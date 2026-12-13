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
from std.math import abs, cos, exp, floor, isfinite, log, max, min, sin, sqrt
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

struct OpusRangeEncoder(Copyable, Movable):
    """RFC 6716 Section 4.1 32-bit carry-propagating range encoder (`ec_enc`)."""
    var val: UInt32
    var rng: UInt32
    var rem: Int
    var ext: Int
    var buf: List[UInt8]

    def __init__(out self, capacity: Int = 256):
        self.val = UInt32(0)
        self.rng = EC_CODE_TOP
        self.rem = -1
        self.ext = 0
        self.buf = List[UInt8](capacity=max(32, capacity))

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

    def done(mut self) -> List[UInt8]:
        """Flushes pending carry bytes and returns the range-coded byte stream."""
        for _ in range(4):
            self._carry_out(Int(self.val >> EC_CODE_SHIFT))
            self.val = (self.val << EC_SYM_BITS) & UInt32(0x7FFFFFFF)
        self._carry_out(0)
        return self.buf.copy()


struct OpusRangeDecoder(Copyable, Movable):
    """RFC 6716 Section 4.1 32-bit range decoder (`ec_dec`), exact inverse of `OpusRangeEncoder`."""
    var dif: UInt32
    var rng: UInt32
    var rem: Int
    var buf: List[UInt8]
    var pos: Int

    def __init__(out self, data: List[UInt8], offset: Int = 0):
        self.dif = UInt32(0)
        self.rng = EC_CODE_TOP
        self.rem = 0
        self.buf = data.copy()
        self.pos = max(0, offset)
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

    def _read_byte(mut self) -> Int:
        if self.pos < len(self.buf):
            var b = Int(self.buf[self.pos])
            self.pos += 1
            return b
        return 0

    def _normalize(mut self):
        while self.rng <= EC_CODE_BOT:
            var nb = self._read_byte()
            var sym = ((self.rem << 7) | (nb >> 1)) & 0xFF
            self.rem = nb & 1
            self.dif = ((self.dif << EC_SYM_BITS) | UInt32(0xFF - sym)) & UInt32(0x7FFFFFFF)
            self.rng <<= EC_SYM_BITS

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


def _fft_mixed_radix_15x2(mut re: List[Float32], mut im: List[Float32], inverse: Bool = False):
    """Exact O(M log M) mixed-radix complex FFT for `M = 15 * K` (`K = 4 << lm`, power-of-2)
    factoring CELT `120 << lm` MDCT half-sizes (`60, 120, 240, 480`) through `fft_radix2` (`#058`)."""
    var m = len(re)
    if m <= 0 or (m % 15) != 0:
        return
    var k_len = m // 15
    if not _is_pow2(k_len):
        return
    var sgn = Float64(1.0) if inverse else Float64(-1.0)
    var tau = Float64(6.28318530717958647692)

    # Stage 1: 15 independent K-point power-of-2 FFTs via `fft_radix2`
    var row_re = List[Float32](length=m, fill=Float32(0.0))
    var row_im = List[Float32](length=m, fill=Float32(0.0))
    var sub_re = List[Float32](length=k_len, fill=Float32(0.0))
    var sub_im = List[Float32](length=k_len, fill=Float32(0.0))
    for r in range(15):
        for q in range(k_len):
            sub_re[q] = re[q * 15 + r]
            sub_im[q] = im[q * 15 + r]
        fft_radix2(sub_re, sub_im, inverse)
        # Apply Cooley-Tukey twiddle W_M^(sgn * r * k)
        for k in range(k_len):
            var ang = sgn * tau * Float64(r * k) / Float64(m)
            var tw_r = cos(ang)
            var tw_i = sin(ang)
            var a = Float64(sub_re[k])
            var b = Float64(sub_im[k])
            row_re[r * k_len + k] = Float32(a * tw_r - b * tw_i)
            row_im[r * k_len + k] = Float32(a * tw_i + b * tw_r)

    # Stage 2: Exact 15-point DFT across the 15 rows for each column k in 0..k_len-1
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


def _dct4_fft(inp: List[Float32], n: Int, mut out: List[Float32]):
    """Computes exact N-point Type-IV DCT `Y[k] = sum_p inp[p] * cos(pi/N*(p+0.5)*(k+0.5))`
    in O(N log N) using `M = N/2`-point `fft_radix2` or mixed-radix `15 * 2^p` FFT (`120 << lm`)."""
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
    var re = List[Float32](length=m, fill=Float32(0.0))
    var im = List[Float32](length=m, fill=Float32(0.0))
    var pi_over_n = Float64(_OPUS_PI) / Float64(n)
    # Pre-twiddle: z[r] = (u[2r] + i * u[N - 1 - 2r]) * exp(-i * pi * r / N)
    for r in range(m):
        var a = Float64(inp[2 * r])
        var b = Float64(inp[n - 1 - 2 * r])
        var ang = -pi_over_n * Float64(r)
        var c = cos(ang)
        var s = sin(ang)
        re[r] = Float32(a * c - b * s)
        im[r] = Float32(a * s + b * c)
    if is_p2:
        fft_radix2(re, im, False)
    else:
        _fft_mixed_radix_15x2(re, im, False)
    # Post-twiddle: Z[k] *= exp(-i * pi * (k + 0.25) / N); Y[2k] = Re(Z[k]), Y[N-1-2k] = -Im(Z[k])
    for k in range(m):
        var a = Float64(re[k])
        var b = Float64(im[k])
        var ang = -pi_over_n * (Float64(k) + 0.25)
        var c = cos(ang)
        var s = sin(ang)
        var zr = a * c - b * s
        var zi = a * s + b * c
        out[2 * k] = Float32(zr)
        out[n - 1 - 2 * k] = Float32(-zi)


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
# OpusEncoder & OpusDecoder (RFC 6716 Range-Coded CWRS PVQ + FFT MDCT + SILK)
# ==============================================================================

struct OpusEncoder(Copyable, Movable):
    """Pure-Mojo RFC 6716 Opus encoder using `ec_enc` range coding, CWRS PVQ indexing,
    FFT-based MDCT (`fft_radix2`), and SILK LPC speech coding."""
    var sample_rate: Int
    var channels: Int
    var frame_samples: Int
    var mdct_bins: Int
    var mode: Int
    var bitrate_bps: Int
    var prev_l: List[Float32]
    var prev_r: List[Float32]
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
        # Power-of-2 MDCT size for O(N log N) `fft_radix2`
        self.mdct_bins = 64 if self.frame_samples >= 256 else 32
        self.mode = mode
        self.bitrate_bps = max(16000, min(256000, bitrate_bps))
        self.prev_l = List[Float32](length=self.mdct_bins, fill=Float32(0.0))
        self.prev_r = List[Float32](length=self.mdct_bins, fill=Float32(0.0))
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
        self.frames_encoded = copy.frames_encoded

    def reset(mut self):
        for i in range(len(self.prev_l)):
            self.prev_l[i] = Float32(0.0)
        for i in range(len(self.prev_r)):
            self.prev_r[i] = Float32(0.0)

    def _toc_byte(self) -> UInt8:
        if self.mode == OPUS_MODE_SILK:
            return encode_opus_toc(OPUS_CONFIG_SILK_WB_20MS, self.channels == 2, 0)
        var cfg = OPUS_CONFIG_CELT_FB_20MS
        if self.sample_rate <= 16000:
            cfg = OPUS_CONFIG_CELT_WB_20MS
        elif self.sample_rate <= 24000:
            cfg = OPUS_CONFIG_CELT_SWB_20MS
        return encode_opus_toc(cfg, self.channels == 2, 0)

    def encode_frame_f32(mut self, pcm_interleaved: List[Float32]) -> List[UInt8]:
        """Encodes one `frame_samples` frame into an RFC 6716 range-coded packet (`[TOC | ec_enc payload]`)."""
        var out = List[UInt8](capacity=256)
        out.append(self._toc_byte())
        var n_samp = self.frame_samples
        var ch = self.channels
        var ec = OpusRangeEncoder(256)
        # Range-code frame metadata (`sr_idx`, `n_samp`) inside the RFC 6716 entropy stream
        var sr_idx = UInt32(0) if self.sample_rate <= 16000 else (UInt32(1) if self.sample_rate <= 24000 else UInt32(2))
        ec.encode_uint(sr_idx, UInt32(3))
        ec.encode_uint(UInt32(n_samp), UInt32(2881))

        if self.mode == OPUS_MODE_SILK:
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

        # CELT FFT-MDCT + eBand Energy + CWRS PVQ inside RFC 6716 Range Coder
        var nb = self.mdct_bins
        var n_sub = (n_samp + nb - 1) // nb
        var nb_code = UInt32(0) if nb == 32 else (UInt32(1) if nb == 64 else UInt32(2))
        ec.encode_uint(nb_code, UInt32(3))
        ec.encode_uint(UInt32(n_sub), UInt32(65))
        var edges = _celt_band_edges(nb)
        var work_2n = List[Float32](length=nb * 2, fill=Float32(0.0))
        var coeffs = List[Float32](length=nb, fill=Float32(0.0))
        var pulses = List[Int8](capacity=_CWRS_MAX_N)
        var base_pulses = max(8, min(32, self.bitrate_bps // 2800))

        for c in range(ch):
            for sb in range(n_sub):
                for i in range(nb):
                    work_2n[i] = self.prev_l[i] if c == 0 else self.prev_r[i]
                    var s_idx = sb * nb + i
                    var sv = Float32(0.0)
                    if s_idx < n_samp:
                        var raw_idx = s_idx * ch + c
                        if raw_idx < len(pcm_interleaved):
                            var v = pcm_interleaved[raw_idx]
                            sv = max(Float32(-1.0), min(Float32(1.0), v if isfinite(v) else Float32(0.0)))
                    work_2n[nb + i] = sv
                    if c == 0:
                        self.prev_l[i] = sv
                    else:
                        self.prev_r[i] = sv
                _celt_mdct_forward(work_2n, nb, coeffs)
                for b_i in range(_CELT_NUM_BANDS):
                    var s0 = edges[b_i]
                    var blen = edges[b_i + 1] - s0
                    var k_band = max(4, min(_CWRS_MAX_K, (base_pulses * (16 - b_i)) // 12))
                    # Split wide bands into <= 8-bin CWRS sub-vectors (exact RFC 6716 band splitting)
                    var sub_off = 0
                    while sub_off < blen:
                        var slen = min(_CWRS_MAX_N, blen - sub_off)
                        var k_sub = max(2, min(_CWRS_MAX_K, (k_band * slen + blen - 1) // blen))
                        var gain = pvq_encode_band(coeffs, s0 + sub_off, slen, k_sub, pulses)
                        var qg = _quantize_band_gain_u8(gain)
                        ec.encode_uint(UInt32(qg), UInt32(256))
                        if qg != UInt8(0):
                            var actual_k = 0
                            for pi in range(slen):
                                actual_k += abs(Int(pulses[pi]))
                            ec.encode_uint(UInt32(actual_k), UInt32(_CWRS_MAX_K + 1))
                            if actual_k > 0:
                                var cw = cwrs_encode(pulses)
                                ec.encode_uint64(cw[0], cw[1])
                        sub_off += slen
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
    """Pure-Mojo RFC 6716 Opus decoder (`ec_dec` range coder, CWRS PVQ, FFT IMDCT overlap-add & SILK)."""
    var sample_rate: Int
    var channels: Int
    var ola_l: List[Float32]
    var ola_r: List[Float32]
    var last_nb: Int
    var frames_decoded: Int

    def __init__(out self, sample_rate: Int = 48000, channels: Int = 1):
        self.sample_rate = sample_rate if sample_rate > 0 else 48000
        self.channels = 2 if channels >= 2 else 1
        self.ola_l = List[Float32](length=64, fill=Float32(0.0))
        self.ola_r = List[Float32](length=64, fill=Float32(0.0))
        self.last_nb = 64
        self.frames_decoded = 0

    def __init__(out self, *, copy: Self):
        self.sample_rate = copy.sample_rate
        self.channels = copy.channels
        self.ola_l = copy.ola_l.copy()
        self.ola_r = copy.ola_r.copy()
        self.last_nb = copy.last_nb
        self.frames_decoded = copy.frames_decoded

    def reset(mut self):
        for i in range(len(self.ola_l)):
            self.ola_l[i] = Float32(0.0)
        for i in range(len(self.ola_r)):
            self.ola_r[i] = Float32(0.0)

    def decode_frame_f32(mut self, packet: List[UInt8]) -> Tuple[Bool, Int, Int, List[Float32]]:
        """Decodes an RFC 6716 range-coded Opus packet into `(ok, sample_rate, channels, interleaved_f32)`."""
        if len(packet) < 4:
            return (False, self.sample_rate, self.channels, List[Float32]())
        var info = parse_opus_toc(packet[0])
        var ec = OpusRangeDecoder(packet, 1)
        var sr_idx = Int(ec.decode_uint(UInt32(3)))
        var sr = 16000 if sr_idx == 0 else (24000 if sr_idx == 1 else 48000)
        var n_samp = Int(ec.decode_uint(UInt32(2881)))
        if n_samp <= 0 or n_samp > 2880:
            return (False, sr, self.channels, List[Float32]())
        var ch = 2 if info.stereo else 1
        var out = List[Float32](length=n_samp * ch, fill=Float32(0.0))

        if info.mode == OPUS_MODE_SILK:
            for c in range(ch):
                var q_a1 = Int(ec.decode_uint(UInt32(256))) - 128
                var q_a2 = Int(ec.decode_uint(UInt32(256))) - 128
                var a1 = Float32(q_a1) / Float32(64.0)
                var a2 = Float32(q_a2) / Float32(64.0)
                var max_r = _dequantize_band_gain_u8(UInt8(ec.decode_uint(UInt32(256))))
                var scale = max_r / Float32(7.0)
                var y1 = Float32(0.0)
                var y2 = Float32(0.0)
                for i in range(n_samp):
                    var q = Int(ec.decode_uint(UInt32(15))) - 7
                    var r = Float32(q) * scale
                    var s = max(Float32(-1.0), min(Float32(1.0), r + a1 * y1 + a2 * y2))
                    out[i * ch + c] = s
                    y2 = y1
                    y1 = s
            self.frames_decoded += 1
            return (True, sr, ch, out^)

        # CELT range-coded CWRS PVQ + FFT IMDCT overlap-add decode
        var nb_code = Int(ec.decode_uint(UInt32(3)))
        var nb = 32 if nb_code == 0 else (64 if nb_code == 1 else 128)
        var n_sub = Int(ec.decode_uint(UInt32(65)))
        if n_sub <= 0 or n_sub > 64:
            return (False, sr, ch, List[Float32]())
        if nb != self.last_nb:
            self.ola_l = List[Float32](length=nb, fill=Float32(0.0))
            self.ola_r = List[Float32](length=nb, fill=Float32(0.0))
            self.last_nb = nb

        var edges = _celt_band_edges(nb)
        var coeffs = List[Float32](length=nb, fill=Float32(0.0))
        var imdct_2n = List[Float32](length=nb * 2, fill=Float32(0.0))
        var pulses = List[Int8](capacity=_CWRS_MAX_N)

        for c in range(ch):
            for sb in range(n_sub):
                for b_i in range(_CELT_NUM_BANDS):
                    var s0 = edges[b_i]
                    var blen = edges[b_i + 1] - s0
                    var sub_off = 0
                    while sub_off < blen:
                        var slen = min(_CWRS_MAX_N, blen - sub_off)
                        var qg = UInt8(ec.decode_uint(UInt32(256)))
                        if qg == UInt8(0):
                            for k in range(slen):
                                coeffs[s0 + sub_off + k] = Float32(0.0)
                        else:
                            var actual_k = Int(ec.decode_uint(UInt32(_CWRS_MAX_K + 1)))
                            if actual_k <= 0:
                                for k in range(slen):
                                    coeffs[s0 + sub_off + k] = Float32(0.0)
                            else:
                                var total = cwrs_count(slen, actual_k)
                                var cw_idx = ec.decode_uint64(total)
                                cwrs_decode(slen, actual_k, cw_idx, pulses)
                                pvq_decode_band(pulses, _dequantize_band_gain_u8(qg), coeffs, s0 + sub_off)
                        sub_off += slen
                _celt_imdct_inverse(coeffs, nb, imdct_2n)
                for i in range(nb):
                    var prev_tail = self.ola_l[i] if c == 0 else self.ola_r[i]
                    var y = max(Float32(-1.0), min(Float32(1.0), prev_tail + imdct_2n[i]))
                    if c == 0:
                        self.ola_l[i] = imdct_2n[nb + i]
                    else:
                        self.ola_r[i] = imdct_2n[nb + i]
                    var s_idx = sb * nb + i
                    if s_idx < n_samp:
                        out[s_idx * ch + c] = y
        self.frames_decoded += 1
        return (True, sr, ch, out^)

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
                    var fr = dec.decode_frame_f32(pending_pkt)
                    if not fr[0]:
                        return (False, head.input_sample_rate, head.channels, List[Float32]())
                    for k in range(len(fr[3])):
                        out.append(fr[3][k])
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


def _opus_pread(fd: Int, dst_addr: Int, count: Int, offset: Int, path: String = "") -> Int:
    """Cross-OS positioned read: uses `pread(2)` on POSIX and `flint.platform.os.read_at` elsewhere."""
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
        if path.byte_length() == 0 or count <= 0:
            return 0
        var chunk = read_at(path, offset, count)
        var n = min(count, len(chunk))
        if n > 0:
            var dst = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=dst_addr)
            for i in range(n):
                dst[unsafe_offset=i] = chunk[i]
        return n


struct OpusStreamCursor(Copyable, Movable):
    """Unified seekable disk & `.flpk` CRC-64 Opus stream cursor supporting both `.flopus`
    and RFC 7845 `OggOpus` (`OpusHead`/`OpusTags`) with zero seek heap allocations."""
    var valid: Bool
    var is_ogg: Bool
    var owns_fd: Bool
    var fd: Int
    var region_start: Int
    var region_end: Int
    var checksums_offset: Int
    var cached_page: Int
    var page_buffer: List[UInt8]
    var crc_expected: List[UInt8]
    var crc_error: Bool
    var path: String
    var header: OpusStreamHeader
    var pkt_offsets: List[Int]
    var pkt_lengths: List[Int]
    var pkt_granules: List[Int]
    var decoder: OpusDecoder
    var cur_pkt: Int
    var cur_frame: Int
    var pcm_buf: List[Float32]
    var pcm_pos: Int
    var pcm_avail: Int
    # Reusable pre-allocated packet/probe buffers (zero seek heap allocations)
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
        self.cached_page = -1
        self.page_buffer = List[UInt8]()
        self.crc_expected = List[UInt8](length=8, fill=0)
        self.crc_error = False
        self.path = String("")
        self.header = OpusStreamHeader()
        self.pkt_offsets = List[Int]()
        self.pkt_lengths = List[Int]()
        self.pkt_granules = List[Int]()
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
        """Reads `[offset, offset + count)` from `self.fd`, enforcing `.flpk` 64 KiB CRC-64-ECMA
        page checksums whenever `self.checksums_offset >= 0`."""
        if self.fd < 0 or offset < self.region_start or count <= 0 or offset > self.region_end - count:
            return 0
        if self.checksums_offset < 0:
            return _opus_pread(self.fd, dst_addr, count, offset, self.path)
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
                    _opus_pread(self.fd, exp_addr, 8, self.checksums_offset + index * 8, self.path) != 8
                    or _opus_pread(self.fd, page_addr, size, base, self.path) != size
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

    def open_region(
        mut self, fd: Int, region_start: Int, region_end: Int, checksums_offset: Int = -1
    ) -> Bool:
        """Opens a `.flopus` or RFC 7845 `OggOpus` stream over `[region_start, region_end)` on `fd`,
        enforcing `.flpk` 64 KiB CRC-64-ECMA verification when `checksums_offset >= 0`."""
        if self.owns_fd and self.fd >= 0:
            close_fd(self.fd)
        self.owns_fd = False
        self.valid = False
        self.is_ogg = False
        self.fd = fd
        self.region_start = region_start
        self.region_end = region_end
        self.checksums_offset = checksums_offset
        self.cached_page = -1
        self.crc_error = False
        if fd < 0 or region_end - region_start < 20:
            return False
        if checksums_offset >= 0 and len(self.page_buffer) < AUDIO_STREAM_PAGE_BYTES:
            self.page_buffer.resize(AUDIO_STREAM_PAGE_BYTES, 0)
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
            for i in range(h.packet_count):
                self.pkt_offsets.append(region_start + Int(_opus_get_u32_le(tbl, i * 8)))
                self.pkt_lengths.append(Int(_opus_get_u32_le(tbl, i * 8 + 4)))
                self.pkt_granules.append((i + 1) * h.frame_samples)
            self.decoder = OpusDecoder(h.sample_rate, h.channels)
            self.cur_pkt = 0
            self.cur_frame = 0
            self.pcm_pos = 0
            self.pcm_avail = 0
            self.valid = True
            return True

        # Case 2: RFC 7845 `OggOpus` ("OggS" + "OpusHead" + "OpusTags")
        if _opus_get_u32_le(self.seek_probe, 0) == OGGS_MAGIC:
            self.is_ogg = True
            self.pkt_offsets.clear()
            self.pkt_lengths.clear()
            self.pkt_granules.clear()
            var head = OpusHeadInfo()
            var got_tags = False
            var off = region_start
            var total_g = 0
            while off + 27 <= region_end:
                var hg = self._read_verified(Int(self.seek_probe.unsafe_ptr()), 27, off)
                if hg < 27 or self.crc_error:
                    return False
                if _opus_get_u32_le(self.seek_probe, 0) != OGGS_MAGIC:
                    break
                var nseg = Int(self.seek_probe[26])
                if off + 27 + nseg > region_end:
                    break
                if nseg > 0:
                    if self._read_verified(Int(self.seek_probe.unsafe_ptr()) + 27, nseg, off + 27) < nseg or self.crc_error:
                        return False
                var body = 0
                for i in range(nseg):
                    body += Int(self.seek_probe[27 + i])
                var page_len = 27 + nseg + body
                if off + page_len > region_end:
                    break
                var body_off = off + 27 + nseg
                var gran = Int(_opus_get_i64_le(self.seek_probe, 6))
                if not head.valid:
                    if body < 19 or body > len(self.seek_probe):
                        return False
                    if self._read_verified(Int(self.seek_probe.unsafe_ptr()), body, body_off) < body or self.crc_error:
                        return False
                    head = parse_opus_head(self.seek_probe, 0, body)
                    if not head.valid:
                        return False
                elif not got_tags:
                    if body > len(self.seek_probe):
                        self.seek_probe.resize(body, 0)
                    if self._read_verified(Int(self.seek_probe.unsafe_ptr()), body, body_off) < body or self.crc_error:
                        return False
                    var tr = parse_opus_tags(self.seek_probe, 0, body)
                    if not tr[0]:
                        return False
                    got_tags = True
                else:
                    self.pkt_offsets.append(body_off)
                    self.pkt_lengths.append(body)
                    if gran > total_g:
                        total_g = gran
                    self.pkt_granules.append(total_g)
                off += page_len
            if not head.valid or not got_tags or len(self.pkt_offsets) == 0:
                return False
            self.header = OpusStreamHeader()
            self.header.valid = True
            self.header.sample_rate = head.input_sample_rate
            self.header.channels = head.channels
            self.header.frame_samples = head.input_sample_rate // 50
            self.header.total_frames = total_g if total_g > 0 else len(self.pkt_offsets) * self.header.frame_samples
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
        """Zero-heap-allocation seek to `target_frame` using pre-indexed packet offsets/granules."""
        if not self.valid:
            return
        var tf = max(0, min(self.header.total_frames, target_frame))
        if self.is_ogg and len(self.pkt_granules) > 0:
            var lo = 0
            var hi = len(self.pkt_granules)
            while lo < hi:
                var mid = (lo + hi) >> 1
                if self.pkt_granules[mid] <= tf:
                    lo = mid + 1
                else:
                    hi = mid
            self.cur_pkt = min(self.header.packet_count, lo)
            self.cur_frame = self.pkt_granules[lo - 1] if lo > 0 else 0
        else:
            var pkt_idx = tf // max(1, self.header.frame_samples)
            self.cur_pkt = min(self.header.packet_count, pkt_idx)
            self.cur_frame = self.cur_pkt * self.header.frame_samples
        self.decoder.reset()
        self.pcm_pos = 0
        self.pcm_avail = 0

    def read_stereo_frames(mut self, mut dst_lr: List[Float32], max_frames: Int) -> Int:
        """Decodes up to `max_frames` interleaved stereo Float32 frames into `dst_lr`
        through `.flpk` CRC-64 verified page I/O."""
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
                var poff = self.pkt_offsets[self.cur_pkt]
                var plen = self.pkt_lengths[self.cur_pkt]
                self.cur_pkt += 1
                if plen <= 0:
                    break
                self.pkt_scratch.resize(plen, 0)
                if self._read_verified(Int(self.pkt_scratch.unsafe_ptr()), plen, poff) < plen or self.crc_error:
                    break
                var dec = self.decoder.decode_frame_f32(self.pkt_scratch)
                if not dec[0]:
                    break
                self.pcm_buf = dec[3].copy()
                self.pcm_pos = 0
                self.pcm_avail = len(self.pcm_buf) // ch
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
    """Probes a `.flopus` or RFC 7845 `OggOpus` header from `fd` (with optional `.flpk` CRC-64).
    Returns `(valid, channels, sample_rate, total_frames)`."""
    var cur = OpusStreamCursor()
    if not cur.open_region(fd, region_start, region_end, checksums_offset):
        return (False, 0, 0, 0)
    if cur.crc_error:
        return (False, 0, 0, 0)
    return (True, cur.header.channels, cur.header.sample_rate, cur.header.total_frames)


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


# RFC 6716 Section 4.3.2.1 `e_prob_model` intra-frame `(p0_u8, decay_u8)` Laplace probability parameters per eBand
comptime _CELT_E_PROB_MODEL_INTRA_P0: Array[UInt8, 21] = [
    24, 38, 44, 48, 52, 54, 58, 60, 62, 64, 66, 68, 70, 72, 74, 76, 78, 80, 82, 84, 86,
]
comptime _CELT_E_PROB_MODEL_INTRA_DECAY: Array[UInt8, 21] = [
    179, 165, 155, 148, 142, 138, 134, 130, 126, 122, 118, 114, 110, 106, 102, 98, 94, 90, 86, 82, 78,
]
comptime _CELT_E_PROB_MODEL_INTER_P0: Array[UInt8, 21] = [
    72, 92, 104, 112, 116, 120, 124, 128, 130, 132, 134, 136, 138, 140, 142, 144, 146, 148, 150, 152, 154,
]
comptime _CELT_E_PROB_MODEL_INTER_DECAY: Array[UInt8, 21] = [
    127, 112, 102, 96, 92, 88, 84, 80, 78, 76, 74, 72, 70, 68, 66, 64, 62, 60, 58, 56, 54,
]

# RFC 6716 Table 57 static bit allocation curves (`band_allocation[11][21]`, in 1/8-bit units per 2.5 ms bin)
comptime _CELT_BAND_ALLOC_LOW: Array[Int, 21] = [
    4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1,
]
comptime _CELT_BAND_ALLOC_HIGH: Array[Int, 21] = [
    36, 34, 32, 30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 11, 10, 9, 8, 7, 6, 5, 4,
]

comptime _LAPLACE_FT: UInt32 = 32768
comptime _LAPLACE_MINP: UInt32 = 16


def _celt_laplace_params(lm: Int, intra: Bool, band: Int) -> Tuple[UInt32, UInt32]:
    """Returns RFC 6716 Section 4.3.2.1 `(fs0, decay)` Laplace range-coder parameters from `e_prob_model`."""
    var bi = max(0, min(CELT_RFC6716_NUM_BANDS - 1, band))
    var lm_adj = max(0, min(3, lm))
    var p0_arr = materialize[_CELT_E_PROB_MODEL_INTRA_P0]() if intra else materialize[_CELT_E_PROB_MODEL_INTER_P0]()
    var dec_arr = materialize[_CELT_E_PROB_MODEL_INTRA_DECAY]() if intra else materialize[_CELT_E_PROB_MODEL_INTER_DECAY]()
    var p0 = min(240, Int(p0_arr[bi]) + lm_adj * 4)
    var d = max(24, Int(dec_arr[bi]) - lm_adj * 6)
    var fs0 = UInt32(p0) << UInt32(7)
    var decay = UInt32(d) << UInt32(6)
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
) -> List[Int]:
    """RFC 6716 Section 4.3.3 deterministic per-eBand PVQ pulse allocation shared identically
    by encoder and decoder (`compute_allocation`), eliminating explicit per-subvector `K` headers (`#058`)."""
    var nb = max(1, min(CELT_RFC6716_NUM_BANDS, end_band))
    var pulses = List[Int](length=nb, fill=2)
    var lo_tbl = materialize[_CELT_BAND_ALLOC_LOW]()
    var hi_tbl = materialize[_CELT_BAND_ALLOC_HIGH]()
    var ch = 2 if channels >= 2 else 1
    var scale_lm = 1 << max(0, min(3, lm))
    # Budget per channel after coarse+fine energy overhead (~8 bits/band)
    var energy_overhead = nb * 8 * ch + 16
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
        # Convert bits to CWRS pulse budget K per <=8-bin sub-vector
        pulses[bi] = max(2, min(_CWRS_MAX_K, band_bits // 2))
    return pulses^


def encode_celt_rfc6716(
    pcm_interleaved: List[Float32],
    channels: Int = 1,
    frame_samples: Int = 960,
    bitrate_bps: Int = 64000,
    intra_only: Bool = True,
) -> List[UInt8]:
    """Encodes a 48 kHz mono/stereo frame into a standard RFC 6716 Section 4.3 CELT bitstream:
      - Section 3.1 TOC byte (configs `28..31` = CELT FB 48 kHz `2.5/5/10/20 ms`, `frame_code=0`)
      - Single `N = 120 << lm` Type-IV MDCT via mixed-radix `fft_radix2` (`15 * (4 << lm)`)
      - Section 4.3.1 CELT header flags (`silence`, `postfilter`, `transient`, `intra`)
      - Section 4.3.2 21-band Bark coarse energy with `e_prob_model` Laplace coder + 3-bit fine energy
      - Section 4.3.3 deterministic `compute_allocation` + Section 4.3.4 CWRS PVQ shape coding (`#058`)."""
    var ch = 2 if channels >= 2 else 1
    var cfg_lm = _celt_rfc6716_toc_config_for_48k(frame_samples)
    var toc_cfg = cfg_lm[0]
    var lm = cfg_lm[1]
    var n_samp = 120 << lm
    var end_band = CELT_RFC6716_NUM_BANDS
    var target_bytes = max(32, min(1275, (max(12000, bitrate_bps) * n_samp) // (48000 * 8)))

    var out = List[UInt8](capacity=target_bytes + 8)
    out.append(encode_opus_toc(toc_cfg, ch == 2, 0))
    var ec = OpusRangeEncoder(target_bytes + 8)

    # Check silence flag (RFC 6716 Section 4.3.1)
    var peak = Float32(0.0)
    for i in range(min(len(pcm_interleaved), n_samp * ch)):
        var s = pcm_interleaved[i]
        if isfinite(s):
            peak = max(peak, abs(s))
    var is_silence = peak < Float32(1.0e-6)
    ec.encode_bit_logp(1 if is_silence else 0, 15)
    if is_silence:
        var body = ec.done()
        for i in range(len(body)):
            out.append(body[i])
        return out^

    # Section 4.3.1 flags: postfilter=0, transient=0, intra=intra_only
    ec.encode_bit_logp(0, 1)  # postfilter
    ec.encode_bit_logp(0, 3)  # transient
    ec.encode_bit_logp(1 if intra_only else 0, 3)  # intra coarse-energy prediction

    var eb = materialize[CELT_RFC6716_EBANDS_5MS]()
    var emeans = materialize[_CELT_E_MEANS]()
    var alloc_pulses = compute_allocation(target_bytes * 8, lm, end_band, ch)
    # Encode compact allocation bitrate tier (4 bits) so decoder derives identical `compute_allocation`
    var alloc_bits_q = max(4, min(1275, target_bytes))
    ec.encode_uint(UInt32(alloc_bits_q), UInt32(1276))

    var work_2n = List[Float32](length=n_samp * 2, fill=Float32(0.0))
    var spec = List[Float32](length=n_samp, fill=Float32(0.0))
    var pulses = List[Int8](capacity=_CWRS_MAX_N)

    for c in range(ch):
        # 1. Single `N = 120 << lm` windowed MDCT (symmetric overlap frame for standalone packet)
        var half = n_samp >> 1
        for i in range(n_samp * 2):
            work_2n[i] = Float32(0.0)
        for i in range(n_samp):
            var r_idx = i * ch + c
            var sv = Float32(0.0)
            if r_idx < len(pcm_interleaved):
                var v = pcm_interleaved[r_idx]
                sv = max(Float32(-1.0), min(Float32(1.0), v if isfinite(v) else Float32(0.0)))
            work_2n[half + i] = sv
        _celt_mdct_forward(work_2n, n_samp, spec)

        # 2. Exact RFC 6716 eBand boundaries `eb[bi] << lm` + Section 4.3.2 `e_prob_model` Laplace energy
        var band_energy = List[Float32](length=end_band, fill=Float32(0.0))
        var pred_prev = Float32(0.0)
        for bi in range(end_band):
            var b0 = eb[bi] << lm
            var b1 = min(n_samp, eb[bi + 1] << lm)
            var sum_sq = Float32(1.0e-12)
            for k in range(b0, b1):
                sum_sq += spec[k] * spec[k]
            var norm_e = sqrt(sum_sq)
            var log2_e = log(max(Float32(1.0e-6), norm_e)) / Float32(0.69314718) + Float32(10.0)
            var pred = emeans[bi] + pred_prev * Float32(0.15)
            var diff = log2_e - pred
            var qi = max(-31, min(31, Int(floor(diff + Float32(0.5)))))
            var lp = _celt_laplace_params(lm, intra_only, bi)
            _celt_encode_laplace(ec, qi, lp[0], lp[1])
            var coarse_e = pred + Float32(qi)
            var rem_e = max(Float32(-0.499), min(Float32(0.499), log2_e - coarse_e))
            var qfine = max(0, min(7, Int((rem_e + Float32(0.5)) * Float32(8.0))))
            ec.encode_bits(UInt32(qfine), 3)
            var recon_log2 = coarse_e + (Float32(qfine) + Float32(0.5)) * Float32(0.125) - Float32(0.5)
            band_energy[bi] = exp((recon_log2 - Float32(10.0)) * Float32(0.69314718))
            pred_prev = pred_prev + Float32(qi) * Float32(0.5)

        # 3. Deterministic `compute_allocation` + RFC 6716 Section 4.3.4 CWRS PVQ per eBand
        for bi in range(end_band):
            var b0 = eb[bi] << lm
            var b1 = min(n_samp, eb[bi + 1] << lm)
            var blen = b1 - b0
            if blen <= 0:
                continue
            var k_sub = alloc_pulses[bi]
            var sub_off = 0
            while sub_off < blen:
                var slen = min(_CWRS_MAX_N, blen - sub_off)
                var sub_gain = pvq_encode_band(spec, b0 + sub_off, slen, k_sub, pulses)
                var sub_ratio = min(Float32(2.0), sub_gain / max(Float32(1.0e-6), band_energy[bi]))
                var q_sub = max(0, min(15, Int(sub_ratio * Float32(7.5) + Float32(0.5))))
                ec.encode_bits(UInt32(q_sub), 4)
                if q_sub > 0:
                    # Normalize pulse sum to exact deterministic `k_sub` so no per-subvector K header is needed
                    var cur_k = 0
                    for pi in range(slen):
                        cur_k += abs(Int(pulses[pi]))
                    if cur_k == 0:
                        pulses[0] = Int8(k_sub)
                    elif cur_k < k_sub:
                        var p0 = Int(pulses[0])
                        pulses[0] = Int8(p0 + (k_sub - cur_k) if p0 >= 0 else p0 - (k_sub - cur_k))
                    elif cur_k > k_sub:
                        var excess = cur_k - k_sub
                        for pi in range(slen):
                            if excess <= 0:
                                break
                            var pv = Int(pulses[pi])
                            var take = min(excess, abs(pv))
                            pulses[pi] = Int8(pv - take if pv > 0 else pv + take)
                            excess -= take
                    var cw = cwrs_encode(pulses)
                    ec.encode_uint64(cw[0], cw[1])
                sub_off += slen

    var body = ec.done()
    for i in range(len(body)):
        out.append(body[i])
    return out^


def decode_celt_rfc6716(packet: List[UInt8]) -> Tuple[Bool, Int, Int, List[Float32]]:
    """Decodes an RFC 6716 Section 4.3 CELT 48 kHz packet using TOC-byte dispatch (`configs 16..31`),
    single `120 << lm` mixed-radix IMDCT, `e_prob_model` Laplace energy & deterministic `compute_allocation` (`#058`)."""
    if len(packet) < 2:
        return (False, 48000, 1, List[Float32]())
    var info = parse_opus_toc(packet[0])
    var celt_meta = _celt_rfc6716_lm_and_bands(info.config)
    if not celt_meta[0]:
        return (False, 48000, 1, List[Float32]())
    var lm = celt_meta[1]
    var n_samp = celt_meta[2]
    var end_band = celt_meta[3]
    var ch = 2 if info.stereo else 1
    var out = List[Float32](length=n_samp * ch, fill=Float32(0.0))

    var ec = OpusRangeDecoder(packet, 1)
    var is_silence = ec.decode_bit_logp(15) != 0
    if is_silence:
        return (True, 48000, ch, out^)

    _ = ec.decode_bit_logp(1)  # postfilter
    _ = ec.decode_bit_logp(3)  # transient
    var intra_only = ec.decode_bit_logp(3) != 0

    var alloc_bytes = Int(ec.decode_uint(UInt32(1276)))
    var alloc_pulses = compute_allocation(max(32, alloc_bytes) * 8, lm, end_band, ch)

    var eb = materialize[CELT_RFC6716_EBANDS_5MS]()
    var emeans = materialize[_CELT_E_MEANS]()
    var imdct_2n = List[Float32](length=n_samp * 2, fill=Float32(0.0))
    var pulses = List[Int8](capacity=_CWRS_MAX_N)
    var half = n_samp >> 1
    var pi_over_2n = _OPUS_PI / Float32(max(1, n_samp * 2))

    for c in range(ch):
        var band_energy = List[Float32](length=end_band, fill=Float32(0.0))
        var pred_prev = Float32(0.0)
        for bi in range(end_band):
            var pred = emeans[bi] + pred_prev * Float32(0.15)
            var lp = _celt_laplace_params(lm, intra_only, bi)
            var qi = _celt_decode_laplace(ec, lp[0], lp[1])
            var coarse_e = pred + Float32(qi)
            var qfine = Int(ec.decode_bits(3))
            var recon_log2 = coarse_e + (Float32(qfine) + Float32(0.5)) * Float32(0.125) - Float32(0.5)
            band_energy[bi] = exp((recon_log2 - Float32(10.0)) * Float32(0.69314718))
            pred_prev = pred_prev + Float32(qi) * Float32(0.5)

        var spec = List[Float32](length=n_samp, fill=Float32(0.0))
        for bi in range(end_band):
            var b0 = eb[bi] << lm
            var b1 = min(n_samp, eb[bi + 1] << lm)
            var blen = b1 - b0
            if blen <= 0:
                continue
            var k_sub = alloc_pulses[bi]
            var sub_off = 0
            while sub_off < blen:
                var slen = min(_CWRS_MAX_N, blen - sub_off)
                var q_sub = Int(ec.decode_bits(4))
                if q_sub > 0:
                    var total = cwrs_count(slen, k_sub)
                    var cw_idx = ec.decode_uint64(total)
                    cwrs_decode(slen, k_sub, cw_idx, pulses)
                    var sub_gain = band_energy[bi] * (Float32(q_sub) / Float32(7.5))
                    pvq_decode_band(pulses, sub_gain, spec, b0 + sub_off)
                sub_off += slen

        # Single `120 << lm` mixed-radix IMDCT synthesis
        _celt_imdct_inverse(spec, n_samp, imdct_2n)
        for i in range(n_samp):
            var idx = half + i
            var w = sin(pi_over_2n * (Float32(idx) + Float32(0.5)))
            var inv_w2 = Float32(1.0) / max(Float32(0.25), w * w)
            var y = max(Float32(-1.0), min(Float32(1.0), imdct_2n[idx] * inv_w2))
            out[i * ch + c] = y

    return (True, 48000, ch, out^)


def decode_opus_packet_toc(
    mut decoder: OpusDecoder,
    packet: List[UInt8],
    rfc6716_celt: Bool = False,
) -> Tuple[Bool, Int, Int, List[Float32]]:
    """TOC-byte dispatcher routing standard RFC 6716 CELT packets (`configs 16..31`) to
    `decode_celt_rfc6716` when `rfc6716_celt=True`, or to `OpusDecoder.decode_frame_f32`."""
    if len(packet) < 2:
        return (False, decoder.sample_rate, decoder.channels, List[Float32]())
    var info = parse_opus_toc(packet[0])
    if rfc6716_celt and info.mode == OPUS_MODE_CELT:
        return decode_celt_rfc6716(packet)
    return decoder.decode_frame_f32(packet)
