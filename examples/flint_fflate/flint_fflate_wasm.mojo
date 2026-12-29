"""Flint Fflate — 100% Pure Mojo 1.3 Freestanding WASM32 DEFLATE / ZLIB / GZIP / PKZIP Engine.

Zero-heap, zero-libc `wasm32-unknown-unknown` SIMD128 codec inspired by `101arrowz/fflate`:
  - Standards-compliant RFC 1951 DEFLATE (hash-chained LZ77 + Fixed Huffman / Stored),
    RFC 1951 Inflate (Stored + Fixed + Dynamic Huffman), RFC 1950 ZLIB (Adler-32),
    RFC 1952 GZIP (IEEE CRC-32), and multi-file PKZIP (`PK\x03\x04`) archive builder.
  - Real-time 256-bin byte histogram, Shannon entropy (`bits/byte`), 256-bucket LZ77 match-density
    ribbon, match count / average length telemetry, and 100% bit-exact roundtrip verification.
"""

from std.math import log2, max, min
from std.sys import size_of

comptime MAX_IN: Int = 262144
comptime MAX_OUT: Int = 294912
comptime MAX_ZIP: Int = 524288
comptime MAX_CD: Int = 16384
comptime H_SIZE: Int = 4096
comptime H_MASK: Int = H_SIZE - 1
comptime W_MASK: Int = 32767


struct FflateWasmState:
    # Buffers
    var in_len: Int32
    var out_len: Int32
    var dec_len: Int32
    var in_buf: Array[UInt8, MAX_IN]
    var out_buf: Array[UInt8, MAX_OUT]
    var dec_buf: Array[UInt8, MAX_IN]

    # LZ77 hash chains (zero heap)
    var lz_head: Array[Int32, H_SIZE]
    var lz_prev: Array[Int32, 32768]

    # Huffman scratch for Inflate (supports Dynamic Huffman external files!)
    var h_cnt1: Array[Int32, 16]
    var h_sym1: Array[Int32, 320]
    var h_cnt2: Array[Int32, 16]
    var h_sym2: Array[Int32, 64]
    var h_cntc: Array[Int32, 16]
    var h_symc: Array[Int32, 32]
    var h_lens: Array[Int32, 352]
    var h_offs: Array[Int32, 16]

    # Multi-file PKZIP archive builder state
    var zip_len: Int32
    var cd_len: Int32
    var zip_entries: Int32
    var zip_buf: Array[UInt8, MAX_ZIP]
    var cd_buf: Array[UInt8, MAX_CD]
    var name_buf: Array[UInt8, 256]

    # Analytics & Telemetry
    var hist: Array[Int32, 256]
    var match_map: Array[Float32, 256]    # 0.0..1.0 LZ77 match density per stream slice
    var slice_tot: Array[Int32, 256]
    var slice_mat: Array[Int32, 256]
    var crc32_val: UInt32
    var adler32_val: UInt32
    var entropy: Float32
    var lz_matches: Int32
    var lz_matched_bytes: Int32
    var lz_literals: Int32
    var roundtrip_diffs: Int32


@always_inline
def _st(ptr: Int) -> Pointer[FflateWasmState, MutAnyOrigin]:
    return Pointer[FflateWasmState, MutAnyOrigin](unsafe_from_address=ptr)


@always_inline
def _crc_step(c_in: UInt32, b: UInt8) -> UInt32:
    var c = c_in ^ UInt32(b)
    for _ in range(8):
        var mask = UInt32(0) - (c & UInt32(1))
        c = (c >> UInt32(1)) ^ (UInt32(0xEDB88320) & mask)
    return c


def _calc_crc32(buf: Pointer[UInt8, MutAnyOrigin], n: Int) -> UInt32:
    var c: UInt32 = 0xFFFFFFFF
    for i in range(n):
        c = _crc_step(c, buf.unsafe_offset(i).unsafe_load())
    return c ^ UInt32(0xFFFFFFFF)


def _calc_adler32(buf: Pointer[UInt8, MutAnyOrigin], n: Int) -> UInt32:
    var s1: UInt32 = 1; var s2: UInt32 = 0
    for i in range(n):
        s1 = (s1 + UInt32(buf.unsafe_offset(i).unsafe_load())) % UInt32(65521)
        s2 = (s2 + s1) % UInt32(65521)
    return (s2 << UInt32(16)) | s1


@always_inline
def _rev_bits(code_in: UInt32, bits: Int) -> UInt32:
    var c = code_in; var r: UInt32 = 0
    for _ in range(bits):
        r = (r << UInt32(1)) | (c & UInt32(1))
        c >>= UInt32(1)
    return r


def _len_sym_extra(length: Int) -> Tuple[Int, Int, Int]:
    if length == 258: return (285, 0, 0)
    if length <= 10: return (257 + (length - 3), 0, 0)
    if length <= 18: var d = length - 11; return (265 + (d >> 1), 1, d & 1)
    if length <= 34: var d = length - 19; return (269 + (d >> 2), 2, d & 3)
    if length <= 66: var d = length - 35; return (273 + (d >> 3), 3, d & 7)
    if length <= 130: var d = length - 67; return (277 + (d >> 4), 4, d & 15)
    var d = length - 131
    return (281 + (d >> 5), 5, d & 31)


def _dist_sym_extra(dist: Int) -> Tuple[Int, Int, Int]:
    if dist <= 4: return (dist - 1, 0, 0)
    var d = dist - 1; var eb = 1; var base = 4; var sym = 4
    while eb <= 13:
        var step = 1 << eb
        if d < base + step: return (sym, eb, d - base)
        if d < base + 2 * step: return (sym + 1, eb, d - (base + step))
        base += 2 * step; sym += 2; eb += 1
    return (29, 13, d - 24576)


@always_inline
def _bw_put(
    dst: Pointer[UInt8, MutAnyOrigin], mut pos: Int, cap: Int,
    mut bits: UInt64, mut nbits: Int, val: UInt32, cnt: Int,
):
    bits |= UInt64(val) << UInt64(nbits)
    nbits += cnt
    while nbits >= 8:
        if pos < cap:
            dst.unsafe_offset(pos).unsafe_store(UInt8(bits & UInt64(0xFF)))
            pos += 1
        bits >>= UInt64(8)
        nbits -= 8


@always_inline
def _emit_fix(
    dst: Pointer[UInt8, MutAnyOrigin], mut pos: Int, cap: Int,
    mut bits: UInt64, mut nbits: Int, sym: Int,
):
    if sym <= 143: _bw_put(dst, pos, cap, bits, nbits, _rev_bits(UInt32(0x30 + sym), 8), 8)
    elif sym <= 255: _bw_put(dst, pos, cap, bits, nbits, _rev_bits(UInt32(0x190 + (sym - 144)), 9), 9)
    elif sym <= 279: _bw_put(dst, pos, cap, bits, nbits, _rev_bits(UInt32(sym - 256), 7), 7)
    else: _bw_put(dst, pos, cap, bits, nbits, _rev_bits(UInt32(0xC0 + (sym - 280)), 8), 8)


def _deflate_into(
    s: Pointer[FflateWasmState, MutAnyOrigin],
    src: Pointer[UInt8, MutAnyOrigin], n: Int,
    dst: Pointer[UInt8, MutAnyOrigin], dst_off: Int, dst_cap: Int,
    level: Int, record_stats: Bool,
) -> Int:
    """RFC 1951 DEFLATE encoder into `dst[dst_off..]`, returning written compressed bytes."""
    var pos = dst_off
    var bits: UInt64 = 0
    var nbits = 0

    if record_stats:
        for b in range(256):
            s[].slice_tot[b] = 0; s[].slice_mat[b] = 0; s[].match_map[b] = 0.0
        s[].lz_matches = 0; s[].lz_matched_bytes = 0; s[].lz_literals = 0

    if level <= 0 or n == 0:
        var p = 0
        while True:
            var chunk = min(65535, n - p)
            var last = (p + chunk >= n)
            _bw_put(dst, pos, dst_cap, bits, nbits, UInt32(1 if last else 0), 1)
            _bw_put(dst, pos, dst_cap, bits, nbits, UInt32(0), 2)
            if nbits > 0:
                if pos < dst_cap: dst.unsafe_offset(pos).unsafe_store(UInt8(bits & UInt64(0xFF))); pos += 1
                bits = 0; nbits = 0
            var ln = UInt32(chunk); var nln = ln ^ UInt32(0xFFFF)
            if pos + 4 + chunk <= dst_cap:
                dst.unsafe_offset(pos + 0).unsafe_store(UInt8(ln & UInt32(0xFF)))
                dst.unsafe_offset(pos + 1).unsafe_store(UInt8((ln >> UInt32(8)) & UInt32(0xFF)))
                dst.unsafe_offset(pos + 2).unsafe_store(UInt8(nln & UInt32(0xFF)))
                dst.unsafe_offset(pos + 3).unsafe_store(UInt8((nln >> UInt32(8)) & UInt32(0xFF)))
                pos += 4
                for i in range(chunk):
                    dst.unsafe_offset(pos).unsafe_store(src.unsafe_offset(p + i).unsafe_load())
                    pos += 1
            p += chunk
            if last: break
        if record_stats:
            s[].lz_literals = Int32(n)
        return pos - dst_off

    # BFINAL=1, BTYPE=01 (Fixed Huffman)
    _bw_put(dst, pos, dst_cap, bits, nbits, UInt32(1), 1)
    _bw_put(dst, pos, dst_cap, bits, nbits, UInt32(1), 2)

    for h in range(H_SIZE): s[].lz_head[h] = -1
    var max_chain = 3 if level <= 2 else (14 if level <= 6 else 44)

    var i = 0
    while i < n:
        var best_len = 0
        var best_dist = 0
        if i + 2 < n:
            var b0 = Int(src.unsafe_offset(i).unsafe_load())
            var b1 = Int(src.unsafe_offset(i + 1).unsafe_load())
            var b2 = Int(src.unsafe_offset(i + 2).unsafe_load())
            var h = ((b0 << 8) ^ (b1 << 4) ^ b2) & H_MASK
            var cur = Int(s[].lz_head[h])
            s[].lz_prev[i & W_MASK] = Int32(cur)
            s[].lz_head[h] = Int32(i)
            var steps = 0
            while cur >= 0 and (i - cur) <= 32768 and steps < max_chain:
                steps += 1
                var max_l = min(258, n - i)
                if best_len == 0 or (best_len < max_l and src.unsafe_offset(cur + best_len).unsafe_load() == src.unsafe_offset(i + best_len).unsafe_load()):
                    var ml = 0
                    while ml < max_l and src.unsafe_offset(cur + ml).unsafe_load() == src.unsafe_offset(i + ml).unsafe_load():
                        ml += 1
                    if ml >= 3 and ml > best_len:
                        best_len = ml; best_dist = i - cur
                        if best_len >= 128: break
                var nxt = Int(s[].lz_prev[cur & W_MASK])
                if nxt >= cur: break
                cur = nxt

        if best_len >= 3:
            var ls = _len_sym_extra(best_len)
            _emit_fix(dst, pos, dst_cap, bits, nbits, ls[0])
            if ls[1] > 0: _bw_put(dst, pos, dst_cap, bits, nbits, UInt32(ls[2]), ls[1])
            var ds = _dist_sym_extra(best_dist)
            _bw_put(dst, pos, dst_cap, bits, nbits, _rev_bits(UInt32(ds[0]), 5), 5)
            if ds[1] > 0: _bw_put(dst, pos, dst_cap, bits, nbits, UInt32(ds[2]), ds[1])
            if record_stats:
                s[].lz_matches += 1
                s[].lz_matched_bytes += Int32(best_len)
            for k in range(best_len):
                var pk = i + k
                if record_stats:
                    var bk = min(255, (pk * 256) // max(1, n))
                    s[].slice_tot[bk] += 1; s[].slice_mat[bk] += 1
                if k > 0 and pk + 2 < n:
                    var hk = ((Int(src.unsafe_offset(pk).unsafe_load()) << 8) ^ (Int(src.unsafe_offset(pk + 1).unsafe_load()) << 4) ^ Int(src.unsafe_offset(pk + 2).unsafe_load())) & H_MASK
                    s[].lz_prev[pk & W_MASK] = s[].lz_head[hk]
                    s[].lz_head[hk] = Int32(pk)
            i += best_len
        else:
            _emit_fix(dst, pos, dst_cap, bits, nbits, Int(src.unsafe_offset(i).unsafe_load()))
            if record_stats:
                s[].lz_literals += 1
                var bk = min(255, (i * 256) // max(1, n))
                s[].slice_tot[bk] += 1
            i += 1

    _emit_fix(dst, pos, dst_cap, bits, nbits, 256)
    if nbits > 0:
        if pos < dst_cap: dst.unsafe_offset(pos).unsafe_store(UInt8(bits & UInt64(0xFF))); pos += 1

    if record_stats:
        for b in range(256):
            var tot = s[].slice_tot[b]
            s[].match_map[b] = Float32(s[].slice_mat[b]) / Float32(tot) if tot > 0 else Float32(0.0)
    return pos - dst_off


# ============================================================================
# Full RFC 1951 Inflate (Stored + Fixed + Dynamic Huffman)
# ============================================================================

@always_inline
def _br_get(
    src: Pointer[UInt8, MutAnyOrigin], end: Int,
    mut pos: Int, mut bits: UInt64, mut nbits: Int, cnt: Int,
) -> Int:
    if cnt == 0: return 0
    while nbits < cnt and pos < end:
        bits |= UInt64(src.unsafe_offset(pos).unsafe_load()) << UInt64(nbits)
        pos += 1; nbits += 8
    var mask = (UInt64(1) << UInt64(cnt)) - UInt64(1)
    var v = Int(bits & mask)
    bits >>= UInt64(cnt); nbits -= cnt
    return v


def _build_huff(
    cnt: Pointer[Int32, MutAnyOrigin], sym: Pointer[Int32, MutAnyOrigin],
    offs: Pointer[Int32, MutAnyOrigin], lens: Pointer[Int32, MutAnyOrigin], n: Int,
):
    for i in range(16): cnt.unsafe_offset(i).unsafe_store(0)
    for i in range(n):
        var l = Int(lens.unsafe_offset(i).unsafe_load())
        if l > 0 and l < 16:
            cnt.unsafe_offset(l).unsafe_store(cnt.unsafe_offset(l).unsafe_load() + 1)
    var acc: Int32 = 0
    for i in range(16):
        offs.unsafe_offset(i).unsafe_store(acc)
        acc += cnt.unsafe_offset(i).unsafe_load()
    for i in range(n):
        var l = Int(lens.unsafe_offset(i).unsafe_load())
        if l > 0 and l < 16:
            var dst = Int(offs.unsafe_offset(l).unsafe_load())
            sym.unsafe_offset(dst).unsafe_store(Int32(i))
            offs.unsafe_offset(l).unsafe_store(Int32(dst + 1))


def _dec_huff(
    cnt: Pointer[Int32, MutAnyOrigin], sym: Pointer[Int32, MutAnyOrigin],
    src: Pointer[UInt8, MutAnyOrigin], end: Int,
    mut pos: Int, mut bits: UInt64, mut nbits: Int,
) -> Int:
    var code = 0; var first = 0; var index = 0
    for b in range(1, 16):
        code |= _br_get(src, end, pos, bits, nbits, 1)
        var c = Int(cnt.unsafe_offset(b).unsafe_load())
        if code - c < first:
            return Int(sym.unsafe_offset(index + (code - first)).unsafe_load())
        index += c; first = (first + c) << 1; code <<= 1
    return -1


def _len_base(sym: Int) -> Tuple[Int, Int]:
    var s = sym - 257
    if s < 8: return (3 + s, 0)
    if s < 12: return (11 + (s - 8) * 2, 1)
    if s < 16: return (19 + (s - 12) * 4, 2)
    if s < 20: return (35 + (s - 16) * 8, 3)
    if s < 24: return (67 + (s - 20) * 16, 4)
    if s < 28: return (131 + (s - 24) * 32, 5)
    return (258, 0)


def _dist_base(sym: Int) -> Tuple[Int, Int]:
    if sym < 4: return (sym + 1, 0)
    var eb = (sym - 2) >> 1
    return (((2 + (sym & 1)) << eb) + 1, eb)


def _inflate_into(
    s: Pointer[FflateWasmState, MutAnyOrigin],
    src: Pointer[UInt8, MutAnyOrigin], start: Int, end: Int,
    dst: Pointer[UInt8, MutAnyOrigin], cap: Int,
) -> Int:
    var pos = start; var bits: UInt64 = 0; var nbits = 0
    var out_n = 0
    var bfinal = 0

    while bfinal == 0:
        bfinal = _br_get(src, end, pos, bits, nbits, 1)
        var btype = _br_get(src, end, pos, bits, nbits, 2)
        if btype == 0:
            var drop = nbits & 7
            bits >>= UInt64(drop); nbits -= drop
            var ln = _br_get(src, end, pos, bits, nbits, 16)
            _ = _br_get(src, end, pos, bits, nbits, 16)
            for _ in range(ln):
                var v = UInt8(_br_get(src, end, pos, bits, nbits, 8))
                if out_n < cap: dst.unsafe_offset(out_n).unsafe_store(v); out_n += 1
        elif btype == 1 or btype == 2:
            if btype == 1:
                for i in range(144): s[].h_lens[i] = 8
                for i in range(144, 256): s[].h_lens[i] = 9
                for i in range(256, 280): s[].h_lens[i] = 7
                for i in range(280, 288): s[].h_lens[i] = 8
                _build_huff(Pointer(to=s[].h_cnt1[0]), Pointer(to=s[].h_sym1[0]), Pointer(to=s[].h_offs[0]), Pointer(to=s[].h_lens[0]), 288)
                for i in range(32): s[].h_lens[i] = 5
                _build_huff(Pointer(to=s[].h_cnt2[0]), Pointer(to=s[].h_sym2[0]), Pointer(to=s[].h_offs[0]), Pointer(to=s[].h_lens[0]), 32)
            else:
                var hlit = _br_get(src, end, pos, bits, nbits, 5) + 257
                var hdist = _br_get(src, end, pos, bits, nbits, 5) + 1
                var hclen = _br_get(src, end, pos, bits, nbits, 4) + 4
                for i in range(19): s[].h_lens[i] = 0
                for i in range(hclen):
                    var ord_i: Int
                    if i == 0: ord_i = 16
                    elif i == 1: ord_i = 17
                    elif i == 2: ord_i = 18
                    elif i == 3: ord_i = 0
                    elif i == 4: ord_i = 8
                    elif i == 5: ord_i = 7
                    elif i == 6: ord_i = 9
                    elif i == 7: ord_i = 6
                    elif i == 8: ord_i = 10
                    elif i == 9: ord_i = 5
                    elif i == 10: ord_i = 11
                    elif i == 11: ord_i = 4
                    elif i == 12: ord_i = 12
                    elif i == 13: ord_i = 3
                    elif i == 14: ord_i = 13
                    elif i == 15: ord_i = 2
                    elif i == 16: ord_i = 14
                    elif i == 17: ord_i = 1
                    else: ord_i = 15
                    s[].h_lens[ord_i] = Int32(_br_get(src, end, pos, bits, nbits, 3))
                _build_huff(Pointer(to=s[].h_cntc[0]), Pointer(to=s[].h_symc[0]), Pointer(to=s[].h_offs[0]), Pointer(to=s[].h_lens[0]), 19)
                var tot = hlit + hdist
                var li = 0
                while li < tot:
                    var sym = _dec_huff(Pointer(to=s[].h_cntc[0]), Pointer(to=s[].h_symc[0]), src, end, pos, bits, nbits)
                    if sym < 0: break
                    if sym < 16:
                        s[].h_lens[li] = Int32(sym); li += 1
                    elif sym == 16:
                        var rep = _br_get(src, end, pos, bits, nbits, 2) + 3
                        var pv = s[].h_lens[li - 1] if li > 0 else Int32(0)
                        for _ in range(rep):
                            if li < tot: s[].h_lens[li] = pv; li += 1
                    elif sym == 17:
                        var rep = _br_get(src, end, pos, bits, nbits, 3) + 3
                        for _ in range(rep):
                            if li < tot: s[].h_lens[li] = 0; li += 1
                    else:
                        var rep = _br_get(src, end, pos, bits, nbits, 7) + 11
                        for _ in range(rep):
                            if li < tot: s[].h_lens[li] = 0; li += 1
                _build_huff(Pointer(to=s[].h_cnt1[0]), Pointer(to=s[].h_sym1[0]), Pointer(to=s[].h_offs[0]), Pointer(to=s[].h_lens[0]), hlit)
                _build_huff(Pointer(to=s[].h_cnt2[0]), Pointer(to=s[].h_sym2[0]), Pointer(to=s[].h_offs[0]), Pointer(to=s[].h_lens[hlit]), hdist)

            while True:
                var sym = _dec_huff(Pointer(to=s[].h_cnt1[0]), Pointer(to=s[].h_sym1[0]), src, end, pos, bits, nbits)
                if sym < 0 or sym == 256: break
                if sym < 256:
                    if out_n < cap: dst.unsafe_offset(out_n).unsafe_store(UInt8(sym)); out_n += 1
                else:
                    var lb = _len_base(sym)
                    var ml = lb[0] + _br_get(src, end, pos, bits, nbits, lb[1])
                    var dsym = _dec_huff(Pointer(to=s[].h_cnt2[0]), Pointer(to=s[].h_sym2[0]), src, end, pos, bits, nbits)
                    var db = _dist_base(dsym)
                    var dist = db[0] + _br_get(src, end, pos, bits, nbits, db[1])
                    var bp = out_n - dist
                    for k in range(ml):
                        var v = dst.unsafe_offset(bp + k).unsafe_load() if (bp + k >= 0 and bp + k < out_n) else UInt8(0)
                        if out_n < cap: dst.unsafe_offset(out_n).unsafe_store(v); out_n += 1
        else:
            break
    return out_n


def _analyze_input(s: Pointer[FflateWasmState, MutAnyOrigin], n: Int):
    for b in range(256): s[].hist[b] = 0
    for i in range(n):
        s[].hist[Int(s[].in_buf[i])] += 1
    var ent: Float32 = 0.0
    if n > 0:
        var inv_n = Float32(1.0) / Float32(n)
        for b in range(256):
            var c = s[].hist[b]
            if c > 0:
                var p = Float32(c) * inv_n
                ent -= p * log2(p)
    s[].entropy = ent
    s[].crc32_val = _calc_crc32(Pointer(to=s[].in_buf[0]), n)
    s[].adler32_val = _calc_adler32(Pointer(to=s[].in_buf[0]), n)


@always_inline
def _w16(buf: Pointer[UInt8, MutAnyOrigin], p: Int, v: UInt32):
    buf.unsafe_offset(p + 0).unsafe_store(UInt8(v & UInt32(0xFF)))
    buf.unsafe_offset(p + 1).unsafe_store(UInt8((v >> UInt32(8)) & UInt32(0xFF)))


@always_inline
def _w32(buf: Pointer[UInt8, MutAnyOrigin], p: Int, v: UInt32):
    buf.unsafe_offset(p + 0).unsafe_store(UInt8(v & UInt32(0xFF)))
    buf.unsafe_offset(p + 1).unsafe_store(UInt8((v >> UInt32(8)) & UInt32(0xFF)))
    buf.unsafe_offset(p + 2).unsafe_store(UInt8((v >> UInt32(16)) & UInt32(0xFF)))
    buf.unsafe_offset(p + 3).unsafe_store(UInt8((v >> UInt32(24)) & UInt32(0xFF)))


# ============================================================================
# Public C-ABI Exports
# ============================================================================

@export("ff_state_size")
def ff_state_size() abi("C") -> Int32: return Int32(size_of[FflateWasmState]())

@export("ff_in_ptr")
def ff_in_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].in_buf[0]))

@export("ff_out_ptr")
def ff_out_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].out_buf[0]))

@export("ff_dec_ptr")
def ff_dec_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].dec_buf[0]))

@export("ff_zip_ptr")
def ff_zip_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].zip_buf[0]))

@export("ff_name_ptr")
def ff_name_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].name_buf[0]))

@export("ff_hist_ptr")
def ff_hist_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].hist[0]))

@export("ff_match_map_ptr")
def ff_match_map_ptr(ptr: Int) abi("C") -> Int: return Int(Pointer(to=_st(ptr)[].match_map[0]))

@export("ff_run_compress")
def ff_run_compress(ptr: Int, in_len: Int32, fmt: Int32, level: Int32) abi("C") -> Int32:
    """Compress in_buf[0..in_len] using fmt (0=DEFLATE, 1=ZLIB, 2=GZIP), verify bit-exact roundtrip!"""
    var s = _st(ptr)
    var n = max(0, min(MAX_IN, Int(in_len)))
    s[].in_len = Int32(n)
    _analyze_input(s, n)

    var out_p = Pointer(to=s[].out_buf[0])
    var in_p = Pointer(to=s[].in_buf[0])
    var dec_p = Pointer(to=s[].dec_buf[0])

    var total_out: Int
    var raw_start: Int
    var raw_end: Int
    if fmt == 1:
        # ZLIB (RFC 1950)
        s[].out_buf[0] = 0x78; s[].out_buf[1] = 0x9C
        var cl = _deflate_into(s, in_p, n, out_p, 2, MAX_OUT - 4, Int(level), True)
        var adl = s[].adler32_val
        s[].out_buf[2 + cl + 0] = UInt8((adl >> UInt32(24)) & UInt32(0xFF))
        s[].out_buf[2 + cl + 1] = UInt8((adl >> UInt32(16)) & UInt32(0xFF))
        s[].out_buf[2 + cl + 2] = UInt8((adl >> UInt32(8)) & UInt32(0xFF))
        s[].out_buf[2 + cl + 3] = UInt8(adl & UInt32(0xFF))
        raw_start = 2; raw_end = 2 + cl; total_out = cl + 6
    elif fmt == 2:
        # GZIP (RFC 1952)
        s[].out_buf[0] = 0x1F; s[].out_buf[1] = 0x8B; s[].out_buf[2] = 0x08; s[].out_buf[3] = 0x00
        s[].out_buf[4] = 0; s[].out_buf[5] = 0; s[].out_buf[6] = 0; s[].out_buf[7] = 0
        s[].out_buf[8] = 0; s[].out_buf[9] = 0xFF
        var cl = _deflate_into(s, in_p, n, out_p, 10, MAX_OUT - 8, Int(level), True)
        _w32(out_p, 10 + cl, s[].crc32_val)
        _w32(out_p, 14 + cl, UInt32(n))
        raw_start = 10; raw_end = 10 + cl; total_out = cl + 18
    else:
        # Raw DEFLATE (RFC 1951)
        var cl = _deflate_into(s, in_p, n, out_p, 0, MAX_OUT, Int(level), True)
        raw_start = 0; raw_end = cl; total_out = cl

    s[].out_len = Int32(total_out)

    # Bit-exact roundtrip inflate verification right inside WASM!
    var dn = _inflate_into(s, out_p, raw_start, raw_end, dec_p, MAX_IN)
    s[].dec_len = Int32(dn)
    var diffs: Int32 = Int32(abs(dn - n))
    var lim = min(dn, n)
    for i in range(lim):
        if s[].dec_buf[i] != s[].in_buf[i]:
            diffs += 1
    s[].roundtrip_diffs = diffs
    return Int32(total_out)


@export("ff_inflate_raw")
def ff_inflate_raw(ptr: Int, comp_len: Int32, start_off: Int32, end_off: Int32) abi("C") -> Int32:
    """Decompress external DEFLATE/GZIP/ZLIB payload copied into out_buf -> dec_buf."""
    var s = _st(ptr)
    var st = max(0, min(MAX_OUT, Int(start_off)))
    var en = max(st, min(MAX_OUT, Int(end_off) if end_off > 0 else Int(comp_len)))
    var dn = _inflate_into(s, Pointer(to=s[].out_buf[0]), st, en, Pointer(to=s[].dec_buf[0]), MAX_IN)
    s[].dec_len = Int32(dn)
    return Int32(dn)


@export("ff_zip_reset")
def ff_zip_reset(ptr: Int) abi("C"):
    var s = _st(ptr)
    s[].zip_len = 0; s[].cd_len = 0; s[].zip_entries = 0


@export("ff_zip_add_inbuf")
def ff_zip_add_inbuf(ptr: Int, data_len: Int32, name_len: Int32, level: Int32) abi("C") -> Int32:
    """Compress in_buf[0..data_len] with name_buf[0..name_len] and append PKZIP entry to zip_buf."""
    var s = _st(ptr)
    var n = max(0, min(MAX_IN, Int(data_len)))
    var nl = max(1, min(255, Int(name_len)))
    var crc = _calc_crc32(Pointer(to=s[].in_buf[0]), n)
    var comp_len = _deflate_into(s, Pointer(to=s[].in_buf[0]), n, Pointer(to=s[].out_buf[0]), 0, MAX_OUT, Int(level), False)
    var method: UInt32 = 8
    var use_raw = False
    if comp_len >= n:
        comp_len = n; method = 0; use_raw = True

    var z_off = Int(s[].zip_len)
    var cd_off = Int(s[].cd_len)
    if z_off + 30 + nl + comp_len >= MAX_ZIP or cd_off + 46 + nl >= MAX_CD:
        return -1

    var zp = Pointer(to=s[].zip_buf[0])
    var cp = Pointer(to=s[].cd_buf[0])
    _w32(zp, z_off + 0, 0x04034B50)
    _w16(zp, z_off + 4, 20); _w16(zp, z_off + 6, 0); _w16(zp, z_off + 8, method)
    _w16(zp, z_off + 10, 0); _w16(zp, z_off + 12, 0)
    _w32(zp, z_off + 14, crc); _w32(zp, z_off + 18, UInt32(comp_len)); _w32(zp, z_off + 22, UInt32(n))
    _w16(zp, z_off + 26, UInt32(nl)); _w16(zp, z_off + 28, 0)
    for k in range(nl): zp.unsafe_offset(z_off + 30 + k).unsafe_store(s[].name_buf[k])
    if use_raw:
        for k in range(n): zp.unsafe_offset(z_off + 30 + nl + k).unsafe_store(s[].in_buf[k])
    else:
        for k in range(comp_len): zp.unsafe_offset(z_off + 30 + nl + k).unsafe_store(s[].out_buf[k])
    s[].zip_len = Int32(z_off + 30 + nl + comp_len)

    _w32(cp, cd_off + 0, 0x02014B50)
    _w16(cp, cd_off + 4, 20); _w16(cp, cd_off + 6, 20); _w16(cp, cd_off + 8, 0); _w16(cp, cd_off + 10, method)
    _w16(cp, cd_off + 12, 0); _w16(cp, cd_off + 14, 0)
    _w32(cp, cd_off + 16, crc); _w32(cp, cd_off + 20, UInt32(comp_len)); _w32(cp, cd_off + 24, UInt32(n))
    _w16(cp, cd_off + 28, UInt32(nl)); _w16(cp, cd_off + 30, 0); _w16(cp, cd_off + 32, 0)
    _w16(cp, cd_off + 34, 0); _w16(cp, cd_off + 36, 0); _w32(cp, cd_off + 38, 0); _w32(cp, cd_off + 42, UInt32(z_off))
    for k in range(nl): cp.unsafe_offset(cd_off + 46 + k).unsafe_store(s[].name_buf[k])
    s[].cd_len = Int32(cd_off + 46 + nl)
    s[].zip_entries += 1
    s[].crc32_val = crc
    return Int32(comp_len)


@export("ff_zip_finish")
def ff_zip_finish(ptr: Int) abi("C") -> Int32:
    """Append Central Directory & EOCD to zip_buf and return total archive byte size."""
    var s = _st(ptr)
    var z_off = Int(s[].zip_len)
    var cl = Int(s[].cd_len)
    if z_off + cl + 22 > MAX_ZIP: return -1
    var zp = Pointer(to=s[].zip_buf[0])
    for k in range(cl): zp.unsafe_offset(z_off + k).unsafe_store(s[].cd_buf[k])
    var e = z_off + cl
    _w32(zp, e + 0, 0x06054B50)
    _w16(zp, e + 4, 0); _w16(zp, e + 6, 0)
    _w16(zp, e + 8, UInt32(s[].zip_entries)); _w16(zp, e + 10, UInt32(s[].zip_entries))
    _w32(zp, e + 12, UInt32(cl)); _w32(zp, e + 16, UInt32(z_off)); _w16(zp, e + 20, 0)
    return Int32(e + 22)


@export("ff_get_crc32")
def ff_get_crc32(ptr: Int) abi("C") -> UInt32: return _st(ptr)[].crc32_val

@export("ff_get_adler32")
def ff_get_adler32(ptr: Int) abi("C") -> UInt32: return _st(ptr)[].adler32_val

@export("ff_get_entropy")
def ff_get_entropy(ptr: Int) abi("C") -> Float32: return _st(ptr)[].entropy

@export("ff_get_lz_matches")
def ff_get_lz_matches(ptr: Int) abi("C") -> Int32: return _st(ptr)[].lz_matches

@export("ff_get_lz_matched_bytes")
def ff_get_lz_matched_bytes(ptr: Int) abi("C") -> Int32: return _st(ptr)[].lz_matched_bytes

@export("ff_get_lz_literals")
def ff_get_lz_literals(ptr: Int) abi("C") -> Int32: return _st(ptr)[].lz_literals

@export("ff_get_roundtrip_diffs")
def ff_get_roundtrip_diffs(ptr: Int) abi("C") -> Int32: return _st(ptr)[].roundtrip_diffs
