"""Pure-Mojo RFC 8439 ChaCha20-Poly1305 AEAD, SHA-256 / HMAC-SHA256, 64-Bit Replay Window & Stateless Cookie Auth (`flint.net.crypto`).

Implements:
- `AeadKey`: 256-bit symmetric key (8 x `UInt32` little-endian words, zero heap allocations).
- `chacha20_block` & `chacha20_xor`: RFC 8439 Section 2.3 stream cipher.
- `poly1305_mac` & `poly1305_verify_tag`: RFC 8439 Section 2.5 130-bit MAC using 5x26-bit limbs
  and constant-time tag comparison.
- `aead_seal` & `aead_open`: RFC 8439 Section 2.8 AEAD with 16-byte authentication tag.
- `Sha256` / `sha256` / `hmac_sha256` / `constant_time_eq`: FIPS 180-4 SHA-256 & RFC 2104 HMAC-SHA256.
- `ReplayWindow64`: 65-packet sliding anti-replay window for 64-bit packet nonces.
- `StatelessCookieAuth`: Zero-state server handshake cookie generator/verifier using truncated
  HMAC-SHA256 over `("COOK" || bucket || peer_endpoint [|| nonce])` to defeat IP-spoofed
  slot-exhaustion DoS without Poly1305 one-time key reuse.
"""
from std.atomic import Atomic
from std.collections import List
from std.math import isfinite
from flint.net.socket_udp import NetEndpoint

comptime AEAD_KEY_BYTES: Int = 32
comptime AEAD_NONCE_BYTES: Int = 8
comptime AEAD_TAG_BYTES: Int = 16
comptime AEAD_OVERHEAD_BYTES: Int = AEAD_NONCE_BYTES + AEAD_TAG_BYTES  # 24 bytes
comptime SHA256_BYTES: Int = 32


@always_inline
def _rotl32(v: UInt32, n: UInt32) -> UInt32:
    return (v << n) | (v >> (UInt32(32) - n))


@always_inline
def _load_u32_le_ptr(ptr: Int, off: Int) -> UInt32:
    var p = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=ptr + off)
    return (
        UInt32(p[unsafe_offset=0])
        | (UInt32(p[unsafe_offset=1]) << 8)
        | (UInt32(p[unsafe_offset=2]) << 16)
        | (UInt32(p[unsafe_offset=3]) << 24)
    )


@always_inline
def _store_u32_le_arr(mut out: Array[UInt8, 64], off: Int, v: UInt32):
    out[off] = UInt8(v & 0xFF)
    out[off + 1] = UInt8((v >> 8) & 0xFF)
    out[off + 2] = UInt8((v >> 16) & 0xFF)
    out[off + 3] = UInt8((v >> 24) & 0xFF)


@fieldwise_init
struct AeadKey(Copyable, ImplicitlyCopyable, Movable):
    """256-bit ChaCha20-Poly1305 key stored as 8 little-endian `UInt32` words."""
    var w0: UInt32
    var w1: UInt32
    var w2: UInt32
    var w3: UInt32
    var w4: UInt32
    var w5: UInt32
    var w6: UInt32
    var w7: UInt32

    def __init__(out self):
        self.w0 = 0
        self.w1 = 0
        self.w2 = 0
        self.w3 = 0
        self.w4 = 0
        self.w5 = 0
        self.w6 = 0
        self.w7 = 0

    @staticmethod
    def from_bytes(key_bytes: List[UInt8]) -> Self:
        if len(key_bytes) < 32:
            return Self()
        var ptr = Int(key_bytes.unsafe_ptr())
        var k = Self(
            _load_u32_le_ptr(ptr, 0),
            _load_u32_le_ptr(ptr, 4),
            _load_u32_le_ptr(ptr, 8),
            _load_u32_le_ptr(ptr, 12),
            _load_u32_le_ptr(ptr, 16),
            _load_u32_le_ptr(ptr, 20),
            _load_u32_le_ptr(ptr, 24),
            _load_u32_le_ptr(ptr, 28),
        )
        _ = len(key_bytes)
        return k

    @staticmethod
    def from_u64x4(k0: UInt64, k1: UInt64, k2: UInt64, k3: UInt64) -> Self:
        return Self(
            UInt32(k0 & 0xFFFFFFFF),
            UInt32(k0 >> 32),
            UInt32(k1 & 0xFFFFFFFF),
            UInt32(k1 >> 32),
            UInt32(k2 & 0xFFFFFFFF),
            UInt32(k2 >> 32),
            UInt32(k3 & 0xFFFFFFFF),
            UInt32(k3 >> 32),
        )

    def to_bytes(self) -> List[UInt8]:
        """Serializes the 256-bit key into 32 little-endian bytes."""
        var out = List[UInt8](capacity=32)
        var words = Array[UInt32, 8](fill=UInt32(0))
        words[0] = self.w0
        words[1] = self.w1
        words[2] = self.w2
        words[3] = self.w3
        words[4] = self.w4
        words[5] = self.w5
        words[6] = self.w6
        words[7] = self.w7
        for i in range(8):
            var w = words[i]
            out.append(UInt8(w & 0xFF))
            out.append(UInt8((w >> 8) & 0xFF))
            out.append(UInt8((w >> 16) & 0xFF))
            out.append(UInt8((w >> 24) & 0xFF))
        return out^


@always_inline
def _qr(mut s: Array[UInt32, 16], a: Int, b: Int, c: Int, d: Int):
    s[a] += s[b]
    s[d] = _rotl32(s[d] ^ s[a], 16)
    s[c] += s[d]
    s[b] = _rotl32(s[b] ^ s[c], 12)
    s[a] += s[b]
    s[d] = _rotl32(s[d] ^ s[a], 8)
    s[c] += s[d]
    s[b] = _rotl32(s[b] ^ s[c], 7)


def chacha20_block(
    key: AeadKey,
    counter: UInt32,
    n0: UInt32,
    n1: UInt32,
    n2: UInt32,
) -> Array[UInt8, 64]:
    """Computes one 64-byte RFC 8439 ChaCha20 keystream block."""
    var init = Array[UInt32, 16](fill=UInt32(0))
    init[0] = UInt32(0x61707865)
    init[1] = UInt32(0x3320646E)
    init[2] = UInt32(0x79622D32)
    init[3] = UInt32(0x6B206574)
    init[4] = key.w0
    init[5] = key.w1
    init[6] = key.w2
    init[7] = key.w3
    init[8] = key.w4
    init[9] = key.w5
    init[10] = key.w6
    init[11] = key.w7
    init[12] = counter
    init[13] = n0
    init[14] = n1
    init[15] = n2

    var s = init.copy()
    for _ in range(10):
        # Column rounds
        _qr(s, 0, 4, 8, 12)
        _qr(s, 1, 5, 9, 13)
        _qr(s, 2, 6, 10, 14)
        _qr(s, 3, 7, 11, 15)
        # Diagonal rounds
        _qr(s, 0, 5, 10, 15)
        _qr(s, 1, 6, 11, 12)
        _qr(s, 2, 7, 8, 13)
        _qr(s, 3, 4, 9, 14)

    var out = Array[UInt8, 64](fill=UInt8(0))
    for i in range(16):
        _store_u32_le_arr(out, i * 4, s[i] + init[i])
    return out^


def chacha20_xor_ptr(
    key: AeadKey,
    initial_counter: UInt32,
    n0: UInt32,
    n1: UInt32,
    n2: UInt32,
    in_ptr: Int,
    length: Int,
    out_ptr: Int,
):
    """XORs `length` bytes from `in_ptr` into `out_ptr` with ChaCha20 keystream."""
    if length <= 0 or in_ptr == 0 or out_ptr == 0:
        return
    var src = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=in_ptr)
    var dst = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=out_ptr)
    var ctr = initial_counter
    var off = 0
    while off < length:
        var block = chacha20_block(key, ctr, n0, n1, n2)
        ctr += 1
        var chunk = min(64, length - off)
        for i in range(chunk):
            dst[unsafe_offset=off + i] = src[unsafe_offset=off + i] ^ block[i]
        off += chunk


struct _Poly1305State:
    """RFC 8439 Poly1305 incremental MAC using 5x26-bit limbs (zero 64-bit overflow)."""
    var r0: UInt64
    var r1: UInt64
    var r2: UInt64
    var r3: UInt64
    var r4: UInt64
    var s1: UInt64
    var s2: UInt64
    var s3: UInt64
    var s4: UInt64
    var h0: UInt64
    var h1: UInt64
    var h2: UInt64
    var h3: UInt64
    var h4: UInt64
    var pad0: UInt64
    var pad1: UInt64
    var pad2: UInt64
    var pad3: UInt64
    var buf: Array[UInt8, 16]
    var buf_len: Int

    def __init__(out self, otk_block: Array[UInt8, 64]):
        # Load r[0..16] little-endian and clamp per RFC 8439 Section 2.5
        var t0 = (
            UInt64(otk_block[0])
            | (UInt64(otk_block[1]) << 8)
            | (UInt64(otk_block[2]) << 16)
            | (UInt64(otk_block[3]) << 24)
        )
        var t1 = (
            UInt64(otk_block[4])
            | (UInt64(otk_block[5]) << 8)
            | (UInt64(otk_block[6]) << 16)
            | (UInt64(otk_block[7]) << 24)
        )
        var t2 = (
            UInt64(otk_block[8])
            | (UInt64(otk_block[9]) << 8)
            | (UInt64(otk_block[10]) << 16)
            | (UInt64(otk_block[11]) << 24)
        )
        var t3 = (
            UInt64(otk_block[12])
            | (UInt64(otk_block[13]) << 8)
            | (UInt64(otk_block[14]) << 16)
            | (UInt64(otk_block[15]) << 24)
        )

        self.r0 = t0 & UInt64(0x03FFFFFF)
        self.r1 = ((t0 >> 26) | (t1 << 6)) & UInt64(0x03FFFF03)
        self.r2 = ((t1 >> 20) | (t2 << 12)) & UInt64(0x03FFC0FF)
        self.r3 = ((t2 >> 14) | (t3 << 18)) & UInt64(0x03F03FFF)
        self.r4 = (t3 >> 8) & UInt64(0x000FFFFF)

        self.s1 = self.r1 * 5
        self.s2 = self.r2 * 5
        self.s3 = self.r3 * 5
        self.s4 = self.r4 * 5

        self.h0 = 0
        self.h1 = 0
        self.h2 = 0
        self.h3 = 0
        self.h4 = 0

        self.pad0 = (
            UInt64(otk_block[16])
            | (UInt64(otk_block[17]) << 8)
            | (UInt64(otk_block[18]) << 16)
            | (UInt64(otk_block[19]) << 24)
        )
        self.pad1 = (
            UInt64(otk_block[20])
            | (UInt64(otk_block[21]) << 8)
            | (UInt64(otk_block[22]) << 16)
            | (UInt64(otk_block[23]) << 24)
        )
        self.pad2 = (
            UInt64(otk_block[24])
            | (UInt64(otk_block[25]) << 8)
            | (UInt64(otk_block[26]) << 16)
            | (UInt64(otk_block[27]) << 24)
        )
        self.pad3 = (
            UInt64(otk_block[28])
            | (UInt64(otk_block[29]) << 8)
            | (UInt64(otk_block[30]) << 16)
            | (UInt64(otk_block[31]) << 24)
        )
        self.buf = Array[UInt8, 16](fill=UInt8(0))
        self.buf_len = 0

    def _process_buf(mut self, hibit: UInt64):
        var t0 = (
            UInt64(self.buf[0])
            | (UInt64(self.buf[1]) << 8)
            | (UInt64(self.buf[2]) << 16)
            | (UInt64(self.buf[3]) << 24)
        )
        var t1 = (
            UInt64(self.buf[4])
            | (UInt64(self.buf[5]) << 8)
            | (UInt64(self.buf[6]) << 16)
            | (UInt64(self.buf[7]) << 24)
        )
        var t2 = (
            UInt64(self.buf[8])
            | (UInt64(self.buf[9]) << 8)
            | (UInt64(self.buf[10]) << 16)
            | (UInt64(self.buf[11]) << 24)
        )
        var t3 = (
            UInt64(self.buf[12])
            | (UInt64(self.buf[13]) << 8)
            | (UInt64(self.buf[14]) << 16)
            | (UInt64(self.buf[15]) << 24)
        )

        var h0 = self.h0 + (t0 & UInt64(0x03FFFFFF))
        var h1 = self.h1 + (((t0 >> 26) | (t1 << 6)) & UInt64(0x03FFFFFF))
        var h2 = self.h2 + (((t1 >> 20) | (t2 << 12)) & UInt64(0x03FFFFFF))
        var h3 = self.h3 + (((t2 >> 14) | (t3 << 18)) & UInt64(0x03FFFFFF))
        var h4 = self.h4 + ((t3 >> 8) | hibit)

        var d0 = (
            h0 * self.r0
            + h1 * self.s4
            + h2 * self.s3
            + h3 * self.s2
            + h4 * self.s1
        )
        var d1 = (
            h0 * self.r1
            + h1 * self.r0
            + h2 * self.s4
            + h3 * self.s3
            + h4 * self.s2
        )
        var d2 = (
            h0 * self.r2
            + h1 * self.r1
            + h2 * self.r0
            + h3 * self.s4
            + h4 * self.s3
        )
        var d3 = (
            h0 * self.r3
            + h1 * self.r2
            + h2 * self.r1
            + h3 * self.r0
            + h4 * self.s4
        )
        var d4 = (
            h0 * self.r4
            + h1 * self.r3
            + h2 * self.r2
            + h3 * self.r1
            + h4 * self.r0
        )

        var c = d0 >> 26
        h0 = d0 & UInt64(0x03FFFFFF)
        d1 += c
        c = d1 >> 26
        h1 = d1 & UInt64(0x03FFFFFF)
        d2 += c
        c = d2 >> 26
        h2 = d2 & UInt64(0x03FFFFFF)
        d3 += c
        c = d3 >> 26
        h3 = d3 & UInt64(0x03FFFFFF)
        d4 += c
        c = d4 >> 26
        h4 = d4 & UInt64(0x03FFFFFF)
        h0 += c * 5
        c = h0 >> 26
        h0 &= UInt64(0x03FFFFFF)
        h1 += c

        self.h0 = h0
        self.h1 = h1
        self.h2 = h2
        self.h3 = h3
        self.h4 = h4

    def update_ptr(mut self, data_ptr: Int, length: Int):
        if length <= 0 or data_ptr == 0:
            return
        var src = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=data_ptr)
        for i in range(length):
            self.buf[self.buf_len] = src[unsafe_offset=i]
            self.buf_len += 1
            if self.buf_len == 16:
                self._process_buf(UInt64(1) << 24)
                self.buf_len = 0

    def update_u64_le(mut self, v: UInt64):
        for s in range(8):
            self.buf[self.buf_len] = UInt8((v >> UInt64(s * 8)) & 0xFF)
            self.buf_len += 1
            if self.buf_len == 16:
                self._process_buf(UInt64(1) << 24)
                self.buf_len = 0

    def pad16(mut self):
        while self.buf_len != 0:
            self.buf[self.buf_len] = 0
            self.buf_len += 1
            if self.buf_len == 16:
                self._process_buf(UInt64(1) << 24)
                self.buf_len = 0

    def finish(mut self) -> Array[UInt8, 16]:
        if self.buf_len > 0:
            self.buf[self.buf_len] = 1
            for i in range(self.buf_len + 1, 16):
                self.buf[i] = 0
            self._process_buf(UInt64(0))
            self.buf_len = 0

        # Full carry chain
        var h0 = self.h0
        var h1 = self.h1
        var h2 = self.h2
        var h3 = self.h3
        var h4 = self.h4

        var c = h1 >> 26
        h1 &= UInt64(0x03FFFFFF)
        h2 += c
        c = h2 >> 26
        h2 &= UInt64(0x03FFFFFF)
        h3 += c
        c = h3 >> 26
        h3 &= UInt64(0x03FFFFFF)
        h4 += c
        c = h4 >> 26
        h4 &= UInt64(0x03FFFFFF)
        h0 += c * 5
        c = h0 >> 26
        h0 &= UInt64(0x03FFFFFF)
        h1 += c

        # Compute h + 5 - 2^130; select if >= 2^130
        var g0 = h0 + 5
        c = g0 >> 26
        g0 &= UInt64(0x03FFFFFF)
        var g1 = h1 + c
        c = g1 >> 26
        g1 &= UInt64(0x03FFFFFF)
        var g2 = h2 + c
        c = g2 >> 26
        g2 &= UInt64(0x03FFFFFF)
        var g3 = h3 + c
        c = g3 >> 26
        g3 &= UInt64(0x03FFFFFF)
        var g4 = (h4 + c) - (UInt64(1) << 26)

        var mask = (g4 >> 63) - UInt64(1)  # 0xFFFF.. if g4 >= 0 else 0
        g0 &= mask
        g1 &= mask
        g2 &= mask
        g3 &= mask
        g4 &= mask
        var inv_mask = ~mask
        h0 = (h0 & inv_mask) | g0
        h1 = (h1 & inv_mask) | g1
        h2 = (h2 & inv_mask) | g2
        h3 = (h3 & inv_mask) | g3
        h4 = (h4 & inv_mask) | g4

        # Repack into 4 x 32-bit words and add pad
        var f0 = ((h0) | (h1 << 26)) & UInt64(0xFFFFFFFF)
        var f1 = ((h1 >> 6) | (h2 << 20)) & UInt64(0xFFFFFFFF)
        var f2 = ((h2 >> 12) | (h3 << 14)) & UInt64(0xFFFFFFFF)
        var f3 = ((h3 >> 18) | (h4 << 8)) & UInt64(0xFFFFFFFF)

        f0 += self.pad0
        var carry = f0 >> 32
        f1 += self.pad1 + carry
        carry = f1 >> 32
        f2 += self.pad2 + carry
        carry = f2 >> 32
        f3 += self.pad3 + carry

        var tag = Array[UInt8, 16](fill=UInt8(0))
        var words = Array[UInt32, 4](fill=UInt32(0))
        words[0] = UInt32(f0 & 0xFFFFFFFF)
        words[1] = UInt32(f1 & 0xFFFFFFFF)
        words[2] = UInt32(f2 & 0xFFFFFFFF)
        words[3] = UInt32(f3 & 0xFFFFFFFF)
        for w in range(4):
            var v = words[w]
            tag[w * 4] = UInt8(v & 0xFF)
            tag[w * 4 + 1] = UInt8((v >> 8) & 0xFF)
            tag[w * 4 + 2] = UInt8((v >> 16) & 0xFF)
            tag[w * 4 + 3] = UInt8((v >> 24) & 0xFF)
        return tag^


@always_inline
def poly1305_verify_tag(
    expected: Array[UInt8, 16], actual_ptr: Int
) -> Bool:
    """Constant-time 16-byte Poly1305 tag comparison."""
    if actual_ptr == 0:
        return False
    var p = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=actual_ptr)
    var diff = UInt8(0)
    for i in range(16):
        diff |= expected[i] ^ p[unsafe_offset=i]
    return diff == 0


def aead_seal_raw(
    key: AeadKey,
    n0: UInt32,
    n1: UInt32,
    n2: UInt32,
    aad_ptr: Int,
    aad_len: Int,
    pt_ptr: Int,
    pt_len: Int,
    mut out_ct_tag: List[UInt8],
):
    """RFC 8439 ChaCha20-Poly1305 AEAD seal: appends `ciphertext (pt_len B) || tag (16 B)`."""
    var otk = chacha20_block(key, 0, n0, n1, n2)
    var base_off = len(out_ct_tag)
    var old_buf = Int(out_ct_tag.unsafe_ptr())
    var aad_aliases = old_buf != 0 and aad_len > 0 and aad_ptr >= old_buf and aad_ptr < old_buf + base_off
    var aad_rel = aad_ptr - old_buf if aad_aliases else 0
    var pt_aliases = old_buf != 0 and pt_len > 0 and pt_ptr >= old_buf and pt_ptr < old_buf + base_off
    var pt_rel = pt_ptr - old_buf if pt_aliases else 0
    var ct_len = max(0, pt_len)
    out_ct_tag.resize(base_off + ct_len + AEAD_TAG_BYTES, UInt8(0))
    var new_buf = Int(out_ct_tag.unsafe_ptr())
    var ct_ptr = new_buf + base_off
    var eff_aad_ptr = (new_buf + aad_rel) if aad_aliases else aad_ptr
    var eff_pt_ptr = (new_buf + pt_rel) if pt_aliases else pt_ptr
    if ct_len > 0:
        chacha20_xor_ptr(key, 1, n0, n1, n2, eff_pt_ptr, ct_len, ct_ptr)

    var mac = _Poly1305State(otk)
    if aad_len > 0:
        mac.update_ptr(eff_aad_ptr, aad_len)
        mac.pad16()
    if ct_len > 0:
        mac.update_ptr(ct_ptr, ct_len)
        mac.pad16()
    mac.update_u64_le(UInt64(max(0, aad_len)))
    mac.update_u64_le(UInt64(ct_len))
    var tag = mac.finish()
    var dst_tag = Pointer[UInt8, MutAnyOrigin](
        unsafe_from_address=ct_ptr + ct_len
    )
    for i in range(16):
        dst_tag[unsafe_offset=i] = tag[i]
    _ = len(out_ct_tag)


def aead_open_raw(
    key: AeadKey,
    n0: UInt32,
    n1: UInt32,
    n2: UInt32,
    aad_ptr: Int,
    aad_len: Int,
    ct_ptr: Int,
    ct_len: Int,
    tag_ptr: Int,
    mut out_pt: List[UInt8],
) -> Bool:
    """RFC 8439 ChaCha20-Poly1305 AEAD open: verifies tag in constant time before decrypting."""
    if ct_len < 0 or tag_ptr == 0 or (ct_len > 0 and ct_ptr == 0):
        return False
    var otk = chacha20_block(key, 0, n0, n1, n2)
    var mac = _Poly1305State(otk)
    if aad_len > 0:
        mac.update_ptr(aad_ptr, aad_len)
        mac.pad16()
    if ct_len > 0:
        mac.update_ptr(ct_ptr, ct_len)
        mac.pad16()
    mac.update_u64_le(UInt64(max(0, aad_len)))
    mac.update_u64_le(UInt64(ct_len))
    var expected = mac.finish()
    if not poly1305_verify_tag(expected, tag_ptr):
        return False

    if ct_len == 0:
        out_pt.clear()
        return True
    var out_buf = Int(out_pt.unsafe_ptr())
    var out_cap = out_pt.capacity()
    var ct_aliases = (
        out_buf != 0
        and ct_ptr < out_buf + out_cap
        and ct_ptr + ct_len > out_buf
    )
    if ct_aliases:
        var ct_copy = List[UInt8](capacity=ct_len)
        var src = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=ct_ptr)
        for i in range(ct_len):
            ct_copy.append(src[unsafe_offset=i])
        out_pt.clear()
        out_pt.resize(ct_len, UInt8(0))
        chacha20_xor_ptr(
            key, 1, n0, n1, n2, Int(ct_copy.unsafe_ptr()), ct_len, Int(out_pt.unsafe_ptr())
        )
        _ = len(ct_copy)
        _ = len(out_pt)
    else:
        out_pt.clear()
        out_pt.resize(ct_len, UInt8(0))
        chacha20_xor_ptr(
            key, 1, n0, n1, n2, ct_ptr, ct_len, Int(out_pt.unsafe_ptr())
        )
        _ = len(out_pt)
    return True


def aead_seal(
    key: AeadKey,
    nonce64: UInt64,
    aad: List[UInt8],
    plaintext: List[UInt8],
    mut out_ct_tag: List[UInt8],
    salt: UInt32 = 0,
):
    """High-level 64-bit nonce ChaCha20-Poly1305 AEAD seal."""
    var n1 = UInt32(nonce64 & 0xFFFFFFFF)
    var n2 = UInt32(nonce64 >> 32)
    var aad_ptr = Int(aad.unsafe_ptr()) if len(aad) > 0 else 0
    var pt_ptr = Int(plaintext.unsafe_ptr()) if len(plaintext) > 0 else 0
    aead_seal_raw(
        key, salt, n1, n2, aad_ptr, len(aad), pt_ptr, len(plaintext), out_ct_tag
    )
    _ = len(aad)
    _ = len(plaintext)


def aead_open(
    key: AeadKey,
    nonce64: UInt64,
    aad: List[UInt8],
    ct_and_tag: List[UInt8],
    mut out_pt: List[UInt8],
    salt: UInt32 = 0,
) -> Bool:
    """High-level 64-bit nonce ChaCha20-Poly1305 AEAD open."""
    if len(ct_and_tag) < AEAD_TAG_BYTES:
        return False
    var ct_len = len(ct_and_tag) - AEAD_TAG_BYTES
    var n1 = UInt32(nonce64 & 0xFFFFFFFF)
    var n2 = UInt32(nonce64 >> 32)
    var aad_ptr = Int(aad.unsafe_ptr()) if len(aad) > 0 else 0
    var base_ptr = Int(ct_and_tag.unsafe_ptr())
    var ok = aead_open_raw(
        key,
        salt,
        n1,
        n2,
        aad_ptr,
        len(aad),
        base_ptr,
        ct_len,
        base_ptr + ct_len,
        out_pt,
    )
    _ = len(aad)
    _ = len(ct_and_tag)
    return ok


struct ReplayWindow64(Copyable, ImplicitlyCopyable, Movable):
    """65-packet sliding anti-replay window for 64-bit nonces (`nonce == 0` rejected)."""
    var initialized: Bool
    var max_nonce: UInt64
    var bitmap: UInt64

    def __init__(out self):
        self.initialized = False
        self.max_nonce = 0
        self.bitmap = 0

    def reset(mut self):
        self.initialized = False
        self.max_nonce = 0
        self.bitmap = 0

    @always_inline
    def would_accept(self, nonce: UInt64) -> Bool:
        """Pure pre-check before AEAD decryption so forged packets cannot mutate the window."""
        if nonce == 0:
            return False
        if not self.initialized:
            return True
        if nonce > self.max_nonce:
            return True
        if nonce == self.max_nonce:
            return False
        var age = self.max_nonce - nonce
        if age > 64:
            return False
        return (self.bitmap & (UInt64(1) << (age - 1))) == 0

    @always_inline
    def record(mut self, nonce: UInt64):
        """Commits an authenticated nonce into the replay window."""
        if not self.initialized:
            self.initialized = True
            self.max_nonce = nonce
            self.bitmap = 0
            return
        if nonce > self.max_nonce:
            var diff = nonce - self.max_nonce
            if diff >= 65:
                self.bitmap = 0
            elif diff == 64:
                self.bitmap = UInt64(1) << 63
            else:
                self.bitmap = (self.bitmap << diff) | (UInt64(1) << (diff - 1))
            self.max_nonce = nonce
        else:
            var age = self.max_nonce - nonce
            if age >= 1 and age <= 64:
                self.bitmap |= UInt64(1) << (age - 1)


# ---------------------------------------------------------------------------
# SHA-256 & HMAC-SHA256 (FIPS 180-4 / RFC 2104)
# ---------------------------------------------------------------------------

def _sha256_k() -> Array[UInt32, 64]:
    var k = Array[UInt32, 64](fill=UInt32(0))
    k[0] = 0x428A2F98
    k[1] = 0x71374491
    k[2] = 0xB5C0FBCF
    k[3] = 0xE9B5DBA5
    k[4] = 0x3956C25B
    k[5] = 0x59F111F1
    k[6] = 0x923F82A4
    k[7] = 0xAB1C5ED5
    k[8] = 0xD807AA98
    k[9] = 0x12835B01
    k[10] = 0x243185BE
    k[11] = 0x550C7DC3
    k[12] = 0x72BE5D74
    k[13] = 0x80DEB1FE
    k[14] = 0x9BDC06A7
    k[15] = 0xC19BF174
    k[16] = 0xE49B69C1
    k[17] = 0xEFBE4786
    k[18] = 0x0FC19DC6
    k[19] = 0x240CA1CC
    k[20] = 0x2DE92C6F
    k[21] = 0x4A7484AA
    k[22] = 0x5CB0A9DC
    k[23] = 0x76F988DA
    k[24] = 0x983E5152
    k[25] = 0xA831C66D
    k[26] = 0xB00327C8
    k[27] = 0xBF597FC7
    k[28] = 0xC6E00BF3
    k[29] = 0xD5A79147
    k[30] = 0x06CA6351
    k[31] = 0x14292967
    k[32] = 0x27B70A85
    k[33] = 0x2E1B2138
    k[34] = 0x4D2C6DFC
    k[35] = 0x53380D13
    k[36] = 0x650A7354
    k[37] = 0x766A0ABB
    k[38] = 0x81C2C92E
    k[39] = 0x92722C85
    k[40] = 0xA2BFE8A1
    k[41] = 0xA81A664B
    k[42] = 0xC24B8B70
    k[43] = 0xC76C51A3
    k[44] = 0xD192E819
    k[45] = 0xD6990624
    k[46] = 0xF40E3585
    k[47] = 0x106AA070
    k[48] = 0x19A4C116
    k[49] = 0x1E376C08
    k[50] = 0x2748774C
    k[51] = 0x34B0BCB5
    k[52] = 0x391C0CB3
    k[53] = 0x4ED8AA4A
    k[54] = 0x5B9CCA4F
    k[55] = 0x682E6FF3
    k[56] = 0x748F82EE
    k[57] = 0x78A5636F
    k[58] = 0x84C87814
    k[59] = 0x8CC70208
    k[60] = 0x90BEFFFA
    k[61] = 0xA4506CEB
    k[62] = 0xBEF9A3F7
    k[63] = 0xC67178F2
    return k^


@always_inline
def _rotr32(x: UInt32, n: UInt32) -> UInt32:
    return (x >> n) | (x << (UInt32(32) - n))


struct Sha256(Copyable, Movable):
    """Streaming FIPS 180-4 SHA-256."""
    var h: Array[UInt32, 8]
    var k: Array[UInt32, 64]
    var buf: Array[UInt8, 64]
    var buf_len: Int
    var total_len: UInt64

    def __init__(out self):
        self.h = Array[UInt32, 8](fill=UInt32(0))
        self.h[0] = 0x6A09E667
        self.h[1] = 0xBB67AE85
        self.h[2] = 0x3C6EF372
        self.h[3] = 0xA54FF53A
        self.h[4] = 0x510E527F
        self.h[5] = 0x9B05688C
        self.h[6] = 0x1F83D9AB
        self.h[7] = 0x5BE0CD19
        self.k = _sha256_k()
        self.buf = Array[UInt8, 64](fill=UInt8(0))
        self.buf_len = 0
        self.total_len = 0

    def _compress(mut self):
        var w = Array[UInt32, 64](fill=UInt32(0))
        for i in range(16):
            w[i] = (
                (UInt32(self.buf[i * 4]) << 24)
                | (UInt32(self.buf[i * 4 + 1]) << 16)
                | (UInt32(self.buf[i * 4 + 2]) << 8)
                | UInt32(self.buf[i * 4 + 3])
            )
        for i in range(16, 64):
            var w15 = w[i - 15]
            var w2 = w[i - 2]
            var s0 = _rotr32(w15, 7) ^ _rotr32(w15, 18) ^ (w15 >> 3)
            var s1 = _rotr32(w2, 17) ^ _rotr32(w2, 19) ^ (w2 >> 10)
            w[i] = w[i - 16] + s0 + w[i - 7] + s1
        var a = self.h[0]
        var b = self.h[1]
        var c = self.h[2]
        var d = self.h[3]
        var e = self.h[4]
        var f = self.h[5]
        var g = self.h[6]
        var hh = self.h[7]
        for i in range(64):
            var s1 = _rotr32(e, 6) ^ _rotr32(e, 11) ^ _rotr32(e, 25)
            var ch = (e & f) ^ ((~e) & g)
            var t1 = hh + s1 + ch + self.k[i] + w[i]
            var s0 = _rotr32(a, 2) ^ _rotr32(a, 13) ^ _rotr32(a, 22)
            var maj = (a & b) ^ (a & c) ^ (b & c)
            var t2 = s0 + maj
            hh = g
            g = f
            f = e
            e = d + t1
            d = c
            c = b
            b = a
            a = t1 + t2
        self.h[0] += a
        self.h[1] += b
        self.h[2] += c
        self.h[3] += d
        self.h[4] += e
        self.h[5] += f
        self.h[6] += g
        self.h[7] += hh

    @always_inline
    def update_byte(mut self, v: UInt8):
        self.buf[self.buf_len] = v
        self.buf_len += 1
        self.total_len += 1
        if self.buf_len == 64:
            self._compress()
            self.buf_len = 0

    def update(mut self, data: List[UInt8]):
        for i in range(len(data)):
            self.update_byte(data[i])

    def finish(mut self) -> List[UInt8]:
        var bit_len = self.total_len * 8
        self.buf[self.buf_len] = 0x80
        self.buf_len += 1
        if self.buf_len > 56:
            while self.buf_len < 64:
                self.buf[self.buf_len] = 0
                self.buf_len += 1
            self._compress()
            self.buf_len = 0
        while self.buf_len < 56:
            self.buf[self.buf_len] = 0
            self.buf_len += 1
        for i in range(8):
            self.buf[56 + i] = UInt8((bit_len >> UInt64(56 - 8 * i)) & 0xFF)
        self._compress()
        self.buf_len = 0
        var out = List[UInt8](capacity=32)
        for i in range(8):
            var v = self.h[i]
            out.append(UInt8((v >> 24) & 0xFF))
            out.append(UInt8((v >> 16) & 0xFF))
            out.append(UInt8((v >> 8) & 0xFF))
            out.append(UInt8(v & 0xFF))
        return out^


def sha256(data: List[UInt8]) -> List[UInt8]:
    """One-shot SHA-256 digest (32 bytes)."""
    var s = Sha256()
    s.update(data)
    return s.finish()


def hmac_sha256(key: List[UInt8], msg: List[UInt8]) -> List[UInt8]:
    """RFC 2104 HMAC-SHA256 (32-byte tag)."""
    var k0 = List[UInt8](length=64, fill=UInt8(0))
    if len(key) > 64:
        var hk = sha256(key)
        for i in range(32):
            k0[i] = hk[i]
    else:
        for i in range(len(key)):
            k0[i] = key[i]
    var inner = Sha256()
    for i in range(64):
        inner.update_byte(k0[i] ^ 0x36)
    inner.update(msg)
    var ih = inner.finish()
    var outer = Sha256()
    for i in range(64):
        outer.update_byte(k0[i] ^ 0x5C)
    outer.update(ih)
    return outer.finish()


def constant_time_eq(a: List[UInt8], b: List[UInt8]) -> Bool:
    """Length-checked constant-time byte comparison."""
    if len(a) != len(b):
        return False
    var diff = UInt8(0)
    for i in range(len(a)):
        diff |= a[i] ^ b[i]
    return diff == 0


@always_inline
def _append_u16_le(mut buf: List[UInt8], v: UInt16):
    buf.append(UInt8(v & 0xFF))
    buf.append(UInt8((v >> 8) & 0xFF))


@always_inline
def _append_u32_le(mut buf: List[UInt8], v: UInt32):
    buf.append(UInt8(v & 0xFF))
    buf.append(UInt8((v >> 8) & 0xFF))
    buf.append(UInt8((v >> 16) & 0xFF))
    buf.append(UInt8((v >> 24) & 0xFF))


@always_inline
def _append_u64_le(mut buf: List[UInt8], v: UInt64):
    for i in range(8):
        buf.append(UInt8((v >> UInt64(8 * i)) & 0xFF))


struct StatelessCookieAuth(Copyable, ImplicitlyCopyable, Movable):
    """Stateless HMAC-SHA256 handshake cookie generator & verifier (zero per-client server state)."""
    var secret: AeadKey
    var bucket_ms: Float64

    def __init__(
        out self,
        secret: AeadKey = AeadKey(),
        bucket_ms: Float64 = 10000.0,
    ):
        self.secret = secret
        self.bucket_ms = max(100.0, bucket_ms)

    def _cookie_for_bucket(
        self,
        ep: NetEndpoint,
        bucket: UInt64,
        extra_nonce: List[UInt8] = List[UInt8](),
    ) -> Array[UInt8, 16]:
        var msg = List[UInt8](capacity=34 + len(extra_nonce))
        # Domain tag "COOK" || bucket || ep.addr_hi || ep.addr_lo || ep.port || ep.scope_id [|| nonce]
        msg.append(UInt8(0x43))
        msg.append(UInt8(0x4F))
        msg.append(UInt8(0x4F))
        msg.append(UInt8(0x4B))
        _append_u64_le(msg, bucket)
        _append_u64_le(msg, ep.addr_hi)
        _append_u64_le(msg, ep.addr_lo)
        _append_u16_le(msg, ep.port)
        _append_u32_le(msg, ep.scope_id)
        for i in range(len(extra_nonce)):
            msg.append(extra_nonce[i])
        var full_tag = hmac_sha256(self.secret.to_bytes(), msg)
        var out = Array[UInt8, 16](fill=UInt8(0))
        for i in range(16):
            out[i] = full_tag[i]
        return out^

    def _time_bucket(self, now_ms: Float64) -> UInt64:
        if not isfinite(now_ms) or now_ms <= 0.0:
            return UInt64(0)
        var q = now_ms / self.bucket_ms
        if not isfinite(q) or q <= 0.0:
            return UInt64(0)
        if q >= 9223372036854774784.0:
            return UInt64(Int64.MAX)
        return UInt64(Int(q))

    def issue_cookie(
        self, ep: NetEndpoint, now_ms: Float64
    ) -> Array[UInt8, 16]:
        var bucket = self._time_bucket(now_ms)
        return self._cookie_for_bucket(ep, bucket)

    def issue_cookie_with_nonce(
        self, ep: NetEndpoint, now_ms: Float64, extra_nonce: List[UInt8]
    ) -> Array[UInt8, 16]:
        var bucket = self._time_bucket(now_ms)
        return self._cookie_for_bucket(ep, bucket, extra_nonce)

    def verify_cookie(
        self, ep: NetEndpoint, cookie_ptr: Int, now_ms: Float64
    ) -> Bool:
        if cookie_ptr == 0:
            return False
        var bucket = self._time_bucket(now_ms)
        var cur = self._cookie_for_bucket(ep, bucket)
        if poly1305_verify_tag(cur, cookie_ptr):
            return True
        if bucket > 0:
            var prev = self._cookie_for_bucket(ep, bucket - 1)
            if poly1305_verify_tag(prev, cookie_ptr):
                return True
        return False

    def verify_cookie_with_nonce(
        self,
        ep: NetEndpoint,
        cookie_ptr: Int,
        now_ms: Float64,
        extra_nonce: List[UInt8],
    ) -> Bool:
        if cookie_ptr == 0:
            return False
        var bucket = self._time_bucket(now_ms)
        var cur = self._cookie_for_bucket(ep, bucket, extra_nonce)
        if poly1305_verify_tag(cur, cookie_ptr):
            return True
        if bucket > 0:
            var prev = self._cookie_for_bucket(ep, bucket - 1, extra_nonce)
            if poly1305_verify_tag(prev, cookie_ptr):
                return True
        return False


# ============================================================================
# Secret Zeroization & FIPS 180-4 SHA-512 (for RFC 8032 Ed25519)
# ============================================================================

comptime SHA512_BYTES: Int = 64


def zeroize_bytes(mut buf: List[UInt8]):
    """Overwrites secret byte buffer in-place using atomic stores immune to `-O3` dead-store elimination."""
    var n = len(buf)
    if n > 0:
        var base = Int(buf.unsafe_ptr())
        for i in range(n):
            var p = Pointer[Atomic[UInt8], MutAnyOrigin](unsafe_from_address=base + i)
            p[unsafe_offset=0].store(UInt8(0))
        _ = len(buf)
    buf.clear()


def zeroize_key(mut key: AeadKey):
    """Wipes an `AeadKey`'s 8 secret words to zero via atomic stores immune to dead-store elimination."""
    var base = Int(Pointer(to=key))
    for i in range(8):
        var p = Pointer[Atomic[UInt32], MutAnyOrigin](unsafe_from_address=base + i * 4)
        p[unsafe_offset=0].store(UInt32(0))
    _ = key.w0


@always_inline
def _rotr64(v: UInt64, n: UInt64) -> UInt64:
    return (v >> n) | (v << (UInt64(64) - n))


@always_inline
def _sha512_k(i: Int) -> UInt64:
    var K: Array[UInt64, 80] = [
        0x428A2F98D728AE22, 0x7137449123EF65CD, 0xB5C0FBCFEC4D3B2F, 0xE9B5DBA58189DBBC,
        0x3956C25BF348B538, 0x59F111F1B605D019, 0x923F82A4AF194F9B, 0xAB1C5ED5DA6D8118,
        0xD807AA98A3030242, 0x12835B0145706FBE, 0x243185BE4EE4B28C, 0x550C7DC3D5FFB4E2,
        0x72BE5D74F27B896F, 0x80DEB1FE3B1696B1, 0x9BDC06A725C71235, 0xC19BF174CF692694,
        0xE49B69C19EF14AD2, 0xEFBE4786384F25E3, 0x0FC19DC68B8CD5B5, 0x240CA1CC77AC9C65,
        0x2DE92C6F592B0275, 0x4A7484AA6EA6E483, 0x5CB0A9DCBD41FBD4, 0x76F988DA831153B5,
        0x983E5152EE66DFAB, 0xA831C66D2DB43210, 0xB00327C898FB213F, 0xBF597FC7BEEF0EE4,
        0xC6E00BF33DA88FC2, 0xD5A79147930AA725, 0x06CA6351E003826F, 0x142929670A0E6E70,
        0x27B70A8546D22FFC, 0x2E1B21385C26C926, 0x4D2C6DFC5AC42AED, 0x53380D139D95B3DF,
        0x650A73548BAF63DE, 0x766A0ABB3C77B2A8, 0x81C2C92E47EDAEE6, 0x92722C851482353B,
        0xA2BFE8A14CF10364, 0xA81A664BBC423001, 0xC24B8B70D0F89791, 0xC76C51A30654BE30,
        0xD192E819D6EF5218, 0xD69906245565A910, 0xF40E35855771202A, 0x106AA07032BBD1B8,
        0x19A4C116B8D2D0C8, 0x1E376C085141AB53, 0x2748774CDF8EEB99, 0x34B0BCB5E19B48A8,
        0x391C0CB3C5C95A63, 0x4ED8AA4AE3418ACB, 0x5B9CCA4F7763E373, 0x682E6FF3D6B2B8A3,
        0x748F82EE5DEFB2FC, 0x78A5636F43172F60, 0x84C87814A1F0AB72, 0x8CC702081A6439EC,
        0x90BEFFFA23631E28, 0xA4506CEBDE82BDE9, 0xBEF9A3F7B2C67915, 0xC67178F2E372532B,
        0xCA273ECEEA26619C, 0xD186B8C721C0C207, 0xEADA7DD6CDE0EB1E, 0xF57D4F7FEE6ED178,
        0x06F067AA72176FBA, 0x0A637DC5A2C898A6, 0x113F9804BEF90DAE, 0x1B710B35131C471B,
        0x28DB77F523047D84, 0x32CAAB7B40C72493, 0x3C9EBE0A15C9BEBC, 0x431D67C49C100D4C,
        0x4CC5D4BECB3E42B6, 0x597F299CFC657E2A, 0x5FCB6FAB3AD6FAEC, 0x6C44198C4A475817,
    ]
    return K[i]


struct Sha512(Copyable, Movable):
    """Pure-Mojo FIPS 180-4 SHA-512 incremental hasher."""
    var h: Array[UInt64, 8]
    var buf: Array[UInt8, 128]
    var buf_len: Int
    var total_len: UInt64

    def __init__(out self):
        self.h = Array[UInt64, 8](fill=UInt64(0))
        self.h[0] = 0x6A09E667F3BCC908
        self.h[1] = 0xBB67AE8584CAA73B
        self.h[2] = 0x3C6EF372FE94F82B
        self.h[3] = 0xA54FF53A5F1D36F1
        self.h[4] = 0x510E527FADE682D1
        self.h[5] = 0x9B05688C2B3E6C1F
        self.h[6] = 0x1F83D9ABFB41BD6B
        self.h[7] = 0x5BE0CD19137E2179
        self.buf = Array[UInt8, 128](fill=UInt8(0))
        self.buf_len = 0
        self.total_len = 0

    def _compress_block(mut self):
        var w = Array[UInt64, 80](fill=UInt64(0))
        for i in range(16):
            var o = i * 8
            w[i] = (
                (UInt64(self.buf[o]) << 56)
                | (UInt64(self.buf[o + 1]) << 48)
                | (UInt64(self.buf[o + 2]) << 40)
                | (UInt64(self.buf[o + 3]) << 32)
                | (UInt64(self.buf[o + 4]) << 24)
                | (UInt64(self.buf[o + 5]) << 16)
                | (UInt64(self.buf[o + 6]) << 8)
                | UInt64(self.buf[o + 7])
            )
        for i in range(16, 80):
            var s0 = _rotr64(w[i - 15], 1) ^ _rotr64(w[i - 15], 8) ^ (w[i - 15] >> 7)
            var s1 = _rotr64(w[i - 2], 19) ^ _rotr64(w[i - 2], 61) ^ (w[i - 2] >> 6)
            w[i] = w[i - 16] + s0 + w[i - 7] + s1

        var a = self.h[0]
        var b = self.h[1]
        var c = self.h[2]
        var d = self.h[3]
        var e = self.h[4]
        var f = self.h[5]
        var g = self.h[6]
        var hh = self.h[7]

        for i in range(80):
            var S1 = _rotr64(e, 14) ^ _rotr64(e, 18) ^ _rotr64(e, 41)
            var ch = (e & f) ^ ((~e) & g)
            var temp1 = hh + S1 + ch + _sha512_k(i) + w[i]
            var S0 = _rotr64(a, 28) ^ _rotr64(a, 34) ^ _rotr64(a, 39)
            var maj = (a & b) ^ (a & c) ^ (b & c)
            var temp2 = S0 + maj
            hh = g
            g = f
            f = e
            e = d + temp1
            d = c
            c = b
            b = a
            a = temp1 + temp2

        self.h[0] += a
        self.h[1] += b
        self.h[2] += c
        self.h[3] += d
        self.h[4] += e
        self.h[5] += f
        self.h[6] += g
        self.h[7] += hh

    def update(mut self, data: List[UInt8]):
        for i in range(len(data)):
            self.buf[self.buf_len] = data[i]
            self.buf_len += 1
            self.total_len += 1
            if self.buf_len == 128:
                self._compress_block()
                self.buf_len = 0

    def finalize(mut self) -> List[UInt8]:
        var bit_len = self.total_len * UInt64(8)
        self.buf[self.buf_len] = UInt8(0x80)
        self.buf_len += 1
        if self.buf_len > 112:
            while self.buf_len < 128:
                self.buf[self.buf_len] = UInt8(0)
                self.buf_len += 1
            self._compress_block()
            self.buf_len = 0
        while self.buf_len < 112:
            self.buf[self.buf_len] = UInt8(0)
            self.buf_len += 1
        # 128-bit big-endian bit length (upper 64 bits = 0)
        for i in range(8):
            self.buf[112 + i] = UInt8(0)
        for i in range(8):
            self.buf[120 + i] = UInt8((bit_len >> UInt64(56 - i * 8)) & UInt64(0xFF))
        self._compress_block()

        var out = List[UInt8](capacity=64)
        for i in range(8):
            var v = self.h[i]
            for s in range(8):
                out.append(UInt8((v >> UInt64(56 - s * 8)) & UInt64(0xFF)))
        return out^


def sha512(data: List[UInt8]) -> List[UInt8]:
    """One-shot FIPS 180-4 SHA-512 hash returning 64 bytes."""
    var st = Sha512()
    st.update(data)
    return st.finalize()
