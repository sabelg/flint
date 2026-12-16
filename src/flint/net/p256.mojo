"""100% Pure-Mojo NIST P-256 (`secp256r1` / `prime256v1`) ECDHE & ECDSA-SHA256 (`flint.net.p256`).

Zero C/C++ wrapper libraries (no OpenSSL, BoringSSL, libsodium, or mbedTLS):
  - Exact 256-bit Montgomery modular arithmetic over:
      p = 2^256 - 2^224 + 2^192 + 2^96 - 1
      n = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
  - Constant-time CIOS Montgomery multiplication, Fermat modular inversion (`a^(m-2) mod m`),
    Jacobian coordinate point doubling (`a = -3`) and addition, and constant-time scalar multiplication.
  - Full SEC 1 uncompressed point validation (`0x04 || X || Y`, `0 <= x, y < p`, `y^2 == x^3 - 3x + b mod p`)
    and point-at-infinity rejection.
  - RFC 6979 deterministic HMAC-SHA256 nonce generation + strict ASN.1 DER `(r, s)` ECDSA sign/verify.
"""
from std.collections import List
from flint.net.crypto import hmac_sha256, sha256
from flint.net.kex import fill_secure_random, is_all_zero

comptime P256_SCALAR_BYTES: Int = 32
comptime P256_PUBLIC_BYTES: Int = 65

# ============================================================================
# 1. 256-bit Unsigned Limbs (8 x UInt32, little-endian word order)
# ============================================================================

@fieldwise_init
struct _U256(Copyable, ImplicitlyCopyable, Movable):
    var d: SIMD[DType.uint32, 8]

    def __init__(out self):
        self.d = SIMD[DType.uint32, 8](0)

    @staticmethod
    @always_inline
    def from_limbs(
        l0: UInt32,
        l1: UInt32,
        l2: UInt32,
        l3: UInt32,
        l4: UInt32,
        l5: UInt32,
        l6: UInt32,
        l7: UInt32,
    ) -> Self:
        return Self(SIMD[DType.uint32, 8](l0, l1, l2, l3, l4, l5, l6, l7))

    @always_inline
    def is_zero(self) -> Bool:
        var acc = (
            self.d[0] | self.d[1] | self.d[2] | self.d[3]
            | self.d[4] | self.d[5] | self.d[6] | self.d[7]
        )
        return acc == UInt32(0)

    @always_inline
    def eq(self, other: Self) -> Bool:
        var diff = UInt32(0)
        for i in range(8):
            diff |= self.d[i] ^ other.d[i]
        return diff == UInt32(0)

    @always_inline
    def bit(self, idx: Int) -> UInt32:
        return (self.d[idx >> 5] >> UInt32(idx & 31)) & UInt32(1)


@always_inline
def _u256_zero() -> _U256:
    return _U256()


@always_inline
def _u256_one() -> _U256:
    return _U256.from_limbs(1, 0, 0, 0, 0, 0, 0, 0)


# NIST P-256 curve & Montgomery constants (little-endian 32-bit limbs)
@always_inline
def _p256_p() -> _U256:
    return _U256.from_limbs(
        0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0x00000000,
        0x00000000, 0x00000000, 0x00000001, 0xFFFFFFFF,
    )


@always_inline
def _p256_p_minus_2() -> _U256:
    return _U256.from_limbs(
        0xFFFFFFFD, 0xFFFFFFFF, 0xFFFFFFFF, 0x00000000,
        0x00000000, 0x00000000, 0x00000001, 0xFFFFFFFF,
    )


@always_inline
def _p256_r_mod_p() -> _U256:
    return _U256.from_limbs(
        0x00000001, 0x00000000, 0x00000000, 0xFFFFFFFF,
        0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFE, 0x00000000,
    )


@always_inline
def _p256_r2_mod_p() -> _U256:
    return _U256.from_limbs(
        0x00000003, 0x00000000, 0xFFFFFFFF, 0xFFFFFFFB,
        0xFFFFFFFE, 0xFFFFFFFF, 0xFFFFFFFD, 0x00000004,
    )


comptime _P256_M0_INV_P: UInt32 = 0x00000001


@always_inline
def _p256_n() -> _U256:
    return _U256.from_limbs(
        0xFC632551, 0xF3B9CAC2, 0xA7179E84, 0xBCE6FAAD,
        0xFFFFFFFF, 0xFFFFFFFF, 0x00000000, 0xFFFFFFFF,
    )


@always_inline
def _p256_n_minus_2() -> _U256:
    return _U256.from_limbs(
        0xFC63254F, 0xF3B9CAC2, 0xA7179E84, 0xBCE6FAAD,
        0xFFFFFFFF, 0xFFFFFFFF, 0x00000000, 0xFFFFFFFF,
    )


@always_inline
def _p256_r_mod_n() -> _U256:
    return _U256.from_limbs(
        0x039CDAAF, 0x0C46353D, 0x58E8617B, 0x43190552,
        0x00000000, 0x00000000, 0xFFFFFFFF, 0x00000000,
    )


@always_inline
def _p256_r2_mod_n() -> _U256:
    return _U256.from_limbs(
        0xBE79EEA2, 0x83244C95, 0x49BD6FA6, 0x4699799C,
        0x2B6BEC59, 0x2845B239, 0xF3D95620, 0x66E12D94,
    )


comptime _P256_M0_INV_N: UInt32 = 0xEE00BC4F


@always_inline
def _p256_b() -> _U256:
    return _U256.from_limbs(
        0x27D2604B, 0x3BCE3C3E, 0xCC53B0F6, 0x651D06B0,
        0x769886BC, 0xB3EBBD55, 0xAA3A93E7, 0x5AC635D8,
    )


@always_inline
def _p256_gx() -> _U256:
    return _U256.from_limbs(
        0xD898C296, 0xF4A13945, 0x2DEB33A0, 0x77037D81,
        0x63A440F2, 0xF8BCE6E5, 0xE12C4247, 0x6B17D1F2,
    )


@always_inline
def _p256_gy() -> _U256:
    return _U256.from_limbs(
        0x37BF51F5, 0xCBB64068, 0x6B315ECE, 0x2BCE3357,
        0x7C0F9E16, 0x8EE7EB4A, 0xFE1A7F9B, 0x4FE342E2,
    )


def _u256_from_be_bytes(data: List[UInt8], offset: Int = 0) -> _U256:
    """Decodes 32 big-endian bytes starting at `offset` into a `_U256`."""
    var out = _U256()
    for i in range(8):
        var boff = offset + (7 - i) * 4
        out.d[i] = (
            (UInt32(data[boff]) << 24)
            | (UInt32(data[boff + 1]) << 16)
            | (UInt32(data[boff + 2]) << 8)
            | UInt32(data[boff + 3])
        )
    return out


def _u256_to_be_bytes(v: _U256) -> List[UInt8]:
    """Encodes a `_U256` into 32 big-endian bytes."""
    var out = List[UInt8](capacity=32)
    for i in range(7, -1, -1):
        var w = v.d[i]
        out.append(UInt8((w >> 24) & 0xFF))
        out.append(UInt8((w >> 16) & 0xFF))
        out.append(UInt8((w >> 8) & 0xFF))
        out.append(UInt8(w & 0xFF))
    return out^


@always_inline
def _u32_is_nonzero(x: UInt32) -> UInt32:
    """Branchless constant-time test: returns `1` iff `x != 0`, else `0`."""
    return (x | (UInt32(0) - x)) >> UInt32(31)


@always_inline
def _u32_is_zero(x: UInt32) -> UInt32:
    """Branchless constant-time test: returns `1` iff `x == 0`, else `0`."""
    return UInt32(1) ^ _u32_is_nonzero(x)


@always_inline
def _u256_is_zero_u32(v: _U256) -> UInt32:
    """Branchless constant-time test: returns `1` iff `v == 0`, else `0`."""
    var acc = (
        v.d[0] | v.d[1] | v.d[2] | v.d[3]
        | v.d[4] | v.d[5] | v.d[6] | v.d[7]
    )
    return _u32_is_zero(acc)


@always_inline
def _u256_select(a: _U256, b: _U256, pick_b: UInt32) -> _U256:
    """Constant-time select: returns `b` if `pick_b == 1`, else `a`."""
    var mask = UInt32(0) - (pick_b & UInt32(1))
    var out = _U256()
    for i in range(8):
        out.d[i] = a.d[i] ^ (mask & (a.d[i] ^ b.d[i]))
    return out


@always_inline
def _u256_add_raw(a: _U256, b: _U256) -> Tuple[_U256, UInt32]:
    var out = _U256()
    var carry = UInt64(0)
    for i in range(8):
        var s = UInt64(a.d[i]) + UInt64(b.d[i]) + carry
        out.d[i] = UInt32(s & 0xFFFFFFFF)
        carry = s >> 32
    return (out, UInt32(carry))


@always_inline
def _u256_sub_raw(a: _U256, b: _U256) -> Tuple[_U256, UInt32]:
    var out = _U256()
    var borrow = UInt64(0)
    for i in range(8):
        var diff = UInt64(a.d[i]) - UInt64(b.d[i]) - borrow
        out.d[i] = UInt32(diff & 0xFFFFFFFF)
        borrow = diff >> 63
    return (out, UInt32(borrow))


@always_inline
def _u256_gte(a: _U256, b: _U256) -> Bool:
    return _u256_sub_raw(a, b)[1] == UInt32(0)


# ============================================================================
# 2. Constant-Time Modular Arithmetic (Mod p and Mod n via CIOS Montgomery)
# ============================================================================

@always_inline
def _mod_add(a: _U256, b: _U256, m: _U256) -> _U256:
    var sum_c = _u256_add_raw(a, b)
    var diff_b = _u256_sub_raw(sum_c[0], m)
    var use_diff = (sum_c[1] | (UInt32(1) - diff_b[1])) & UInt32(1)
    return _u256_select(sum_c[0], diff_b[0], use_diff)


@always_inline
def _mod_sub(a: _U256, b: _U256, m: _U256) -> _U256:
    var diff_b = _u256_sub_raw(a, b)
    var corr = _u256_add_raw(diff_b[0], m)[0]
    return _u256_select(diff_b[0], corr, diff_b[1])


def _mont_mul(a: _U256, b: _U256, m: _U256, m0_inv: UInt32) -> _U256:
    """CIOS Montgomery multiplication: computes `a * b * R^-1 mod m` (`R = 2^256`)."""
    var t = Array[UInt32, 10](fill=UInt32(0))
    for i in range(8):
        var bi = UInt64(b.d[i])
        var c = UInt64(0)
        for j in range(8):
            var s = UInt64(t[j]) + UInt64(a.d[j]) * bi + c
            t[j] = UInt32(s & 0xFFFFFFFF)
            c = s >> 32
        var s8 = UInt64(t[8]) + c
        t[8] = UInt32(s8 & 0xFFFFFFFF)
        t[9] = UInt32(s8 >> 32)

        var u = UInt64(UInt32((UInt64(t[0]) * UInt64(m0_inv)) & 0xFFFFFFFF))
        var c2 = (UInt64(t[0]) + u * UInt64(m.d[0])) >> 32
        for j in range(1, 8):
            var s = UInt64(t[j]) + u * UInt64(m.d[j]) + c2
            t[j - 1] = UInt32(s & 0xFFFFFFFF)
            c2 = s >> 32
        var s_hi = UInt64(t[8]) + c2
        t[7] = UInt32(s_hi & 0xFFFFFFFF)
        t[8] = t[9] + UInt32(s_hi >> 32)
        t[9] = UInt32(0)

    var res = _U256()
    for i in range(8):
        res.d[i] = t[i]
    var diff_b = _u256_sub_raw(res, m)
    var use_diff = (_u32_is_nonzero(t[8]) | (UInt32(1) - diff_b[1])) & UInt32(1)
    return _u256_select(res, diff_b[0], use_diff)


# Field F_p operations (Montgomery domain: x_bar = x * R mod p)
@always_inline
def _fp_to_mont(x: _U256) -> _U256:
    return _mont_mul(x, _p256_r2_mod_p(), _p256_p(), _P256_M0_INV_P)


@always_inline
def _fp_from_mont(x: _U256) -> _U256:
    return _mont_mul(x, _u256_one(), _p256_p(), _P256_M0_INV_P)


@always_inline
def _fp_add(a: _U256, b: _U256) -> _U256:
    return _mod_add(a, b, _p256_p())


@always_inline
def _fp_sub(a: _U256, b: _U256) -> _U256:
    return _mod_sub(a, b, _p256_p())


@always_inline
def _fp_mul(a: _U256, b: _U256) -> _U256:
    return _mont_mul(a, b, _p256_p(), _P256_M0_INV_P)


@always_inline
def _fp_sqr(a: _U256) -> _U256:
    return _mont_mul(a, a, _p256_p(), _P256_M0_INV_P)


def _fp_inv(a: _U256) -> _U256:
    """Constant-time inversion in F_p (Montgomery form) via Fermat's Little Theorem `a^(p-2)`."""
    var exp = _p256_p_minus_2()
    var res = _p256_r_mod_p()
    var base = a
    for i in range(256):
        var prod = _fp_mul(res, base)
        res = _u256_select(res, prod, exp.bit(i))
        base = _fp_sqr(base)
    return res


# Scalar field F_n operations (Montgomery domain: x_bar = x * R mod n)
@always_inline
def _fn_reduce(x: _U256) -> _U256:
    """Reduces a 256-bit integer modulo n (since 2^256 < 2*n, at most one subtraction is needed)."""
    var diff_b = _u256_sub_raw(x, _p256_n())
    var use_diff = UInt32(1) - diff_b[1]
    return _u256_select(x, diff_b[0], use_diff)


@always_inline
def _fn_to_mont(x: _U256) -> _U256:
    return _mont_mul(_fn_reduce(x), _p256_r2_mod_n(), _p256_n(), _P256_M0_INV_N)


@always_inline
def _fn_from_mont(x: _U256) -> _U256:
    return _mont_mul(x, _u256_one(), _p256_n(), _P256_M0_INV_N)


@always_inline
def _fn_add(a: _U256, b: _U256) -> _U256:
    return _mod_add(a, b, _p256_n())


@always_inline
def _fn_mul(a: _U256, b: _U256) -> _U256:
    return _mont_mul(a, b, _p256_n(), _P256_M0_INV_N)


def _fn_inv(a: _U256) -> _U256:
    """Constant-time inversion in F_n (Montgomery form) via `a^(n-2) mod n`."""
    var exp = _p256_n_minus_2()
    var res = _p256_r_mod_n()
    var base = a
    for i in range(256):
        var prod = _fn_mul(res, base)
        res = _u256_select(res, prod, exp.bit(i))
        base = _fn_mul(base, base)
    return res


# ============================================================================
# 3. P-256 Jacobian Point Arithmetic (`y^2 = x^3 - 3x + b mod p`)
# ============================================================================

@fieldwise_init
struct _P256Point(Copyable, ImplicitlyCopyable, Movable):
    """Jacobian coordinates `(X, Y, Z)` in Montgomery F_p form; `inf == 1` is point at infinity."""
    var x: _U256
    var y: _U256
    var z: _U256
    var inf: UInt32

    @staticmethod
    @always_inline
    def infinity() -> Self:
        return Self(_u256_zero(), _u256_zero(), _u256_zero(), UInt32(1))

    @staticmethod
    @always_inline
    def from_affine_mont(x_m: _U256, y_m: _U256) -> Self:
        return Self(x_m, y_m, _p256_r_mod_p(), UInt32(0))


@always_inline
def _pt_select(a: _P256Point, b: _P256Point, pick_b: UInt32) -> _P256Point:
    var pb = pick_b & UInt32(1)
    var mask = UInt32(0) - pb
    return _P256Point(
        _u256_select(a.x, b.x, pb),
        _u256_select(a.y, b.y, pb),
        _u256_select(a.z, b.z, pb),
        a.inf ^ (mask & (a.inf ^ b.inf)),
    )


def _pt_double(p: _P256Point) -> _P256Point:
    """Constant-time Jacobian point doubling (`dbl-2001-b`) for `a = -3` (zero secret-dependent branches)."""
    var delta = _fp_sqr(p.z)
    var gamma = _fp_sqr(p.y)
    var beta = _fp_mul(p.x, gamma)
    var x_minus_d = _fp_sub(p.x, delta)
    var x_plus_d = _fp_add(p.x, delta)
    var prod = _fp_mul(x_minus_d, x_plus_d)
    var alpha = _fp_add(_fp_add(prod, prod), prod)  # 3 * (X - Z^2) * (X + Z^2)

    var beta2 = _fp_add(beta, beta)
    var beta4 = _fp_add(beta2, beta2)
    var beta8 = _fp_add(beta4, beta4)
    var x3 = _fp_sub(_fp_sqr(alpha), beta8)

    var y_plus_z = _fp_add(p.y, p.z)
    var z3 = _fp_sub(_fp_sub(_fp_sqr(y_plus_z), gamma), delta)

    var gamma2 = _fp_sqr(gamma)
    var g2_2 = _fp_add(gamma2, gamma2)
    var g2_4 = _fp_add(g2_2, g2_2)
    var g2_8 = _fp_add(g2_4, g2_4)
    var y3 = _fp_sub(_fp_mul(alpha, _fp_sub(beta4, x3)), g2_8)

    var dbl_pt = _P256Point(x3, y3, z3, UInt32(0))
    var is_inf = (p.inf | _u256_is_zero_u32(p.y) | _u256_is_zero_u32(p.z)) & UInt32(1)
    return _pt_select(dbl_pt, _P256Point.infinity(), is_inf)


def _pt_add(p: _P256Point, q: _P256Point) -> _P256Point:
    """Constant-time complete Jacobian point addition (`add-2007-bl`) handling infinity,
    `P == Q`, and `P == -Q` with zero secret-dependent branches."""
    var z1z1 = _fp_sqr(p.z)
    var z2z2 = _fp_sqr(q.z)
    var u1 = _fp_mul(p.x, z2z2)
    var u2 = _fp_mul(q.x, z1z1)
    var s1 = _fp_mul(p.y, _fp_mul(q.z, z2z2))
    var s2 = _fp_mul(q.y, _fp_mul(p.z, z1z1))
    var h = _fp_sub(u2, u1)
    var ds = _fp_sub(s2, s1)

    var h2 = _fp_add(h, h)
    var i_v = _fp_sqr(h2)
    var j_v = _fp_mul(h, i_v)
    var r = _fp_add(ds, ds)
    var v = _fp_mul(u1, i_v)
    var v2 = _fp_add(v, v)
    var x3 = _fp_sub(_fp_sub(_fp_sqr(r), j_v), v2)
    var s1j = _fp_mul(s1, j_v)
    var y3 = _fp_sub(_fp_mul(r, _fp_sub(v, x3)), _fp_add(s1j, s1j))
    var z_sum = _fp_add(p.z, q.z)
    var z3 = _fp_mul(_fp_sub(_fp_sub(_fp_sqr(z_sum), z1z1), z2z2), h)
    var add_pt = _P256Point(x3, y3, z3, UInt32(0))
    var dbl_pt = _pt_double(p)

    var h_zero = _u256_is_zero_u32(h)
    var ds_zero = _u256_is_zero_u32(ds)
    var is_dbl = h_zero & ds_zero
    var is_opp = h_zero & (UInt32(1) ^ ds_zero)

    var res = _pt_select(add_pt, dbl_pt, is_dbl)
    res = _pt_select(res, _P256Point.infinity(), is_opp)
    res = _pt_select(res, p, q.inf & UInt32(1))
    res = _pt_select(res, q, p.inf & UInt32(1))
    return res


def _pt_scalar_mul(scalar: _U256, base: _P256Point) -> _P256Point:
    """Constant-time double-and-always-add scalar multiplication `scalar * base`."""
    var acc = _P256Point.infinity()
    for i in range(255, -1, -1):
        acc = _pt_double(acc)
        var added = _pt_add(acc, base)
        acc = _pt_select(acc, added, scalar.bit(i))
    return acc


def _pt_generator() -> _P256Point:
    return _P256Point.from_affine_mont(_fp_to_mont(_p256_gx()), _fp_to_mont(_p256_gy()))


def _pt_to_affine(p: _P256Point) -> Tuple[Bool, _U256, _U256]:
    if p.inf != UInt32(0) or p.z.is_zero():
        return (False, _u256_zero(), _u256_zero())
    var z_inv = _fp_inv(p.z)
    var z_inv2 = _fp_sqr(z_inv)
    var z_inv3 = _fp_mul(z_inv2, z_inv)
    var ax = _fp_from_mont(_fp_mul(p.x, z_inv2))
    var ay = _fp_from_mont(_fp_mul(p.y, z_inv3))
    return (True, ax, ay)


def _pt_encode_uncompressed(p: _P256Point) -> List[UInt8]:
    var aff = _pt_to_affine(p)
    if not aff[0]:
        return List[UInt8]()
    var xb = _u256_to_be_bytes(aff[1])
    var yb = _u256_to_be_bytes(aff[2])
    var out = List[UInt8](capacity=P256_PUBLIC_BYTES)
    out.append(UInt8(0x04))
    for i in range(32):
        out.append(xb[i])
    for i in range(32):
        out.append(yb[i])
    return out^


def _scalar_valid(d: _U256) -> Bool:
    return not d.is_zero() and not _u256_gte(d, _p256_n())


# ============================================================================
# 4. Public P-256 Point Validation, Keygen & ECDH API
# ============================================================================

def _parse_and_validate_point(pub65: List[UInt8]) -> Tuple[Bool, _P256Point]:
    """Validates SEC 1 uncompressed P-256 point (`0x04 || X || Y`):
    checks `0 <= x, y < p` and `y^2 == x^3 - 3x + b (mod p)`."""
    if len(pub65) != P256_PUBLIC_BYTES or pub65[0] != UInt8(0x04):
        return (False, _P256Point.infinity())
    var x = _u256_from_be_bytes(pub65, 1)
    var y = _u256_from_be_bytes(pub65, 33)
    var p_mod = _p256_p()
    if _u256_gte(x, p_mod) or _u256_gte(y, p_mod):
        return (False, _P256Point.infinity())
    var xm = _fp_to_mont(x)
    var ym = _fp_to_mont(y)
    var lhs = _fp_sqr(ym)
    var x2 = _fp_sqr(xm)
    var x3 = _fp_mul(x2, xm)
    var three_x = _fp_add(_fp_add(xm, xm), xm)
    var rhs = _fp_add(_fp_sub(x3, three_x), _fp_to_mont(_p256_b()))
    if not lhs.eq(rhs):
        return (False, _P256Point.infinity())
    return (True, _P256Point.from_affine_mont(xm, ym))


def p256_validate_point(pub65: List[UInt8]) -> Bool:
    """Returns True iff `pub65` is a valid uncompressed NIST P-256 point on `y^2 = x^3 - 3x + b mod p`."""
    return _parse_and_validate_point(pub65)[0]


def p256_generate_private() -> List[UInt8]:
    """Generates a cryptographically random P-256 private scalar `d` in `[1, n - 1]`
    using pure unbiased rejection sampling."""
    for _ in range(64):
        var raw = List[UInt8]()
        if not fill_secure_random(raw, P256_SCALAR_BYTES):
            break
        var d = _u256_from_be_bytes(raw, 0)
        if not _scalar_valid(d):
            continue
        return raw^
    return List[UInt8]()


def p256_public_key(priv32: List[UInt8]) -> List[UInt8]:
    """Computes the 65-byte uncompressed P-256 public key `0x04 || X || Y` for 32-byte scalar `priv32`."""
    if len(priv32) != P256_SCALAR_BYTES:
        return List[UInt8]()
    var d = _u256_from_be_bytes(priv32, 0)
    if not _scalar_valid(d):
        return List[UInt8]()
    var pt = _pt_scalar_mul(d, _pt_generator())
    return _pt_encode_uncompressed(pt)


def p256_ecdh(priv32: List[UInt8], peer_pub65: List[UInt8]) -> Tuple[Bool, List[UInt8]]:
    """Computes RFC 8422 / NIST SP 800-56A P-256 ECDH 32-byte shared X-coordinate.
    Validates `1 <= priv32 < n`, full on-curve membership of `peer_pub65`, and rejects point-at-infinity."""
    if len(priv32) != P256_SCALAR_BYTES:
        return (False, List[UInt8]())
    var d = _u256_from_be_bytes(priv32, 0)
    if not _scalar_valid(d):
        return (False, List[UInt8]())
    var parsed = _parse_and_validate_point(peer_pub65)
    if not parsed[0]:
        return (False, List[UInt8]())
    var shared_pt = _pt_scalar_mul(d, parsed[1])
    var aff = _pt_to_affine(shared_pt)
    if not aff[0]:
        return (False, List[UInt8]())
    var out = _u256_to_be_bytes(aff[1])
    if is_all_zero(out):
        return (False, List[UInt8]())
    return (True, out^)


# ============================================================================
# 5. ASN.1 DER ECDSA `(r, s)` Encoding / Strict Parsing & RFC 6979 Nonce
# ============================================================================

def _der_encode_positive_u256(v: _U256) -> List[UInt8]:
    var be = _u256_to_be_bytes(v)
    var start = 0
    while start < 31 and be[start] == UInt8(0):
        start += 1
    var need_pad = (be[start] & UInt8(0x80)) != UInt8(0)
    var ilen = (32 - start) + (1 if need_pad else 0)
    var out = List[UInt8](capacity=2 + ilen)
    out.append(UInt8(0x02))
    out.append(UInt8(ilen))
    if need_pad:
        out.append(UInt8(0x00))
    for i in range(start, 32):
        out.append(be[i])
    return out^


def _der_encode_ecdsa_sig(r: _U256, s: _U256) -> List[UInt8]:
    var r_der = _der_encode_positive_u256(r)
    var s_der = _der_encode_positive_u256(s)
    var seq_len = len(r_der) + len(s_der)
    var out = List[UInt8](capacity=2 + seq_len)
    out.append(UInt8(0x30))
    out.append(UInt8(seq_len))
    for i in range(len(r_der)):
        out.append(r_der[i])
    for i in range(len(s_der)):
        out.append(s_der[i])
    return out^


def _der_parse_positive_u256(data: List[UInt8], off: Int) -> Tuple[Bool, _U256, Int]:
    """Strictly parses a canonical positive ASN.1 DER INTEGER up to 256 bits."""
    if off < 0 or off + 2 > len(data) or data[off] != UInt8(0x02):
        return (False, _u256_zero(), off)
    var ilen = Int(data[off + 1])
    if ilen <= 0 or ilen > 33 or (ilen & 0x80) != 0:
        return (False, _u256_zero(), off)
    var val_off = off + 2
    if val_off + ilen > len(data):
        return (False, _u256_zero(), off)
    # Reject negative integers (MSB set)
    if (data[val_off] & UInt8(0x80)) != UInt8(0):
        return (False, _u256_zero(), off)
    # Reject non-minimal leading zero bytes (0x00 is only valid if followed by byte with MSB set)
    if ilen > 1 and data[val_off] == UInt8(0x00) and (data[val_off + 1] & UInt8(0x80)) == UInt8(0):
        return (False, _u256_zero(), off)
    var start = val_off
    var rem = ilen
    if rem > 0 and data[start] == UInt8(0x00):
        start += 1
        rem -= 1
    if rem > 32:
        return (False, _u256_zero(), off)
    var padded = List[UInt8](length=32, fill=UInt8(0))
    var dst_off = 32 - rem
    for i in range(rem):
        padded[dst_off + i] = data[start + i]
    return (True, _u256_from_be_bytes(padded, 0), val_off + ilen)


def _der_parse_ecdsa_sig(der_sig: List[UInt8]) -> Tuple[Bool, _U256, _U256]:
    """Strictly parses ASN.1 DER `SEQUENCE { INTEGER r, INTEGER s }` with zero trailing bytes."""
    if len(der_sig) < 8 or der_sig[0] != UInt8(0x30):
        return (False, _u256_zero(), _u256_zero())
    var seq_len = Int(der_sig[1])
    if (seq_len & 0x80) != 0 or 2 + seq_len != len(der_sig):
        return (False, _u256_zero(), _u256_zero())
    var r_res = _der_parse_positive_u256(der_sig, 2)
    if not r_res[0]:
        return (False, _u256_zero(), _u256_zero())
    var s_res = _der_parse_positive_u256(der_sig, r_res[2])
    if not s_res[0] or s_res[2] != len(der_sig):
        return (False, _u256_zero(), _u256_zero())
    return (True, r_res[1], s_res[1])


def _append_all(mut dst: List[UInt8], src: List[UInt8]):
    for i in range(len(src)):
        dst.append(src[i])


def p256_rfc6979_nonce(priv32: List[UInt8], msg_hash32: List[UInt8]) -> List[UInt8]:
    """RFC 6979 Section 3.2 deterministic HMAC-SHA256 nonce `k` in `[1, n - 1]` for P-256."""
    if len(priv32) != 32 or len(msg_hash32) != 32:
        return List[UInt8]()
    var d = _u256_from_be_bytes(priv32, 0)
    if not _scalar_valid(d):
        return List[UInt8]()
    var h1_int = _fn_reduce(_u256_from_be_bytes(msg_hash32, 0))
    var h1_octets = _u256_to_be_bytes(h1_int)

    var v = List[UInt8](length=32, fill=UInt8(0x01))
    var k_mac = List[UInt8](length=32, fill=UInt8(0x00))

    var m0 = List[UInt8](capacity=97)
    _append_all(m0, v)
    m0.append(UInt8(0x00))
    _append_all(m0, priv32)
    _append_all(m0, h1_octets)
    k_mac = hmac_sha256(k_mac, m0)
    v = hmac_sha256(k_mac, v)

    var m1 = List[UInt8](capacity=97)
    _append_all(m1, v)
    m1.append(UInt8(0x01))
    _append_all(m1, priv32)
    _append_all(m1, h1_octets)
    k_mac = hmac_sha256(k_mac, m1)
    v = hmac_sha256(k_mac, v)

    for _ in range(64):
        v = hmac_sha256(k_mac, v)
        var cand = _u256_from_be_bytes(v, 0)
        if _scalar_valid(cand):
            return v^
        var mk = List[UInt8](capacity=33)
        _append_all(mk, v)
        mk.append(UInt8(0x00))
        k_mac = hmac_sha256(k_mac, mk)
        v = hmac_sha256(k_mac, v)
    return List[UInt8]()


# ============================================================================
# 6. Public P-256 ECDSA-SHA256 Sign & Verify API
# ============================================================================

def _p256_ecdsa_sign_with_k(d: _U256, z: _U256, k: _U256) -> Tuple[Bool, List[UInt8]]:
    if not _scalar_valid(k):
        return (False, List[UInt8]())
    var r_pt = _pt_scalar_mul(k, _pt_generator())
    var aff = _pt_to_affine(r_pt)
    if not aff[0]:
        return (False, List[UInt8]())
    var r = _fn_reduce(aff[1])
    if r.is_zero():
        return (False, List[UInt8]())
    var km = _fn_to_mont(k)
    var k_inv = _fn_inv(km)
    var rm = _fn_to_mont(r)
    var dm = _fn_to_mont(d)
    var zm = _fn_to_mont(z)
    var rd = _fn_mul(rm, dm)
    var z_plus_rd = _fn_add(zm, rd)
    var s = _fn_from_mont(_fn_mul(k_inv, z_plus_rd))
    if s.is_zero():
        return (False, List[UInt8]())
    return (True, _der_encode_ecdsa_sig(r, s))


def p256_ecdsa_sign_der(
    priv32: List[UInt8],
    msg_hash32: List[UInt8],
    k32: List[UInt8] = List[UInt8](),
) -> List[UInt8]:
    """Signs a 32-byte digest `msg_hash32` with NIST P-256 private scalar `priv32`, returning
    a canonical ASN.1 DER `SEQUENCE { INTEGER r, INTEGER s }` signature.
    Uses `k32` when provided (32 bytes), or deterministic RFC 6979 HMAC-SHA256 nonce when omitted."""
    if len(priv32) != P256_SCALAR_BYTES or len(msg_hash32) != 32:
        return List[UInt8]()
    var d = _u256_from_be_bytes(priv32, 0)
    if not _scalar_valid(d):
        return List[UInt8]()
    var z = _fn_reduce(_u256_from_be_bytes(msg_hash32, 0))
    if len(k32) > 0:
        if len(k32) != P256_SCALAR_BYTES:
            return List[UInt8]()
        var k = _u256_from_be_bytes(k32, 0)
        var res = _p256_ecdsa_sign_with_k(d, z, k)
        return res[1].copy() if res[0] else List[UInt8]()
    # RFC 6979 deterministic signing with full retry loop if r == 0 or s == 0
    var h1_octets = _u256_to_be_bytes(z)
    var v = List[UInt8](length=32, fill=UInt8(0x01))
    var k_mac = List[UInt8](length=32, fill=UInt8(0x00))
    var m0 = List[UInt8](capacity=97)
    _append_all(m0, v); m0.append(UInt8(0x00)); _append_all(m0, priv32); _append_all(m0, h1_octets)
    k_mac = hmac_sha256(k_mac, m0)
    v = hmac_sha256(k_mac, v)
    var m1 = List[UInt8](capacity=97)
    _append_all(m1, v); m1.append(UInt8(0x01)); _append_all(m1, priv32); _append_all(m1, h1_octets)
    k_mac = hmac_sha256(k_mac, m1)
    v = hmac_sha256(k_mac, v)
    for _ in range(64):
        v = hmac_sha256(k_mac, v)
        var k = _u256_from_be_bytes(v, 0)
        if _scalar_valid(k):
            var res = _p256_ecdsa_sign_with_k(d, z, k)
            if res[0]:
                return res[1].copy()
        var mk = List[UInt8](capacity=33)
        _append_all(mk, v); mk.append(UInt8(0x00))
        k_mac = hmac_sha256(k_mac, mk)
        v = hmac_sha256(k_mac, v)
    return List[UInt8]()


def p256_ecdsa_verify_der(
    pub65: List[UInt8],
    msg_hash32: List[UInt8],
    der_sig: List[UInt8],
) -> Bool:
    """Verifies an ASN.1 DER ECDSA signature `(r, s)` over 32-byte digest `msg_hash32`
    against 65-byte uncompressed P-256 public key `pub65` (`u1*G + u2*Q = R, R.x mod n == r`)."""
    if len(msg_hash32) != 32:
        return False
    var q_res = _parse_and_validate_point(pub65)
    if not q_res[0]:
        return False
    var sig_res = _der_parse_ecdsa_sig(der_sig)
    if not sig_res[0]:
        return False
    var r = sig_res[1]
    var s = sig_res[2]
    if not _scalar_valid(r) or not _scalar_valid(s):
        return False

    var z = _fn_reduce(_u256_from_be_bytes(msg_hash32, 0))
    var sm = _fn_to_mont(s)
    var w = _fn_inv(sm)
    var u1 = _fn_from_mont(_fn_mul(_fn_to_mont(z), w))
    var u2 = _fn_from_mont(_fn_mul(_fn_to_mont(r), w))

    var p1 = _pt_scalar_mul(u1, _pt_generator())
    var p2 = _pt_scalar_mul(u2, q_res[1])
    var r_pt = _pt_add(p1, p2)
    var aff = _pt_to_affine(r_pt)
    if not aff[0]:
        return False
    var rx_mod_n = _fn_reduce(aff[1])
    return rx_mod_n.eq(r)


def p256_ecdsa_sign_message_der(
    priv32: List[UInt8],
    message: List[UInt8],
    k32: List[UInt8] = List[UInt8](),
) -> List[UInt8]:
    """Convenience wrapper: computes `SHA-256(message)` and signs with `p256_ecdsa_sign_der`."""
    return p256_ecdsa_sign_der(priv32, sha256(message), k32)


def p256_ecdsa_verify_message_der(
    pub65: List[UInt8],
    message: List[UInt8],
    der_sig: List[UInt8],
) -> Bool:
    """Convenience wrapper: computes `SHA-256(message)` and verifies with `p256_ecdsa_verify_der`."""
    return p256_ecdsa_verify_der(pub65, sha256(message), der_sig)
