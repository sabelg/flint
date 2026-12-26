"""Deterministic math for the simulation (package 0.12).

The simulation must give the same bits on every machine, build and worker
count (docs/DETERMINISM.md). The C library's `sinf`, `cosf`, `expf`, `logf` and
`powf` differ between glibc versions and pick FMA or non-FMA code at run time
by CPU, and the standard library's own polynomials are whatever its version
ships. So simulation code calls these instead: each is a fixed sequence of
IEEE-754 single-precision adds, multiplies, divides, `sqrt` and `floor` (all
correctly rounded, so exact on every x86-64 and ARM CPU), compiled with FMA
contraction off (`--fp-mode contract=off` in tools/build.sh).

Accuracy is a few units in the last place over the ranges the game uses
(tests/test_determinism.mojo measures it against Float64), which is all
gameplay needs; being the same everywhere is the point. The polynomials are
the classic single-precision minimax fits (Moshier's Cephes) with Cody-Waite
range reduction; see docs/RESEARCH.md, Test oracles.

The MXCSR helpers keep every thread that runs simulation code in one
floating-point mode: round to nearest, denormals kept (FTZ and DAZ off), all
exceptions masked. `core/jobs.mojo` sets it on every worker, and a tick
asserts it (`gameplay/invariants.mojo`).
"""
from std.math import floor, sqrt
from std.memory import bitcast
from std.sys import is_apple_gpu, llvm_intrinsic
from std.sys._assembly import inlined_assembly
from std.sys.info import CompilationTarget
from flint.core.math import DVec3

comptime PI: Float32 = 3.14159265358979323846
comptime HALF_PI: Float32 = 1.57079632679489661923
comptime QUARTER_PI: Float32 = 0.78539816339744830962
comptime TWO_OVER_PI: Float32 = 0.63661977236758134308

# pi/2 in three parts; the first two have few enough bits that j * part is
# exact for every |j| < 2^15, which covers |x| below about 51000.
comptime PIO2_1: Float32 = 1.5703125
comptime PIO2_2: Float32 = 4.837512969970703125e-4
comptime PIO2_3: Float32 = 7.54978995489188216e-8

comptime LOG2E: Float32 = 1.44269504088896341
comptime LN2_HI: Float32 = 0.693359375
comptime LN2_LO: Float32 = -2.12194440e-4
comptime SQRT_HALF: Float32 = 0.707106781186547524

# MXCSR: the control bits only (6-15); 0-5 are sticky exception flags.
comptime MXCSR_CONTROL_MASK: UInt32 = 0xFFC0
# Round to nearest, every exception masked, FTZ (bit 15) and DAZ (bit 6) off:
# the IEEE default, which is also what Linux starts every thread with.
comptime MXCSR_SIM: UInt32 = 0x1F80


comptime CANONICAL_QNAN_F32_BITS: UInt32 = 0x7FC00000
comptime CANONICAL_QNAN_F64_BITS: UInt64 = 0x7FF8000000000000
comptime PI_F64: Float64 = 3.141592653589793115997963468544185161590576171875
comptime HALF_PI_F64: Float64 = 1.5707963267948965579989817342720925807952880859375
comptime QUARTER_PI_F64: Float64 = 0.78539816339744827899949086713604629039764404296875
comptime TWO_OVER_PI_F64: Float64 = 0.63661977236758138243288840385503135621547698974609375
comptime PIO2_F64_HI: Float64 = 1.5707963267948965579989817342720925807952880859375
comptime PIO2_F64_LO: Float64 = 6.1232339957367660358688201472919830231284606233879e-17
comptime LOG2E_F64: Float64 = 1.4426950408889634073599246810018921374266459541530
comptime LN2_F64_HI: Float64 = 6.93147180369123816490e-01
comptime LN2_F64_LO: Float64 = 1.90821492927058770002e-10
comptime SQRT_HALF_F64: Float64 = 0.7071067811865475244008443621048490392848359376885

# Exact 1280-bit (40 x 32-bit unsigned limbs) binary expansion of 2/pi for cross-ISA
# integer Payne-Hanek trig range reduction (bit-exact across x86-64 and ARM64).
comptime _TWO_OVER_PI_LIMBS = [
    UInt32(0xA2F9836E), UInt32(0x4E441529), UInt32(0xFC2757D1), UInt32(0xF534DDC0),
    UInt32(0xDB629599), UInt32(0x3C439041), UInt32(0xFE5163AB), UInt32(0xDEBBC561),
    UInt32(0xB7246E3A), UInt32(0x424DD2E0), UInt32(0x06492EEA), UInt32(0x09D1921C),
    UInt32(0xFE1DEB1C), UInt32(0xB129A73E), UInt32(0xE88235F5), UInt32(0x2EBB4484),
    UInt32(0xE99C7026), UInt32(0xB45F7E41), UInt32(0x3991D639), UInt32(0x835339F4),
    UInt32(0x9C845F8B), UInt32(0xBDF9283B), UInt32(0x1FF897FF), UInt32(0xDE05980F),
    UInt32(0xEF2F118B), UInt32(0x5A0A6D1F), UInt32(0x6D367ECF), UInt32(0x27CB09B7),
    UInt32(0x4F463F66), UInt32(0x9E5FEA2D), UInt32(0x7527BAC7), UInt32(0xEBE5F17B),
    UInt32(0x3D0739F7), UInt32(0x8A5292EA), UInt32(0x6BFB5FB1), UInt32(0x1F8D5D08),
    UInt32(0x56033046), UInt32(0xFC7B6BAB), UInt32(0xF0CFBC20), UInt32(0x9AF4361D),
]


@always_inline
def f32_bits(value: Float32) -> UInt32:
    var copy = value
    return Pointer(to=copy).unsafe_bitcast[UInt32]()[unsafe_offset=0]


@always_inline
def f32_from_bits(bits: UInt32) -> Float32:
    var copy = bits
    return Pointer(to=copy).unsafe_bitcast[Float32]()[unsafe_offset=0]


@always_inline
def f64_bits(value: Float64) -> UInt64:
    var copy = value
    return Pointer(to=copy).unsafe_bitcast[UInt64]()[unsafe_offset=0]


@always_inline
def f64_from_bits(bits: UInt64) -> Float64:
    var copy = bits
    return Pointer(to=copy).unsafe_bitcast[Float64]()[unsafe_offset=0]


@always_inline
def is_nan(x: Float32) -> Bool:
    return x != x


@always_inline
def is_nan_f64(x: Float64) -> Bool:
    return x != x


@always_inline
def is_finite32(x: Float32) -> Bool:
    return (f32_bits(x) & 0x7F800000) != 0x7F800000


@always_inline
def is_finite64(x: Float64) -> Bool:
    return (f64_bits(x) & 0x7FF0000000000000) != 0x7FF0000000000000


@always_inline
def quiet_nan() -> Float32:
    return f32_from_bits(CANONICAL_QNAN_F32_BITS)


@always_inline
def quiet_nan_f64() -> Float64:
    return f64_from_bits(CANONICAL_QNAN_F64_BITS)


@always_inline
def infinity() -> Float32:
    return f32_from_bits(0x7F800000)


@always_inline
def infinity_f64() -> Float64:
    return f64_from_bits(0x7FF0000000000000)


@always_inline
def canonicalize_f32(x: Float32) -> Float32:
    """Canonicalizes any NaN sign/payload to `0x7FC00000` for bit-exact x86-64/ARM64 determinism."""
    if is_nan(x):
        return quiet_nan()
    return x


@always_inline
def canonicalize_f64(x: Float64) -> Float64:
    """Canonicalizes any NaN sign/payload to `0x7FF8000000000000` for cross-ISA determinism."""
    if is_nan_f64(x):
        return quiet_nan_f64()
    return x


@always_inline
def normalize_zero_f32(x: Float32) -> Float32:
    """Canonicalizes NaNs to `0x7FC00000` and `-0.0` to `+0.0`."""
    if is_nan(x):
        return quiet_nan()
    if x == Float32(0.0):
        return Float32(0.0)
    return x


@always_inline
def normalize_zero_f64(x: Float64) -> Float64:
    """Canonicalizes NaNs to `0x7FF8000000000000` and `-0.0` to `+0.0`."""
    if is_nan_f64(x):
        return quiet_nan_f64()
    if x == 0.0:
        return 0.0
    return x


@always_inline
def hash_canonical_f32(x: Float32, seed: UInt64 = 0xCBF29CE484222325) -> UInt64:
    """FNV-1a 64-bit hash of `normalize_zero_f32(x)` so `-0.0`/`+0.0` and all NaNs hash identically."""
    var bits = f32_bits(normalize_zero_f32(x))
    var h = seed
    for shift in range(4):
        h = (h ^ UInt64((bits >> UInt32(shift * 8)) & UInt32(0xFF))) * UInt64(0x100000001B3)
    return h


@always_inline
def hash_canonical_f64(x: Float64, seed: UInt64 = 0xCBF29CE484222325) -> UInt64:
    """FNV-1a 64-bit hash of `normalize_zero_f64(x)` so `-0.0`/`+0.0` and all NaNs hash identically."""
    var bits = f64_bits(normalize_zero_f64(x))
    var h = seed
    for shift in range(8):
        h = (h ^ UInt64((bits >> UInt64(shift * 8)) & UInt64(0xFF))) * UInt64(0x100000001B3)
    return h


def hash_canonical_f32_slice(vals: List[Float32], seed: UInt64 = 0xCBF29CE484222325) -> UInt64:
    """Deterministic canonical FNV-1a 64-bit hash over a `List[Float32]` normalizing `-0.0` and NaN."""
    var h = seed
    for i in range(len(vals)):
        h = hash_canonical_f32(vals[i], h)
    return h


def hash_canonical_f64_slice(vals: List[Float64], seed: UInt64 = 0xCBF29CE484222325) -> UInt64:
    """Deterministic canonical FNV-1a 64-bit hash over a `List[Float64]` normalizing `-0.0` and NaN."""
    var h = seed
    for i in range(len(vals)):
        h = hash_canonical_f64(vals[i], h)
    return h


def scale_by_pow2(x: Float32, n: Int) -> Float32:
    """`x` * 2^n with exact powers of two (ldexp). At most three steps, so a
    result that underflows rounds the same way everywhere."""
    var value = x
    var e = n
    while e > 127:
        value = value * f32_from_bits(UInt32(254) << 23)  # 2^127
        e -= 127
        if e > 127 and not is_finite32(value):
            return value
    while e < -126:
        value = value * f32_from_bits(UInt32(1) << 23)  # 2^-126
        e += 126
        if e < -126 and value == 0:
            return value
    return value * f32_from_bits(UInt32(e + 127) << 23)


# ---------------------------------------------------------------------------
# Cross-ISA Payne-Hanek multi-limb range reduction & Float64 transcendentals
# ---------------------------------------------------------------------------

def _payne_hanek_reduce_f64(x: Float64) -> Tuple[Float64, Float64, Int]:
    """Exact integer Payne-Hanek reduction of `x` modulo `pi/2`.

    Returns `(r_hi, r_lo, q)` such that `r_hi + r_lo` is in `[-pi/4, pi/4]` to > 100 bits
    and `x = (4k + q) * (pi/2) + r_hi + r_lo`, bit-exact across x86-64 and ARM64 for all
    finite `Float64` inputs (including `|x| = 1e6`, `1e12`, `1e20`).
    """
    var bits = f64_bits(x)
    var neg = (bits >> 63) != 0
    var exp_raw = Int((bits >> 52) & 0x7FF)
    var frac_raw = bits & 0x000FFFFFFFFFFFFF
    if exp_raw == 0 and frac_raw == 0:
        return (0.0, 0.0, 0)

    var m: UInt64
    var e: Int
    if exp_raw == 0:
        # Subnormal Float64: x = frac_raw * 2^(-1074)
        m = frac_raw
        e = -1074
    else:
        m = (UInt64(1) << 52) | frac_raw
        e = exp_raw - 1023 - 52

    var m_lo = m & 0xFFFFFFFF
    var m_hi = m >> 32

    var acc0: UInt64 = 0
    var acc1: UInt64 = 0
    var acc2: UInt64 = 0
    var limbs = materialize[_TWO_OVER_PI_LIMBS]()

    for i in range(40):
        var shift = e - 32 * (i + 1) + 128
        if shift >= 130:
            continue
        if shift <= -85:
            break
        var limb = UInt64(limbs[i])
        var low_prod = m_lo * limb
        var high_prod = m_hi * limb + (low_prod >> 32)
        var q0 = ((high_prod & 0xFFFFFFFF) << 32) | (low_prod & 0xFFFFFFFF)
        var q1 = high_prod >> 32

        var t0: UInt64 = 0
        var t1: UInt64 = 0
        var t2: UInt64 = 0
        if shift == 0:
            t0 = q0
            t1 = q1
        elif shift > 0 and shift < 64:
            var s = UInt64(shift)
            var rs = UInt64(64 - shift)
            t0 = q0 << s
            t1 = (q0 >> rs) | (q1 << s)
            t2 = q1 >> rs
        elif shift >= 64 and shift < 128:
            var s = UInt64(shift - 64)
            if s == 0:
                t1 = q0
                t2 = q1
            else:
                var rs = UInt64(128 - shift)
                t1 = q0 << s
                t2 = (q0 >> rs) | (q1 << s)
        elif shift >= 128:
            var s = UInt64(shift - 128)
            t2 = q0 << s
        elif shift > -64:
            var r = UInt64(-shift)
            var ls = UInt64(64 + shift)
            t0 = (q0 >> r) | (q1 << ls)
            t1 = q1 >> r
        else:
            var r = UInt64(-shift - 64)
            t0 = q1 >> r

        var s0 = acc0 + t0
        var c0 = UInt64(1) if s0 < acc0 else UInt64(0)
        var s1a = acc1 + t1
        var c1a = UInt64(1) if s1a < acc1 else UInt64(0)
        var s1 = s1a + c0
        var c1b = UInt64(1) if s1 < s1a else UInt64(0)
        acc0 = s0
        acc1 = s1
        acc2 = (acc2 + t2 + c1a + c1b) & UInt64(3)

    var q = Int(acc2 & UInt64(3))
    var is_neg_f = False
    var hi64 = acc1
    var lo64 = acc0
    if hi64 >= (UInt64(1) << 63):
        q = (q + 1) & 3
        is_neg_f = True
        var neg0 = (~acc0) + 1
        var carry = UInt64(1) if acc0 == 0 else UInt64(0)
        hi64 = (~acc1) + carry
        lo64 = neg0

    var w3 = Float64((hi64 >> 32) & 0xFFFFFFFF) * Float64(2.3283064365386962890625e-10)       # 2^-32
    var w2 = Float64(hi64 & 0xFFFFFFFF) * Float64(5.42101086242752217003726400434970855712890625e-20)   # 2^-64
    var w1 = Float64((lo64 >> 32) & 0xFFFFFFFF) * Float64(1.2621774483536188886587657044524579674771302961744e-29)  # 2^-96
    var w0 = Float64(lo64 & 0xFFFFFFFF) * Float64(2.9387358770557187699218413430556141945466638919302e-39)  # 2^-128
    var f_hi = w3 + w2
    var f_mid = (w3 - f_hi) + w2
    var f_lo = f_mid + w1 + w0

    if is_neg_f:
        f_hi = -f_hi
        f_lo = -f_lo
    if neg:
        q = (-q) & 3
        f_hi = -f_hi
        f_lo = -f_lo

    var r_hi = f_hi * PIO2_F64_HI
    var r_lo = f_hi * PIO2_F64_LO + f_lo * PIO2_F64_HI
    return (r_hi, r_lo, q)


@always_inline
def _sin_poly_f64(x: Float64, y: Float64) -> Float64:
    """fdlibm kernel `__kernel_sin(x, y)` accurate to < 1 ULP on `[-pi/4, pi/4]`."""
    var z = x * x
    var v = z * x
    var s1: Float64 = -1.66666666666666324348e-01
    var s2: Float64 = 8.33333333332248946124e-03
    var s3: Float64 = -1.98412698298579493134e-04
    var s4: Float64 = 2.75573137070700678489e-06
    var s5: Float64 = -2.50507602534068634195e-08
    var s6: Float64 = 1.58969099521155010221e-10
    var poly = s2 + z * (s3 + z * (s4 + z * (s5 + z * s6)))
    return x - ((z * (0.5 * y - v * poly) - y) - v * s1)


@always_inline
def _cos_poly_f64(x: Float64, y: Float64) -> Float64:
    """fdlibm kernel `__kernel_cos(x, y)` accurate to < 1 ULP on `[-pi/4, pi/4]`."""
    var c1: Float64 = 4.16666666666666019037e-02
    var c2: Float64 = -1.38888888888741095749e-03
    var c3: Float64 = 2.48015872894767294178e-05
    var c4: Float64 = -2.75573143513906633035e-07
    var c5: Float64 = 2.08757232129817482790e-09
    var c6: Float64 = -1.13596475577881948265e-11
    var z = x * x
    var r = z * (c1 + z * (c2 + z * (c3 + z * (c4 + z * (c5 + z * c6)))))
    var hz = 0.5 * z
    var w = 1.0 - hz
    return w + (((1.0 - w) - hz) + (z * r - x * y))


def det_sin_f64(x: Float64) -> Float64:
    """Deterministic `Float64` sine using exact Payne-Hanek reduction for large `|x|`."""
    return det_sin_simd[DType.float64, 1](x)


def det_cos_f64(x: Float64) -> Float64:
    """Deterministic `Float64` cosine using exact Payne-Hanek reduction for large `|x|`."""
    return det_cos_simd[DType.float64, 1](x)


def det_sincos_f64(x: Float64) -> Tuple[Float64, Float64]:
    """Deterministic `Float64` `(sin(x), cos(x))` sharing one range reduction."""
    if not is_finite64(x):
        var qn = quiet_nan_f64()
        return (qn, qn)
    if x == 0.0:
        return (x, 1.0)
    if abs(x) <= QUARTER_PI_F64:
        return (_sin_poly_f64(x, 0.0), _cos_poly_f64(x, 0.0))
    var red = _payne_hanek_reduce_f64(x)
    var s = _sin_poly_f64(red[0], red[1])
    var c = _cos_poly_f64(red[0], red[1])
    var q = red[2]
    if q == 0:
        return (s, c)
    if q == 1:
        return (c, -s)
    if q == 2:
        return (-s, -c)
    return (-c, s)


def det_tan_f64(x: Float64) -> Float64:
    """Deterministic `Float64` tangent."""
    if not is_finite64(x):
        return quiet_nan_f64()
    var sc = det_sincos_f64(x)
    return canonicalize_f64(sc[0] / sc[1])


@always_inline
def det_sqrt_f64(x: Float64) -> Float64:
    """Deterministic IEEE-754 correctly-rounded `Float64` square root with canonical NaN."""
    if is_nan_f64(x) or x < 0.0:
        return quiet_nan_f64()
    return sqrt(x)


def det_atan_f64(x: Float64) -> Float64:
    """Deterministic `Float64` arctangent with canonical NaN."""
    if is_nan_f64(x):
        return quiet_nan_f64()
    var neg = x < 0.0
    var a = abs(x)
    if not is_finite64(a):
        return -HALF_PI_F64 if neg else HALF_PI_F64
    var base = 0.0
    if a > 2.41421356237309504880:
        base = HALF_PI_F64
        a = -1.0 / a
    elif a > 0.41421356237309504880:
        base = QUARTER_PI_F64
        a = (a - 1.0) / (a + 1.0)
    var z = a * a
    # Degree-21 minimax odd polynomial on [-tan(pi/8), tan(pi/8)] (fdlibm)
    var s1 = z * (
        3.33333333333329318027e-01
        + z * (
            -1.99999999998764832476e-01
            + z * (
                1.42857142725034663711e-01
                + z * (
                    -1.11111104054623557880e-01
                    + z * (
                        9.09088713343650656196e-02
                        + z * (
                            -7.69187620504482999495e-02
                            + z * (
                                6.66107313738753120669e-02
                                + z * (
                                    -5.83357013379057348645e-02
                                    + z * (
                                        4.97687799461593236017e-02
                                        + z * (
                                            -3.65315727442169155270e-02
                                            + z * 1.62858201153657823623e-02
                                        )
                                    )
                                )
                            )
                        )
                    )
                )
            )
        )
    )
    var res = base + (a - a * s1)
    return -res if neg else res


def det_atan2_f64(y: Float64, x: Float64) -> Float64:
    """Deterministic `Float64` atan2(y, x) in `[-pi, pi]` with canonical NaN."""
    if is_nan_f64(x) or is_nan_f64(y):
        return quiet_nan_f64()
    var y_neg = (f64_bits(y) >> 63) != 0
    if x == 0.0:
        if y == 0.0:
            var x_neg = (f64_bits(x) >> 63) != 0
            if x_neg:
                return -PI_F64 if y_neg else PI_F64
            return -0.0 if y_neg else 0.0
        return -HALF_PI_F64 if y < 0.0 else HALF_PI_F64
    if y == 0.0:
        if x > 0.0:
            return y
        return -PI_F64 if y_neg else PI_F64
    var angle = det_atan_f64(y / x)
    if x < 0.0:
        angle = angle - PI_F64 if y < 0.0 else angle + PI_F64
    return angle


def scale_by_pow2_f64(x: Float64, n: Int) -> Float64:
    """Exact `x * 2^n` for `Float64` by exponent adjustment (deterministic across x86-64/ARM64)."""
    var value = x
    var e = n
    while e > 1023:
        value *= f64_from_bits(UInt64(2046) << 52)
        e -= 1023
        if not is_finite64(value):
            return value
    while e < -1022:
        value *= f64_from_bits(UInt64(1) << 52)
        e += 1022
        if value == 0.0:
            return value
    return value * f64_from_bits(UInt64(e + 1023) << 52)


def det_asin_f64(x: Float64) -> Float64:
    """Deterministic `Float64` arcsine in `[-pi/2, pi/2]` with canonical NaN."""
    var a = abs(x)
    if not (a <= 1.0):
        return quiet_nan_f64()
    if a == 1.0:
        return -HALF_PI_F64 if x < 0.0 else HALF_PI_F64
    var res: Float64
    if a <= 0.5:
        res = det_atan_f64(a / sqrt(1.0 - a * a))
    else:
        res = HALF_PI_F64 - det_atan_f64(sqrt((1.0 - a) * (1.0 + a)) / a)
    return -res if x < 0.0 else res


def det_acos_f64(x: Float64) -> Float64:
    """Deterministic `Float64` arccosine in `[0, pi]` with canonical NaN."""
    if not (abs(x) <= 1.0):
        return quiet_nan_f64()
    if x < -0.5:
        return PI_F64 - 2.0 * det_asin_f64(sqrt(0.5 * (1.0 + x)))
    if x > 0.5:
        return 2.0 * det_asin_f64(sqrt(0.5 * (1.0 - x)))
    return HALF_PI_F64 - det_asin_f64(x)


def det_exp_f64(x: Float64) -> Float64:
    """Deterministic `Float64` exponential (`e^x`) with Cody-Waite range reduction and degree-11 minimax polynomial."""
    return det_exp_simd[DType.float64, 1](x)


def det_log_f64(x: Float64) -> Float64:
    """Deterministic `Float64` natural logarithm: `-inf` at 0, canonical NaN for `< 0`."""
    return det_log_simd[DType.float64, 1](x)


def det_pow_f64(x: Float64, y: Float64) -> Float64:
    """Deterministic `Float64` `x^y` with IEEE/C special-case rules and canonical NaN."""
    if y == 0.0 or x == 1.0:
        return 1.0
    if is_nan_f64(x) or is_nan_f64(y):
        return quiet_nan_f64()
    if x == 0.0:
        return 0.0 if y > 0.0 else infinity_f64()
    if x < 0.0:
        if floor(y) != y:
            return quiet_nan_f64()
        var mag = det_exp_f64(y * det_log_f64(-x))
        var half = y * 0.5
        return -mag if floor(half) != half else mag
    return det_exp_f64(y * det_log_f64(x))


# Clean Float64 overloads mirroring the Float32 `det_*` API
@always_inline
def det_sin(x: Float64) -> Float64:
    return det_sin_f64(x)


@always_inline
def det_cos(x: Float64) -> Float64:
    return det_cos_f64(x)


@always_inline
def det_atan(x: Float64) -> Float64:
    return det_atan_f64(x)


@always_inline
def det_atan2(y: Float64, x: Float64) -> Float64:
    return det_atan2_f64(y, x)


@always_inline
def det_asin(x: Float64) -> Float64:
    return det_asin_f64(x)


@always_inline
def det_acos(x: Float64) -> Float64:
    return det_acos_f64(x)


@always_inline
def det_exp(x: Float64) -> Float64:
    return det_exp_f64(x)


@always_inline
def det_log(x: Float64) -> Float64:
    return det_log_f64(x)


@always_inline
def det_pow(x: Float64, y: Float64) -> Float64:
    return det_pow_f64(x, y)


comptime DetVec3f64 = DVec3


# ---------------------------------------------------------------------------
# Parametric SIMD deterministic transcendentals (`Float32` & `Float64`, any width)
# ---------------------------------------------------------------------------

comptime _CODY_WAITE_LIMIT_F32: Float32 = 32768.0


@always_inline
def _sin_poly_f32_simd[width: Int](r: SIMD[DType.float32, width], z: SIMD[DType.float32, width]) -> SIMD[DType.float32, width]:
    comptime F = SIMD[DType.float32, width]
    return ((F(-1.9515295891e-4) * z + F(8.3321608736e-3)) * z + F(-1.6666654611e-1)) * z * r + r


@always_inline
def _cos_poly_f32_simd[width: Int](z: SIMD[DType.float32, width]) -> SIMD[DType.float32, width]:
    comptime F = SIMD[DType.float32, width]
    return ((F(2.443315711809948e-5) * z + F(-1.388731625493765e-3)) * z + F(4.166664568298827e-2)) * z * z - F(0.5) * z + F(1.0)


@always_inline
def _sin_poly_f64_simd[width: Int](x: SIMD[DType.float64, width], y: SIMD[DType.float64, width]) -> SIMD[DType.float64, width]:
    comptime F = SIMD[DType.float64, width]
    var z = x * x
    var v = z * x
    var poly = F(8.33333333332248946124e-03) + z * (
        F(-1.98412698298579493134e-04) + z * (
            F(2.75573137070700678489e-06) + z * (
                F(-2.50507602534068634195e-08) + z * F(1.58969099521155010221e-10)
            )
        )
    )
    return x - ((z * (F(0.5) * y - v * poly) - y) - v * F(-1.66666666666666324348e-01))


@always_inline
def _cos_poly_f64_simd[width: Int](x: SIMD[DType.float64, width], y: SIMD[DType.float64, width]) -> SIMD[DType.float64, width]:
    comptime F = SIMD[DType.float64, width]
    var z = x * x
    var r = z * (
        F(4.16666666666666019037e-02) + z * (
            F(-1.38888888888741095749e-03) + z * (
                F(2.48015872894767294178e-05) + z * (
                    F(-2.75573143513906633035e-07) + z * (
                        F(2.08757232129817482790e-09) + z * F(-1.13596475577881948265e-11)
                    )
                )
            )
        )
    )
    var hz = F(0.5) * z
    var w = F(1.0) - hz
    return w + (((F(1.0) - w) - hz) + (z * r - x * y))


@always_inline
def scale_by_pow2_simd[dtype: DType, width: Int](
    x: SIMD[dtype, width], n: SIMD[DType.int32, width]
) -> SIMD[dtype, width]:
    """Parametric `width`-lane `x * 2^n` with exact powers of two (`Float32` or `Float64`)."""
    comptime assert dtype == DType.float32 or dtype == DType.float64
    comptime if dtype == DType.float32:
        comptime F = SIMD[DType.float32, width]
        comptime I = SIMD[DType.int32, width]
        comptime U = SIMD[DType.uint32, width]
        comptime B = SIMD[DType.bool, width]
        var value = rebind[F](x)
        var e = n
        var done = B(fill=False)
        var pow2_hi = bitcast[DType.float32](U(UInt32(254) << 23))
        var pow2_lo = bitcast[DType.float32](U(UInt32(1) << 23))
        while True:
            var gt = (~done) & e.gt(I(127))
            if not gt.reduce_or():
                break
            value = gt.select(value * pow2_hi, value)
            e = gt.select(e - I(127), e)
            var is_fin = (bitcast[DType.uint32](value) & U(0x7F800000)).ne(U(0x7F800000))
            var early_hi = gt & e.gt(I(127)) & (~is_fin)
            done |= early_hi
            var cont_hi = gt & (~early_hi) & e.gt(I(127))
            if not cont_hi.reduce_or():
                break
        while True:
            var lt = (~done) & e.lt(I(-126))
            if not lt.reduce_or():
                break
            value = lt.select(value * pow2_lo, value)
            e = lt.select(e + I(126), e)
            var early_lo = lt & e.lt(I(-126)) & value.eq(F(0.0))
            done |= early_lo
            var cont_lo = lt & (~early_lo) & e.lt(I(-126))
            if not cont_lo.reduce_or():
                break
        var safe_e = done.select(I(0), e)
        var scale_bits = ((safe_e + I(127)).cast[DType.uint32]()) << U(23)
        var scaled = value * bitcast[DType.float32](scale_bits)
        return rebind[SIMD[dtype, width]](done.select(value, scaled))
    else:
        comptime F = SIMD[DType.float64, width]
        comptime I = SIMD[DType.int32, width]
        comptime U = SIMD[DType.uint64, width]
        comptime B = SIMD[DType.bool, width]
        var value = rebind[F](x)
        var e = n
        var done = B(fill=False)
        var pow2_hi = bitcast[DType.float64](U(UInt64(2046) << 52))
        var pow2_lo = bitcast[DType.float64](U(UInt64(1) << 52))
        while True:
            var gt = (~done) & e.gt(I(1023))
            if not gt.reduce_or():
                break
            value = gt.select(value * pow2_hi, value)
            e = gt.select(e - I(1023), e)
            var is_fin = (bitcast[DType.uint64](value) & U(0x7FF0000000000000)).ne(U(0x7FF0000000000000))
            var early_hi = gt & e.gt(I(1023)) & (~is_fin)
            done |= early_hi
            var cont_hi = gt & (~early_hi) & e.gt(I(1023))
            if not cont_hi.reduce_or():
                break
        while True:
            var lt = (~done) & e.lt(I(-1022))
            if not lt.reduce_or():
                break
            value = lt.select(value * pow2_lo, value)
            e = lt.select(e + I(1022), e)
            var early_lo = lt & e.lt(I(-1022)) & value.eq(F(0.0))
            done |= early_lo
            var cont_lo = lt & (~early_lo) & e.lt(I(-1022))
            if not cont_lo.reduce_or():
                break
        var safe_e = done.select(I(0), e)
        var scale_bits = ((safe_e + I(1023)).cast[DType.uint64]()) << U(52)
        var scaled = value * bitcast[DType.float64](scale_bits)
        return rebind[SIMD[dtype, width]](done.select(value, scaled))


def _payne_hanek_reduce_f32(x: Float32) -> Tuple[Float32, Int]:
    """Payne-Hanek reduction of a finite `Float32` with no `Float64` arithmetic.

    For GPUs without double precision (Apple). Returns `(r, q)` with `r` in `[-pi/4, pi/4]` and
    `x = (4k + q) * (pi/2) + r`, for `|x| >= 2^-8`. The 64-bit fraction is exact integer work, so
    only the last two roundings differ from the `Float64` path (`r` is within 2 ulp of it).
    """
    var bits = f32_bits(x)
    var m = UInt64((bits & UInt32(0x7FFFFF)) | UInt32(0x800000))
    # |x| * 2/pi = m * 0.L0 L1 L2 ... * 2^e. Start the window at the limb whose
    # weight is the last below 2^32; everything above it is a multiple of four.
    var e = Int((bits >> 23) & UInt32(0xFF)) - 150 + 32
    var first = (e >> 5) - 2
    var s = UInt64(e & 31)
    var limbs = materialize[_TWO_OVER_PI_LIMBS]()
    var w = SIMD[DType.uint64, 4](0)
    comptime for k in range(4):
        var hi = UInt64(limbs[first + k]) if first + k >= 0 else UInt64(0)
        var lo = UInt64(limbs[first + k + 1]) if first + k + 1 >= 0 else UInt64(0)
        w[k] = (((hi << 32) | lo) >> (UInt64(32) - s)) & UInt64(0xFFFFFFFF)
    var p1 = m * w[1]
    var p2 = m * w[2] + ((m * w[3]) >> 32)
    var frac = (p1 << 32) + p2
    var whole = m * w[0] + (p1 >> 32) + (UInt64(1) if frac < p2 else UInt64(0))
    var q = Int(whole & UInt64(3))
    var flip = (bits >> 31) != 0
    if frac >= (UInt64(1) << 63):
        q = (q + 1) & 3
        frac = ~frac + UInt64(1)
        flip = not flip
    if (bits >> 31) != 0:
        q = (-q) & 3
    var r = Float32(frac) * Float32(8.5153039502163867e-20)  # 2^-64 * pi/2
    return (-r if flip else r, q)


def _sin_large_f32(x: Float32) -> Float32:
    """`det_sin` past the Cody-Waite range, on GPUs without `Float64`."""
    var red = _payne_hanek_reduce_f32(x)
    var z = red[0] * red[0]
    var s = _sin_poly_f32_simd[1](red[0], z)
    var c = _cos_poly_f32_simd[1](z)
    var v = s if (red[1] & 1) == 0 else c
    return -v if red[1] >= 2 else v


def _cos_large_f32(x: Float32) -> Float32:
    """`det_cos` past the Cody-Waite range, on GPUs without `Float64`."""
    var red = _payne_hanek_reduce_f32(x)
    var z = red[0] * red[0]
    var s = _sin_poly_f32_simd[1](red[0], z)
    var c = _cos_poly_f32_simd[1](z)
    var v = c if (red[1] & 1) == 0 else s
    return -v if red[1] == 1 or red[1] == 2 else v


@always_inline
def det_sin_simd[dtype: DType, width: Int](x: SIMD[dtype, width]) -> SIMD[dtype, width]:
    """Unified parametric deterministic sine (`Float32` or `Float64`, any SIMD width)."""
    comptime assert dtype == DType.float32 or dtype == DType.float64
    comptime if dtype == DType.float32:
        comptime F = SIMD[DType.float32, width]
        comptime I = SIMD[DType.int32, width]
        var xv = rebind[F](x)
        var in_fast = abs(xv).le(F(_CODY_WAITE_LIMIT_F32))
        var xr = in_fast.select(xv, F(0.0))
        var j = floor(xr * F(TWO_OVER_PI) + F(0.5))
        var r = ((xr - j * F(PIO2_1)) - j * F(PIO2_2)) - j * F(PIO2_3)
        var z = r * r
        var s = _sin_poly_f32_simd[width](r, z)
        var c = _cos_poly_f32_simd[width](z)
        var q = j.cast[DType.int32]() & I(3)
        var poly = q.eq(0).select(s, q.eq(1).select(c, q.eq(2).select(-s, -c)))
        if in_fast.reduce_and():
            return rebind[SIMD[dtype, width]](poly)
        var out = poly
        comptime for lane in range(width):
            if not in_fast[lane]:
                var xl = xv[lane]
                comptime if is_apple_gpu():
                    out[lane] = quiet_nan() if not is_finite32(xl) else _sin_large_f32(xl)
                else:
                    out[lane] = quiet_nan() if not is_finite32(xl) else Float32(det_sin_simd[DType.float64, 1](Float64(xl)))
        return rebind[SIMD[dtype, width]](out)
    else:
        comptime F = SIMD[DType.float64, width]
        comptime U = SIMD[DType.uint64, width]
        comptime I = SIMD[DType.int32, width]
        var xv = rebind[F](x)
        var is_fin = (bitcast[DType.uint64](xv) & U(0x7FF0000000000000)).ne(U(0x7FF0000000000000))
        var is_zero = xv.eq(F(0.0))
        var small = is_fin & abs(xv).le(F(QUARTER_PI_F64))
        if small.reduce_and():
            var sp = _sin_poly_f64_simd[width](xv, F(0.0))
            return rebind[SIMD[dtype, width]](is_zero.select(xv, sp))
        var r_hi = F(0.0)
        var r_lo = F(0.0)
        var q = I(0)
        comptime for lane in range(width):
            if is_fin[lane]:
                if small[lane]:
                    r_hi[lane] = xv[lane]
                    r_lo[lane] = 0.0
                    q[lane] = 0
                else:
                    var red = _payne_hanek_reduce_f64(xv[lane])
                    r_hi[lane] = red[0]
                    r_lo[lane] = red[1]
                    q[lane] = Int32(red[2])
        var s = _sin_poly_f64_simd[width](r_hi, r_lo)
        var c = _cos_poly_f64_simd[width](r_hi, r_lo)
        var poly = q.eq(0).select(s, q.eq(1).select(c, q.eq(2).select(-s, -c)))
        var qn = bitcast[DType.float64](U(CANONICAL_QNAN_F64_BITS))
        var res = is_fin.select(is_zero.select(xv, poly), qn)
        return rebind[SIMD[dtype, width]](res)


@always_inline
def det_cos_simd[dtype: DType, width: Int](x: SIMD[dtype, width]) -> SIMD[dtype, width]:
    """Unified parametric deterministic cosine (`Float32` or `Float64`, any SIMD width)."""
    comptime assert dtype == DType.float32 or dtype == DType.float64
    comptime if dtype == DType.float32:
        comptime F = SIMD[DType.float32, width]
        comptime I = SIMD[DType.int32, width]
        var xv = rebind[F](x)
        var in_fast = abs(xv).le(F(_CODY_WAITE_LIMIT_F32))
        var xr = in_fast.select(xv, F(0.0))
        var j = floor(xr * F(TWO_OVER_PI) + F(0.5))
        var r = ((xr - j * F(PIO2_1)) - j * F(PIO2_2)) - j * F(PIO2_3)
        var z = r * r
        var s = _sin_poly_f32_simd[width](r, z)
        var c = _cos_poly_f32_simd[width](z)
        var q = j.cast[DType.int32]() & I(3)
        var poly = q.eq(0).select(c, q.eq(1).select(-s, q.eq(2).select(-c, s)))
        if in_fast.reduce_and():
            return rebind[SIMD[dtype, width]](poly)
        var out = poly
        comptime for lane in range(width):
            if not in_fast[lane]:
                var xl = xv[lane]
                comptime if is_apple_gpu():
                    out[lane] = quiet_nan() if not is_finite32(xl) else _cos_large_f32(xl)
                else:
                    out[lane] = quiet_nan() if not is_finite32(xl) else Float32(det_cos_simd[DType.float64, 1](Float64(xl)))
        return rebind[SIMD[dtype, width]](out)
    else:
        comptime F = SIMD[DType.float64, width]
        comptime U = SIMD[DType.uint64, width]
        comptime I = SIMD[DType.int32, width]
        var xv = rebind[F](x)
        var is_fin = (bitcast[DType.uint64](xv) & U(0x7FF0000000000000)).ne(U(0x7FF0000000000000))
        var is_zero = xv.eq(F(0.0))
        var small = is_fin & abs(xv).le(F(QUARTER_PI_F64))
        if small.reduce_and():
            var cp = _cos_poly_f64_simd[width](xv, F(0.0))
            return rebind[SIMD[dtype, width]](is_zero.select(F(1.0), cp))
        var r_hi = F(0.0)
        var r_lo = F(0.0)
        var q = I(0)
        comptime for lane in range(width):
            if is_fin[lane]:
                if small[lane]:
                    r_hi[lane] = xv[lane]
                    r_lo[lane] = 0.0
                    q[lane] = 0
                else:
                    var red = _payne_hanek_reduce_f64(xv[lane])
                    r_hi[lane] = red[0]
                    r_lo[lane] = red[1]
                    q[lane] = Int32(red[2])
        var s = _sin_poly_f64_simd[width](r_hi, r_lo)
        var c = _cos_poly_f64_simd[width](r_hi, r_lo)
        var poly = q.eq(0).select(c, q.eq(1).select(-s, q.eq(2).select(-c, s)))
        var qn = bitcast[DType.float64](U(CANONICAL_QNAN_F64_BITS))
        var res = is_fin.select(is_zero.select(F(1.0), poly), qn)
        return rebind[SIMD[dtype, width]](res)


@always_inline
def det_exp_simd[dtype: DType, width: Int](x: SIMD[dtype, width]) -> SIMD[dtype, width]:
    """Unified parametric deterministic exponential (`Float32` or `Float64`, any SIMD width)."""
    comptime assert dtype == DType.float32 or dtype == DType.float64
    comptime if dtype == DType.float32:
        comptime F = SIMD[DType.float32, width]
        comptime U = SIMD[DType.uint32, width]
        var xv = rebind[F](x)
        var is_nan_v = (bitcast[DType.uint32](xv) & U(0x7FFFFFFF)).gt(U(0x7F800000))
        var ov = xv.gt(F(88.72283905206835))
        var un = xv.lt(F(-103.97207708))
        var in_rng = (~is_nan_v) & (~ov) & (~un)
        var xr = in_rng.select(xv, F(0.0))
        var n = floor(F(LOG2E) * xr + F(0.5))
        var r = (xr - n * F(LN2_HI)) - n * F(LN2_LO)
        var z = r * r
        var p = (((((F(1.9875691500e-4) * r + F(1.3981999507e-3)) * r + F(8.3334519073e-3)) * r + F(4.1665795894e-2)) * r + F(1.6666665459e-1)) * r + F(5.0000001201e-1)) * z + r + F(1.0)
        var res = scale_by_pow2_simd[DType.float32, width](p, n.cast[DType.int32]())
        var inf_v = bitcast[DType.float32](U(0x7F800000))
        var qn = bitcast[DType.float32](U(CANONICAL_QNAN_F32_BITS))
        var non_nan = ov.select(inf_v, un.select(F(0.0), res))
        return rebind[SIMD[dtype, width]](is_nan_v.select(qn, non_nan))
    else:
        comptime F = SIMD[DType.float64, width]
        comptime U = SIMD[DType.uint64, width]
        var xv = rebind[F](x)
        var is_nan_v = (bitcast[DType.uint64](xv) & U(0x7FFFFFFFFFFFFFFF)).gt(U(0x7FF0000000000000))
        var ov = xv.gt(F(709.782712893384))
        var un = xv.lt(F(-745.1332191019412))
        var in_rng = (~is_nan_v) & (~ov) & (~un)
        var xr = in_rng.select(xv, F(0.0))
        var n = floor(F(LOG2E_F64) * xr + F(0.5))
        var r = (xr - n * F(LN2_F64_HI)) - n * F(LN2_F64_LO)
        var p = (
            F(1.0)
            + r
            * (
                F(1.0)
                + r
                * (
                    F(5.00000000000000000000e-01)
                    + r
                    * (
                        F(1.66666666666666657415e-01)
                        + r
                        * (
                            F(4.16666666666666643537e-02)
                            + r
                            * (
                                F(8.33333333333333321769e-03)
                                + r
                                * (
                                    F(1.38888888888888894190e-03)
                                    + r
                                    * (
                                        F(1.98412698412698412527e-04)
                                        + r
                                        * (
                                            F(2.48015873015873015659e-05)
                                            + r
                                            * (
                                                F(2.75573192239858925107e-06)
                                                + r
                                                * (
                                                    F(2.75573192239858882745e-07)
                                                    + r * F(2.50521083854417202299e-08)
                                                )
                                            )
                                        )
                                    )
                                )
                            )
                        )
                    )
                )
            )
        )
        var res = scale_by_pow2_simd[DType.float64, width](p, n.cast[DType.int32]())
        var inf_v = bitcast[DType.float64](U(0x7FF0000000000000))
        var qn = bitcast[DType.float64](U(CANONICAL_QNAN_F64_BITS))
        var non_nan = ov.select(inf_v, un.select(F(0.0), res))
        return rebind[SIMD[dtype, width]](is_nan_v.select(qn, non_nan))


@always_inline
def det_log_simd[dtype: DType, width: Int](x: SIMD[dtype, width]) -> SIMD[dtype, width]:
    """Unified parametric deterministic natural logarithm (`Float32` or `Float64`, any SIMD width)."""
    comptime assert dtype == DType.float32 or dtype == DType.float64
    comptime if dtype == DType.float32:
        comptime F = SIMD[DType.float32, width]
        comptime I = SIMD[DType.int32, width]
        comptime U = SIMD[DType.uint32, width]
        var xv = rebind[F](x)
        var is_nan_v = (bitcast[DType.uint32](xv) & U(0x7FFFFFFF)).gt(U(0x7F800000))
        var is_fin = (bitcast[DType.uint32](xv) & U(0x7F800000)).ne(U(0x7F800000))
        var bad = is_nan_v | xv.lt(F(0.0))
        var is_zero = xv.eq(F(0.0))
        var is_pinf = (~bad) & (~is_zero) & (~is_fin)
        var valid = (~bad) & (~is_zero) & (~is_pinf)
        var xs = valid.select(xv, F(1.0))
        var bits = bitcast[DType.uint32](xs)
        var is_sub = (bits & U(0x7F800000)).eq(U(0))
        bits = is_sub.select(bitcast[DType.uint32](xs * bitcast[DType.float32](U(UInt32(152) << 23))), bits)
        var e = is_sub.select(I(-25), I(0)) + ((bits >> U(23)) & U(0xFF)).cast[DType.int32]() - I(126)
        var m = bitcast[DType.float32]((bits & U(0x007FFFFF)) | U(0x3F000000))
        var lt_sh = m.lt(F(SQRT_HALF))
        e = lt_sh.select(e - I(1), e)
        m = lt_sh.select(m + m - F(1.0), m - F(1.0))
        var z = m * m
        var y = ((((((((F(7.0376836292e-2) * m - F(1.1514610310e-1)) * m + F(1.1676998740e-1)) * m - F(1.2420140846e-1)) * m + F(1.4249322787e-1)) * m - F(1.6668057665e-1)) * m + F(2.0000714765e-1)) * m - F(2.4999993993e-1)) * m + F(3.3333331174e-1)) * m * z
        var fe = e.cast[DType.float32]()
        y = y + fe * F(LN2_LO)
        y = y - F(0.5) * z
        var res = (m + y) + fe * F(LN2_HI)
        var qn = bitcast[DType.float32](U(CANONICAL_QNAN_F32_BITS))
        var neg_inf = -bitcast[DType.float32](U(0x7F800000))
        return rebind[SIMD[dtype, width]](bad.select(qn, is_zero.select(neg_inf, is_pinf.select(xv, res))))
    else:
        comptime F = SIMD[DType.float64, width]
        comptime I = SIMD[DType.int32, width]
        comptime U = SIMD[DType.uint64, width]
        var xv = rebind[F](x)
        var is_nan_v = (bitcast[DType.uint64](xv) & U(0x7FFFFFFFFFFFFFFF)).gt(U(0x7FF0000000000000))
        var is_fin = (bitcast[DType.uint64](xv) & U(0x7FF0000000000000)).ne(U(0x7FF0000000000000))
        var bad = is_nan_v | xv.lt(F(0.0))
        var is_zero = xv.eq(F(0.0))
        var is_pinf = (~bad) & (~is_zero) & (~is_fin)
        var valid = (~bad) & (~is_zero) & (~is_pinf)
        var xs = valid.select(xv, F(1.0))
        var bits = bitcast[DType.uint64](xs)
        var is_sub = (bits & U(0x7FF0000000000000)).eq(U(0))
        bits = is_sub.select(bitcast[DType.uint64](xs * bitcast[DType.float64](U(UInt64(1023 + 54) << 52))), bits)
        var e = is_sub.select(I(-54), I(0)) + ((bits >> U(52)) & U(0x7FF)).cast[DType.int32]() - I(1022)
        var m = bitcast[DType.float64]((bits & U(0x000FFFFFFFFFFFFF)) | U(0x3FE0000000000000))
        var lt_sh = m.lt(F(SQRT_HALF_F64))
        e = lt_sh.select(e - I(1), e)
        m = lt_sh.select(m + m, m)
        var f = m - F(1.0)
        var s = f / (F(2.0) + f)
        var z = s * s
        var w = z * z
        var t1 = w * (
            F(3.999999999940941908e-01)
            + w * (F(2.222219843214978396e-01) + w * F(1.531383769920937332e-01))
        )
        var t2 = z * (
            F(6.666666666666735130e-01)
            + w * (
                F(2.857142874366239149e-01)
                + w * (F(1.818357216161805012e-01) + w * F(1.479819860511658591e-01))
            )
        )
        var r = t1 + t2
        var hfsq = F(0.5) * f * f
        var fe = e.cast[DType.float64]()
        var res = fe * F(LN2_F64_HI) + ((s * (hfsq + r) + fe * F(LN2_F64_LO)) - hfsq + f)
        var qn = bitcast[DType.float64](U(CANONICAL_QNAN_F64_BITS))
        var neg_inf = -bitcast[DType.float64](U(0x7FF0000000000000))
        return rebind[SIMD[dtype, width]](bad.select(qn, is_zero.select(neg_inf, is_pinf.select(xv, res))))


# ---------------------------------------------------------------------------
# Scalar Float32 thin forwards
# ---------------------------------------------------------------------------

@always_inline
def det_sin(x: Float32) -> Float32:
    return det_sin_simd[DType.float32, 1](x)


@always_inline
def det_cos(x: Float32) -> Float32:
    return det_cos_simd[DType.float32, 1](x)


# ---------------------------------------------------------------------------
# Inverse trigonometry
# ---------------------------------------------------------------------------

def det_atan(x: Float32) -> Float32:
    if is_nan(x):
        return quiet_nan()
    var negative = x < 0
    var a = abs(x)
    var base = Float32(0)
    if a > Float32(2.414213562373095):
        base = HALF_PI
        a = Float32(-1.0) / a
    elif a > Float32(0.4142135623730950):
        base = QUARTER_PI
        a = (a - Float32(1.0)) / (a + Float32(1.0))
    var z = a * a
    var result = base + ((((Float32(8.05374449538e-2) * z - Float32(1.38776856032e-1)) * z + Float32(1.99777106478e-1)) * z - Float32(3.33329491539e-1)) * z * a + a)
    return -result if negative else result


def det_atan2(y: Float32, x: Float32) -> Float32:
    """The angle of (x, y), in [-pi, pi], as std atan2 for every finite input
    (signed zeros: atan2(+0, -x) is pi, atan2(-0, -x) is -pi)."""
    if is_nan(x) or is_nan(y):
        return quiet_nan()
    var y_negative = (f32_bits(y) >> 31) != 0
    if x == 0:
        if y == 0:
            var x_negative = (f32_bits(x) >> 31) != 0
            if x_negative:
                return -PI if y_negative else PI
            return Float32(-0.0) if y_negative else Float32(0.0)
        return -HALF_PI if y < 0 else HALF_PI
    if y == 0:
        if x > 0:
            return y
        return -PI if y_negative else PI
    var angle = det_atan(y / x)
    if x < 0:
        angle = angle - PI if y < 0 else angle + PI
    return angle


def _asin_core(s: Float32, z: Float32) -> Float32:
    return ((((Float32(4.2163199048e-2) * z + Float32(2.4181311049e-2)) * z + Float32(4.5470025998e-2)) * z + Float32(7.4953002686e-2)) * z + Float32(1.6666752422e-1)) * z * s + s


def det_asin(x: Float32) -> Float32:
    var a = abs(x)
    if not (a <= Float32(1.0)):
        return quiet_nan()
    var result: Float32
    if a > Float32(0.5):
        var z = Float32(0.5) * (Float32(1.0) - a)
        var s = sqrt(z)
        var p = _asin_core(s, z)
        result = HALF_PI - (p + p)
    else:
        result = _asin_core(a, a * a)
    return -result if x < 0 else result


def det_acos(x: Float32) -> Float32:
    if not (abs(x) <= Float32(1.0)):
        return quiet_nan()
    if x < Float32(-0.5):
        return PI - Float32(2.0) * det_asin(sqrt(Float32(0.5) * (Float32(1.0) + x)))
    if x > Float32(0.5):
        return Float32(2.0) * det_asin(sqrt(Float32(0.5) * (Float32(1.0) - x)))
    return HALF_PI - det_asin(x)


# ---------------------------------------------------------------------------
# exp, log, pow
# ---------------------------------------------------------------------------

@always_inline
def det_exp(x: Float32) -> Float32:
    return det_exp_simd[DType.float32, 1](x)


@always_inline
def det_log(x: Float32) -> Float32:
    """Natural logarithm: -inf at 0, NaN below."""
    return det_log_simd[DType.float32, 1](x)


def det_pow(x: Float32, y: Float32) -> Float32:
    """`x`^y as exp(y log |x|), with C's rules for zeros, ones and negative bases
    (an integer power keeps the sign; a fractional power of a negative is NaN)."""
    if y == 0 or x == 1:
        return Float32(1)
    if is_nan(x) or is_nan(y):
        return quiet_nan()
    if x == 0:
        return Float32(0) if y > 0 else infinity()
    if x < 0:
        if floor(y) != y:
            return quiet_nan()
        var magnitude = det_exp(y * det_log(-x))
        var half = y * Float32(0.5)
        return -magnitude if floor(half) != half else magnitude
    return det_exp(y * det_log(x))


# ---------------------------------------------------------------------------
# 8-lane SIMD deterministic math (bit-exact with scalar Float32)
# ---------------------------------------------------------------------------

comptime _F8 = SIMD[DType.float32, 8]
comptime _I8 = SIMD[DType.int32, 8]
comptime _U8 = SIMD[DType.uint32, 8]
comptime _B8 = SIMD[DType.bool, 8]


@always_inline
def _f8_bits(x: _F8) -> _U8:
    return bitcast[DType.uint32](x)


@always_inline
def _f8_from_bits(bits: _U8) -> _F8:
    return bitcast[DType.float32](bits)


@always_inline
def _is_nan8(x: _F8) -> _B8:
    return (_f8_bits(x) & _U8(0x7FFFFFFF)).gt(_U8(0x7F800000))


@always_inline
def _is_finite8(x: _F8) -> _B8:
    return (_f8_bits(x) & _U8(0x7F800000)).ne(_U8(0x7F800000))


@always_inline
def _qnan8() -> _F8:
    return _f8_from_bits(_U8(0x7FC00000))


@always_inline
def _inf8() -> _F8:
    return _f8_from_bits(_U8(0x7F800000))


@always_inline
def _neg_zero8() -> _F8:
    return _f8_from_bits(_U8(0x80000000))


@always_inline
def scale_by_pow2(x: SIMD[DType.float32, 8], n: SIMD[DType.int32, 8]) -> SIMD[DType.float32, 8]:
    """8-lane `x * 2^n` forwarding to parametric `scale_by_pow2_simd`."""
    return scale_by_pow2_simd[DType.float32, 8](x, n)


@always_inline
def canonicalize_f32x8(x: _F8) -> _F8:
    """Canonicalizes any NaN lane in an 8-lane Float32 vector to `0x7FC00000`."""
    return _is_nan8(x).select(_qnan8(), x)


@always_inline
def det_sin(x: SIMD[DType.float32, 8]) -> SIMD[DType.float32, 8]:
    return det_sin_simd[DType.float32, 8](x)


@always_inline
def det_cos(x: SIMD[DType.float32, 8]) -> SIMD[DType.float32, 8]:
    return det_cos_simd[DType.float32, 8](x)


@always_inline
def det_atan(x: SIMD[DType.float32, 8]) -> SIMD[DType.float32, 8]:
    var a = abs(x)
    var gt_hi = a.gt(_F8(2.414213562373095))
    var gt_mid = (~gt_hi) & a.gt(_F8(0.4142135623730950))
    var base = gt_hi.select(_F8(HALF_PI), gt_mid.select(_F8(QUARTER_PI), _F8(0.0)))
    var ar = gt_hi.select(_F8(-1.0) / a, gt_mid.select((a - _F8(1.0)) / (a + _F8(1.0)), a))
    var z = ar * ar
    var res = base + ((((_F8(8.05374449538e-2) * z - _F8(1.38776856032e-1)) * z + _F8(1.99777106478e-1)) * z - _F8(3.33329491539e-1)) * z * ar + ar)
    var signed = x.lt(_F8(0.0)).select(-res, res)
    return _is_nan8(x).select(_qnan8(), signed)


@always_inline
def det_atan2(y: SIMD[DType.float32, 8], x: SIMD[DType.float32, 8]) -> SIMD[DType.float32, 8]:
    var x_zero = x.eq(_F8(0.0))
    var y_zero = y.eq(_F8(0.0))
    var y_neg = (_f8_bits(y) >> _U8(31)).ne(_U8(0))
    var x_neg = (_f8_bits(x) >> _U8(31)).ne(_U8(0))
    var x_safe = x_zero.select(_F8(1.0), x)
    var angle = det_atan(y / x_safe)
    angle = x.lt(_F8(0.0)).select(y.lt(_F8(0.0)).select(angle - _F8(PI), angle + _F8(PI)), angle)
    var y_zero_res = x.gt(_F8(0.0)).select(y, y_neg.select(_F8(-PI), _F8(PI)))
    var res = y_zero.select(y_zero_res, angle)
    var x0_y0 = x_neg.select(y_neg.select(_F8(-PI), _F8(PI)), y_neg.select(_neg_zero8(), _F8(0.0)))
    var x0_res = y_zero.select(x0_y0, y.lt(_F8(0.0)).select(_F8(-HALF_PI), _F8(HALF_PI)))
    res = x_zero.select(x0_res, res)
    return (_is_nan8(x) | _is_nan8(y)).select(_qnan8(), res)


@always_inline
def _asin_core8(s: _F8, z: _F8) -> _F8:
    return ((((_F8(4.2163199048e-2) * z + _F8(2.4181311049e-2)) * z + _F8(4.5470025998e-2)) * z + _F8(7.4953002686e-2)) * z + _F8(1.6666752422e-1)) * z * s + s


@always_inline
def det_asin(x: SIMD[DType.float32, 8]) -> SIMD[DType.float32, 8]:
    var a = abs(x)
    var in_dom = a.le(_F8(1.0))
    var asafe = in_dom.select(a, _F8(0.0))
    var gt_half = asafe.gt(_F8(0.5))
    var z_hi = _F8(0.5) * (_F8(1.0) - asafe)
    var s_hi = sqrt(z_hi)
    var p = _asin_core8(gt_half.select(s_hi, asafe), gt_half.select(z_hi, asafe * asafe))
    var res = gt_half.select(_F8(HALF_PI) - (p + p), p)
    var signed = x.lt(_F8(0.0)).select(-res, res)
    return in_dom.select(signed, _qnan8())


@always_inline
def det_acos(x: SIMD[DType.float32, 8]) -> SIMD[DType.float32, 8]:
    var in_dom = abs(x).le(_F8(1.0))
    var xs = in_dom.select(x, _F8(0.0))
    var lt_nh = xs.lt(_F8(-0.5))
    var gt_ph = xs.gt(_F8(0.5))
    var arg = lt_nh.select(sqrt(_F8(0.5) * (_F8(1.0) + xs)), gt_ph.select(sqrt(_F8(0.5) * (_F8(1.0) - xs)), xs))
    var s = det_asin(arg)
    var res = lt_nh.select(_F8(PI) - _F8(2.0) * s, gt_ph.select(_F8(2.0) * s, _F8(HALF_PI) - s))
    return in_dom.select(res, _qnan8())


@always_inline
def det_exp(x: SIMD[DType.float32, 8]) -> SIMD[DType.float32, 8]:
    return det_exp_simd[DType.float32, 8](x)


@always_inline
def det_log(x: SIMD[DType.float32, 8]) -> SIMD[DType.float32, 8]:
    return det_log_simd[DType.float32, 8](x)


@always_inline
def det_pow(x: SIMD[DType.float32, 8], y: SIMD[DType.float32, 8]) -> SIMD[DType.float32, 8]:
    var is_one = y.eq(_F8(0.0)) | x.eq(_F8(1.0))
    var is_nan_xy = _is_nan8(x) | _is_nan8(y)
    var x_zero = x.eq(_F8(0.0))
    var x_neg = x.lt(_F8(0.0))
    var mag = det_exp(y * det_log(abs(x)))
    var neg_bad = floor(y).ne(y)
    var half = y * _F8(0.5)
    var neg_odd = floor(half).ne(half)
    var neg_res = neg_bad.select(_qnan8(), neg_odd.select(-mag, mag))
    var res = x_neg.select(neg_res, mag)
    res = x_zero.select(y.gt(_F8(0.0)).select(_F8(0.0), _inf8()), res)
    res = is_nan_xy.select(_qnan8(), res)
    return is_one.select(_F8(1.0), res)


# ---------------------------------------------------------------------------
# The floating-point mode of the thread
# ---------------------------------------------------------------------------
comptime FPCR_CONTROL_MASK: UInt64 = 0x07FF9F00
comptime FPCR_DN_BIT: UInt64 = UInt64(1) << 25  # Canonical Quiet-NaN (Default NaN) on ARM64


def read_mxcsr() -> UInt32:
    comptime if CompilationTarget.is_x86():
        var value = UInt32(0)
        llvm_intrinsic["llvm.x86.sse.stmxcsr", NoneType](Pointer(to=value))
        return value
    elif CompilationTarget.has_neon():
        var fpcr = inlined_assembly["mrs $0, fpcr", UInt64, constraints="=r"]()
        var mxcsr = MXCSR_SIM
        if (fpcr & (UInt64(1) << 24)) != 0:
            mxcsr |= UInt32(1 << 15)  # FZ -> FTZ
        if (fpcr & (UInt64(1) << 19)) != 0 or (fpcr & FPCR_DN_BIT) == 0:
            mxcsr |= UInt32(1 << 6)  # FZ16 or missing DN -> DAZ flag
        var rmode = UInt32((fpcr >> 22) & 3)
        mxcsr |= rmode << 13
        return mxcsr
    else:
        # Clean scalar fallback for WASM / RISC-V targets without x86 MXCSR or ARM64 FPCR.
        return MXCSR_SIM


def write_mxcsr(value: UInt32):
    comptime if CompilationTarget.is_x86():
        var copy = value
        llvm_intrinsic["llvm.x86.sse.ldmxcsr", NoneType](Pointer(to=copy))
    elif CompilationTarget.has_neon():
        var fpcr = inlined_assembly["mrs $0, fpcr", UInt64, constraints="=r"]()
        fpcr = (fpcr & ~FPCR_CONTROL_MASK) | FPCR_DN_BIT
        if (value & UInt32(1 << 15)) != 0:
            fpcr |= UInt64(1) << 24
        if (value & UInt32(1 << 6)) != 0:
            fpcr |= UInt64(1) << 19
        var rmode = UInt64((value >> 13) & 3)
        fpcr |= rmode << 22
        inlined_assembly["msr fpcr, $0", NoneType, constraints="r"](fpcr)
    else:
        _ = value


def set_sim_float_mode():
    """Round to nearest, FTZ and DAZ off, canonical Quiet-NaN on ARM64, exceptions masked."""
    comptime if CompilationTarget.is_x86():
        write_mxcsr(MXCSR_SIM)
    elif CompilationTarget.has_neon():
        var fpcr = inlined_assembly["mrs $0, fpcr", UInt64, constraints="=r"]()
        inlined_assembly["msr fpcr, $0", NoneType, constraints="r"]((fpcr & ~FPCR_CONTROL_MASK) | FPCR_DN_BIT)
    else:
        pass


def sim_float_mode_ok() -> Bool:
    comptime if CompilationTarget.is_x86():
        return (read_mxcsr() & MXCSR_CONTROL_MASK) == MXCSR_SIM
    elif CompilationTarget.has_neon():
        var fpcr = inlined_assembly["mrs $0, fpcr", UInt64, constraints="=r"]()
        return (fpcr & FPCR_CONTROL_MASK) == FPCR_DN_BIT
    else:
        return True
