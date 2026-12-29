"""Exact Adaptive-Precision Geometric Predicates & Simulation of Simplicity (`flint.procedural.brep_predicates`).

100% Pure Mojo 1.3 clean-room computational geometry kernel (`--fp-mode contract=off` compliant):
  - Shewchuk (1997) error-free transformations (`fast_two_sum`, `two_sum`, `two_diff`,
    Dekker `split_f64`, and Dekker `two_prod` with zero FMA dependence).
  - Stack-allocated `Expansion[N]` (`Array[Float64, N]`) exact arithmetic:
    `grow_expansion`, `expansion_sum`, `scale_expansion`, `expansion_negate`, `expansion_sign`.
  - Filtered exact predicates with fast Stage-A IEEE-754 error-bound filters falling back to
    exact Shewchuk expansions:
      - `orient2d_exact(ax, ay, bx, by, cx, cy) -> Float64`
      - `orient3d_exact(ax, ay, az, bx, by, bz, cx, cy, cz, dx, dy, dz) -> Float64`
      - `incircle2d_exact(ax, ay, bx, by, cx, cy, dx, dy) -> Float64`
  - Edelsbrunner & Mücke (1990) Simulation of Simplicity (SoS) symbolic perturbation:
      - `orient3d_sos(a, id_a, b, id_b, c, id_c, d, id_d) -> Int` (strict `+1` / `-1`, never `0`,
        globally consistent & strictly antisymmetric via immutable `UInt64` vertex IDs).
      - `ray_tri_intersect_sos(ro, a, id_a, b, id_b, c, id_c) -> Bool` (watertight exact `+X`
        ray-triangle parity with zero edge/vertex double hits).
"""
from std.math import abs

from flint.procedural.brep import Vec3d

# IEEE-754 binary64 constants (53-bit significand, unit roundoff = 2^-53)
comptime _EPSILON: Float64 = 1.1102230246251565e-16
comptime _SPLITTER: Float64 = 134217729.0  # 2^27 + 1

# Shewchuk Stage-A conservative error bounds
comptime _CCWERRBOUND_A: Float64 = (3.0 + 16.0 * _EPSILON) * _EPSILON
comptime _O3DERRBOUND_A: Float64 = (7.0 + 56.0 * _EPSILON) * _EPSILON
comptime _ICCERRBOUND_A: Float64 = (10.0 + 96.0 * _EPSILON) * _EPSILON


# ---------------------------------------------------------------------------
# Shewchuk Error-Free Transformations (EFT) — exact with --fp-mode contract=off
# ---------------------------------------------------------------------------

def fast_two_sum(a: Float64, b: Float64) -> Tuple[Float64, Float64]:
    """Error-free sum `(hi, lo)` such that `hi + lo == a + b` exactly, requiring `|a| >= |b|`."""
    var x = a + b
    var bvirt = x - a
    var y = b - bvirt
    return (x, y)


def two_sum(a: Float64, b: Float64) -> Tuple[Float64, Float64]:
    """Knuth/Shewchuk error-free sum `(hi, lo)` such that `hi + lo == a + b` exactly."""
    var x = a + b
    var bvirt = x - a
    var avirt = x - bvirt
    var bround = b - bvirt
    var around = a - avirt
    var y = around + bround
    return (x, y)


def two_diff(a: Float64, b: Float64) -> Tuple[Float64, Float64]:
    """Shewchuk error-free difference `(hi, lo)` such that `hi + lo == a - b` exactly."""
    var x = a - b
    var bvirt = a - x
    var avirt = x + bvirt
    var bround = bvirt - b
    var around = a - avirt
    var y = around + bround
    return (x, y)


def split_f64(a: Float64) -> Tuple[Float64, Float64]:
    """Dekker split of a 53-bit Float64 into `(hi, lo)` with at most 26 significant bits each."""
    var c = _SPLITTER * a
    var abig = c - a
    var ahi = c - abig
    var alo = a - ahi
    return (ahi, alo)


def two_prod_presplit(
    a: Float64, b: Float64, bhi: Float64, blo: Float64
) -> Tuple[Float64, Float64]:
    """Error-free product `(hi, lo)` of `a * b` using pre-split `b = bhi + blo` (no FMA)."""
    var x = a * b
    var sa = split_f64(a)
    var err1 = x - (sa[0] * bhi)
    var err2 = err1 - (sa[1] * bhi)
    var err3 = err2 - (sa[0] * blo)
    var y = (sa[1] * blo) - err3
    return (x, y)


def two_prod(a: Float64, b: Float64) -> Tuple[Float64, Float64]:
    """Dekker error-free product `(hi, lo)` such that `hi + lo == a * b` exactly (no FMA)."""
    var sb = split_f64(b)
    return two_prod_presplit(a, b, sb[0], sb[1])


def _two_one_diff(
    a1: Float64, a0: Float64, b: Float64
) -> Tuple[Float64, Float64, Float64]:
    """Exact difference `(a1 + a0) - b` returned as `(x2, x1, x0)` (MSB to LSB)."""
    var d0 = two_diff(a0, b)
    var d1 = two_sum(a1, d0[0])
    return (d1[0], d1[1], d0[1])


def _two_two_diff_exp(
    a1: Float64, a0: Float64, b1: Float64, b0: Float64
) -> Expansion[4]:
    """Exact difference `(a1 + a0) - (b1 + b0)` as a zero-eliminated `Expansion[4]`."""
    var r0 = _two_one_diff(a1, a0, b0)
    var r1 = _two_one_diff(r0[0], r0[1], b1)
    var res = Expansion[4]()
    if r0[2] != 0.0:
        res.push(r0[2])
    if r1[2] != 0.0:
        res.push(r1[2])
    if r1[1] != 0.0:
        res.push(r1[1])
    if r1[0] != 0.0 or res.length == 0:
        res.push(r1[0])
    return res^


# ---------------------------------------------------------------------------
# Stack-allocated Shewchuk Expansion[N]
# ---------------------------------------------------------------------------

struct Expansion[N: Int](Copyable, Movable):
    """Stack-allocated nonoverlapping Float64 expansion in increasing magnitude order."""
    var data: Array[Float64, Self.N]
    var length: Int

    def __init__(out self):
        self.data = Array[Float64, Self.N](fill=0.0)
        self.length = 0

    def __init__(out self, value: Float64):
        self.data = Array[Float64, Self.N](fill=0.0)
        self.data[0] = value
        self.length = 1

    def __init__(out self, *, copy: Self):
        self.data = copy.data.copy()
        self.length = copy.length

    def push(mut self, value: Float64):
        if self.length < Self.N:
            self.data[self.length] = value
            self.length += 1

    def most_significant(self) -> Float64:
        """Returns the highest-magnitude nonzero component (exact sign guarantee)."""
        var i = self.length - 1
        while i >= 0:
            var v = self.data[i]
            if v != 0.0:
                return v
            i -= 1
        return 0.0

    def estimate(self) -> Float64:
        """Approximate Float64 sum of the expansion components."""
        var s: Float64 = 0.0
        for i in range(self.length):
            s += self.data[i]
        return s


def expansion_sign[N: Int](e: Expansion[N]) -> Int:
    """Returns exact sign (`+1`, `-1`, or `0`) of a nonoverlapping expansion."""
    var ms = e.most_significant()
    if ms > 0.0:
        return 1
    if ms < 0.0:
        return -1
    return 0


def expansion_negate[N: Int](e: Expansion[N]) -> Expansion[N]:
    """Exact negation of an expansion."""
    var res = Expansion[N]()
    for i in range(e.length):
        res.data[i] = -e.data[i]
    res.length = e.length
    return res^


def grow_expansion[N: Int, NO: Int](e: Expansion[N], b: Float64) -> Expansion[NO]:
    """Shewchuk `Grow-Expansion-ZeroElim`: exact sum of expansion `e` and scalar `b`."""
    var res = Expansion[NO]()
    var q = b
    for i in range(e.length):
        var s = two_sum(q, e.data[i])
        q = s[0]
        if s[1] != 0.0:
            res.push(s[1])
    if q != 0.0 or res.length == 0:
        res.push(q)
    return res^


def expansion_sum[
    N1: Int, N2: Int, NO: Int
](e: Expansion[N1], f: Expansion[N2]) -> Expansion[NO]:
    """Shewchuk `Fast-Expansion-Sum-ZeroElim`: linear-time exact sum of two expansions."""
    var res = Expansion[NO]()
    var elen = e.length
    var flen = f.length
    if elen == 0 and flen == 0:
        res.push(0.0)
        return res^
    if elen == 0:
        for i in range(flen):
            if f.data[i] != 0.0:
                res.push(f.data[i])
        if res.length == 0:
            res.push(0.0)
        return res^
    if flen == 0:
        for i in range(elen):
            if e.data[i] != 0.0:
                res.push(e.data[i])
        if res.length == 0:
            res.push(0.0)
        return res^

    var ei = 0
    var fi = 0
    var enow = e.data[0]
    var fnow = f.data[0]
    var q: Float64
    if abs(fnow) < abs(enow):
        q = fnow
        fi += 1
        if fi < flen:
            fnow = f.data[fi]
    else:
        q = enow
        ei += 1
        if ei < elen:
            enow = e.data[ei]

    while ei < elen and fi < flen:
        var next_val: Float64
        if abs(fnow) < abs(enow):
            next_val = fnow
            fi += 1
            if fi < flen:
                fnow = f.data[fi]
        else:
            next_val = enow
            ei += 1
            if ei < elen:
                enow = e.data[ei]
        var s = two_sum(q, next_val)
        q = s[0]
        if s[1] != 0.0:
            res.push(s[1])

    while ei < elen:
        var s = two_sum(q, enow)
        q = s[0]
        if s[1] != 0.0:
            res.push(s[1])
        ei += 1
        if ei < elen:
            enow = e.data[ei]

    while fi < flen:
        var s = two_sum(q, fnow)
        q = s[0]
        if s[1] != 0.0:
            res.push(s[1])
        fi += 1
        if fi < flen:
            fnow = f.data[fi]

    if q != 0.0 or res.length == 0:
        res.push(q)
    return res^


def scale_expansion[N: Int, NO: Int](e: Expansion[N], b: Float64) -> Expansion[NO]:
    """Shewchuk `Scale-Expansion-ZeroElim`: exact product of expansion `e` and scalar `b`."""
    var res = Expansion[NO]()
    if e.length == 0 or b == 0.0:
        res.push(0.0)
        return res^

    var sb = split_f64(b)
    var bhi = sb[0]
    var blo = sb[1]

    var p0 = two_prod_presplit(e.data[0], b, bhi, blo)
    var q = p0[0]
    if p0[1] != 0.0:
        res.push(p0[1])

    for i in range(1, e.length):
        var enow = e.data[i]
        var prod = two_prod_presplit(enow, b, bhi, blo)
        var s1 = two_sum(q, prod[1])
        if s1[1] != 0.0:
            res.push(s1[1])
        var s2 = two_sum(prod[0], s1[0])
        q = s2[0]
        if s2[1] != 0.0:
            res.push(s2[1])

    if q != 0.0 or res.length == 0:
        res.push(q)
    return res^


# ---------------------------------------------------------------------------
# Filtered Exact Predicates: orient2d, orient3d, incircle2d
# ---------------------------------------------------------------------------

def _det2_exact_exp(
    ax: Float64, ay: Float64, bx: Float64, by: Float64
) -> Expansion[4]:
    """Exact 2x2 determinant `ax * by - ay * bx` as `Expansion[4]`."""
    var p1 = two_prod(ax, by)
    var p2 = two_prod(ay, bx)
    return _two_two_diff_exp(p1[0], p1[1], p2[0], p2[1])


def _orient2d_exact_slow(
    ax: Float64,
    ay: Float64,
    bx: Float64,
    by: Float64,
    cx: Float64,
    cy: Float64,
) -> Float64:
    """Exact Shewchuk 2D orientation via 3 exact 2x2 minors (zero cancellation loss)."""
    var ab = _det2_exact_exp(ax, ay, bx, by)
    var bc = _det2_exact_exp(bx, by, cx, cy)
    var ca = _det2_exact_exp(cx, cy, ax, ay)
    var ab_bc = expansion_sum[4, 4, 8](ab, bc)
    var total = expansion_sum[8, 4, 12](ab_bc, ca)
    return total.most_significant()


def orient2d_exact(
    ax: Float64,
    ay: Float64,
    bx: Float64,
    by: Float64,
    cx: Float64,
    cy: Float64,
) -> Float64:
    """Filtered exact 2D orientation `det([[ax-cx, ay-cy], [bx-cx, by-cy]])`.

    Returns `> 0` iff `(a, b, c)` is strictly CCW, `< 0` iff CW, `0.0` iff exactly collinear.
    """
    var detleft = (ax - cx) * (by - cy)
    var detright = (ay - cy) * (bx - cx)
    var det = detleft - detright
    var detsum: Float64
    if detleft > 0.0:
        if detright <= 0.0:
            return det
        detsum = detleft + detright
    elif detleft < 0.0:
        if detright >= 0.0:
            return det
        detsum = -detleft - detright
    else:
        return det

    var errbound = _CCWERRBOUND_A * detsum
    if det >= errbound or -det >= errbound:
        return det
    return _orient2d_exact_slow(ax, ay, bx, by, cx, cy)


def _orient3d_exact_slow(
    ax: Float64,
    ay: Float64,
    az: Float64,
    bx: Float64,
    by: Float64,
    bz: Float64,
    cx: Float64,
    cy: Float64,
    cz: Float64,
    dx: Float64,
    dy: Float64,
    dz: Float64,
) -> Float64:
    """Exact Shewchuk 3D orientation via 4x4 cofactor expansion in stack-allocated expansions."""
    var ab = _det2_exact_exp(ax, ay, bx, by)
    var bc = _det2_exact_exp(bx, by, cx, cy)
    var cd = _det2_exact_exp(cx, cy, dx, dy)
    var da = _det2_exact_exp(dx, dy, ax, ay)
    var ac = _det2_exact_exp(ax, ay, cx, cy)
    var bd = _det2_exact_exp(bx, by, dx, dy)

    # Coeff of az: +(bc + cd - bd)
    var bc_cd = expansion_sum[4, 4, 8](bc, cd)
    var bcd = expansion_sum[8, 4, 12](bc_cd, expansion_negate(bd))

    # Coeff of bz: -(cd + da + ac)
    var cd_da = expansion_sum[4, 4, 8](cd, da)
    var cda = expansion_negate(expansion_sum[8, 4, 12](cd_da, ac))

    # Coeff of cz: +(ab + bd + da)
    var ab_bd = expansion_sum[4, 4, 8](ab, bd)
    var dab = expansion_sum[8, 4, 12](ab_bd, da)

    # Coeff of dz: -(ab + bc - ac) = ac - ab - bc
    var ab_bc = expansion_sum[4, 4, 8](ab, bc)
    var abc = expansion_sum[4, 8, 12](ac, expansion_negate(ab_bc))

    var ta = scale_expansion[12, 24](bcd, az)
    var tb = scale_expansion[12, 24](cda, bz)
    var tc = scale_expansion[12, 24](dab, cz)
    var td = scale_expansion[12, 24](abc, dz)

    var tab = expansion_sum[24, 24, 48](ta, tb)
    var tcd = expansion_sum[24, 24, 48](tc, td)
    var total = expansion_sum[48, 48, 96](tab, tcd)
    return total.most_significant()


def orient3d_exact(
    ax: Float64,
    ay: Float64,
    az: Float64,
    bx: Float64,
    by: Float64,
    bz: Float64,
    cx: Float64,
    cy: Float64,
    cz: Float64,
    dx: Float64,
    dy: Float64,
    dz: Float64,
) -> Float64:
    """Filtered exact 3D orientation `det([a-d, b-d, c-d])` (Shewchuk convention).

    Positive iff `d` lies strictly below the oriented plane `(a, b, c)` (when `a,b,c` is CCW
    as seen from above), negative iff above, `0.0` iff exactly coplanar.
    """
    var adx = ax - dx
    var bdx = bx - dx
    var cdx = cx - dx
    var ady = ay - dy
    var bdy = by - dy
    var cdy = cy - dy
    var adz = az - dz
    var bdz = bz - dz
    var cdz = cz - dz

    var bdxcdy = bdx * cdy
    var cdxbdy = cdx * bdy
    var cdxady = cdx * ady
    var adxcdy = adx * cdy
    var adxbdy = adx * bdy
    var bdxady = bdx * ady

    var det = (
        adz * (bdxcdy - cdxbdy)
        + bdz * (cdxady - adxcdy)
        + cdz * (adxbdy - bdxady)
    )
    var permanent = (
        (abs(bdxcdy) + abs(cdxbdy)) * abs(adz)
        + (abs(cdxady) + abs(adxcdy)) * abs(bdz)
        + (abs(adxbdy) + abs(bdxady)) * abs(cdz)
    )
    var errbound = _O3DERRBOUND_A * permanent
    if det > errbound or -det > errbound:
        return det
    return _orient3d_exact_slow(ax, ay, az, bx, by, bz, cx, cy, cz, dx, dy, dz)


def _scale_lifted(
    cofactor: Expansion[12], px: Float64, py: Float64
) -> Expansion[96]:
    """Exact product `cofactor * (px^2 + py^2)`."""
    var x1 = scale_expansion[12, 24](cofactor, px)
    var x2 = scale_expansion[24, 48](x1, px)
    var y1 = scale_expansion[12, 24](cofactor, py)
    var y2 = scale_expansion[24, 48](y1, py)
    return expansion_sum[48, 48, 96](x2, y2)


def _incircle2d_exact_slow(
    ax: Float64,
    ay: Float64,
    bx: Float64,
    by: Float64,
    cx: Float64,
    cy: Float64,
    dx: Float64,
    dy: Float64,
) -> Float64:
    """Exact Shewchuk 2D incircle predicate via lifted 4x4 cofactor expansion."""
    var ab = _det2_exact_exp(ax, ay, bx, by)
    var bc = _det2_exact_exp(bx, by, cx, cy)
    var cd = _det2_exact_exp(cx, cy, dx, dy)
    var da = _det2_exact_exp(dx, dy, ax, ay)
    var ac = _det2_exact_exp(ax, ay, cx, cy)
    var bd = _det2_exact_exp(bx, by, dx, dy)

    var bc_cd = expansion_sum[4, 4, 8](bc, cd)
    var bcd = expansion_sum[8, 4, 12](bc_cd, expansion_negate(bd))

    var cd_da = expansion_sum[4, 4, 8](cd, da)
    var cda = expansion_negate(expansion_sum[8, 4, 12](cd_da, ac))

    var ab_bd = expansion_sum[4, 4, 8](ab, bd)
    var dab = expansion_sum[8, 4, 12](ab_bd, da)

    var ab_bc = expansion_sum[4, 4, 8](ab, bc)
    var abc = expansion_sum[4, 8, 12](ac, expansion_negate(ab_bc))

    var ta = _scale_lifted(bcd, ax, ay)
    var tb = _scale_lifted(cda, bx, by)
    var tc = _scale_lifted(dab, cx, cy)
    var td = _scale_lifted(abc, dx, dy)

    var tab = expansion_sum[96, 96, 192](ta, tb)
    var tcd = expansion_sum[96, 96, 192](tc, td)
    var total = expansion_sum[192, 192, 384](tab, tcd)
    return total.most_significant()


def incircle2d_exact(
    ax: Float64,
    ay: Float64,
    bx: Float64,
    by: Float64,
    cx: Float64,
    cy: Float64,
    dx: Float64,
    dy: Float64,
) -> Float64:
    """Filtered exact 2D incircle predicate.

    Positive iff `d` lies strictly inside the circle passing through CCW `(a, b, c)`,
    negative iff strictly outside, `0.0` iff exactly cocircular.
    """
    var adx = ax - dx
    var bdx = bx - dx
    var cdx = cx - dx
    var ady = ay - dy
    var bdy = by - dy
    var cdy = cy - dy

    var bdxcdy = bdx * cdy
    var cdxbdy = cdx * bdy
    var alift = adx * adx + ady * ady

    var cdxady = cdx * ady
    var adxcdy = adx * cdy
    var blift = bdx * bdx + bdy * bdy

    var adxbdy = adx * bdy
    var bdxady = bdx * ady
    var clift = cdx * cdx + cdy * cdy

    var det = (
        alift * (bdxcdy - cdxbdy)
        + blift * (cdxady - adxcdy)
        + clift * (adxbdy - bdxady)
    )
    var permanent = (
        (abs(bdxcdy) + abs(cdxbdy)) * alift
        + (abs(cdxady) + abs(adxcdy)) * blift
        + (abs(adxbdy) + abs(bdxady)) * clift
    )
    var errbound = _ICCERRBOUND_A * permanent
    if det > errbound or -det > errbound:
        return det
    return _incircle2d_exact_slow(ax, ay, bx, by, cx, cy, dx, dy)


# ---------------------------------------------------------------------------
# Simulation of Simplicity (SoS) — Edelsbrunner & Mücke (1990)
# ---------------------------------------------------------------------------

def _sign_f64(v: Float64) -> Int:
    if v > 0.0:
        return 1
    if v < 0.0:
        return -1
    return 0


def _orient3d_sos_sorted(
    p0: Vec3d, p1: Vec3d, p2: Vec3d, p3: Vec3d
) -> Int:
    """Edelsbrunner-Mücke SoS tie-breaker for `id0 < id1 < id2 < id3` (unperturbed `p3`).

    Evaluates the exact 14-term ε-expansion of the perturbed 4x4 orientation matrix
    where `p_k` is perturbed by `(ε^(2^(4*i_k-1)), ε^(2^(4*i_k-2)), ε^(2^(4*i_k-3)))`.
    Never returns `0` (terminates at Term 14 with constant `+1`).
    """
    # Term 1: {(0,2)} -> +orient2d(x1,y1, x2,y2, x3,y3)
    var s = _sign_f64(orient2d_exact(p1.x, p1.y, p2.x, p2.y, p3.x, p3.y))
    if s != 0:
        return s
    # Term 2: {(0,1)} -> -orient2d(x1,z1, x2,z2, x3,z3)
    s = -_sign_f64(orient2d_exact(p1.x, p1.z, p2.x, p2.z, p3.x, p3.z))
    if s != 0:
        return s
    # Term 3: {(0,0)} -> +orient2d(y1,z1, y2,z2, y3,z3)
    s = _sign_f64(orient2d_exact(p1.y, p1.z, p2.y, p2.z, p3.y, p3.z))
    if s != 0:
        return s
    # Term 4: {(1,2)} -> -orient2d(x0,y0, x2,y2, x3,y3)
    s = -_sign_f64(orient2d_exact(p0.x, p0.y, p2.x, p2.y, p3.x, p3.y))
    if s != 0:
        return s
    # Term 5: {(1,2),(0,1)} -> +(x2 - x3)
    if p2.x != p3.x:
        return 1 if p2.x > p3.x else -1
    # Term 6: {(1,2),(0,0)} -> -(y2 - y3)
    if p2.y != p3.y:
        return -1 if p2.y > p3.y else 1
    # Term 7: {(1,1)} -> +orient2d(x0,z0, x2,z2, x3,z3)
    s = _sign_f64(orient2d_exact(p0.x, p0.z, p2.x, p2.z, p3.x, p3.z))
    if s != 0:
        return s
    # Term 8: {(1,1),(0,0)} -> +(z2 - z3)
    if p2.z != p3.z:
        return 1 if p2.z > p3.z else -1
    # Term 9: {(1,0)} -> -orient2d(y0,z0, y2,z2, y3,z3)
    s = -_sign_f64(orient2d_exact(p0.y, p0.z, p2.y, p2.z, p3.y, p3.z))
    if s != 0:
        return s
    # Term 10: {(2,2)} -> +orient2d(x0,y0, x1,y1, x3,y3)
    s = _sign_f64(orient2d_exact(p0.x, p0.y, p1.x, p1.y, p3.x, p3.y))
    if s != 0:
        return s
    # Term 11: {(2,2),(0,1)} -> -(x1 - x3)
    if p1.x != p3.x:
        return -1 if p1.x > p3.x else 1
    # Term 12: {(2,2),(0,0)} -> +(y1 - y3)
    if p1.y != p3.y:
        return 1 if p1.y > p3.y else -1
    # Term 13: {(2,2),(1,1)} -> +(x0 - x3)
    if p0.x != p3.x:
        return 1 if p0.x > p3.x else -1
    # Term 14: {(2,2),(1,1),(0,0)} -> constant +1
    return 1


def orient3d_sos(
    a: Vec3d,
    id_a: UInt64,
    b: Vec3d,
    id_b: UInt64,
    c: Vec3d,
    id_c: UInt64,
    d: Vec3d,
    id_d: UInt64,
) -> Int:
    """Simulation-of-Simplicity exact 3D orientation returning strict `+1` or `-1` (never `0`).

    Globally consistent and strictly antisymmetric under any permutation of 4 distinct
    `(point, id)` pairs.
    """
    var det = orient3d_exact(
        a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z, d.x, d.y, d.z
    )
    if det > 0.0:
        return 1
    if det < 0.0:
        return -1

    # Sort the 4 vertices by ascending immutable UInt64 ID using a 4-element sorting network.
    var p0 = a
    var p1 = b
    var p2 = c
    var p3 = d
    var i0 = id_a
    var i1 = id_b
    var i2 = id_c
    var i3 = id_d
    var swap_sign = 1

    if i0 > i1:
        var tp = p0
        p0 = p1
        p1 = tp
        var ti = i0
        i0 = i1
        i1 = ti
        swap_sign = -swap_sign
    if i2 > i3:
        var tp = p2
        p2 = p3
        p3 = tp
        var ti = i2
        i2 = i3
        i3 = ti
        swap_sign = -swap_sign
    if i0 > i2:
        var tp = p0
        p0 = p2
        p2 = tp
        i2 = i0
        swap_sign = -swap_sign
    if i1 > i3:
        var tp = p1
        p1 = p3
        p3 = tp
        i1 = i3
        swap_sign = -swap_sign
    if i1 > i2:
        var tp = p1
        p1 = p2
        p2 = tp
        swap_sign = -swap_sign

    return swap_sign * _orient3d_sos_sorted(p0, p1, p2, p3)


def _orient2d_sos_yz(
    u: Vec3d, id_u: UInt64, v: Vec3d, id_v: UInt64, ro: Vec3d
) -> Int:
    """Exact SoS 2D orientation in the YZ plane for perturbed `(u, v)` against unperturbed `ro`.

    Uses the exact same Edelsbrunner-Mücke `(ε(i, 2), ε(i, 3))` perturbation as `orient3d_sos`,
    so edge classification is 100% consistent across adjacent triangles sharing `(u, v)`.
    Never returns `0`, and strictly satisfies `_orient2d_sos_yz(u, v, ro) == -_orient2d_sos_yz(v, u, ro)`.
    """
    var det = orient2d_exact(u.y, u.z, v.y, v.z, ro.y, ro.z)
    if det > 0.0:
        return 1
    if det < 0.0:
        return -1

    var p0 = u
    var p1 = v
    var swap_sign = 1
    if id_u > id_v:
        p0 = v
        p1 = u
        swap_sign = -1

    # Perturbed det([[p0.y + ε(i0,2), p0.z + ε(i0,3), 1],
    #                [p1.y + ε(i1,2), p1.z + ε(i1,3), 1],
    #                [ro.y,           ro.z,           1]]):
    # Term 1: ε(i0,3) -> -(p1.y - ro.y)
    if p1.y != ro.y:
        return swap_sign * (-1 if p1.y > ro.y else 1)
    # Term 2: ε(i0,2) -> +(p1.z - ro.z)
    if p1.z != ro.z:
        return swap_sign * (1 if p1.z > ro.z else -1)
    # Term 3: ε(i1,3) -> +(p0.y - ro.y)
    if p0.y != ro.y:
        return swap_sign * (1 if p0.y > ro.y else -1)
    # Term 4: ε(i1,3)*ε(i0,2) -> constant +1
    return swap_sign


def _orient3d_sos_vs_unperturbed_ray(
    a: Vec3d,
    id_a: UInt64,
    b: Vec3d,
    id_b: UInt64,
    c: Vec3d,
    id_c: UInt64,
    ro: Vec3d,
) -> Int:
    """Exact SoS `orient3d(a(ε), b(ε), c(ε), ro)` with unperturbed `ro` fixed as row 3."""
    var det = orient3d_exact(
        a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z, ro.x, ro.y, ro.z
    )
    if det > 0.0:
        return 1
    if det < 0.0:
        return -1

    var p0 = a
    var p1 = b
    var p2 = c
    var i0 = id_a
    var i1 = id_b
    var i2 = id_c
    var swap_sign = 1

    if i0 > i1:
        var tp = p0
        p0 = p1
        p1 = tp
        var ti = i0
        i0 = i1
        i1 = ti
        swap_sign = -swap_sign
    if i1 > i2:
        var tp = p1
        p1 = p2
        p2 = tp
        i1 = i2
        swap_sign = -swap_sign
    if i0 > i1:
        var tp = p0
        p0 = p1
        p1 = tp
        swap_sign = -swap_sign

    return swap_sign * _orient3d_sos_sorted(p0, p1, p2, ro)


def ray_tri_intersect_sos(
    ro: Vec3d,
    a: Vec3d,
    id_a: UInt64,
    b: Vec3d,
    id_b: UInt64,
    c: Vec3d,
    id_c: UInt64,
) -> Bool:
    """Watertight exact `+X` ray-triangle intersection using Simulation of Simplicity (SoS).

    Tests whether the `+X` ray starting at `ro` intersects the symbolically perturbed triangle
    `(a(ε), b(ε), c(ε))`. Adjacent triangles sharing an edge or vertex evaluate the identical
    symbolic perturbation on shared `UInt64` vertex IDs, guaranteeing exact ray-parity counts
    with zero edge or vertex double hits and zero misses.
    """
    if id_a == id_b or id_b == id_c or id_c == id_a:
        return False

    # Fast AABB rejection: strictly outside bounding box cannot hit under infinitesimal ε -> 0+.
    # Note: equality `==` MUST NOT be rejected because SoS resolves exact boundary hits!
    if ro.x > a.x and ro.x > b.x and ro.x > c.x:
        return False
    if ro.y < a.y and ro.y < b.y and ro.y < c.y:
        return False
    if ro.y > a.y and ro.y > b.y and ro.y > c.y:
        return False
    if ro.z < a.z and ro.z < b.z and ro.z < c.z:
        return False
    if ro.z > a.z and ro.z > b.z and ro.z > c.z:
        return False

    var s0 = _orient2d_sos_yz(a, id_a, b, id_b, ro)
    var s1 = _orient2d_sos_yz(b, id_b, c, id_c, ro)
    if s0 != s1:
        return False
    var s2 = _orient2d_sos_yz(c, id_c, a, id_a, ro)
    if s1 != s2:
        return False

    # Line through `ro` along +X strictly pierces perturbed triangle (a(ε), b(ε), c(ε)).
    # Intersection satisfies x*(ε) > ro.x iff orient3d(a(ε), b(ε), c(ε), ro) has sign == s0.
    var s3 = _orient3d_sos_vs_unperturbed_ray(a, id_a, b, id_b, c, id_c, ro)
    return s3 == s0
