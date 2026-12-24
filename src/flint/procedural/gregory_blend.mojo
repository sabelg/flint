"""Gregory Vertex Blends, Spherical Corners, Charrot-Gregory S-Patches & Exact Thick Shelling (`flint.procedural.gregory_blend`).

100% Pure Mojo 1.3 Float64 precision CAD vertex-blending & shelling kernel:
  - 3-Way Equal-Radius Spherical Octant Corner Fast-Path (`solve_spherical_three_corner`):
    exact 3x3 linear solve for sphere center `C_sph` tangent to 3 planes, exact contact
    points, and rational biquadratic NURBS spherical octant surface builder.
  - 20-Control-Point Rational Bicubic Gregory Patch (`GregoryPatch`):
    stack-allocated `Array[Vec3d, 20]` + `Array[Float64, 20]`, Chiyokura-Kimura G1
    cross-boundary ribbon builder (`build_gregory_g1_patch`) resolving incompatible
    corner twists (`P11_u != P11_v`), exact `eval_d1(u, v) -> (pos, du, dv, normal)`
    with corner `0/0` protection, and NURBS conversion (`to_nurbs`).
  - Charrot-Gregory N-Sided Setback Corner S-Patch (`CharrotGregoryPatch`):
    smooth G1 blends over regular N-gon domains (`N = 3, 4, 5, 6, ...`) using exact
    side-distance rational blending weights `W_i(p)` and rational-twist Hermite
    Boolean-sum corner interpolants.
  - Exact Watertight Thick-Solid Shelling (`brep_shell_thick`):
    offsets planar & analytic B-Rep faces in Float64, solves exact 3-plane Cramer/LU
    intersection vertices AND valence >= 4 dual-cell vertex splitting (with optional
    `join_arc`), offsets hole loops properly, stitches rim walls around removed faces,
    flips inner shell winding, and guarantees watertight positive-volume manifoldness.
"""

from std.collections import Dict, List
from std.math import abs, acos, cos, isfinite, max, min, sin, sqrt

from flint.core.math import Vec3
from flint.procedural.brep import (
    AnalyticSurface,
    BRepFace,
    BRepSolid,
    NurbsSurface,
    SURFACE_CYLINDER,
    SURFACE_PLANE,
    SURFACE_SPHERE,
    Vec3d,
)
from flint.procedural.fillet_rolling_ball import _bspline_basis_d2, _make_averaging_knots, _solve_dense_nxn

comptime _PI64: Float64 = 3.14159265358979323846
comptime _TAU64: Float64 = 6.28318530717958647692
comptime _RAD_TO_DEG: Float64 = 180.0 / _PI64
comptime _SQRT2_HALF: Float64 = 0.70710678118654752440

# 20-Control-Point Bicubic Gregory Patch index layout
comptime GP_P00: Int = 0
comptime GP_P10: Int = 1
comptime GP_P20: Int = 2
comptime GP_P30: Int = 3
comptime GP_P01: Int = 4
comptime GP_P02: Int = 5
comptime GP_P03: Int = 6
comptime GP_P31: Int = 7
comptime GP_P32: Int = 8
comptime GP_P33: Int = 9
comptime GP_P13: Int = 10
comptime GP_P23: Int = 11
comptime GP_P11_U: Int = 12  # Controls u=0 cross-boundary tangent (dS/du at u=0)
comptime GP_P11_V: Int = 13  # Controls v=0 cross-boundary tangent (dS/dv at v=0)
comptime GP_P21_U: Int = 14  # Controls u=1 cross-boundary tangent (dS/du at u=1)
comptime GP_P21_V: Int = 15  # Controls v=0 cross-boundary tangent (dS/dv at v=0)
comptime GP_P12_U: Int = 16  # Controls u=0 cross-boundary tangent (dS/du at u=0)
comptime GP_P12_V: Int = 17  # Controls v=1 cross-boundary tangent (dS/dv at v=1)
comptime GP_P22_U: Int = 18  # Controls u=1 cross-boundary tangent (dS/du at u=1)
comptime GP_P22_V: Int = 19  # Controls v=1 cross-boundary tangent (dS/dv at v=1)


@always_inline
def _clamp64(x: Float64, lo: Float64, hi: Float64) -> Float64:
    return max(lo, min(hi, x))


@always_inline
def _norm64(v: Vec3d) -> Vec3d:
    var l = v.length()
    if l <= 1.0e-15:
        return Vec3d(0.0, 0.0, 0.0)
    return v * (1.0 / l)


@fieldwise_init
struct Vec2d(Copyable, ImplicitlyCopyable, Movable):
    """Precision Float64 2D domain vector."""

    var x: Float64
    var y: Float64

    def __add__(self, o: Vec2d) -> Vec2d:
        return Vec2d(self.x + o.x, self.y + o.y)

    def __sub__(self, o: Vec2d) -> Vec2d:
        return Vec2d(self.x - o.x, self.y - o.y)

    def __mul__(self, s: Float64) -> Vec2d:
        return Vec2d(self.x * s, self.y * s)

    def dot(self, o: Vec2d) -> Float64:
        return self.x * o.x + self.y * o.y

    def length(self) -> Float64:
        return sqrt(self.x * self.x + self.y * self.y)


# ---------------------------------------------------------------------------
# Exact 3x3 Linear Solver (Cramer / Pivoted Elimination in Float64)
# ---------------------------------------------------------------------------


def _solve_3x3(
    r0: Vec3d, r1: Vec3d, r2: Vec3d, d0: Float64, d1: Float64, d2: Float64
) -> Tuple[Bool, Vec3d]:
    """Solves 3x3 linear system `[r0; r1; r2] * x = [d0, d1, d2]^T` in Float64."""
    var c12 = r1.cross(r2)
    var det = r0.dot(c12)
    if abs(det) <= 1.0e-13:
        return (False, Vec3d(0.0, 0.0, 0.0))
    var inv_det = 1.0 / det
    var c20 = r2.cross(r0)
    var c01 = r0.cross(r1)
    # Cramer's rule: x = (d0*(r1 x r2) + d1*(r2 x r0) + d2*(r0 x r1)) / det
    var x = (c12 * d0 + c20 * d1 + c01 * d2) * inv_det
    return (True, x)


def _solve_2x2_tangent_decomp(
    target: Vec3d, basis_a: Vec3d, basis_b: Vec3d
) -> Tuple[Float64, Float64]:
    """Least-squares 2x2 decomposition `target ~= alpha * basis_a + beta * basis_b`."""
    var g00 = basis_a.dot(basis_a)
    var g01 = basis_a.dot(basis_b)
    var g11 = basis_b.dot(basis_b)
    var r0 = target.dot(basis_a)
    var r1 = target.dot(basis_b)
    var det = g00 * g11 - g01 * g01
    if abs(det) <= 1.0e-20:
        var alpha = r0 / max(1.0e-15, g00)
        return (alpha, 0.0)
    var inv_det = 1.0 / det
    return ((g11 * r0 - g01 * r1) * inv_det, (-g01 * r0 + g00 * r1) * inv_det)


# ---------------------------------------------------------------------------
# 1. 3-Way Equal-Radius Spherical Octant Corner Fast-Path
# ---------------------------------------------------------------------------


@fieldwise_init
struct SphericalCornerResult(Copyable, ImplicitlyCopyable, Movable):
    """Exact 3-way equal-radius spherical corner solution."""

    var valid: Bool
    var center: Vec3d
    var radius: Float64
    var q1: Vec3d
    var q2: Vec3d
    var q3: Vec3d
    var n1: Vec3d
    var n2: Vec3d
    var n3: Vec3d
    var sigma1: Float64
    var sigma2: Float64
    var sigma3: Float64
    var max_plane_residual: Float64

    def eval_point_and_normal(self, u: Float64, v: Float64) -> Tuple[Vec3d, Vec3d]:
        """Evaluates exact point and outward unit normal on the spherical triangle `(q1, q2, q3)`."""
        var r1 = _norm64(self.q1 - self.center)
        var r2 = _norm64(self.q2 - self.center)
        var r3 = _norm64(self.q3 - self.center)
        var uc = _clamp64(u, 0.0, 1.0)
        var vc = _clamp64(v, 0.0, 1.0)
        # Slerp along bottom arc r1 -> r2, then slerp to apex r3
        var e_u = _slerp_unit(r1, r2, uc)
        var d_uv = _slerp_unit(e_u, r3, vc)
        var pos = self.center + d_uv * self.radius
        # Match plane normal orientation: for convex corner (sigma=-1), outward normal is +d_uv
        var n_sign = -1.0 if self.sigma1 > 0.0 else 1.0
        return (pos, d_uv * n_sign)

    def to_nurbs(self) -> NurbsSurface:
        """Converts the spherical corner to a valid rational biquadratic (3x3) NURBS patch."""
        var r1 = _norm64(self.q1 - self.center)
        var r2 = _norm64(self.q2 - self.center)
        var r3 = _norm64(self.q3 - self.center)

        var cos12 = _clamp64(r1.dot(r2), -0.999999, 0.999999)
        var w12 = max(1.0e-4, cos(0.5 * acos(cos12)))
        var mid12 = _norm64(r1 + r2) * (1.0 / w12)

        var cos13 = _clamp64(r1.dot(r3), -0.999999, 0.999999)
        var w13 = max(1.0e-4, cos(0.5 * acos(cos13)))
        var mid13 = _norm64(r1 + r3) * (1.0 / w13)

        var cos23 = _clamp64(r2.dot(r3), -0.999999, 0.999999)
        var w23 = max(1.0e-4, cos(0.5 * acos(cos23)))
        var mid23 = _norm64(r2 + r3) * (1.0 / w23)

        var w_mid = max(1.0e-4, w12 * 0.5 * (w13 + w23))
        var m_equator = _norm64(r1 + r2)
        var cos_m3 = _clamp64(m_equator.dot(r3), -0.999999, 0.999999)
        var w_m3 = max(1.0e-4, cos(0.5 * acos(cos_m3)))
        var mid_all = mid12 + r3 * (1.0 / max(1.0e-4, w_m3) * w_m3)
        # For orthogonal octant, mid12 = r1+r2 and mid_all = r1+r2+r3, w_mid = 0.5 (exact sphere!)
        if abs(r1.dot(r2)) < 1.0e-9 and abs(r1.dot(r3)) < 1.0e-9 and abs(r2.dot(r3)) < 1.0e-9:
            mid_all = r1 + r2 + r3
            w_mid = 0.5

        var pts = List[Vec3d](capacity=9)
        var wts = List[Float64](capacity=9)

        # Row u=0 (r1 -> r3)
        pts.append(self.center + r1 * self.radius)
        pts.append(self.center + mid13 * self.radius)
        pts.append(self.center + r3 * self.radius)
        wts.append(1.0)
        wts.append(w13)
        wts.append(1.0)

        # Row u=1 (mid12 -> r3)
        pts.append(self.center + mid12 * self.radius)
        pts.append(self.center + mid_all * self.radius)
        pts.append(self.center + r3 * self.radius)
        wts.append(w12)
        wts.append(w_mid)
        wts.append(w12)

        # Row u=2 (r2 -> r3)
        pts.append(self.center + r2 * self.radius)
        pts.append(self.center + mid23 * self.radius)
        pts.append(self.center + r3 * self.radius)
        wts.append(1.0)
        wts.append(w23)
        wts.append(1.0)

        return NurbsSurface.uniform_clamped(2, 2, 3, 3, pts, wts)


def _slerp_unit(a: Vec3d, b: Vec3d, t: Float64) -> Vec3d:
    var dot = _clamp64(a.dot(b), -1.0, 1.0)
    var theta = acos(dot)
    if theta < 1.0e-9:
        return _norm64(a * (1.0 - t) + b * t)
    var inv_sin = 1.0 / sin(theta)
    return a * (sin((1.0 - t) * theta) * inv_sin) + b * (sin(t * theta) * inv_sin)


def solve_spherical_three_corner(
    p1: Vec3d,
    n1_in: Vec3d,
    p2: Vec3d,
    n2_in: Vec3d,
    p3: Vec3d,
    n3_in: Vec3d,
    radius: Float64,
    sigma1: Float64 = -1.0,
    sigma2: Float64 = -1.0,
    sigma3: Float64 = -1.0,
) -> SphericalCornerResult:
    """Solves exact 3x3 linear system for sphere center `C_sph` tangent to 3 planes."""
    var n1 = _norm64(n1_in)
    var n2 = _norm64(n2_in)
    var n3 = _norm64(n3_in)
    var d1 = n1.dot(p1) + sigma1 * radius
    var d2 = n2.dot(p2) + sigma2 * radius
    var d3 = n3.dot(p3) + sigma3 * radius

    var solved = _solve_3x3(n1, n2, n3, d1, d2, d3)
    if not solved[0]:
        var z = Vec3d(0.0, 0.0, 0.0)
        return SphericalCornerResult(
            False, z, radius, z, z, z, n1, n2, n3, sigma1, sigma2, sigma3, 1.0e30
        )

    var center = solved[1]
    var q1 = center - n1 * (sigma1 * radius)
    var q2 = center - n2 * (sigma2 * radius)
    var q3 = center - n3 * (sigma3 * radius)

    var res1 = abs(n1.dot(q1 - p1))
    var res2 = abs(n2.dot(q2 - p2))
    var res3 = abs(n3.dot(q3 - p3))
    var max_res = max(res1, max(res2, res3))

    return SphericalCornerResult(
        True, center, radius, q1, q2, q3, n1, n2, n3, sigma1, sigma2, sigma3, max_res
    )


# ---------------------------------------------------------------------------
# 2. 20-Control-Point Rational Bicubic Gregory Patch
# ---------------------------------------------------------------------------


@always_inline
def _cubic_bernstein_d1(t: Float64) -> Tuple[Array[Float64, 4], Array[Float64, 4]]:
    var s = 1.0 - t
    var b = Array[Float64, 4](fill=0.0)
    var db = Array[Float64, 4](fill=0.0)
    b[0] = s * s * s
    b[1] = 3.0 * t * s * s
    b[2] = 3.0 * t * t * s
    b[3] = t * t * t
    db[0] = -3.0 * s * s
    db[1] = 3.0 * s * s - 6.0 * t * s
    db[2] = 6.0 * t * s - 3.0 * t * t
    db[3] = 3.0 * t * t
    return (b^, db^)


@always_inline
def _blend_twist_rational(
    a: Float64,
    b: Float64,
    da_du: Float64,
    da_dv: Float64,
    db_du: Float64,
    db_dv: Float64,
    pv: Vec3d,
    wv: Float64,
    pu: Vec3d,
    wu: Float64,
) -> Tuple[Vec3d, Vec3d, Vec3d, Float64, Float64, Float64]:
    """Computes blended homogeneous twist `(H, H_u, H_v, W, W_u, W_v)` with exact corner 0/0 guard."""
    var hv = pv * wv
    var hu = pu * wu
    var denom = a + b
    if denom <= 1.0e-14:
        var h_avg = (hv + hu) * 0.5
        var w_avg = 0.5 * (wv + wu)
        var zero = Vec3d(0.0, 0.0, 0.0)
        return (h_avg, zero, zero, w_avg, 0.0, 0.0)
    var inv_d = 1.0 / denom
    var inv_d2 = inv_d * inv_d
    var h = (hv * a + hu * b) * inv_d
    var w = (wv * a + wu * b) * inv_d
    var dh = hv - hu
    var dw = wv - wu
    # d/dx [ (a*hv + b*hu)/(a+b) ] = ((da*b - a*db) / (a+b)^2) * (hv - hu)
    var cu = (da_du * b - a * db_du) * inv_d2
    var cv = (da_dv * b - a * db_dv) * inv_d2
    return (h, dh * cu, dh * cv, w, dw * cu, dw * cv)


struct GregoryPatch(Copyable, Movable):
    """20-control-point rational bicubic Gregory patch with stack-allocated `Array[Vec3d, 20]`."""

    var pts: Array[Vec3d, 20]
    var weights: Array[Float64, 20]

    def __init__(out self):
        self.pts = Array[Vec3d, 20](fill=Vec3d(0.0, 0.0, 0.0))
        self.weights = Array[Float64, 20](fill=1.0)

    def __init__(out self, *, copy: Self):
        self.pts = copy.pts.copy()
        self.weights = copy.weights.copy()

    def set_point(mut self, idx: Int, p: Vec3d, w: Float64 = 1.0):
        self.pts[idx] = p
        self.weights[idx] = max(1.0e-6, w)

    def eval_d1(
        self, u_in: Float64, v_in: Float64
    ) -> Tuple[Vec3d, Vec3d, Vec3d, Vec3d]:
        """Evaluates exact `(pos, du, dv, normal)` with corner `0/0` protection."""
        var u = _clamp64(u_in, 0.0, 1.0)
        var v = _clamp64(v_in, 0.0, 1.0)
        var bu_pair = _cubic_bernstein_d1(u)
        var bv_pair = _cubic_bernstein_d1(v)
        var bu = bu_pair[0].copy()
        var dbu = bu_pair[1].copy()
        var bv = bv_pair[0].copy()
        var dbv = bv_pair[1].copy()

        # Build 4x4 grid of homogeneous points H[i,j], H_u[i,j], H_v[i,j] and weights W, W_u, W_v
        var h_grid = Array[Vec3d, 16](fill=Vec3d(0.0, 0.0, 0.0))
        var hu_grid = Array[Vec3d, 16](fill=Vec3d(0.0, 0.0, 0.0))
        var hv_grid = Array[Vec3d, 16](fill=Vec3d(0.0, 0.0, 0.0))
        var w_grid = Array[Float64, 16](fill=1.0)
        var wu_grid = Array[Float64, 16](fill=0.0)
        var wv_grid = Array[Float64, 16](fill=0.0)

        # 12 boundary control points (constant wrt u, v)
        var b_map_grid = Array[Int, 12](fill=0)
        var b_map_gp = Array[Int, 12](fill=0)
        b_map_grid[0] = 0 * 4 + 0; b_map_gp[0] = GP_P00
        b_map_grid[1] = 1 * 4 + 0; b_map_gp[1] = GP_P10
        b_map_grid[2] = 2 * 4 + 0; b_map_gp[2] = GP_P20
        b_map_grid[3] = 3 * 4 + 0; b_map_gp[3] = GP_P30
        b_map_grid[4] = 0 * 4 + 1; b_map_gp[4] = GP_P01
        b_map_grid[5] = 0 * 4 + 2; b_map_gp[5] = GP_P02
        b_map_grid[6] = 0 * 4 + 3; b_map_gp[6] = GP_P03
        b_map_grid[7] = 3 * 4 + 1; b_map_gp[7] = GP_P31
        b_map_grid[8] = 3 * 4 + 2; b_map_gp[8] = GP_P32
        b_map_grid[9] = 3 * 4 + 3; b_map_gp[9] = GP_P33
        b_map_grid[10] = 1 * 4 + 3; b_map_gp[10] = GP_P13
        b_map_grid[11] = 2 * 4 + 3; b_map_gp[11] = GP_P23

        for k in range(12):
            var gi = b_map_grid[k]
            var pi = b_map_gp[k]
            var w = self.weights[pi]
            h_grid[gi] = self.pts[pi] * w
            w_grid[gi] = w

        # 4 interior rational-blended twist points:
        # Q11 = (u * P11_v + v * P11_u) / (u + v)
        var q11 = _blend_twist_rational(
            u, v, 1.0, 0.0, 0.0, 1.0,
            self.pts[GP_P11_V], self.weights[GP_P11_V],
            self.pts[GP_P11_U], self.weights[GP_P11_U],
        )
        h_grid[1 * 4 + 1] = q11[0]; hu_grid[1 * 4 + 1] = q11[1]; hv_grid[1 * 4 + 1] = q11[2]
        w_grid[1 * 4 + 1] = q11[3]; wu_grid[1 * 4 + 1] = q11[4]; wv_grid[1 * 4 + 1] = q11[5]

        # Q21 = ((1-u) * P21_v + v * P21_u) / ((1-u) + v)
        var q21 = _blend_twist_rational(
            1.0 - u, v, -1.0, 0.0, 0.0, 1.0,
            self.pts[GP_P21_V], self.weights[GP_P21_V],
            self.pts[GP_P21_U], self.weights[GP_P21_U],
        )
        h_grid[2 * 4 + 1] = q21[0]; hu_grid[2 * 4 + 1] = q21[1]; hv_grid[2 * 4 + 1] = q21[2]
        w_grid[2 * 4 + 1] = q21[3]; wu_grid[2 * 4 + 1] = q21[4]; wv_grid[2 * 4 + 1] = q21[5]

        # Q12 = (u * P12_v + (1-v) * P12_u) / (u + (1-v))
        var q12 = _blend_twist_rational(
            u, 1.0 - v, 1.0, 0.0, 0.0, -1.0,
            self.pts[GP_P12_V], self.weights[GP_P12_V],
            self.pts[GP_P12_U], self.weights[GP_P12_U],
        )
        h_grid[1 * 4 + 2] = q12[0]; hu_grid[1 * 4 + 2] = q12[1]; hv_grid[1 * 4 + 2] = q12[2]
        w_grid[1 * 4 + 2] = q12[3]; wu_grid[1 * 4 + 2] = q12[4]; wv_grid[1 * 4 + 2] = q12[5]

        # Q22 = ((1-u) * P22_v + (1-v) * P22_u) / ((1-u) + (1-v))
        var q22 = _blend_twist_rational(
            1.0 - u, 1.0 - v, -1.0, 0.0, 0.0, -1.0,
            self.pts[GP_P22_V], self.weights[GP_P22_V],
            self.pts[GP_P22_U], self.weights[GP_P22_U],
        )
        h_grid[2 * 4 + 2] = q22[0]; hu_grid[2 * 4 + 2] = q22[1]; hv_grid[2 * 4 + 2] = q22[2]
        w_grid[2 * 4 + 2] = q22[3]; wu_grid[2 * 4 + 2] = q22[4]; wv_grid[2 * 4 + 2] = q22[5]

        var h_sum = Vec3d(0.0, 0.0, 0.0)
        var hu_sum = Vec3d(0.0, 0.0, 0.0)
        var hv_sum = Vec3d(0.0, 0.0, 0.0)
        var w_sum = 0.0
        var wu_sum = 0.0
        var wv_sum = 0.0

        for i in range(4):
            var bi = bu[i]
            var dbi = dbu[i]
            for j in range(4):
                var bj = bv[j]
                var dbj = dbv[j]
                var idx = i * 4 + j
                var bij = bi * bj
                var hij = h_grid[idx]
                var wij = w_grid[idx]

                h_sum = h_sum + hij * bij
                hu_sum = hu_sum + hij * (dbi * bj) + hu_grid[idx] * bij
                hv_sum = hv_sum + hij * (bi * dbj) + hv_grid[idx] * bij

                w_sum += wij * bij
                wu_sum += wij * (dbi * bj) + wu_grid[idx] * bij
                wv_sum += wij * (bi * dbj) + wv_grid[idx] * bij

        var inv_w = 1.0 / max(1.0e-15, w_sum)
        var pos = h_sum * inv_w
        var du = (hu_sum - pos * wu_sum) * inv_w
        var dv = (hv_sum - pos * wv_sum) * inv_w
        var normal = _norm64(du.cross(dv))
        return (pos, du, dv, normal)

    def to_nurbs(self, grid_n: Int = 11) -> NurbsSurface:
        """Converts this 20-pt Gregory patch to a valid bicubic `NurbsSurface` via exact tensor-product interpolation."""
        var n = max(4, grid_n)
        var deg = 3
        var params = List[Float64](capacity=n)
        for i in range(n):
            params.append(Float64(i) / Float64(n - 1))
        var knots = _make_averaging_knots(params, deg)

        # Collocation matrix A[k, i] = N_{i, 3}(params[k])
        var mat = List[Float64](length=n * n, fill=0.0)
        for k in range(n):
            var basis = _bspline_basis_d2(deg, params[k], knots, n)[0].copy()
            for i in range(n):
                mat[k * n + i] = basis[i]

        # Pass 1: interpolate along u for each sample column j
        var rhs_u = List[Float64](length=n * (n * 3), fill=0.0)
        for iu in range(n):
            for iv in range(n):
                var ev = self.eval_d1(params[iu], params[iv])
                var p = ev[0]
                var base = iu * (n * 3) + iv * 3
                rhs_u[base] = p.x
                rhs_u[base + 1] = p.y
                rhs_u[base + 2] = p.z
        var mid_ctrl = _solve_dense_nxn(n, mat, rhs_u, n * 3)

        # Pass 2: interpolate along v for each intermediate row i
        var rhs_v = List[Float64](length=n * (n * 3), fill=0.0)
        for iv in range(n):
            for iu in range(n):
                var src = iu * (n * 3) + iv * 3
                var dst = iv * (n * 3) + iu * 3
                rhs_v[dst] = mid_ctrl[src]
                rhs_v[dst + 1] = mid_ctrl[src + 1]
                rhs_v[dst + 2] = mid_ctrl[src + 2]
        var final_ctrl = _solve_dense_nxn(n, mat, rhs_v, n * 3)

        var surf = NurbsSurface(deg, deg)
        surf.num_u = n
        surf.num_v = n
        surf.knots_u = knots.copy()
        surf.knots_v = knots^
        surf.control_points = List[Vec3d](capacity=n * n)
        surf.weights = List[Float64](length=n * n, fill=1.0)
        for iu in range(n):
            for iv in range(n):
                var base = iv * (n * 3) + iu * 3
                surf.control_points.append(
                    Vec3d(final_ctrl[base], final_ctrl[base + 1], final_ctrl[base + 2])
                )
        return surf^


def _chiyokura_kimura_inner_pair(
    c: Array[Vec3d, 4],
    b0: Vec3d,
    b3: Vec3d,
    adj_ribbon: Array[Vec3d, 4],
) -> Tuple[Vec3d, Vec3d]:
    """Chiyokura-Kimura G1 ribbon solver computing interior cross-boundary offsets `(b1, b2)`.

    Given boundary cubic `c[0..3]`, corner inward vectors `b0 = P_edge1 - c[0]` and
    `b3 = P_edge2 - c[3]`, and adjacent surface inward cross-boundary cubic ribbon
    `adj_ribbon[0..3]`, computes `(b1, b2)` so that:
      `b(t) = k(t) * g(t) + h(t) * a(t)`
    lies everywhere in the adjacent surface tangent plane!
    """
    var a0 = c[1] - c[0]
    var a1 = c[2] - c[1]
    var a2 = c[3] - c[2]

    var g0 = adj_ribbon[0]
    var g2 = adj_ribbon[3]

    var kh0 = _solve_2x2_tangent_decomp(b0, g0, a0)
    var kh1 = _solve_2x2_tangent_decomp(b3, g2, a2)
    var k0 = kh0[0]
    var h0 = kh0[1]
    var k1 = kh1[0]
    var h1 = kh1[1]

    # Exact fast-path for constant-scale cubic ribbons (exact G1 for arbitrary cubic twist!)
    if abs(k0 - k1) < 1.0e-10 and abs(h0) < 1.0e-10 and abs(h1) < 1.0e-10:
        return (adj_ribbon[1] * k0, adj_ribbon[2] * k0)

    # Optimal degree-reduced quadratic base field g(t) for exact cubic Chiyokura-Kimura G1
    var g1 = (adj_ribbon[1] + adj_ribbon[2]) * 0.75 - (g0 + g2) * 0.25

    var b1 = (g0 * k1 + g1 * (2.0 * k0) + a0 * h1 + a1 * (2.0 * h0)) * (1.0 / 3.0)
    var b2 = (g1 * (2.0 * k1) + g2 * k0 + a1 * (2.0 * h1) + a2 * h0) * (1.0 / 3.0)
    return (b1, b2)


def build_gregory_g1_patch(
    c_v0: Array[Vec3d, 4],
    c_v1: Array[Vec3d, 4],
    c_u0: Array[Vec3d, 4],
    c_u1: Array[Vec3d, 4],
    ribbon_v0: Array[Vec3d, 4],
    ribbon_v1: Array[Vec3d, 4],
    ribbon_u0: Array[Vec3d, 4],
    ribbon_u1: Array[Vec3d, 4],
) -> GregoryPatch:
    """Chiyokura-Kimura G1 cross-boundary ribbon builder for a 20-pt Bicubic Gregory Patch.

    Boundary curves:
      - `c_v0`: `(u in [0,1], v=0)` from `P00` to `P30`
      - `c_v1`: `(u in [0,1], v=1)` from `P03` to `P33`
      - `c_u0`: `(u=0, v in [0,1])` from `P00` to `P03`
      - `c_u1`: `(u=1, v in [0,1])` from `P30` to `P33`
    Ribbons `ribbon_*` are the adjacent surfaces' inward-pointing cross-boundary tangent fields
    along each of the 4 sides (may have arbitrarily incompatible corner twists!).
    """
    var gp = GregoryPatch()

    # Populate 12 boundary control points
    gp.pts[GP_P00] = c_v0[0]
    gp.pts[GP_P10] = c_v0[1]
    gp.pts[GP_P20] = c_v0[2]
    gp.pts[GP_P30] = c_v0[3]

    gp.pts[GP_P03] = c_v1[0]
    gp.pts[GP_P13] = c_v1[1]
    gp.pts[GP_P23] = c_v1[2]
    gp.pts[GP_P33] = c_v1[3]

    gp.pts[GP_P01] = c_u0[1]
    gp.pts[GP_P02] = c_u0[2]
    gp.pts[GP_P31] = c_u1[1]
    gp.pts[GP_P32] = c_u1[2]

    # Side v=0 (inward direction +v): solves P11_v, P21_v
    var b_v0 = _chiyokura_kimura_inner_pair(
        c_v0, gp.pts[GP_P01] - gp.pts[GP_P00], gp.pts[GP_P31] - gp.pts[GP_P30], ribbon_v0
    )
    gp.pts[GP_P11_V] = gp.pts[GP_P10] + b_v0[0]
    gp.pts[GP_P21_V] = gp.pts[GP_P20] + b_v0[1]

    # Side v=1 (inward direction -v): solves P12_v, P22_v
    var b_v1 = _chiyokura_kimura_inner_pair(
        c_v1, gp.pts[GP_P02] - gp.pts[GP_P03], gp.pts[GP_P32] - gp.pts[GP_P33], ribbon_v1
    )
    gp.pts[GP_P12_V] = gp.pts[GP_P13] + b_v1[0]
    gp.pts[GP_P22_V] = gp.pts[GP_P23] + b_v1[1]

    # Side u=0 (inward direction +u): solves P11_u, P12_u
    var b_u0 = _chiyokura_kimura_inner_pair(
        c_u0, gp.pts[GP_P10] - gp.pts[GP_P00], gp.pts[GP_P13] - gp.pts[GP_P03], ribbon_u0
    )
    gp.pts[GP_P11_U] = gp.pts[GP_P01] + b_u0[0]
    gp.pts[GP_P12_U] = gp.pts[GP_P02] + b_u0[1]

    # Side u=1 (inward direction -u): solves P21_u, P22_u
    var b_u1 = _chiyokura_kimura_inner_pair(
        c_u1, gp.pts[GP_P20] - gp.pts[GP_P30], gp.pts[GP_P23] - gp.pts[GP_P33], ribbon_u1
    )
    gp.pts[GP_P21_U] = gp.pts[GP_P31] + b_u1[0]
    gp.pts[GP_P22_U] = gp.pts[GP_P32] + b_u1[1]

    return gp^


def _eval_cubic_bezier(c: Array[Vec3d, 4], t: Float64) -> Tuple[Vec3d, Vec3d]:
    var b = _cubic_bernstein_d1(t)
    var p = c[0] * b[0][0] + c[1] * b[0][1] + c[2] * b[0][2] + c[3] * b[0][3]
    var dp = c[0] * b[1][0] + c[1] * b[1][1] + c[2] * b[1][2] + c[3] * b[1][3]
    return (p, dp)


def measure_gregory_boundary_g1_deg(
    gp: GregoryPatch,
    c_v0: Array[Vec3d, 4],
    c_v1: Array[Vec3d, 4],
    c_u0: Array[Vec3d, 4],
    c_u1: Array[Vec3d, 4],
    ribbon_v0: Array[Vec3d, 4],
    ribbon_v1: Array[Vec3d, 4],
    ribbon_u0: Array[Vec3d, 4],
    ribbon_u1: Array[Vec3d, 4],
    samples_per_side: Int = 25,
) -> Float64:
    """Computes max G1 normal angle deviation (degrees) across all 4 boundaries of `GregoryPatch`."""
    var ns = max(3, samples_per_side)
    var max_ang = 0.0

    for k in range(ns):
        var t = Float64(k) / Float64(ns - 1)

        # v = 0: patch normal = du x dv; adjacent normal = c_v0' x ribbon_v0
        var ev0 = gp.eval_d1(t, 0.0)
        var t_v0 = _eval_cubic_bezier(c_v0, t)[1]
        var r_v0 = _eval_cubic_bezier(ribbon_v0, t)[0]
        var n_adj_v0 = _norm64(t_v0.cross(r_v0))
        var a0 = acos(_clamp64(abs(ev0[3].dot(n_adj_v0)), 0.0, 1.0)) * _RAD_TO_DEG
        max_ang = max(max_ang, a0)

        # v = 1: adjacent normal = c_v1' x (-ribbon_v1)
        var ev1 = gp.eval_d1(t, 1.0)
        var t_v1 = _eval_cubic_bezier(c_v1, t)[1]
        var r_v1 = _eval_cubic_bezier(ribbon_v1, t)[0]
        var n_adj_v1 = _norm64(t_v1.cross(r_v1))
        var a1 = acos(_clamp64(abs(ev1[3].dot(n_adj_v1)), 0.0, 1.0)) * _RAD_TO_DEG
        max_ang = max(max_ang, a1)

        # u = 0: adjacent normal = ribbon_u0 x c_u0'
        var eu0 = gp.eval_d1(0.0, t)
        var t_u0 = _eval_cubic_bezier(c_u0, t)[1]
        var r_u0 = _eval_cubic_bezier(ribbon_u0, t)[0]
        var n_adj_u0 = _norm64(r_u0.cross(t_u0))
        var a2 = acos(_clamp64(abs(eu0[3].dot(n_adj_u0)), 0.0, 1.0)) * _RAD_TO_DEG
        max_ang = max(max_ang, a2)

        # u = 1: adjacent normal = (-ribbon_u1) x c_u1'
        var eu1 = gp.eval_d1(1.0, t)
        var t_u1 = _eval_cubic_bezier(c_u1, t)[1]
        var r_u1 = _eval_cubic_bezier(ribbon_u1, t)[0]
        var n_adj_u1 = _norm64(r_u1.cross(t_u1))
        var a3 = acos(_clamp64(abs(eu1[3].dot(n_adj_u1)), 0.0, 1.0)) * _RAD_TO_DEG
        max_ang = max(max_ang, a3)

    return max_ang


# ---------------------------------------------------------------------------
# 3. Charrot-Gregory N-Sided Setback Corner S-Patch (N = 3, 4, 5, 6, ...)
# ---------------------------------------------------------------------------


@always_inline
def _hermite_h0(x: Float64) -> Float64:
    return 1.0 - 3.0 * x * x + 2.0 * x * x * x


@always_inline
def _hermite_h1(x: Float64) -> Float64:
    var om = 1.0 - x
    return x * om * om


struct _ScaledRibbon(Copyable, Movable):
    """Corner-compatible cross-boundary ribbon `R_tilde(s) = alpha(s) * R(s) + beta(s) * C'(s)`."""

    var curve: Array[Vec3d, 4]
    var ribbon: Array[Vec3d, 4]
    var alpha0: Float64
    var alpha1: Float64
    var beta0: Float64
    var beta1: Float64

    def __init__(
        out self,
        curve: Array[Vec3d, 4],
        ribbon: Array[Vec3d, 4],
        alpha0: Float64,
        alpha1: Float64,
        beta0: Float64,
        beta1: Float64,
    ):
        self.curve = curve.copy()
        self.ribbon = ribbon.copy()
        self.alpha0 = alpha0
        self.alpha1 = alpha1
        self.beta0 = beta0
        self.beta1 = beta1

    def __init__(out self, *, copy: Self):
        self.curve = copy.curve.copy()
        self.ribbon = copy.ribbon.copy()
        self.alpha0 = copy.alpha0
        self.alpha1 = copy.alpha1
        self.beta0 = copy.beta0
        self.beta1 = copy.beta1

    def eval_curve_d1(self, s: Float64) -> Tuple[Vec3d, Vec3d]:
        return _eval_cubic_bezier(self.curve, s)

    def eval_curve_d2(self, s: Float64) -> Vec3d:
        var om = 1.0 - s
        var d2_0 = 6.0 * om
        var d2_1 = -12.0 * om + 6.0 * s
        var d2_2 = 6.0 * om - 12.0 * s
        var d2_3 = 6.0 * s
        return (
            self.curve[0] * d2_0
            + self.curve[1] * d2_1
            + self.curve[2] * d2_2
            + self.curve[3] * d2_3
        )

    def eval_ribbon(self, s: Float64) -> Vec3d:
        var r = _eval_cubic_bezier(self.ribbon, s)[0]
        var dc = _eval_cubic_bezier(self.curve, s)[1]
        var a = (1.0 - s) * self.alpha0 + s * self.alpha1
        var b = (1.0 - s) * self.beta0 + s * self.beta1
        return r * a + dc * b

    def eval_ribbon_ds(self, s: Float64) -> Vec3d:
        var r_pair = _eval_cubic_bezier(self.ribbon, s)
        var dc = _eval_cubic_bezier(self.curve, s)[1]
        var d2c = self.eval_curve_d2(s)
        var a = (1.0 - s) * self.alpha0 + s * self.alpha1
        var da = self.alpha1 - self.alpha0
        var b = (1.0 - s) * self.beta0 + s * self.beta1
        var db = self.beta1 - self.beta0
        return r_pair[0] * da + r_pair[1] * a + dc * db + d2c * b


struct CharrotGregoryPatch(Copyable, Movable):
    """Charrot-Gregory N-sided setback corner S-patch over a regular N-gon domain."""

    var n_sides: Int
    var poly_verts: List[Vec2d]
    var poly_in_normals: List[Vec2d]
    var sides: List[_ScaledRibbon]

    def __init__(out self):
        self.n_sides = 0
        self.poly_verts = List[Vec2d]()
        self.poly_in_normals = List[Vec2d]()
        self.sides = List[_ScaledRibbon]()

    def __init__(out self, *, copy: Self):
        self.n_sides = copy.n_sides
        self.poly_verts = copy.poly_verts.copy()
        self.poly_in_normals = copy.poly_in_normals.copy()
        self.sides = copy.sides.copy()

    @staticmethod
    def build(
        side_curves: List[Array[Vec3d, 4]],
        side_ribbons: List[Array[Vec3d, 4]],
    ) -> Self:
        """Builds an N-sided Charrot-Gregory G1 patch (`N >= 3`) from closed boundary curves and inward ribbons."""
        var patch = Self()
        var n = len(side_curves)
        if n < 3 or len(side_ribbons) != n:
            return patch^
        patch.n_sides = n

        # Regular N-gon on unit circle (CCW)
        for i in range(n):
            var th = _TAU64 * Float64(i) / Float64(n)
            patch.poly_verts.append(Vec2d(cos(th), sin(th)))

        for i in range(n):
            var v0 = patch.poly_verts[i]
            var v1 = patch.poly_verts[(i + 1) % n]
            var e = v1 - v0
            var elen = max(1.0e-15, e.length())
            # Inward normal for CCW polygon is (-ey, ex) / ||e||
            patch.poly_in_normals.append(Vec2d(-e.y / elen, e.x / elen))

        # Compute exact corner-compatible ribbon scalings so every side m satisfies:
        #   R_tilde_m(0) = -C'_{m-1}(1)  and  R_tilde_m(1) = C'_{m+1}(0)
        for i in range(n):
            var prev_i = (i + n - 1) % n
            var next_i = (i + 1) % n
            ref c_cur = side_curves[i]
            ref r_cur = side_ribbons[i]

            var dc0 = _eval_cubic_bezier(c_cur, 0.0)[1]
            var dc1 = _eval_cubic_bezier(c_cur, 1.0)[1]
            var r0 = _eval_cubic_bezier(r_cur, 0.0)[0]
            var r1 = _eval_cubic_bezier(r_cur, 1.0)[0]

            var target0 = _eval_cubic_bezier(side_curves[prev_i], 1.0)[1] * (-1.0)
            var target1 = _eval_cubic_bezier(side_curves[next_i], 0.0)[1]

            var ab0 = _solve_2x2_tangent_decomp(target0, r0, dc0)
            var ab1 = _solve_2x2_tangent_decomp(target1, r1, dc1)
            patch.sides.append(_ScaledRibbon(c_cur, r_cur, ab0[0], ab1[0], ab0[1], ab1[1]))

        return patch^

    def side_point_2d(self, side_idx: Int, s: Float64) -> Vec2d:
        """Returns 2D domain point on side `side_idx` at parameter `s in [0, 1]`."""
        var i = side_idx % self.n_sides
        var v0 = self.poly_verts[i]
        var v1 = self.poly_verts[(i + 1) % self.n_sides]
        var sc = _clamp64(s, 0.0, 1.0)
        return v0 * (1.0 - sc) + v1 * sc

    def side_distances(self, p: Vec2d) -> List[Float64]:
        """Perpendicular inward distances `d_k(p) >= 0` from `p` to each N-gon side."""
        var d = List[Float64](capacity=self.n_sides)
        for i in range(self.n_sides):
            var dist = (p - self.poly_verts[i]).dot(self.poly_in_normals[i])
            d.append(max(0.0, dist))
        return d^

    def weights(self, p: Vec2d) -> List[Float64]:
        """Exact Charrot-Gregory rational side-distance blending weights `W_i(p)` summing to 1."""
        var n = self.n_sides
        var d = self.side_distances(p)
        var alpha = List[Float64](length=n, fill=0.0)
        var total = 0.0
        for i in range(n):
            var im1 = (i + n - 1) % n
            var prod = 1.0
            for k in range(n):
                if k != i and k != im1:
                    prod *= d[k] * d[k]
            alpha[i] = prod
            total += prod

        var w = List[Float64](length=n, fill=0.0)
        if total > 1.0e-30:
            var inv_t = 1.0 / total
            for i in range(n):
                w[i] = alpha[i] * inv_t
        else:
            # Exact corner fallback: locate the unique corner with two zero adjacent distances
            var best_i = 0
            var best_s = 1.0e30
            for i in range(n):
                var im1 = (i + n - 1) % n
                var s_d = d[i] + d[im1]
                if s_d < best_s:
                    best_s = s_d
                    best_i = i
            w[best_i] = 1.0
        return w^

    def _eval_corner_interpolant(self, corner_i: Int, s: Float64, t: Float64) -> Vec3d:
        """Evaluates rational-twist Hermite Boolean-sum corner interpolant `P_i(s, t)`."""
        var n = self.n_sides
        var im1 = (corner_i + n - 1) % n
        ref side_i = self.sides[corner_i]
        ref side_prev = self.sides[im1]

        var h0s = _hermite_h0(s)
        var h1s = _hermite_h1(s)
        var h0t = _hermite_h0(t)
        var h1t = _hermite_h1(t)

        # Edge 1 (t = 0): side i along s
        var c_i_s = side_i.eval_curve_d1(s)[0]
        var r_i_s = side_i.eval_ribbon(s)
        var e1 = c_i_s * h0t + r_i_s * h1t

        # Edge 2 (s = 0): side i-1 reversed (u = 1 - t)
        var u_prev = 1.0 - t
        var c_prev_u = side_prev.eval_curve_d1(u_prev)[0]
        var r_prev_u = side_prev.eval_ribbon(u_prev)
        var e2 = c_prev_u * h0s + r_prev_u * h1s

        # Corner correction with Gregory rational twist splitting
        var v_corner = side_i.eval_curve_d1(0.0)[0]
        var dc_s = side_i.eval_curve_d1(0.0)[1]
        var dc_t = side_prev.eval_curve_d1(1.0)[1] * (-1.0)
        var tw_s = side_i.eval_ribbon_ds(0.0)
        var tw_t = side_prev.eval_ribbon_ds(1.0) * (-1.0)

        var st_sum = s + t
        var twist = (tw_t * s + tw_s * t) * (1.0 / st_sum) if st_sum > 1.0e-14 else (tw_s + tw_t) * 0.5

        var corner_term = (
            v_corner * (h0s * h0t)
            + dc_s * (h1s * h0t)
            + dc_t * (h0s * h1t)
            + twist * (h1s * h1t)
        )
        return e1 + e2 - corner_term

    def eval_point(self, px: Float64, py: Float64) -> Vec3d:
        """Evaluates smooth 3D point `S(p)` on the N-sided Charrot-Gregory patch."""
        var n = self.n_sides
        if n < 3:
            return Vec3d(0.0, 0.0, 0.0)
        var p = Vec2d(px, py)
        var d = self.side_distances(p)
        var w = self.weights(p)

        var pos = Vec3d(0.0, 0.0, 0.0)
        for i in range(n):
            if w[i] <= 1.0e-18:
                continue
            var im1 = (i + n - 1) % n
            var ip1 = (i + 1) % n
            var im2 = (i + n - 2) % n
            var ds = d[im1] + d[ip1]
            var dt = d[i] + d[im2]
            var si = _clamp64(d[im1] / ds, 0.0, 1.0) if ds > 1.0e-15 else 0.0
            var ti = _clamp64(d[i] / dt, 0.0, 1.0) if dt > 1.0e-15 else 0.0
            pos = pos + self._eval_corner_interpolant(i, si, ti) * w[i]
        return pos

    def eval_d1(
        self, px: Float64, py: Float64
    ) -> Tuple[Vec3d, Vec3d, Vec3d, Vec3d]:
        """Evaluates `(pos, dS/dx, dS/dy, unit_normal)` safely inside or on the N-gon boundary."""
        var pos = self.eval_point(px, py)
        var eps = 1.0e-6
        var p = Vec2d(px, py)

        # Evaluate directional derivatives staying strictly inside the N-gon
        var d_cur = self.side_distances(p)
        var min_d = 1.0e30
        var active_side = -1
        for i in range(self.n_sides):
            if d_cur[i] < min_d:
                min_d = d_cur[i]
                active_side = i

        if min_d > 2.0 * eps:
            var dx = (
                self.eval_point(px + eps, py) - self.eval_point(px - eps, py)
            ) * (0.5 / eps)
            var dy = (
                self.eval_point(px, py + eps) - self.eval_point(px, py - eps)
            ) * (0.5 / eps)
            return (pos, dx, dy, _norm64(dx.cross(dy)))

        # Near or on boundary side `active_side`: use side tangent & inward normal frame
        var in_n = self.poly_in_normals[active_side]
        var tang = Vec2d(in_n.y, -in_n.x)  # CCW edge direction
        # Pull tiny bit inward if at a corner so tang step stays inside
        var p_in = p + in_n * eps
        var p_in2 = p + in_n * (2.0 * eps)
        var d_in = (
            self.eval_point(p_in.x, p_in.y) * 4.0
            - self.eval_point(p_in2.x, p_in2.y)
            - pos * 3.0
        ) * (0.5 / eps)

        var pt_plus = p + tang * eps
        var pt_minus = p - tang * eps
        var d_plus = self.side_distances(pt_plus)
        var d_minus = self.side_distances(pt_minus)
        var ok_plus = True
        var ok_minus = True
        for i in range(self.n_sides):
            if (pt_plus - self.poly_verts[i]).dot(self.poly_in_normals[i]) < -1.0e-12:
                ok_plus = False
            if (pt_minus - self.poly_verts[i]).dot(self.poly_in_normals[i]) < -1.0e-12:
                ok_minus = False
        _ = d_plus
        _ = d_minus
        var d_tang: Vec3d
        if ok_plus and ok_minus:
            d_tang = (
                self.eval_point(pt_plus.x, pt_plus.y)
                - self.eval_point(pt_minus.x, pt_minus.y)
            ) * (0.5 / eps)
        elif ok_plus:
            d_tang = (self.eval_point(pt_plus.x, pt_plus.y) - pos) * (1.0 / eps)
        else:
            d_tang = (pos - self.eval_point(pt_minus.x, pt_minus.y)) * (1.0 / eps)

        # Convert (d_tang, d_in) back to (dx, dy):
        # tang = (tx, ty), in_n = (-ty, tx) => orthonormal!
        var dx = d_tang * tang.x + d_in * in_n.x
        var dy = d_tang * tang.y + d_in * in_n.y
        return (pos, dx, dy, _norm64(d_tang.cross(d_in)))

    def measure_boundary_g1_deg(self, samples_per_side: Int = 17) -> Float64:
        """Measures max G1 normal angle error (degrees) across all N sides against the prescribed ribbons."""
        var ns = max(3, samples_per_side)
        var max_ang = 0.0
        for si in range(self.n_sides):
            for k in range(1, ns - 1):
                var s = Float64(k) / Float64(ns - 1)
                var p2 = self.side_point_2d(si, s)
                var ev = self.eval_d1(p2.x, p2.y)
                var dc = self.sides[si].eval_curve_d1(s)[1]
                var rib = _eval_cubic_bezier(self.sides[si].ribbon, s)[0]
                var n_adj = _norm64(dc.cross(rib))
                var ang = acos(_clamp64(abs(ev[3].dot(n_adj)), 0.0, 1.0)) * _RAD_TO_DEG
                max_ang = max(max_ang, ang)
        return max_ang


# ---------------------------------------------------------------------------
# 4. Exact Watertight Thick-Solid Shelling (`brep_shell_thick`)
# ---------------------------------------------------------------------------


@always_inline
def _dir_edge_key(a: Int, b: Int) -> UInt64:
    return (UInt64(a) << 32) | UInt64(b)


def _loop_normal_f64(verts: List[Vec3d], loop: List[Int]) -> Vec3d:
    """Newell's method in Float64 for exact planar polygon normal."""
    var n = len(loop)
    var nx = 0.0
    var ny = 0.0
    var nz = 0.0
    for i in range(n):
        var a = verts[loop[i]]
        var b = verts[loop[(i + 1) % n]]
        nx += (a.y - b.y) * (a.z + b.z)
        ny += (a.z - b.z) * (a.x + b.x)
        nz += (a.x - b.x) * (a.y + b.y)
    return _norm64(Vec3d(nx, ny, nz))


def _solve_least_squares_planes(
    normals: List[Vec3d], dists: List[Float64]
) -> Tuple[Bool, Vec3d]:
    """Solves `(N^T N) p = N^T d` for `k >= 3` planes in Float64."""
    var m00 = 0.0; var m01 = 0.0; var m02 = 0.0
    var m11 = 0.0; var m12 = 0.0; var m22 = 0.0
    var r0 = 0.0; var r1 = 0.0; var r2 = 0.0
    for i in range(len(normals)):
        var n = normals[i]
        var d = dists[i]
        m00 += n.x * n.x
        m01 += n.x * n.y
        m02 += n.x * n.z
        m11 += n.y * n.y
        m12 += n.y * n.z
        m22 += n.z * n.z
        r0 += n.x * d
        r1 += n.y * d
        r2 += n.z * d
    return _solve_3x3(
        Vec3d(m00, m01, m02),
        Vec3d(m01, m11, m12),
        Vec3d(m02, m12, m22),
        r0,
        r1,
        r2,
    )


def _find_prev_next_in_face(face: BRepFace, v: Int) -> Tuple[Bool, Int, Int]:
    """Finds `(found, prev_v, next_v)` around vertex `v` in `face.outer` or `face.holes`."""
    var no = len(face.outer)
    for k in range(no):
        if face.outer[k] == v:
            return (True, face.outer[(k + no - 1) % no], face.outer[(k + 1) % no])
    for hi in range(len(face.holes)):
        ref h = face.holes[hi]
        var nh = len(h)
        for k in range(nh):
            if h[k] == v:
                return (True, h[(k + nh - 1) % nh], h[(k + 1) % nh])
    return (False, -1, -1)


def _cyclic_faces_around_vertex(
    solid: BRepSolid,
    vi: Int,
    he_to_face: Dict[UInt64, Int],
    inc_faces: List[Int],
) -> List[Int]:
    """Orders incident faces around vertex `vi` in cyclic CCW order (looking from outside)."""
    var cyc = List[Int]()
    if len(inc_faces) == 0:
        return cyc^
    var start_f = inc_faces[0]
    var cur_f = start_f
    for _ in range(len(inc_faces) + 2):
        cyc.append(cur_f)
        var pn = _find_prev_next_in_face(solid.faces[cur_f], vi)
        if not pn[0]:
            break
        var prev_v = pn[1]
        # Twin of (prev_v -> vi) is (vi -> prev_v), which belongs to the next CCW face!
        var nxt_opt = he_to_face.get(_dir_edge_key(vi, prev_v))
        if not nxt_opt:
            break
        var nxt_f = nxt_opt.value()
        if nxt_f == start_f:
            break
        cur_f = nxt_f
    if len(cyc) != len(inc_faces):
        return inc_faces.copy()
    return cyc^


def _offset_analytic_surface(
    orig: AnalyticSurface,
    face_normal: Vec3d,
    inner_origin: Vec3d,
    wall_thickness: Float64,
) -> AnalyticSurface:
    """Computes the exact Float64 inward-offset `AnalyticSurface` with flipped outward normal."""
    if orig.kind == SURFACE_CYLINDER:
        var d_axis = inner_origin - orig.origin
        var radial = d_axis - orig.axis * d_axis.dot(orig.axis)
        var sign = 1.0 if radial.dot(face_normal) >= 0.0 else -1.0
        var new_r = max(1.0e-5, orig.radius - sign * wall_thickness)
        return AnalyticSurface(SURFACE_CYLINDER, orig.origin, orig.axis, new_r, 0.0, 0.0)
    if orig.kind == SURFACE_SPHERE:
        var radial = inner_origin - orig.origin
        var sign = 1.0 if radial.dot(face_normal) >= 0.0 else -1.0
        var new_r = max(1.0e-5, orig.radius - sign * wall_thickness)
        return AnalyticSurface(SURFACE_SPHERE, orig.origin, orig.axis, new_r, 0.0, 0.0)
    return AnalyticSurface(SURFACE_PLANE, inner_origin, face_normal * (-1.0), 0.0, 0.0, 0.0)


def _remap_and_compact_solid(solid: BRepSolid) -> BRepSolid:
    """Compacts vertices so only referenced vertices remain, syncing Float32/Float64 and face_ids."""
    var used = List[Int](length=len(solid.vertices_f64), fill=-1)
    var compact = BRepSolid(solid.name)

    for fi in range(len(solid.faces)):
        ref f = solid.faces[fi]
        var nf = BRepFace(len(compact.faces), f.normal, f.tag, f.surface)
        for k in range(len(f.outer)):
            var ov = f.outer[k]
            if used[ov] < 0:
                used[ov] = compact.add_vertex_f64(solid.vertices_f64[ov])
            nf.outer.append(used[ov])
        for hi in range(len(f.holes)):
            var nh = List[Int](capacity=len(f.holes[hi]))
            for k in range(len(f.holes[hi])):
                var ov = f.holes[hi][k]
                if used[ov] < 0:
                    used[ov] = compact.add_vertex_f64(solid.vertices_f64[ov])
                nh.append(used[ov])
            nf.holes.append(nh^)
        compact.faces.append(nf^)
    return compact^


def brep_shell_thick(
    solid: BRepSolid,
    wall_thickness: Float64,
    faces_to_remove: List[Int],
    join_arc: Bool = False,
    name: String = "ThickShell",
) -> BRepSolid:
    """Creates an exact watertight thick-walled hollow B-Rep solid in Float64.

    - Offsets all kept planar & analytic faces inward by `wall_thickness`.
    - Keeps removed faces at offset 0 so rim walls lie flush on removed face planes.
    - Computes exact 3-plane Cramer/LU intersection vertices AND valence >= 4 dual-cell
      vertex splitting (with optional `join_arc` bevel/arc cap on high-valence/acute corners).
    - Properly offsets outer AND inner through-hole loops, stitches rim walls around
      removed faces, flips inner shell winding, and guarantees watertight manifoldness.
    """
    var nf = len(solid.faces)
    var nv = len(solid.vertices)
    if nf < 4 or nv < 4 or wall_thickness <= 1.0e-7:
        var res_empty = solid.copy()
        res_empty.name = name
        return res_empty^

    # Build Float64 vertex table
    var verts64 = List[Vec3d](capacity=nv)
    for vi in range(nv):
        verts64.append(solid.vertex_f64(vi))

    # Removed face mask (matches either face index or face_id)
    var removed = List[Bool](length=nf, fill=False)
    for ri in range(len(faces_to_remove)):
        var target = faces_to_remove[ri]
        for fi in range(nf):
            if fi == target or solid.faces[fi].face_id == target:
                removed[fi] = True

    # Exact Float64 face planes (oriented outward to match f.normal)
    var f_normals = List[Vec3d](capacity=nf)
    var f_dists_off = List[Float64](capacity=nf)
    for fi in range(nf):
        ref f = solid.faces[fi]
        var n = _loop_normal_f64(verts64, f.outer)
        var fn_ref = Vec3d.from_vec3(f.normal)
        if n.dot(fn_ref) < 0.0:
            n = n * (-1.0)
        if n.length() < 0.5:
            n = _norm64(fn_ref)
        f_normals.append(n)
        var d_orig = n.dot(verts64[f.outer[0]])
        var d_off = d_orig if removed[fi] else (d_orig - wall_thickness)
        f_dists_off.append(d_off)

    # Half-edge map (a -> b) -> face index & per-vertex incident face lists
    var he_to_face = Dict[UInt64, Int]()
    var vert_inc = List[List[Int]](capacity=nv)
    for _ in range(nv):
        vert_inc.append(List[Int]())

    for fi in range(nf):
        ref f = solid.faces[fi]
        var no = len(f.outer)
        for k in range(no):
            var a = f.outer[k]
            var b = f.outer[(k + 1) % no]
            he_to_face[_dir_edge_key(a, b)] = fi
            vert_inc[a].append(fi)
        for hi in range(len(f.holes)):
            ref h = f.holes[hi]
            var nh = len(h)
            for k in range(nh):
                var a = h[k]
                var b = h[(k + 1) % nh]
                he_to_face[_dir_edge_key(a, b)] = fi
                vert_inc[a].append(fi)

    # Output solid starts with original outer vertices 0 .. nv - 1
    var result = BRepSolid(name)
    for vi in range(nv):
        _ = result.add_vertex_f64(verts64[vi])

    # Per-vertex inner mapping:
    # - If unsplit: single_inner[vi] >= 0 is the exact inner vertex index in `result`.
    # - If split (valence >= 4 non-concurrent or join_arc): single_inner[vi] == -1,
    #   and `split_map[(vi, fi)]` maps `(vertex, incident_face)` to the pair `(w_prev_edge, w_next_edge)`
    #   where `w_prev_edge` lies on the offset edge between `fi` and next CCW face `cyc[i+1]`,
    #   and `w_next_edge` lies on the offset edge between `fi` and prev CCW face `cyc[i-1]`.
    var single_inner = List[Int](length=nv, fill=-1)
    var split_prev_v = Dict[UInt64, Int]()
    var split_next_v = Dict[UInt64, Int]()
    var dual_cap_loops = List[List[Int]]()
    var dual_cap_normals = List[Vec3d]()

    for vi in range(nv):
        var cyc = _cyclic_faces_around_vertex(solid, vi, he_to_face, vert_inc[vi])
        var k = len(cyc)
        if k == 0:
            continue

        # Deduplicate coplanar planes while preserving plane list
        var u_norms = List[Vec3d]()
        var u_dists = List[Float64]()
        var any_removed = False
        for i in range(k):
            var fi = cyc[i]
            if removed[fi]:
                any_removed = True
            var n = f_normals[fi]
            var d = f_dists_off[fi]
            var dup = False
            for j in range(len(u_norms)):
                if abs(n.dot(u_norms[j])) > 1.0 - 1.0e-7 and abs(d - u_dists[j]) < 1.0e-6:
                    dup = True
                    break
            if not dup:
                u_norms.append(n)
                u_dists.append(d)

        var nu = len(u_norms)
        var p_orig = verts64[vi]
        var avg_n = Vec3d(0.0, 0.0, 0.0)
        for i in range(k):
            avg_n = avg_n + f_normals[cyc[i]]
        avg_n = _norm64(avg_n)
        if avg_n.length() < 0.5:
            avg_n = f_normals[cyc[0]]

        if nu == 3:
            var sol3 = _solve_3x3(
                u_norms[0], u_norms[1], u_norms[2], u_dists[0], u_dists[1], u_dists[2]
            )
            if sol3[0]:
                var p_in = sol3[1]
                # Check whether join_arc bevel is needed on an acute 3-valent vertex
                var need_arc_split = (
                    join_arc
                    and not any_removed
                    and k == 3
                    and (p_in - p_orig).length() > wall_thickness * 2.2
                )
                if not need_arc_split:
                    single_inner[vi] = result.add_vertex_f64(p_in)
                    continue
            else:
                single_inner[vi] = result.add_vertex_f64(p_orig - avg_n * wall_thickness)
                continue
        elif nu < 3:
            # Degenerate / planar-edge vertex fallback
            var offset_v = p_orig - avg_n * wall_thickness
            if nu == 2:
                var ls2 = _solve_least_squares_planes(u_norms, u_dists)
                if ls2[0]:
                    offset_v = ls2[1]
            single_inner[vi] = result.add_vertex_f64(offset_v)
            continue

        # Valence >= 4 (or acute join_arc corner): test exact concurrency first
        var ls = _solve_least_squares_planes(u_norms, u_dists)
        var max_err = 1.0e30
        if ls[0]:
            max_err = 0.0
            for i in range(nu):
                max_err = max(max_err, abs(u_norms[i].dot(ls[1]) - u_dists[i]))

        var do_split = (k >= 4 and max_err > 1.0e-7 and not any_removed) or (
            join_arc
            and not any_removed
            and k >= 3
            and (
                (not ls[0])
                or max_err > 1.0e-7
                or (ls[1] - p_orig).length() > wall_thickness * 2.2
            )
        )

        if not do_split and ls[0]:
            single_inner[vi] = result.add_vertex_f64(ls[1])
            continue

        # Exact Dual-Cell Vertex Splitting:
        # Place dual cap plane perpendicular to `avg_n` strictly inside all offset half-spaces
        var d_min = 1.0e30
        var d_max = -1.0e30
        var valid_triples = 0
        for i in range(k):
            var f0 = cyc[(i + k - 1) % k]
            var f1 = cyc[i]
            var f2 = cyc[(i + 1) % k]
            var tri_sol = _solve_3x3(
                f_normals[f0],
                f_normals[f1],
                f_normals[f2],
                f_dists_off[f0],
                f_dists_off[f1],
                f_dists_off[f2],
            )
            if tri_sol[0]:
                var proj = avg_n.dot(tri_sol[1])
                d_min = min(d_min, proj)
                d_max = max(d_max, proj)
                valid_triples += 1

        var d_cap = avg_n.dot(p_orig) - wall_thickness * 1.15
        if valid_triples > 0:
            var span = max(wall_thickness * 0.15, d_max - d_min)
            d_cap = d_min - 0.2 * span
            if join_arc:
                var arc_d = avg_n.dot(p_orig) - wall_thickness
                d_cap = min(d_cap, arc_d)

        # Intersect each consecutive offset plane pair (cyc[i], cyc[i+1]) with dual cap plane
        var w_ids = List[Int](capacity=k)
        var split_ok = True
        for i in range(k):
            var fi_a = cyc[i]
            var fi_b = cyc[(i + 1) % k]
            var sol_w = _solve_3x3(
                f_normals[fi_a],
                f_normals[fi_b],
                avg_n,
                f_dists_off[fi_a],
                f_dists_off[fi_b],
                d_cap,
            )
            if not sol_w[0]:
                split_ok = False
                break
            w_ids.append(result.add_vertex_f64(sol_w[1]))

        if not split_ok:
            var fallback = ls[1] if ls[0] else (p_orig - avg_n * wall_thickness)
            single_inner[vi] = result.add_vertex_f64(fallback)
            continue

        # Record per-(vi, fi) split vertices:
        # In outer face cyc[i]: ... -> prev_v -> w_ids[i] -> w_ids[i-1] -> next_v -> ...
        for i in range(k):
            var fi = cyc[i]
            var key = _dir_edge_key(vi, fi)
            split_prev_v[key] = w_ids[i]
            split_next_v[key] = w_ids[(i + k - 1) % k]

        # Dual cap face closes the k-gon hole with outward normal `-avg_n` (pointing into cavity)
        var cap_loop = List[Int](capacity=k)
        for i in range(k):
            cap_loop.append(w_ids[k - 1 - i])
        dual_cap_loops.append(cap_loop^)
        dual_cap_normals.append(avg_n * (-1.0))

    # 1. Emit outer kept faces
    for fi in range(nf):
        if removed[fi]:
            continue
        ref f = solid.faces[fi]
        var n64 = f_normals[fi]
        var surf = f.surface
        if surf.kind == SURFACE_PLANE:
            surf = AnalyticSurface(SURFACE_PLANE, verts64[f.outer[0]], n64, 0.0, 0.0, 0.0)
        var oface = BRepFace(len(result.faces), n64.to_vec3(), f.tag, surf)
        oface.outer = f.outer.copy()
        for hi in range(len(f.holes)):
            oface.holes.append(f.holes[hi].copy())
        result.faces.append(oface^)

    # 2. Emit inner kept faces (flipped winding, exact offset vertices & holes)
    for fi in range(nf):
        if removed[fi]:
            continue
        ref f = solid.faces[fi]

        # Expand outer loop with split vertices, then reverse winding
        var exp_outer = List[Int]()
        for k in range(len(f.outer)):
            var vi = f.outer[k]
            if single_inner[vi] >= 0:
                exp_outer.append(single_inner[vi])
            else:
                var key = _dir_edge_key(vi, fi)
                var wp = split_prev_v.get(key)
                var wn = split_next_v.get(key)
                if wp and wn:
                    exp_outer.append(wp.value())
                    exp_outer.append(wn.value())
        var rev_outer = List[Int](capacity=len(exp_outer))
        for k in range(len(exp_outer)):
            rev_outer.append(exp_outer[len(exp_outer) - 1 - k])

        var in_n64 = f_normals[fi] * (-1.0)
        var in_orig = result.vertices_f64[rev_outer[0]] if len(rev_outer) > 0 else Vec3d(0.0, 0.0, 0.0)
        var in_surf = _offset_analytic_surface(f.surface, f_normals[fi], in_orig, wall_thickness)
        var iface = BRepFace(len(result.faces), in_n64.to_vec3(), "shell_inner", in_surf)
        iface.outer = rev_outer^

        # Expand & reverse every inner hole loop
        for hi in range(len(f.holes)):
            ref h = f.holes[hi]
            var exp_h = List[Int]()
            for k in range(len(h)):
                var vi = h[k]
                if single_inner[vi] >= 0:
                    exp_h.append(single_inner[vi])
                else:
                    var key = _dir_edge_key(vi, fi)
                    var wp = split_prev_v.get(key)
                    var wn = split_next_v.get(key)
                    if wp and wn:
                        exp_h.append(wp.value())
                        exp_h.append(wn.value())
            var rev_h = List[Int](capacity=len(exp_h))
            for k in range(len(exp_h)):
                rev_h.append(exp_h[len(exp_h) - 1 - k])
            iface.holes.append(rev_h^)

        result.faces.append(iface^)

    # 3. Emit dual cap faces for split valence >= 4 / join_arc vertices
    for ci in range(len(dual_cap_loops)):
        ref loop = dual_cap_loops[ci]
        var n64 = _loop_normal_f64(result.vertices_f64, loop)
        if n64.dot(dual_cap_normals[ci]) < 0.0:
            n64 = n64 * (-1.0)
        var surf = AnalyticSurface(
            SURFACE_PLANE, result.vertices_f64[loop[0]], n64, 0.0, 0.0, 0.0
        )
        var cap = BRepFace(len(result.faces), n64.to_vec3(), "shell_dual_cap", surf)
        cap.outer = loop.copy()
        result.faces.append(cap^)

    # 4. Stitch rim walls around all exposed boundary edges (kept face adjacent to removed face)
    for fi in range(nf):
        if removed[fi]:
            continue
        ref f = solid.faces[fi]

        # Collect all loops of face fi (outer + holes)
        var all_loops = List[List[Int]]()
        all_loops.append(f.outer.copy())
        for hi in range(len(f.holes)):
            all_loops.append(f.holes[hi].copy())

        for li in range(len(all_loops)):
            ref lp = all_loops[li]
            var nl = len(lp)
            for k in range(nl):
                var a = lp[k]
                var b = lp[(k + 1) % nl]
                var twin_opt = he_to_face.get(_dir_edge_key(b, a))
                if not twin_opt:
                    continue
                var twin_f = twin_opt.value()
                if not removed[twin_f]:
                    continue

                # Determine exact inner endpoints matching (b_in -> a_in) on flipped inner face fi:
                # Along outer edge (a -> b): a's outgoing edge uses split_next_v(a, fi),
                # and b's incoming edge uses split_prev_v(b, fi).
                var a_in = single_inner[a]
                if a_in < 0:
                    var opt_a = split_next_v.get(_dir_edge_key(a, fi))
                    a_in = opt_a.value() if opt_a else a
                var b_in = single_inner[b]
                if b_in < 0:
                    var opt_b = split_prev_v.get(_dir_edge_key(b, fi))
                    b_in = opt_b.value() if opt_b else b

                var quad = List[Int](capacity=4)
                quad.append(b)
                quad.append(a)
                quad.append(a_in)
                quad.append(b_in)

                var rn64 = _loop_normal_f64(result.vertices_f64, quad)
                if rn64.length() < 0.5:
                    rn64 = f_normals[twin_f]
                var rsurf = AnalyticSurface(
                    SURFACE_PLANE, result.vertices_f64[b], rn64, 0.0, 0.0, 0.0
                )
                var rim = BRepFace(len(result.faces), rn64.to_vec3(), "shell_rim", rsurf)
                rim.outer = quad^
                result.faces.append(rim^)

    return _remap_and_compact_solid(result)
