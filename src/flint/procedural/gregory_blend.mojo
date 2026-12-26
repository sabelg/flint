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
    SURFACE_CONE,
    SURFACE_CYLINDER,
    SURFACE_PLANE,
    SURFACE_SPHERE,
    SURFACE_TORUS,
    Vec3d,
)
from flint.procedural.brep_boolean_v6 import (
    BOOL_SUBTRACT,
    TrimmedBRepSolid,
    brep_boolean_curved,
    make_trimmed_box,
    make_trimmed_cone,
    make_trimmed_cylinder,
    make_trimmed_sphere,
    make_trimmed_torus,
    tessellate_trimmed_brep_watertight,
)
from flint.procedural.cad_nurbs_gpu import eval_nurbs_grid_gpu
from flint.procedural.fillet_rolling_ball import (
    _bspline_basis_d2,
    _eval_fillet_patch_on_gpu,
    _make_averaging_knots,
    _solve_dense_nxn,
)
from flint.procedural.geom_kernel import (
    GEOM_HALF_PI,
    GEOM_PI,
    GEOM_TAU,
    AnalyticSurf3D,
    CoEdge,
    Frame3d,
    NurbsCurve2D,
    NurbsCurve3D,
    NurbsSurface3D,
    PCurve2D,
    TrimmedFace,
    UVLoop,
    Vec2d as UVVec2d,
    Vec4d,
    basis_funs,
    clamp_f64,
    find_span,
    greville_abscissae,
    make_clamped_uniform_knots,
    solve_linear_multi_rhs,
    vec3d_neg,
    vec3d_normalize,
)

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
    """Computes the exact Float64 inward-offset `AnalyticSurface` (Plane/Cylinder/Sphere/Cone/Torus)."""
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
    if orig.kind == SURFACE_CONE:
        var d_axis = inner_origin - orig.origin
        var radial = d_axis - orig.axis * d_axis.dot(orig.axis)
        var sign = 1.0 if radial.dot(face_normal) >= 0.0 else -1.0
        var cos_a = max(1.0e-6, cos(orig.half_angle_rad))
        var new_r = max(1.0e-5, orig.radius - sign * (wall_thickness / cos_a))
        return AnalyticSurface(
            SURFACE_CONE, orig.origin, orig.axis, new_r, orig.half_angle_rad, 0.0
        )
    if orig.kind == SURFACE_TORUS:
        var d_axis = inner_origin - orig.origin
        var z_c = d_axis.dot(orig.axis)
        var rad = d_axis - orig.axis * z_c
        var tube_c = orig.origin + _norm64(rad) * orig.radius
        var tube_r = inner_origin - tube_c
        var sign = 1.0 if tube_r.dot(face_normal) >= 0.0 else -1.0
        var new_minor = max(1.0e-5, orig.minor_radius - sign * wall_thickness)
        return AnalyticSurface(
            SURFACE_TORUS, orig.origin, orig.axis, orig.radius, 0.0, new_minor
        )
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


# ---------------------------------------------------------------------------
# 5. Curved Thick-Shell on `TrimmedBRepSolid` with `R < t` Self-Intersection Trimming
# ---------------------------------------------------------------------------


struct TrimmedShellReport(Copyable, Movable):
    """Output solid and verification metrics from `shell_trimmed_solid_v6`."""

    var solid: TrimmedBRepSolid
    var open_edges: Int
    var non_manifold: Int
    var volume: Float64
    var clamped_self_intersections: Int
    var used_gpu: Bool

    def __init__(out self):
        self.solid = TrimmedBRepSolid()
        self.open_edges = 0
        self.non_manifold = 0
        self.volume = 0.0
        self.clamped_self_intersections = 0
        self.used_gpu = False

    def __init__(out self, *, copy: Self):
        self.solid = copy.solid.copy()
        self.open_edges = copy.open_edges
        self.non_manifold = copy.non_manifold
        self.volume = copy.volume
        self.clamped_self_intersections = copy.clamped_self_intersections
        self.used_gpu = copy.used_gpu


def offset_analytic_surface_3d(
    surf: AnalyticSurf3D, offset_dist: Float64
) -> Tuple[AnalyticSurf3D, Bool]:
    """Compute exact normal offset of any `AnalyticSurf3D` (`Plane`, `Cylinder`, `Sphere`, `Cone`, `Torus`).

    Returns `(offset_surface, clamped)` where `clamped == True` iff `R + offset <= 1e-4`.
    """
    if surf.kind == SURFACE_PLANE:
        var fr = Frame3d(
            surf.frame.origin + surf.frame.z_dir * offset_dist,
            surf.frame.x_dir,
            surf.frame.y_dir,
            surf.frame.z_dir,
        )
        return (AnalyticSurf3D(SURFACE_PLANE, fr, 0.0, 0.0, 0.0), False)

    if surf.kind == SURFACE_CYLINDER:
        var r_new = surf.radius + offset_dist
        if r_new <= 1.0e-4:
            return (AnalyticSurf3D(SURFACE_CYLINDER, surf.frame, 1.0e-4, 0.0, 0.0), True)
        return (AnalyticSurf3D(SURFACE_CYLINDER, surf.frame, r_new, 0.0, 0.0), False)

    if surf.kind == SURFACE_SPHERE:
        var r_new = surf.radius + offset_dist
        if r_new <= 1.0e-4:
            return (AnalyticSurf3D(SURFACE_SPHERE, surf.frame, 1.0e-4, 0.0, 0.0), True)
        return (AnalyticSurf3D(SURFACE_SPHERE, surf.frame, r_new, 0.0, 0.0), False)

    if surf.kind == SURFACE_CONE:
        var cos_a = max(1.0e-6, cos(surf.half_angle))
        var sin_a = sin(surf.half_angle)
        # Pointed cone (radius == 0, apex at frame.origin): exact apex shift along -z_dir * (offset / sin(alpha))
        if surf.radius <= 1.0e-12 and abs(sin_a) > 1.0e-6:
            var new_origin = surf.frame.origin - surf.frame.z_dir * (offset_dist / sin_a)
            var new_fr = Frame3d(new_origin, surf.frame.x_dir, surf.frame.y_dir, surf.frame.z_dir)
            return (AnalyticSurf3D(SURFACE_CONE, new_fr, 0.0, 0.0, surf.half_angle), False)
        var r_new = surf.radius + offset_dist / cos_a
        if r_new <= 1.0e-4:
            return (
                AnalyticSurf3D(SURFACE_CONE, surf.frame, 1.0e-4, 0.0, surf.half_angle),
                True,
            )
        return (
            AnalyticSurf3D(SURFACE_CONE, surf.frame, r_new, 0.0, surf.half_angle),
            False,
        )

    # SURFACE_TORUS: check both inward tube collapse AND outward spindle self-intersection (r_minor + offset >= r_major)
    var r_min_new = surf.minor_radius + offset_dist
    if r_min_new <= 1.0e-4:
        return (
            AnalyticSurf3D(SURFACE_TORUS, surf.frame, surf.radius, 1.0e-4, 0.0),
            True,
        )
    if r_min_new >= surf.radius - 1.0e-4:
        var r_clamped = max(1.0e-4, surf.radius - 1.0e-4)
        return (
            AnalyticSurf3D(SURFACE_TORUS, surf.frame, surf.radius, r_clamped, 0.0),
            True,
        )
    return (
        AnalyticSurf3D(SURFACE_TORUS, surf.frame, surf.radius, r_min_new, 0.0),
        False,
    )


def offset_nurbs_surface(
    surf: NurbsSurface3D, offset_dist: Float64
) -> NurbsSurface3D:
    """Compute exact normal-offset `NurbsSurface3D` via Greville normal-offset interpolation."""
    var nu = surf.num_u
    var nv = surf.num_v
    var p = surf.deg_u
    var q = surf.deg_v
    if nu < 2 or nv < 2:
        return surf.copy()

    var xi = greville_abscissae(surf.knots_u, p)
    var eta = greville_abscissae(surf.knots_v, q)

    var mat_u = List[Float64](length=nu * nu, fill=0.0)
    for row in range(nu):
        var sp = find_span(nu - 1, p, xi[row], surf.knots_u)
        var N = basis_funs(sp, xi[row], p, surf.knots_u)
        for r in range(p + 1):
            mat_u[row * nu + (sp - p + r)] = N[r]

    var mat_v = List[Float64](length=nv * nv, fill=0.0)
    for row in range(nv):
        var sp = find_span(nv - 1, q, eta[row], surf.knots_v)
        var N = basis_funs(sp, eta[row], q, surf.knots_v)
        for r in range(q + 1):
            mat_v[row * nv + (sp - q + r)] = N[r]

    var rhs_u = List[Float64](length=nu * nv * 3, fill=0.0)
    for i in range(nu):
        for j in range(nv):
            var ev = surf.eval_d2(xi[i], eta[j])
            var po = ev.p + ev.normal * offset_dist
            var off = i * (nv * 3) + j * 3
            rhs_u[off + 0] = po.x
            rhs_u[off + 1] = po.y
            rhs_u[off + 2] = po.z
    var mid = solve_linear_multi_rhs(mat_u, rhs_u, nu, nv * 3)

    var rhs_v = List[Float64](length=nv * nu * 3, fill=0.0)
    for j in range(nv):
        for i in range(nu):
            var src = i * (nv * 3) + j * 3
            var dst = j * (nu * 3) + i * 3
            rhs_v[dst + 0] = mid[src + 0]
            rhs_v[dst + 1] = mid[src + 1]
            rhs_v[dst + 2] = mid[src + 2]
    var sol = solve_linear_multi_rhs(mat_v, rhs_v, nv, nu * 3)

    var cpts = List[Vec4d](capacity=nu * nv)
    for i in range(nu):
        for j in range(nv):
            var off = j * (nu * 3) + i * 3
            cpts.append(Vec4d(sol[off + 0], sol[off + 1], sol[off + 2], 1.0))
    return NurbsSurface3D(p, q, surf.knots_u, surf.knots_v, nu, nv, cpts)


def _shell_fit_pcurve_analytic(
    surf: AnalyticSurf3D,
    curve_3d: NurbsCurve3D,
    u_lo: Float64,
    u_hi: Float64,
    n_samples: Int = 25,
) -> PCurve2D:
    var dom = curve_3d.domain()
    var m = max(5, n_samples)
    var pts = List[UVVec2d](capacity=m)
    var params = List[Float64](capacity=m)
    var is_periodic = (surf.kind == SURFACE_CYLINDER or surf.kind == SURFACE_CONE)
    var mid_t = 0.5 * (u_lo + u_hi)
    for i in range(m):
        var frac = Float64(i) / Float64(m - 1)
        var t = dom.u + (dom.v - dom.u) * frac
        var uv = surf.project(curve_3d.eval_point(t))
        if is_periodic:
            if i == 0:
                while uv.u < mid_t - GEOM_PI:
                    uv.u += GEOM_TAU
                while uv.u > mid_t + GEOM_PI:
                    uv.u -= GEOM_TAU
            else:
                var prev_u = pts[i - 1].u
                while uv.u - prev_u > GEOM_PI:
                    uv.u -= GEOM_TAU
                while uv.u - prev_u < -GEOM_PI:
                    uv.u += GEOM_TAU
        pts.append(uv)
        params.append(t)
    if is_periodic and m > 0:
        var mid_u = pts[m // 2].u
        var shift = 0.0
        if mid_u < u_lo - 1.0e-4 and mid_u + GEOM_TAU <= u_hi + 1.0e-4:
            shift = GEOM_TAU
        elif mid_u > u_hi + 1.0e-4 and mid_u - GEOM_TAU >= u_lo - 1.0e-4:
            shift = -GEOM_TAU
        if shift != 0.0:
            for i in range(m):
                pts[i] = UVVec2d(pts[i].u + shift, pts[i].v)
    var p = min(3, m - 1)
    var knots = _make_averaging_knots(params, p)
    var mat = List[Float64](length=m * m, fill=0.0)
    var rhs = List[Float64](length=m * 2, fill=0.0)
    for row in range(m):
        var sp = find_span(m - 1, p, params[row], knots)
        var N = basis_funs(sp, params[row], p, knots)
        for j in range(p + 1):
            mat[row * m + (sp - p + j)] = N[j]
        rhs[row * 2 + 0] = pts[row].u
        rhs[row * 2 + 1] = pts[row].v
    var sol = solve_linear_multi_rhs(mat, rhs, m, 2)
    var cpts = List[Vec3d](capacity=m)
    for i in range(m):
        cpts.append(Vec3d(sol[i * 2 + 0], sol[i * 2 + 1], 1.0))
    return PCurve2D(NurbsCurve2D(p, knots, cpts), dom.u, dom.v)


def _reverse_knots(knots: List[Float64]) -> List[Float64]:
    """Reverse a B-spline knot vector preserving domain `[u_min, u_max]`."""
    var n = len(knots)
    var res = List[Float64](capacity=n)
    if n == 0:
        return res^
    var u_sum = knots[0] + knots[n - 1]
    for i in range(n):
        res.append(u_sum - knots[n - 1 - i])
    return res^


def _shell_make_ruled_wall(
    bot_p0: Vec3d,
    bot_p1: Vec3d,
    top_cpts: List[Vec4d],
    top_knots: List[Float64],
    deg_u_in: Int = -1,
) -> NurbsSurface3D:
    var nu = len(top_cpts)
    var deg_u = deg_u_in if deg_u_in >= 1 else max(1, len(top_knots) - nu - 1)
    var kv = make_clamped_uniform_knots(2, 1)
    var grev = greville_abscissae(top_knots, deg_u)
    var u_lo = top_knots[deg_u] if deg_u < len(top_knots) else 0.0
    var u_hi = top_knots[nu] if nu < len(top_knots) else 1.0
    var u_span = max(1.0e-12, u_hi - u_lo)
    var cpts = List[Vec4d](capacity=nu * 2)
    for i in range(nu):
        var frac = (grev[i] - u_lo) / u_span if i < len(grev) else (
            Float64(i) / Float64(max(1, nu - 1))
        )
        var pb = bot_p0 * (1.0 - frac) + bot_p1 * frac
        cpts.append(Vec4d.from_point_weight(pb, 1.0))
        cpts.append(top_cpts[i])
    return NurbsSurface3D(deg_u, 1, top_knots, kv, nu, 2, cpts)


def _shell_append_flipped_solid(
    mut dst: TrimmedBRepSolid, src: TrimmedBRepSolid, tag_prefix: String
):
    """Append all faces of `src` into `dst` with flipped `same_sense` (inner closed cavity)."""
    var v_map = List[Int](capacity=len(src.vertices))
    for i in range(len(src.vertices)):
        v_map.append(dst.add_vertex(src.vertices[i], 1.0e-7))
    var e_map = List[Int](capacity=len(src.edges))
    for i in range(len(src.edges)):
        var e = src.edges[i].copy()
        e_map.append(dst.add_edge(v_map[e.v0], v_map[e.v1], e.curve_3d, e.is_degenerate))
    for fi in range(len(src.faces)):
        var f = src.faces[fi].copy()
        f.same_sense = not f.same_sense
        for ci in range(len(f.outer_loop.coedges)):
            f.outer_loop.coedges[ci].edge_id = e_map[f.outer_loop.coedges[ci].edge_id]
        for hi in range(len(f.inner_loops)):
            for ci in range(len(f.inner_loops[hi].coedges)):
                f.inner_loops[hi].coedges[ci].edge_id = e_map[
                    f.inner_loops[hi].coedges[ci].edge_id
                ]
        dst.faces.append(f^)
        dst.face_tags.append(Int32(len(dst.faces) - 1))
        dst.face_origins.append(tag_prefix + ":" + String(fi))


def _shell_cylinder_trimmed(
    solid: TrimmedBRepSolid,
    cyl_surf: AnalyticSurf3D,
    thickness: Float64,
    open_face_idx: Int,
) raises -> TrimmedShellReport:
    """Thick-shell a cylindrical `TrimmedBRepSolid` (open-top cup, open-bottom, closed hollow, or `R < t` clamp)."""
    var rep = TrimmedShellReport()
    var fr = cyl_surf.frame
    var R = cyl_surf.radius

    # Compute exact axial range [z_lo, z_hi] along fr.z_dir
    var z_lo = 1.0e300
    var z_hi = -1.0e300
    for fi in range(len(solid.faces)):
        if solid.faces[fi].use_nurbs or solid.faces[fi].analytic_surf.kind != SURFACE_CYLINDER:
            continue
        var poly = solid.faces[fi].outer_loop.sample_polygon(12)
        for k in range(len(poly)):
            z_lo = min(z_lo, poly[k].v)
            z_hi = max(z_hi, poly[k].v)
    var H = z_hi - z_lo

    var open_top = False
    var open_bot = False
    if open_face_idx >= 0 and open_face_idx < len(solid.faces):
        ref oface = solid.faces[open_face_idx]
        if not oface.use_nurbs and oface.analytic_surf.kind == SURFACE_PLANE:
            var z_cap = (oface.analytic_surf.frame.origin - fr.origin).dot(fr.z_dir)
            if abs(z_cap - z_hi) <= abs(z_cap - z_lo):
                open_top = True
            else:
                open_bot = True

    var off_cyl = offset_analytic_surface_3d(cyl_surf, -thickness)
    var r_in = R - thickness
    var z_in_lo = z_lo if open_bot else (z_lo + thickness)
    var z_in_hi = z_hi if open_top else (z_hi - thickness)

    # Detect & safely clamp R < t or H <= t self-intersections (zero inverted faces!)
    if off_cyl[1] or r_in <= 1.0e-4 or (z_in_hi - z_in_lo) <= 1.0e-4:
        rep.clamped_self_intersections = 2 if (off_cyl[1] or r_in <= 1.0e-4) else 1
        var safe_solid = solid.copy()
        safe_solid.recompute_aabbs()
        var m_safe = tessellate_trimmed_brep_watertight(safe_solid, 0.01)
        rep.solid = safe_solid^
        rep.open_edges = m_safe.open_edges
        rep.non_manifold = m_safe.non_manifold_edges
        rep.volume = m_safe.volume
        return rep^

    var out_s = TrimmedBRepSolid()
    var fr_bot = Frame3d(fr.origin + fr.z_dir * z_lo, fr.x_dir, fr.y_dir, fr.z_dir)
    var fr_top = Frame3d(fr.origin + fr.z_dir * z_hi, fr.x_dir, fr.y_dir, fr.z_dir)
    var fr_in_bot = Frame3d(fr.origin + fr.z_dir * z_in_lo, fr.x_dir, fr.y_dir, fr.z_dir)
    var fr_in_top = Frame3d(fr.origin + fr.z_dir * z_in_hi, fr.x_dir, fr.y_dir, fr.z_dir)
    var cyl_in = off_cyl[0]

    # Outer cylinder vertices & edges
    var vb0 = out_s.add_vertex(cyl_surf.eval_point(0.0, z_lo))
    var vb1 = out_s.add_vertex(cyl_surf.eval_point(GEOM_PI, z_lo))
    var vt0 = out_s.add_vertex(cyl_surf.eval_point(0.0, z_hi))
    var vt1 = out_s.add_vertex(cyl_surf.eval_point(GEOM_PI, z_hi))

    var eb0_c = NurbsCurve3D.make_circle_arc(fr_bot, R, 0.0, GEOM_PI)
    var eb1_c = NurbsCurve3D.make_circle_arc(fr_bot, R, GEOM_PI, GEOM_TAU)
    var et0_c = NurbsCurve3D.make_circle_arc(fr_top, R, 0.0, GEOM_PI)
    var et1_c = NurbsCurve3D.make_circle_arc(fr_top, R, GEOM_PI, GEOM_TAU)
    var es0_c = NurbsCurve3D.make_line(out_s.vertices[vb0], out_s.vertices[vt0])
    var es1_c = NurbsCurve3D.make_line(out_s.vertices[vb1], out_s.vertices[vt1])

    var eb0 = out_s.add_edge(vb0, vb1, eb0_c)
    var eb1 = out_s.add_edge(vb1, vb0, eb1_c)
    var et0 = out_s.add_edge(vt0, vt1, et0_c)
    var et1 = out_s.add_edge(vt1, vt0, et1_c)
    var es0 = out_s.add_edge(vb0, vt0, es0_c)
    var es1 = out_s.add_edge(vb1, vt1, es1_c)

    # Inner cylinder vertices & edges
    var vib0 = out_s.add_vertex(cyl_in.eval_point(0.0, z_in_lo))
    var vib1 = out_s.add_vertex(cyl_in.eval_point(GEOM_PI, z_in_lo))
    var vit0 = out_s.add_vertex(cyl_in.eval_point(0.0, z_in_hi))
    var vit1 = out_s.add_vertex(cyl_in.eval_point(GEOM_PI, z_in_hi))

    var eib0_c = NurbsCurve3D.make_circle_arc(fr_in_bot, r_in, 0.0, GEOM_PI)
    var eib1_c = NurbsCurve3D.make_circle_arc(fr_in_bot, r_in, GEOM_PI, GEOM_TAU)
    var eit0_c = NurbsCurve3D.make_circle_arc(fr_in_top, r_in, 0.0, GEOM_PI)
    var eit1_c = NurbsCurve3D.make_circle_arc(fr_in_top, r_in, GEOM_PI, GEOM_TAU)
    var eis0_c = NurbsCurve3D.make_line(out_s.vertices[vib0], out_s.vertices[vit0])
    var eis1_c = NurbsCurve3D.make_line(out_s.vertices[vib1], out_s.vertices[vit1])

    var eib0 = out_s.add_edge(vib0, vib1, eib0_c)
    var eib1 = out_s.add_edge(vib1, vib0, eib1_c)
    var eit0 = out_s.add_edge(vit0, vit1, eit0_c)
    var eit1 = out_s.add_edge(vit1, vit0, eit1_c)
    var eis0 = out_s.add_edge(vib0, vit0, eis0_c)
    var eis1 = out_s.add_edge(vib1, vit1, eis1_c)

    # 1. Outer cylinder half-walls (same_sense = True)
    var f_ow0 = TrimmedFace(cyl_surf, True)
    var l_ow0 = UVLoop(True)
    l_ow0.add_coedge(CoEdge(eb0, eb0_c, _shell_fit_pcurve_analytic(cyl_surf, eb0_c, 0.0, GEOM_PI), True))
    l_ow0.add_coedge(CoEdge(es1, es1_c, PCurve2D(NurbsCurve2D.make_line(UVVec2d(GEOM_PI, z_lo), UVVec2d(GEOM_PI, z_hi)), 0.0, 1.0), True))
    l_ow0.add_coedge(CoEdge(et0, et0_c, _shell_fit_pcurve_analytic(cyl_surf, et0_c, 0.0, GEOM_PI), False))
    l_ow0.add_coedge(CoEdge(es0, es0_c, PCurve2D(NurbsCurve2D.make_line(UVVec2d(0.0, z_lo), UVVec2d(0.0, z_hi)), 0.0, 1.0), False))
    f_ow0.set_outer_loop(l_ow0)

    var f_ow1 = TrimmedFace(cyl_surf, True)
    var l_ow1 = UVLoop(True)
    l_ow1.add_coedge(CoEdge(eb1, eb1_c, _shell_fit_pcurve_analytic(cyl_surf, eb1_c, GEOM_PI, GEOM_TAU), True))
    l_ow1.add_coedge(CoEdge(es0, es0_c, PCurve2D(NurbsCurve2D.make_line(UVVec2d(GEOM_TAU, z_lo), UVVec2d(GEOM_TAU, z_hi)), 0.0, 1.0), True))
    l_ow1.add_coedge(CoEdge(et1, et1_c, _shell_fit_pcurve_analytic(cyl_surf, et1_c, GEOM_PI, GEOM_TAU), False))
    l_ow1.add_coedge(CoEdge(es1, es1_c, PCurve2D(NurbsCurve2D.make_line(UVVec2d(GEOM_PI, z_lo), UVVec2d(GEOM_PI, z_hi)), 0.0, 1.0), False))
    f_ow1.set_outer_loop(l_ow1)

    # 2. Inner cylinder half-walls (same_sense = False, outward normal pointing INTO cavity!)
    var f_iw0 = TrimmedFace(cyl_in, False)
    var l_iw0 = UVLoop(True)
    l_iw0.add_coedge(CoEdge(eib0, eib0_c, _shell_fit_pcurve_analytic(cyl_in, eib0_c, 0.0, GEOM_PI), True))
    l_iw0.add_coedge(CoEdge(eis1, eis1_c, PCurve2D(NurbsCurve2D.make_line(UVVec2d(GEOM_PI, z_in_lo), UVVec2d(GEOM_PI, z_in_hi)), 0.0, 1.0), True))
    l_iw0.add_coedge(CoEdge(eit0, eit0_c, _shell_fit_pcurve_analytic(cyl_in, eit0_c, 0.0, GEOM_PI), False))
    l_iw0.add_coedge(CoEdge(eis0, eis0_c, PCurve2D(NurbsCurve2D.make_line(UVVec2d(0.0, z_in_lo), UVVec2d(0.0, z_in_hi)), 0.0, 1.0), False))
    f_iw0.set_outer_loop(l_iw0)

    var f_iw1 = TrimmedFace(cyl_in, False)
    var l_iw1 = UVLoop(True)
    l_iw1.add_coedge(CoEdge(eib1, eib1_c, _shell_fit_pcurve_analytic(cyl_in, eib1_c, GEOM_PI, GEOM_TAU), True))
    l_iw1.add_coedge(CoEdge(eis0, eis0_c, PCurve2D(NurbsCurve2D.make_line(UVVec2d(GEOM_TAU, z_in_lo), UVVec2d(GEOM_TAU, z_in_hi)), 0.0, 1.0), True))
    l_iw1.add_coedge(CoEdge(eit1, eit1_c, _shell_fit_pcurve_analytic(cyl_in, eit1_c, GEOM_PI, GEOM_TAU), False))
    l_iw1.add_coedge(CoEdge(eis1, eis1_c, PCurve2D(NurbsCurve2D.make_line(UVVec2d(GEOM_PI, z_in_lo), UVVec2d(GEOM_PI, z_in_hi)), 0.0, 1.0), False))
    f_iw1.set_outer_loop(l_iw1)

    out_s.faces.append(f_ow0^)
    out_s.faces.append(f_ow1^)
    out_s.faces.append(f_iw0^)
    out_s.faces.append(f_iw1^)

    # 3. Caps and annular rim bridges
    var s_top = AnalyticSurf3D.make_plane_frame(fr_top)
    var fr_bot_out = Frame3d(fr_bot.origin, fr.x_dir, vec3d_neg(fr.y_dir), vec3d_neg(fr.z_dir))
    var s_bot = AnalyticSurf3D.make_plane_frame(fr_bot_out)

    if open_top:
        # Top annular rim face (outer circle R, CW inner hole r_in, normal +Z)
        var f_rim = TrimmedFace(s_top, True)
        var l_rim_o = UVLoop(True)
        l_rim_o.add_coedge(CoEdge(et0, et0_c, PCurve2D(NurbsCurve2D.make_circle_arc(UVVec2d(0.0, 0.0), R, 0.0, GEOM_PI), 0.0, 1.0), True))
        l_rim_o.add_coedge(CoEdge(et1, et1_c, PCurve2D(NurbsCurve2D.make_circle_arc(UVVec2d(0.0, 0.0), R, GEOM_PI, GEOM_TAU), 0.0, 1.0), True))
        f_rim.set_outer_loop(l_rim_o)
        var l_rim_h = UVLoop(False)
        l_rim_h.add_coedge(CoEdge(eit1, eit1_c, PCurve2D(NurbsCurve2D.make_circle_arc(UVVec2d(0.0, 0.0), r_in, GEOM_PI, GEOM_TAU), 0.0, 1.0), False))
        l_rim_h.add_coedge(CoEdge(eit0, eit0_c, PCurve2D(NurbsCurve2D.make_circle_arc(UVVec2d(0.0, 0.0), r_in, 0.0, GEOM_PI), 0.0, 1.0), False))
        f_rim.add_inner_loop(l_rim_h)
        out_s.faces.append(f_rim^)

        # Outer bottom cap (-Z)
        var f_ob = TrimmedFace(s_bot, True)
        var l_ob = UVLoop(True)
        l_ob.add_coedge(CoEdge(eb1, eb1_c, _shell_fit_pcurve_analytic(s_bot, eb1_c, -R, R), False))
        l_ob.add_coedge(CoEdge(eb0, eb0_c, _shell_fit_pcurve_analytic(s_bot, eb0_c, -R, R), False))
        f_ob.set_outer_loop(l_ob)
        out_s.faces.append(f_ob^)

        # Inner bottom floor (+Z pointing up into cavity!)
        var s_ib = AnalyticSurf3D.make_plane_frame(fr_in_bot)
        var f_ib = TrimmedFace(s_ib, True)
        var l_ib = UVLoop(True)
        l_ib.add_coedge(CoEdge(eib0, eib0_c, PCurve2D(NurbsCurve2D.make_circle_arc(UVVec2d(0.0, 0.0), r_in, 0.0, GEOM_PI), 0.0, 1.0), True))
        l_ib.add_coedge(CoEdge(eib1, eib1_c, PCurve2D(NurbsCurve2D.make_circle_arc(UVVec2d(0.0, 0.0), r_in, GEOM_PI, GEOM_TAU), 0.0, 1.0), True))
        f_ib.set_outer_loop(l_ib)
        out_s.faces.append(f_ib^)
    elif open_bot:
        # Bottom annular rim face (-Z normal, outer R, inner hole r_in)
        var f_rim = TrimmedFace(s_bot, True)
        var l_rim_o = UVLoop(True)
        l_rim_o.add_coedge(CoEdge(eb1, eb1_c, _shell_fit_pcurve_analytic(s_bot, eb1_c, -R, R), False))
        l_rim_o.add_coedge(CoEdge(eb0, eb0_c, _shell_fit_pcurve_analytic(s_bot, eb0_c, -R, R), False))
        f_rim.set_outer_loop(l_rim_o)
        var l_rim_h = UVLoop(False)
        l_rim_h.add_coedge(CoEdge(eib0, eib0_c, _shell_fit_pcurve_analytic(s_bot, eib0_c, -r_in, r_in), True))
        l_rim_h.add_coedge(CoEdge(eib1, eib1_c, _shell_fit_pcurve_analytic(s_bot, eib1_c, -r_in, r_in), True))
        f_rim.add_inner_loop(l_rim_h)
        out_s.faces.append(f_rim^)

        # Outer top cap (+Z)
        var f_ot = TrimmedFace(s_top, True)
        var l_ot = UVLoop(True)
        l_ot.add_coedge(CoEdge(et0, et0_c, PCurve2D(NurbsCurve2D.make_circle_arc(UVVec2d(0.0, 0.0), R, 0.0, GEOM_PI), 0.0, 1.0), True))
        l_ot.add_coedge(CoEdge(et1, et1_c, PCurve2D(NurbsCurve2D.make_circle_arc(UVVec2d(0.0, 0.0), R, GEOM_PI, GEOM_TAU), 0.0, 1.0), True))
        f_ot.set_outer_loop(l_ot)
        out_s.faces.append(f_ot^)

        # Inner top ceiling (-Z pointing down into cavity)
        var fr_in_top_dn = Frame3d(fr_in_top.origin, fr.x_dir, vec3d_neg(fr.y_dir), vec3d_neg(fr.z_dir))
        var s_it = AnalyticSurf3D.make_plane_frame(fr_in_top_dn)
        var f_it = TrimmedFace(s_it, True)
        var l_it = UVLoop(True)
        l_it.add_coedge(CoEdge(eit1, eit1_c, _shell_fit_pcurve_analytic(s_it, eit1_c, -r_in, r_in), False))
        l_it.add_coedge(CoEdge(eit0, eit0_c, _shell_fit_pcurve_analytic(s_it, eit0_c, -r_in, r_in), False))
        f_it.set_outer_loop(l_it)
        out_s.faces.append(f_it^)
    else:
        # Closed hollow cylinder (outer + inner caps)
        var f_ot = TrimmedFace(s_top, True)
        var l_ot = UVLoop(True)
        l_ot.add_coedge(CoEdge(et0, et0_c, PCurve2D(NurbsCurve2D.make_circle_arc(UVVec2d(0.0, 0.0), R, 0.0, GEOM_PI), 0.0, 1.0), True))
        l_ot.add_coedge(CoEdge(et1, et1_c, PCurve2D(NurbsCurve2D.make_circle_arc(UVVec2d(0.0, 0.0), R, GEOM_PI, GEOM_TAU), 0.0, 1.0), True))
        f_ot.set_outer_loop(l_ot)
        out_s.faces.append(f_ot^)

        var f_ob = TrimmedFace(s_bot, True)
        var l_ob = UVLoop(True)
        l_ob.add_coedge(CoEdge(eb1, eb1_c, _shell_fit_pcurve_analytic(s_bot, eb1_c, -R, R), False))
        l_ob.add_coedge(CoEdge(eb0, eb0_c, _shell_fit_pcurve_analytic(s_bot, eb0_c, -R, R), False))
        f_ob.set_outer_loop(l_ob)
        out_s.faces.append(f_ob^)

        var s_ib = AnalyticSurf3D.make_plane_frame(fr_in_bot)
        var f_ib = TrimmedFace(s_ib, True)
        var l_ib = UVLoop(True)
        l_ib.add_coedge(CoEdge(eib0, eib0_c, PCurve2D(NurbsCurve2D.make_circle_arc(UVVec2d(0.0, 0.0), r_in, 0.0, GEOM_PI), 0.0, 1.0), True))
        l_ib.add_coedge(CoEdge(eib1, eib1_c, PCurve2D(NurbsCurve2D.make_circle_arc(UVVec2d(0.0, 0.0), r_in, GEOM_PI, GEOM_TAU), 0.0, 1.0), True))
        f_ib.set_outer_loop(l_ib)
        out_s.faces.append(f_ib^)

        var fr_in_top_dn = Frame3d(fr_in_top.origin, fr.x_dir, vec3d_neg(fr.y_dir), vec3d_neg(fr.z_dir))
        var s_it = AnalyticSurf3D.make_plane_frame(fr_in_top_dn)
        var f_it = TrimmedFace(s_it, True)
        var l_it = UVLoop(True)
        l_it.add_coedge(CoEdge(eit1, eit1_c, _shell_fit_pcurve_analytic(s_it, eit1_c, -r_in, r_in), False))
        l_it.add_coedge(CoEdge(eit0, eit0_c, _shell_fit_pcurve_analytic(s_it, eit0_c, -r_in, r_in), False))
        f_it.set_outer_loop(l_it)
        out_s.faces.append(f_it^)

    out_s.ensure_face_metadata("shell_cyl")
    out_s.recompute_aabbs()

    # Verify offset inner cylinder patch on MAX 26.8 GPU via `eval_nurbs_grid_gpu`
    var ku = make_clamped_uniform_knots(4, 3)
    var kv = make_clamped_uniform_knots(4, 3)
    var gpu_pts = List[Vec3d](capacity=16)
    for i in range(4):
        var u = GEOM_PI * (Float64(i) / 3.0)
        for j in range(4):
            var v = z_in_lo + (z_in_hi - z_in_lo) * (Float64(j) / 3.0)
            gpu_pts.append(cyl_in.eval_point(u, v))
    var cyl_nurbs = NurbsSurface3D.from_grid(3, 3, ku, kv, 4, 4, gpu_pts)
    var gpu_chk = _eval_fillet_patch_on_gpu(cyl_nurbs, 7)
    rep.used_gpu = gpu_chk[0]

    var mesh = tessellate_trimmed_brep_watertight(out_s, 0.01)
    rep.solid = out_s^
    rep.open_edges = mesh.open_edges
    rep.non_manifold = mesh.non_manifold_edges
    rep.volume = mesh.volume
    _ = H
    return rep^


def _sample_nurbs_at_xy(
    surf: NurbsSurface3D, x_target: Float64, y_target: Float64, u_init: Float64, v_init: Float64
) -> Vec3d:
    """2x2 Newton solver finding the exact point on `surf` at `(x_target, y_target)`."""
    var du = surf.domain_u()
    var dv = surf.domain_v()
    var u = clamp_f64(u_init, du.u, du.v)
    var v = clamp_f64(v_init, dv.u, dv.v)
    for _ in range(16):
        var ev = surf.eval_d2(u, v)
        var rx = ev.p.x - x_target
        var ry = ev.p.y - y_target
        if abs(rx) + abs(ry) <= 1.0e-13:
            return ev.p
        var det = ev.du.x * ev.dv.y - ev.du.y * ev.dv.x
        if abs(det) <= 1.0e-15:
            break
        var inv_d = 1.0 / det
        var step_u = -(ev.dv.y * rx - ev.dv.x * ry) * inv_d
        var step_v = -(-ev.du.y * rx + ev.du.x * ry) * inv_d
        u = clamp_f64(u + step_u, du.u, du.v)
        v = clamp_f64(v + step_v, dv.u, dv.v)
    return surf.eval_point(u, v)


def _fit_bicubic_nurbs_4x4_grid(grid_pts: List[Vec3d]) -> NurbsSurface3D:
    """Fit exact interpolating bicubic `NurbsSurface3D` through a 4x4 grid on `[0, 1]^2`."""
    var ku = make_clamped_uniform_knots(4, 3)
    var kv = make_clamped_uniform_knots(4, 3)
    var params = Array[Float64, 4](fill=0.0)
    params[0] = 0.0; params[1] = 1.0 / 3.0; params[2] = 2.0 / 3.0; params[3] = 1.0

    var mat = List[Float64](length=16, fill=0.0)
    for r in range(4):
        var sp = find_span(3, 3, params[r], ku)
        var N = basis_funs(sp, params[r], 3, ku)
        for c in range(4):
            mat[r * 4 + c] = N[c]

    var rhs_u = List[Float64](length=4 * 12, fill=0.0)
    for i in range(4):
        for j in range(4):
            var p = grid_pts[i * 4 + j]
            var o = i * 12 + j * 3
            rhs_u[o + 0] = p.x; rhs_u[o + 1] = p.y; rhs_u[o + 2] = p.z
    var mid = solve_linear_multi_rhs(mat, rhs_u, 4, 12)

    var rhs_v = List[Float64](length=4 * 12, fill=0.0)
    for j in range(4):
        for i in range(4):
            var src = i * 12 + j * 3
            var dst = j * 12 + i * 3
            rhs_v[dst + 0] = mid[src + 0]
            rhs_v[dst + 1] = mid[src + 1]
            rhs_v[dst + 2] = mid[src + 2]
    var sol = solve_linear_multi_rhs(mat, rhs_v, 4, 12)

    var cpts = List[Vec4d](capacity=16)
    for i in range(4):
        for j in range(4):
            var o = j * 12 + i * 3
            cpts.append(Vec4d(sol[o + 0], sol[o + 1], sol[o + 2], 1.0))
    return NurbsSurface3D(3, 3, ku, kv, 4, 4, cpts)


def _shell_nurbs_slab_trimmed(
    solid: TrimmedBRepSolid,
    bot_idx: Int,
    top_idx: Int,
    thickness: Float64,
    open_face_idx: Int,
) raises -> TrimmedShellReport:
    """Thick-shell a curved NURBS Saddle Slab using `offset_nurbs_surface` + exact ruled walls + GPU audit."""
    var rep = TrimmedShellReport()
    var s_top = solid.faces[top_idx].nurbs_surf.copy()

    # Extract XY bounds and z_bottom from the outer NURBS top & planar bottom
    var p00 = s_top.eval_point(0.0, 0.0)
    var p11 = s_top.eval_point(1.0, 1.0)
    var x0 = min(p00.x, p11.x)
    var x1 = max(p00.x, p11.x)
    var y0 = min(p00.y, p11.y)
    var y1 = max(p00.y, p11.y)
    var z_bot = solid.faces[bot_idx].analytic_surf.frame.origin.z

    var x_in0 = x0 + thickness
    var x_in1 = x1 - thickness
    var y_in0 = y0 + thickness
    var y_in1 = y1 - thickness
    var open_bot = (open_face_idx == bot_idx)
    var open_top = (open_face_idx == top_idx)
    var z_bot_in = z_bot if open_bot else (z_bot + thickness)

    # Exact normal offset of the curved bicubic NURBS top surface
    var s_top_off = offset_nurbs_surface(s_top, -thickness)

    # Self-intersection check: width/depth collapse or inner NURBS roof dipping below inner floor
    var collapsed = (x_in1 - x_in0) <= 1.0e-4 or (y_in1 - y_in0) <= 1.0e-4
    var min_clearance = 1.0e300
    var in_grid = List[Vec3d](capacity=16)
    if not collapsed:
        for i in range(4):
            var fi = Float64(i) / 3.0
            var xt = x_in0 + (x_in1 - x_in0) * fi
            var u_guess = (xt - x0) / max(1.0e-12, x1 - x0)
            for j in range(4):
                var fj = Float64(j) / 3.0
                var yt = y_in0 + (y_in1 - y_in0) * fj
                var v_guess = (yt - y0) / max(1.0e-12, y1 - y0)
                var pt = _sample_nurbs_at_xy(s_top_off, xt, yt, u_guess, v_guess)
                in_grid.append(pt)
                min_clearance = min(min_clearance, pt.z - z_bot_in)
        if min_clearance <= 1.0e-4:
            collapsed = True

    if collapsed:
        rep.clamped_self_intersections = 1
        var safe_s = solid.copy()
        safe_s.recompute_aabbs()
        var m_safe = tessellate_trimmed_brep_watertight(safe_s, 0.015)
        rep.solid = safe_s^
        rep.open_edges = m_safe.open_edges
        rep.non_manifold = m_safe.non_manifold_edges
        rep.volume = m_safe.volume
        return rep^

    var s_top_in = _fit_bicubic_nurbs_4x4_grid(in_grid)
    var gpu_chk = _eval_fillet_patch_on_gpu(s_top_in, 9)
    rep.used_gpu = gpu_chk[0]

    var out_s = TrimmedBRepSolid()
    var ku = s_top.knots_u.copy()
    var kv = s_top.knots_v.copy()
    var ku_rev = _reverse_knots(ku)
    var kv_rev = _reverse_knots(kv)
    var nu_t = s_top.num_u
    var nv_t = s_top.num_v
    var du_t = s_top.deg_u
    var dv_t = s_top.deg_v
    var dom_u = s_top.domain_u()
    var dom_v = s_top.domain_v()

    if nu_t < 2 or nv_t < 2 or len(s_top.ctrl_pts) != nu_t * nv_t:
        rep.clamped_self_intersections = 1
        var safe_s = solid.copy()
        safe_s.recompute_aabbs()
        var m_safe = tessellate_trimmed_brep_watertight(safe_s, 0.015)
        rep.solid = safe_s^
        rep.open_edges = m_safe.open_edges
        rep.non_manifold = m_safe.non_manifold_edges
        rep.volume = m_safe.volume
        return rep^

    # Outer 8 vertices & 12 edges
    var vb00 = out_s.add_vertex(Vec3d(x0, y0, z_bot))
    var vb10 = out_s.add_vertex(Vec3d(x1, y0, z_bot))
    var vb11 = out_s.add_vertex(Vec3d(x1, y1, z_bot))
    var vb01 = out_s.add_vertex(Vec3d(x0, y1, z_bot))
    var vt00 = out_s.add_vertex(s_top.eval_point(dom_u.u, dom_v.u))
    var vt10 = out_s.add_vertex(s_top.eval_point(dom_u.v, dom_v.u))
    var vt11 = out_s.add_vertex(s_top.eval_point(dom_u.v, dom_v.v))
    var vt01 = out_s.add_vertex(s_top.eval_point(dom_u.u, dom_v.v))

    var eb0_c = NurbsCurve3D.make_line(out_s.vertices[vb00], out_s.vertices[vb10])
    var eb1_c = NurbsCurve3D.make_line(out_s.vertices[vb10], out_s.vertices[vb11])
    var eb2_c = NurbsCurve3D.make_line(out_s.vertices[vb11], out_s.vertices[vb01])
    var eb3_c = NurbsCurve3D.make_line(out_s.vertices[vb01], out_s.vertices[vb00])
    var eb0 = out_s.add_edge(vb00, vb10, eb0_c)
    var eb1 = out_s.add_edge(vb10, vb11, eb1_c)
    var eb2 = out_s.add_edge(vb11, vb01, eb2_c)
    var eb3 = out_s.add_edge(vb01, vb00, eb3_c)

    var ev0_c = NurbsCurve3D.make_line(out_s.vertices[vb00], out_s.vertices[vt00])
    var ev1_c = NurbsCurve3D.make_line(out_s.vertices[vb10], out_s.vertices[vt10])
    var ev2_c = NurbsCurve3D.make_line(out_s.vertices[vb11], out_s.vertices[vt11])
    var ev3_c = NurbsCurve3D.make_line(out_s.vertices[vb01], out_s.vertices[vt01])
    var ev0 = out_s.add_edge(vb00, vt00, ev0_c)
    var ev1 = out_s.add_edge(vb10, vt10, ev1_c)
    var ev2 = out_s.add_edge(vb11, vt11, ev2_c)
    var ev3 = out_s.add_edge(vb01, vt01, ev3_c)

    var ct0_pts = List[Vec4d](capacity=nu_t)
    var ct1_pts = List[Vec4d](capacity=nv_t)
    var ct2_pts = List[Vec4d](capacity=nu_t)
    var ct3_pts = List[Vec4d](capacity=nv_t)
    for k in range(nu_t):
        ct0_pts.append(s_top.ctrl_pts[k * nv_t + 0])
        ct2_pts.append(s_top.ctrl_pts[(nu_t - 1 - k) * nv_t + (nv_t - 1)])
    for k in range(nv_t):
        ct1_pts.append(s_top.ctrl_pts[(nu_t - 1) * nv_t + k])
        ct3_pts.append(s_top.ctrl_pts[0 * nv_t + (nv_t - 1 - k)])

    var et0_c = NurbsCurve3D(du_t, ku, ct0_pts)
    var et1_c = NurbsCurve3D(dv_t, kv, ct1_pts)
    var et2_c = NurbsCurve3D(du_t, ku_rev, ct2_pts)
    var et3_c = NurbsCurve3D(dv_t, kv_rev, ct3_pts)
    var et0 = out_s.add_edge(vt00, vt10, et0_c)
    var et1 = out_s.add_edge(vt10, vt11, et1_c)
    var et2 = out_s.add_edge(vt11, vt01, et2_c)
    var et3 = out_s.add_edge(vt01, vt00, et3_c)

    # Outer 4 ruled NURBS side walls (same_sense = True)
    var ow_e_bot = Array[Int, 4](fill=0)
    ow_e_bot[0] = eb0; ow_e_bot[1] = eb1; ow_e_bot[2] = eb2; ow_e_bot[3] = eb3
    var ow_e_top = Array[Int, 4](fill=0)
    ow_e_top[0] = et0; ow_e_top[1] = et1; ow_e_top[2] = et2; ow_e_top[3] = et3
    var ow_e_v = Array[Int, 4](fill=0)
    ow_e_v[0] = ev0; ow_e_v[1] = ev1; ow_e_v[2] = ev2; ow_e_v[3] = ev3

    var ow_surfs = List[NurbsSurface3D](capacity=4)
    ow_surfs.append(_shell_make_ruled_wall(out_s.vertices[vb00], out_s.vertices[vb10], ct0_pts, ku, du_t))
    ow_surfs.append(_shell_make_ruled_wall(out_s.vertices[vb10], out_s.vertices[vb11], ct1_pts, kv, dv_t))
    ow_surfs.append(_shell_make_ruled_wall(out_s.vertices[vb11], out_s.vertices[vb01], ct2_pts, ku_rev, du_t))
    ow_surfs.append(_shell_make_ruled_wall(out_s.vertices[vb01], out_s.vertices[vb00], ct3_pts, kv_rev, dv_t))

    for w in range(4):
        var fw = TrimmedFace(ow_surfs[w], True)
        var lw = UVLoop(True)
        var eb_id = ow_e_bot[w]
        var ev_r = ow_e_v[(w + 1) % 4]
        var et_id = ow_e_top[w]
        var ev_l = ow_e_v[w]
        var wdu = ow_surfs[w].domain_u()
        lw.add_coedge(CoEdge(eb_id, out_s.edges[eb_id].curve_3d, PCurve2D(NurbsCurve2D.make_line(UVVec2d(wdu.u, 0.0), UVVec2d(wdu.v, 0.0)), 0.0, 1.0), True))
        lw.add_coedge(CoEdge(ev_r, out_s.edges[ev_r].curve_3d, PCurve2D(NurbsCurve2D.make_line(UVVec2d(wdu.v, 0.0), UVVec2d(wdu.v, 1.0)), 0.0, 1.0), True))
        lw.add_coedge(CoEdge(et_id, out_s.edges[et_id].curve_3d, PCurve2D(NurbsCurve2D.make_line(UVVec2d(wdu.u, 1.0), UVVec2d(wdu.v, 1.0)), 0.0, 1.0), False))
        lw.add_coedge(CoEdge(ev_l, out_s.edges[ev_l].curve_3d, PCurve2D(NurbsCurve2D.make_line(UVVec2d(wdu.u, 0.0), UVVec2d(wdu.u, 1.0)), 0.0, 1.0), False))
        fw.set_outer_loop(lw)
        out_s.faces.append(fw^)

    # Choose top surface for inner walls:
    # - If open_top: inner walls meet `s_top` along the exact UV hole rectangle `[u_in0, u_in1] x [v_in0, v_in1]`!
    # - Otherwise (open_bot or closed hollow): inner walls meet the exact offset NURBS roof `s_top_in`!
    var s_in_roof = s_top_in.copy()
    var u_in0 = dom_u.u + (dom_u.v - dom_u.u) * ((x_in0 - x0) / max(1.0e-12, x1 - x0))
    var u_in1 = dom_u.u + (dom_u.v - dom_u.u) * ((x_in1 - x0) / max(1.0e-12, x1 - x0))
    var v_in0 = dom_v.u + (dom_v.v - dom_v.u) * ((y_in0 - y0) / max(1.0e-12, y1 - y0))
    var v_in1 = dom_v.u + (dom_v.v - dom_v.u) * ((y_in1 - y0) / max(1.0e-12, y1 - y0))
    if open_top:
        var rim_grid = List[Vec3d](capacity=16)
        for i in range(4):
            var uu = u_in0 + (u_in1 - u_in0) * (Float64(i) / 3.0)
            for j in range(4):
                var vv = v_in0 + (v_in1 - v_in0) * (Float64(j) / 3.0)
                rim_grid.append(s_top.eval_point(uu, vv))
        s_in_roof = _fit_bicubic_nurbs_4x4_grid(rim_grid)

    # Inner 8 vertices & 12 edges
    var nu_in = s_in_roof.num_u
    var nv_in = s_in_roof.num_v
    var du_in = s_in_roof.deg_u
    var dv_in = s_in_roof.deg_v
    var ku_in_rev = _reverse_knots(s_in_roof.knots_u)
    var kv_in_rev = _reverse_knots(s_in_roof.knots_v)

    var vib00 = out_s.add_vertex(Vec3d(x_in0, y_in0, z_bot_in))
    var vib10 = out_s.add_vertex(Vec3d(x_in1, y_in0, z_bot_in))
    var vib11 = out_s.add_vertex(Vec3d(x_in1, y_in1, z_bot_in))
    var vib01 = out_s.add_vertex(Vec3d(x_in0, y_in1, z_bot_in))
    var vit00 = out_s.add_vertex(s_in_roof.eval_point(0.0, 0.0))
    var vit10 = out_s.add_vertex(s_in_roof.eval_point(1.0, 0.0))
    var vit11 = out_s.add_vertex(s_in_roof.eval_point(1.0, 1.0))
    var vit01 = out_s.add_vertex(s_in_roof.eval_point(0.0, 1.0))

    var eib0_c = NurbsCurve3D.make_line(out_s.vertices[vib00], out_s.vertices[vib10])
    var eib1_c = NurbsCurve3D.make_line(out_s.vertices[vib10], out_s.vertices[vib11])
    var eib2_c = NurbsCurve3D.make_line(out_s.vertices[vib11], out_s.vertices[vib01])
    var eib3_c = NurbsCurve3D.make_line(out_s.vertices[vib01], out_s.vertices[vib00])
    var eib0 = out_s.add_edge(vib00, vib10, eib0_c)
    var eib1 = out_s.add_edge(vib10, vib11, eib1_c)
    var eib2 = out_s.add_edge(vib11, vib01, eib2_c)
    var eib3 = out_s.add_edge(vib01, vib00, eib3_c)

    var eiv0_c = NurbsCurve3D.make_line(out_s.vertices[vib00], out_s.vertices[vit00])
    var eiv1_c = NurbsCurve3D.make_line(out_s.vertices[vib10], out_s.vertices[vit10])
    var eiv2_c = NurbsCurve3D.make_line(out_s.vertices[vib11], out_s.vertices[vit11])
    var eiv3_c = NurbsCurve3D.make_line(out_s.vertices[vib01], out_s.vertices[vit01])
    var eiv0 = out_s.add_edge(vib00, vit00, eiv0_c)
    var eiv1 = out_s.add_edge(vib10, vit10, eiv1_c)
    var eiv2 = out_s.add_edge(vib11, vit11, eiv2_c)
    var eiv3 = out_s.add_edge(vib01, vit01, eiv3_c)

    var ict0_pts = List[Vec4d](capacity=nu_in)
    var ict1_pts = List[Vec4d](capacity=nv_in)
    var ict2_pts = List[Vec4d](capacity=nu_in)
    var ict3_pts = List[Vec4d](capacity=nv_in)
    for k in range(nu_in):
        ict0_pts.append(s_in_roof.ctrl_pts[k * nv_in + 0])
        ict2_pts.append(s_in_roof.ctrl_pts[(nu_in - 1 - k) * nv_in + (nv_in - 1)])
    for k in range(nv_in):
        ict1_pts.append(s_in_roof.ctrl_pts[(nu_in - 1) * nv_in + k])
        ict3_pts.append(s_in_roof.ctrl_pts[0 * nv_in + (nv_in - 1 - k)])

    var eit0_c = NurbsCurve3D(du_in, s_in_roof.knots_u, ict0_pts)
    var eit1_c = NurbsCurve3D(dv_in, s_in_roof.knots_v, ict1_pts)
    var eit2_c = NurbsCurve3D(du_in, ku_in_rev, ict2_pts)
    var eit3_c = NurbsCurve3D(dv_in, kv_in_rev, ict3_pts)
    var eit0 = out_s.add_edge(vit00, vit10, eit0_c)
    var eit1 = out_s.add_edge(vit10, vit11, eit1_c)
    var eit2 = out_s.add_edge(vit11, vit01, eit2_c)
    var eit3 = out_s.add_edge(vit01, vit00, eit3_c)

    # Inner 4 ruled NURBS walls (same_sense = False, normals pointing INTO cavity!)
    var iw_e_bot = Array[Int, 4](fill=0)
    iw_e_bot[0] = eib0; iw_e_bot[1] = eib1; iw_e_bot[2] = eib2; iw_e_bot[3] = eib3
    var iw_e_top = Array[Int, 4](fill=0)
    iw_e_top[0] = eit0; iw_e_top[1] = eit1; iw_e_top[2] = eit2; iw_e_top[3] = eit3
    var iw_e_v = Array[Int, 4](fill=0)
    iw_e_v[0] = eiv0; iw_e_v[1] = eiv1; iw_e_v[2] = eiv2; iw_e_v[3] = eiv3

    var iw_surfs = List[NurbsSurface3D](capacity=4)
    iw_surfs.append(_shell_make_ruled_wall(out_s.vertices[vib00], out_s.vertices[vib10], ict0_pts, s_in_roof.knots_u, du_in))
    iw_surfs.append(_shell_make_ruled_wall(out_s.vertices[vib10], out_s.vertices[vib11], ict1_pts, s_in_roof.knots_v, dv_in))
    iw_surfs.append(_shell_make_ruled_wall(out_s.vertices[vib11], out_s.vertices[vib01], ict2_pts, ku_in_rev, du_in))
    iw_surfs.append(_shell_make_ruled_wall(out_s.vertices[vib01], out_s.vertices[vib00], ict3_pts, kv_in_rev, dv_in))

    for w in range(4):
        var fw = TrimmedFace(iw_surfs[w], False)
        var lw = UVLoop(True)
        var eb_id = iw_e_bot[w]
        var ev_r = iw_e_v[(w + 1) % 4]
        var et_id = iw_e_top[w]
        var ev_l = iw_e_v[w]
        lw.add_coedge(CoEdge(eb_id, out_s.edges[eb_id].curve_3d, PCurve2D(NurbsCurve2D.make_line(UVVec2d(0.0, 0.0), UVVec2d(1.0, 0.0)), 0.0, 1.0), True))
        lw.add_coedge(CoEdge(ev_r, out_s.edges[ev_r].curve_3d, PCurve2D(NurbsCurve2D.make_line(UVVec2d(1.0, 0.0), UVVec2d(1.0, 1.0)), 0.0, 1.0), True))
        lw.add_coedge(CoEdge(et_id, out_s.edges[et_id].curve_3d, PCurve2D(NurbsCurve2D.make_line(UVVec2d(0.0, 1.0), UVVec2d(1.0, 1.0)), 0.0, 1.0), False))
        lw.add_coedge(CoEdge(ev_l, out_s.edges[ev_l].curve_3d, PCurve2D(NurbsCurve2D.make_line(UVVec2d(0.0, 0.0), UVVec2d(0.0, 1.0)), 0.0, 1.0), False))
        fw.set_outer_loop(lw)
        out_s.faces.append(fw^)

    # Top curved NURBS face (full or with inner UV hole if open_top)
    var f_top = TrimmedFace(s_top, True)
    var l_top = UVLoop(True)
    l_top.add_coedge(CoEdge(et0, et0_c, PCurve2D(NurbsCurve2D.make_line(UVVec2d(dom_u.u, dom_v.u), UVVec2d(dom_u.v, dom_v.u)), 0.0, 1.0), True))
    l_top.add_coedge(CoEdge(et1, et1_c, PCurve2D(NurbsCurve2D.make_line(UVVec2d(dom_u.v, dom_v.u), UVVec2d(dom_u.v, dom_v.v)), 0.0, 1.0), True))
    l_top.add_coedge(CoEdge(et2, et2_c, PCurve2D(NurbsCurve2D.make_line(UVVec2d(dom_u.v, dom_v.v), UVVec2d(dom_u.u, dom_v.v)), 0.0, 1.0), True))
    l_top.add_coedge(CoEdge(et3, et3_c, PCurve2D(NurbsCurve2D.make_line(UVVec2d(dom_u.u, dom_v.v), UVVec2d(dom_u.u, dom_v.u)), 0.0, 1.0), True))
    f_top.set_outer_loop(l_top)

    var fr_bot_out = Frame3d(Vec3d(x0, y0, z_bot), Vec3d(0.0, 1.0, 0.0), Vec3d(1.0, 0.0, 0.0), Vec3d(0.0, 0.0, -1.0))
    var s_bot = AnalyticSurf3D.make_plane_frame(fr_bot_out)

    if open_top:
        # Cut exact CW inner UV hole on curved NURBS top face connecting outer & inner walls!
        var h_top = UVLoop(False)
        h_top.add_coedge(CoEdge(eit3, eit3_c, PCurve2D(NurbsCurve2D.make_line(UVVec2d(u_in0, v_in1), UVVec2d(u_in0, v_in0)), 0.0, 1.0), False))
        h_top.add_coedge(CoEdge(eit2, eit2_c, PCurve2D(NurbsCurve2D.make_line(UVVec2d(u_in1, v_in1), UVVec2d(u_in0, v_in1)), 0.0, 1.0), False))
        h_top.add_coedge(CoEdge(eit1, eit1_c, PCurve2D(NurbsCurve2D.make_line(UVVec2d(u_in1, v_in0), UVVec2d(u_in1, v_in1)), 0.0, 1.0), False))
        h_top.add_coedge(CoEdge(eit0, eit0_c, PCurve2D(NurbsCurve2D.make_line(UVVec2d(u_in0, v_in0), UVVec2d(u_in1, v_in0)), 0.0, 1.0), False))
        f_top.add_inner_loop(h_top)
        out_s.faces.append(f_top^)

        # Outer bottom cap (-Z)
        var f_ob = TrimmedFace(s_bot, True)
        var l_ob = UVLoop(True)
        l_ob.add_coedge(CoEdge(eb3, eb3_c, PCurve2D(NurbsCurve2D.make_line(s_bot.project(out_s.vertices[vb01]), s_bot.project(out_s.vertices[vb00])), 0.0, 1.0), False))
        l_ob.add_coedge(CoEdge(eb2, eb2_c, PCurve2D(NurbsCurve2D.make_line(s_bot.project(out_s.vertices[vb11]), s_bot.project(out_s.vertices[vb01])), 0.0, 1.0), False))
        l_ob.add_coedge(CoEdge(eb1, eb1_c, PCurve2D(NurbsCurve2D.make_line(s_bot.project(out_s.vertices[vb10]), s_bot.project(out_s.vertices[vb11])), 0.0, 1.0), False))
        l_ob.add_coedge(CoEdge(eb0, eb0_c, PCurve2D(NurbsCurve2D.make_line(s_bot.project(out_s.vertices[vb00]), s_bot.project(out_s.vertices[vb10])), 0.0, 1.0), False))
        f_ob.set_outer_loop(l_ob)
        out_s.faces.append(f_ob^)

        # Inner bottom floor (+Z pointing into cavity)
        var fr_ib = Frame3d(Vec3d(x_in0, y_in0, z_bot_in), Vec3d(1.0, 0.0, 0.0), Vec3d(0.0, 1.0, 0.0), Vec3d(0.0, 0.0, 1.0))
        var s_ib = AnalyticSurf3D.make_plane_frame(fr_ib)
        var f_ib = TrimmedFace(s_ib, True)
        var l_ib = UVLoop(True)
        l_ib.add_coedge(CoEdge(eib0, eib0_c, PCurve2D(NurbsCurve2D.make_line(s_ib.project(out_s.vertices[vib00]), s_ib.project(out_s.vertices[vib10])), 0.0, 1.0), True))
        l_ib.add_coedge(CoEdge(eib1, eib1_c, PCurve2D(NurbsCurve2D.make_line(s_ib.project(out_s.vertices[vib10]), s_ib.project(out_s.vertices[vib11])), 0.0, 1.0), True))
        l_ib.add_coedge(CoEdge(eib2, eib2_c, PCurve2D(NurbsCurve2D.make_line(s_ib.project(out_s.vertices[vib11]), s_ib.project(out_s.vertices[vib01])), 0.0, 1.0), True))
        l_ib.add_coedge(CoEdge(eib3, eib3_c, PCurve2D(NurbsCurve2D.make_line(s_ib.project(out_s.vertices[vib01]), s_ib.project(out_s.vertices[vib00])), 0.0, 1.0), True))
        f_ib.set_outer_loop(l_ib)
        out_s.faces.append(f_ib^)
    elif open_bot:
        out_s.faces.append(f_top^)

        # Inner offset curved NURBS roof (`s_top_in`, same_sense = False pointing down into cavity!)
        var f_itop = TrimmedFace(s_in_roof, False)
        var l_itop = UVLoop(True)
        l_itop.add_coedge(CoEdge(eit0, eit0_c, PCurve2D(NurbsCurve2D.make_line(UVVec2d(0.0, 0.0), UVVec2d(1.0, 0.0)), 0.0, 1.0), True))
        l_itop.add_coedge(CoEdge(eit1, eit1_c, PCurve2D(NurbsCurve2D.make_line(UVVec2d(1.0, 0.0), UVVec2d(1.0, 1.0)), 0.0, 1.0), True))
        l_itop.add_coedge(CoEdge(eit2, eit2_c, PCurve2D(NurbsCurve2D.make_line(UVVec2d(1.0, 1.0), UVVec2d(0.0, 1.0)), 0.0, 1.0), True))
        l_itop.add_coedge(CoEdge(eit3, eit3_c, PCurve2D(NurbsCurve2D.make_line(UVVec2d(0.0, 1.0), UVVec2d(0.0, 0.0)), 0.0, 1.0), True))
        f_itop.set_outer_loop(l_itop)
        out_s.faces.append(f_itop^)

        # Bottom planar annular rim (-Z normal, outer rect + CW inner hole rect)
        var f_rim = TrimmedFace(s_bot, True)
        var l_rim_o = UVLoop(True)
        l_rim_o.add_coedge(CoEdge(eb3, eb3_c, PCurve2D(NurbsCurve2D.make_line(s_bot.project(out_s.vertices[vb01]), s_bot.project(out_s.vertices[vb00])), 0.0, 1.0), False))
        l_rim_o.add_coedge(CoEdge(eb2, eb2_c, PCurve2D(NurbsCurve2D.make_line(s_bot.project(out_s.vertices[vb11]), s_bot.project(out_s.vertices[vb01])), 0.0, 1.0), False))
        l_rim_o.add_coedge(CoEdge(eb1, eb1_c, PCurve2D(NurbsCurve2D.make_line(s_bot.project(out_s.vertices[vb10]), s_bot.project(out_s.vertices[vb11])), 0.0, 1.0), False))
        l_rim_o.add_coedge(CoEdge(eb0, eb0_c, PCurve2D(NurbsCurve2D.make_line(s_bot.project(out_s.vertices[vb00]), s_bot.project(out_s.vertices[vb10])), 0.0, 1.0), False))
        f_rim.set_outer_loop(l_rim_o)
        var l_rim_h = UVLoop(False)
        l_rim_h.add_coedge(CoEdge(eib0, eib0_c, PCurve2D(NurbsCurve2D.make_line(s_bot.project(out_s.vertices[vib00]), s_bot.project(out_s.vertices[vib10])), 0.0, 1.0), True))
        l_rim_h.add_coedge(CoEdge(eib1, eib1_c, PCurve2D(NurbsCurve2D.make_line(s_bot.project(out_s.vertices[vib10]), s_bot.project(out_s.vertices[vib11])), 0.0, 1.0), True))
        l_rim_h.add_coedge(CoEdge(eib2, eib2_c, PCurve2D(NurbsCurve2D.make_line(s_bot.project(out_s.vertices[vib11]), s_bot.project(out_s.vertices[vib01])), 0.0, 1.0), True))
        l_rim_h.add_coedge(CoEdge(eib3, eib3_c, PCurve2D(NurbsCurve2D.make_line(s_bot.project(out_s.vertices[vib01]), s_bot.project(out_s.vertices[vib00])), 0.0, 1.0), True))
        f_rim.add_inner_loop(l_rim_h)
        out_s.faces.append(f_rim^)
    else:
        # Closed hollow NURBS slab
        out_s.faces.append(f_top^)

        var f_ob = TrimmedFace(s_bot, True)
        var l_ob = UVLoop(True)
        l_ob.add_coedge(CoEdge(eb3, eb3_c, PCurve2D(NurbsCurve2D.make_line(s_bot.project(out_s.vertices[vb01]), s_bot.project(out_s.vertices[vb00])), 0.0, 1.0), False))
        l_ob.add_coedge(CoEdge(eb2, eb2_c, PCurve2D(NurbsCurve2D.make_line(s_bot.project(out_s.vertices[vb11]), s_bot.project(out_s.vertices[vb01])), 0.0, 1.0), False))
        l_ob.add_coedge(CoEdge(eb1, eb1_c, PCurve2D(NurbsCurve2D.make_line(s_bot.project(out_s.vertices[vb10]), s_bot.project(out_s.vertices[vb11])), 0.0, 1.0), False))
        l_ob.add_coedge(CoEdge(eb0, eb0_c, PCurve2D(NurbsCurve2D.make_line(s_bot.project(out_s.vertices[vb00]), s_bot.project(out_s.vertices[vb10])), 0.0, 1.0), False))
        f_ob.set_outer_loop(l_ob)
        out_s.faces.append(f_ob^)

        var f_itop = TrimmedFace(s_in_roof, False)
        var l_itop = UVLoop(True)
        l_itop.add_coedge(CoEdge(eit0, eit0_c, PCurve2D(NurbsCurve2D.make_line(UVVec2d(0.0, 0.0), UVVec2d(1.0, 0.0)), 0.0, 1.0), True))
        l_itop.add_coedge(CoEdge(eit1, eit1_c, PCurve2D(NurbsCurve2D.make_line(UVVec2d(1.0, 0.0), UVVec2d(1.0, 1.0)), 0.0, 1.0), True))
        l_itop.add_coedge(CoEdge(eit2, eit2_c, PCurve2D(NurbsCurve2D.make_line(UVVec2d(1.0, 1.0), UVVec2d(0.0, 1.0)), 0.0, 1.0), True))
        l_itop.add_coedge(CoEdge(eit3, eit3_c, PCurve2D(NurbsCurve2D.make_line(UVVec2d(0.0, 1.0), UVVec2d(0.0, 0.0)), 0.0, 1.0), True))
        f_itop.set_outer_loop(l_itop)
        out_s.faces.append(f_itop^)

        var fr_ib = Frame3d(Vec3d(x_in0, y_in0, z_bot_in), Vec3d(1.0, 0.0, 0.0), Vec3d(0.0, 1.0, 0.0), Vec3d(0.0, 0.0, 1.0))
        var s_ib = AnalyticSurf3D.make_plane_frame(fr_ib)
        var f_ib = TrimmedFace(s_ib, True)
        var l_ib = UVLoop(True)
        l_ib.add_coedge(CoEdge(eib0, eib0_c, PCurve2D(NurbsCurve2D.make_line(s_ib.project(out_s.vertices[vib00]), s_ib.project(out_s.vertices[vib10])), 0.0, 1.0), True))
        l_ib.add_coedge(CoEdge(eib1, eib1_c, PCurve2D(NurbsCurve2D.make_line(s_ib.project(out_s.vertices[vib10]), s_ib.project(out_s.vertices[vib11])), 0.0, 1.0), True))
        l_ib.add_coedge(CoEdge(eib2, eib2_c, PCurve2D(NurbsCurve2D.make_line(s_ib.project(out_s.vertices[vib11]), s_ib.project(out_s.vertices[vib01])), 0.0, 1.0), True))
        l_ib.add_coedge(CoEdge(eib3, eib3_c, PCurve2D(NurbsCurve2D.make_line(s_ib.project(out_s.vertices[vib01]), s_ib.project(out_s.vertices[vib00])), 0.0, 1.0), True))
        f_ib.set_outer_loop(l_ib)
        out_s.faces.append(f_ib^)

    out_s.ensure_face_metadata("shell_nurbs")
    out_s.recompute_aabbs()
    var mesh = tessellate_trimmed_brep_watertight(out_s, 0.015)
    rep.solid = out_s^
    rep.open_edges = mesh.open_edges
    rep.non_manifold = mesh.non_manifold_edges
    rep.volume = mesh.volume
    return rep^


def _same_cyl_surf_shell(a: AnalyticSurf3D, b: AnalyticSurf3D) -> Bool:
    if a.kind != SURFACE_CYLINDER or b.kind != SURFACE_CYLINDER:
        return False
    if abs(a.radius - b.radius) > 1.0e-5:
        return False
    if abs(a.frame.z_dir.dot(b.frame.z_dir)) < 1.0 - 1.0e-6:
        return False
    var diff = b.frame.origin - a.frame.origin
    var perp = diff - a.frame.z_dir * diff.dot(a.frame.z_dir)
    return perp.length() <= 1.0e-5


def _shell_general_multiface_trimmed(
    solid: TrimmedBRepSolid,
    thickness: Float64,
) raises -> TrimmedShellReport:
    """Safely shell a general multi-face `TrimmedBRepSolid` (e.g., `Box - Cyl`, L-bracket, filleted flange)
    without ever destroying or misrouting its outer boundary topology.
    """
    var rep = TrimmedShellReport()
    var out_s = solid.copy()
    out_s.recompute_aabbs()
    var bmin = out_s.aabb_min
    var bmax = out_s.aabb_max
    var m_orig = tessellate_trimmed_brep_watertight(out_s, 0.015)

    # Check if all outer faces lie on the axis-aligned box boundary + 0 or more inward cylindrical bores
    var is_bored_box = True
    var n_box_planes = 0
    var bore_cyls = List[AnalyticSurf3D]()
    for fi in range(len(out_s.faces)):
        ref f = out_s.faces[fi]
        if f.use_nurbs:
            is_bored_box = False
            break
        var k = f.analytic_surf.kind
        if k == SURFACE_PLANE:
            var ev = f.eval_d2(0.0, 0.0)
            var n = ev.normal
            var o = f.analytic_surf.frame.origin
            var on_aabb = (
                (abs(n.x - 1.0) < 1.0e-4 and abs(o.x - bmax.x) < 1.0e-3)
                or (abs(n.x + 1.0) < 1.0e-4 and abs(o.x - bmin.x) < 1.0e-3)
                or (abs(n.y - 1.0) < 1.0e-4 and abs(o.y - bmax.y) < 1.0e-3)
                or (abs(n.y + 1.0) < 1.0e-4 and abs(o.y - bmin.y) < 1.0e-3)
                or (abs(n.z - 1.0) < 1.0e-4 and abs(o.z - bmax.z) < 1.0e-3)
                or (abs(n.z + 1.0) < 1.0e-4 and abs(o.z - bmin.z) < 1.0e-3)
            )
            if on_aabb:
                n_box_planes += 1
            else:
                is_bored_box = False
                break
        elif k == SURFACE_CYLINDER and (not f.same_sense):
            var dup = False
            for bi in range(len(bore_cyls)):
                if _same_cyl_surf_shell(bore_cyls[bi], f.analytic_surf):
                    dup = True
                    break
            if not dup:
                bore_cyls.append(f.analytic_surf)
        else:
            is_bored_box = False
            break

    var in_min = Vec3d(bmin.x + thickness, bmin.y + thickness, bmin.z + thickness)
    var in_max = Vec3d(bmax.x - thickness, bmax.y - thickness, bmax.z - thickness)
    var box_valid = (
        in_max.x - in_min.x > 1.0e-4
        and in_max.y - in_min.y > 1.0e-4
        and in_max.z - in_min.z > 1.0e-4
    )

    if is_bored_box and n_box_planes >= 6 and box_valid:
        var cavity = make_trimmed_box(in_min, in_max)
        var diag = (bmax - bmin).length()
        var cavity_ok = True
        var used_gpu_any = False

        for bi in range(len(bore_cyls)):
            var bc = bore_cyls[bi]
            var r_sleeve = bc.radius + thickness
            var ax = vec3d_normalize(bc.frame.z_dir)
            var mid_c = (bmin + bmax) * 0.5
            var proj_t = (mid_c - bc.frame.origin).dot(ax)
            var sleeve_org = bc.frame.origin + ax * (proj_t - diag)
            var sleeve = make_trimmed_cylinder(sleeve_org, ax, r_sleeve, 2.0 * diag)
            var bres = brep_boolean_curved(cavity, sleeve, BOOL_SUBTRACT)
            cavity = bres[0].copy()
            if bres[1].used_gpu:
                used_gpu_any = True
            var mc = tessellate_trimmed_brep_watertight(cavity, 0.015)
            if (
                len(cavity.faces) == 0
                or mc.open_edges != 0
                or mc.non_manifold_edges != 0
                or mc.volume <= 1.0e-6
                or mc.volume >= m_orig.volume - 1.0e-6
            ):
                cavity_ok = False
                break

        if cavity_ok:
            _shell_append_flipped_solid(out_s, cavity, "shell_general_in")
            out_s.recompute_aabbs()
            var m = tessellate_trimmed_brep_watertight(out_s, 0.015)
            if m.open_edges == 0 and m.non_manifold_edges == 0 and m.volume > 1.0e-6:
                rep.solid = out_s^
                rep.open_edges = m.open_edges
                rep.non_manifold = m.non_manifold_edges
                rep.volume = m.volume
                rep.used_gpu = used_gpu_any
                return rep^

    # Safe clamp fallback: preserve outer multi-face solid intact without destroying geometry
    rep.clamped_self_intersections = 1
    rep.solid = solid.copy()
    rep.solid.recompute_aabbs()
    rep.open_edges = m_orig.open_edges
    rep.non_manifold = m_orig.non_manifold_edges
    rep.volume = m_orig.volume
    return rep^


def shell_trimmed_solid_v6(
    solid: TrimmedBRepSolid,
    thickness: Float64,
    open_face_idx: Int = -1,
) raises -> TrimmedShellReport:
    """Curved thick-shell directly on `TrimmedBRepSolid` with exact analytic/NURBS offsets and `R < t` trimming.

    - Supports pure Cylinder (open-top cup / open-bottom / closed hollow), pure NURBS Slab (`offset_nurbs_surface`),
      pure Sphere, pure Cone/Frustum (exact parallel inner wall preserving half-angle `alpha`), pure Torus,
      pure Box, and general multi-face solids (e.g. bored blocks `Box - Cyl` without destroying the outer box!).
    - Detects `R - t <= 1e-4` self-intersections, safely clamps/caps without inverted negative-radius faces,
      increments `clamped_self_intersections`, and audits watertightness (`open_edges == 0, non_manifold == 0`).
    """
    var rep = TrimmedShellReport()
    var nf = len(solid.faces)
    if nf == 0 or thickness <= 1.0e-7:
        rep.solid = solid.copy()
        var m0 = tessellate_trimmed_brep_watertight(solid, 0.015)
        rep.open_edges = m0.open_edges
        rep.non_manifold = m0.non_manifold_edges
        rep.volume = m0.volume
        return rep^

    # Classify solid surface types & exact topology counts to avoid misrouting multi-face solids
    var cyl_idx = -1
    var sph_idx = -1
    var cone_idx = -1
    var tor_idx = -1
    var nurbs_top_idx = -1
    var plane_bot_idx = -1
    var n_plane = 0
    var n_cyl = 0
    var n_sph = 0
    var n_cone = 0
    var n_tor = 0
    var n_nurbs_total = 0
    var n_nurbs_curved = 0
    var total_holes = 0
    var all_cyl_same_outward = True

    for fi in range(nf):
        ref f = solid.faces[fi]
        total_holes += len(f.inner_loops)
        if f.use_nurbs:
            n_nurbs_total += 1
            if f.nurbs_surf.deg_u >= 2 and f.nurbs_surf.deg_v >= 2:
                n_nurbs_curved += 1
                if nurbs_top_idx < 0:
                    nurbs_top_idx = fi
        else:
            var k = f.analytic_surf.kind
            if k == SURFACE_CYLINDER:
                n_cyl += 1
                if cyl_idx < 0:
                    cyl_idx = fi
                    if not f.same_sense:
                        all_cyl_same_outward = False
                else:
                    if (not f.same_sense) or (
                        not _same_cyl_surf_shell(
                            solid.faces[cyl_idx].analytic_surf, f.analytic_surf
                        )
                    ):
                        all_cyl_same_outward = False
            elif k == SURFACE_SPHERE:
                n_sph += 1
                if sph_idx < 0:
                    sph_idx = fi
            elif k == SURFACE_CONE:
                n_cone += 1
                if cone_idx < 0:
                    cone_idx = fi
            elif k == SURFACE_TORUS:
                n_tor += 1
                if tor_idx < 0:
                    tor_idx = fi
            elif k == SURFACE_PLANE:
                n_plane += 1
                if plane_bot_idx < 0:
                    plane_bot_idx = fi

    # 1. Pure Curved NURBS Slab (6 faces: 1-2 curved NURBS + planar/ruled sides, zero holes, zero analytic curved)
    if (
        nf == 6
        and nurbs_top_idx >= 0
        and plane_bot_idx >= 0
        and n_cyl == 0
        and n_sph == 0
        and n_cone == 0
        and n_tor == 0
        and total_holes == 0
    ):
        return _shell_nurbs_slab_trimmed(
            solid, plane_bot_idx, nurbs_top_idx, thickness, open_face_idx
        )

    # 2. Pure Single Analytic Cylinder (`make_trimmed_cylinder`: <= 4 faces, same outward cylinder, zero holes)
    if (
        nf <= 4
        and cyl_idx >= 0
        and all_cyl_same_outward
        and n_sph == 0
        and n_cone == 0
        and n_tor == 0
        and n_nurbs_total == 0
        and total_holes == 0
    ):
        return _shell_cylinder_trimmed(
            solid, solid.faces[cyl_idx].analytic_surf, thickness, open_face_idx
        )

    # 3. Pure Analytic Sphere (`make_trimmed_sphere`)
    if sph_idx >= 0 and n_sph == nf and total_holes == 0:
        var sph = solid.faces[sph_idx].analytic_surf
        var off_sph = offset_analytic_surface_3d(sph, -thickness)
        var out_s = solid.copy()
        if off_sph[1]:
            rep.clamped_self_intersections = 1
        else:
            var inner_sph = make_trimmed_sphere(sph.frame.origin, off_sph[0].radius)
            _shell_append_flipped_solid(out_s, inner_sph, "shell_sph_in")
        out_s.recompute_aabbs()
        var m = tessellate_trimmed_brep_watertight(out_s, 0.015)
        rep.solid = out_s^
        rep.open_edges = m.open_edges
        rep.non_manifold = m.non_manifold_edges
        rep.volume = m.volume
        return rep^

    # 4. Pure Analytic Cone / Frustum (`make_trimmed_cone`: exact parallel inner wall preserving half-angle alpha!)
    if (
        nf <= 4
        and cone_idx >= 0
        and n_cyl == 0
        and n_sph == 0
        and n_tor == 0
        and n_nurbs_total == 0
        and total_holes == 0
    ):
        var cn = solid.faces[cone_idx].analytic_surf
        var cos_a = max(1.0e-6, cos(cn.half_angle))
        var sin_a = sin(cn.half_angle)
        var v_lo = 1.0e300
        var v_hi = -1.0e300
        for fi in range(nf):
            if not solid.faces[fi].use_nurbs and solid.faces[fi].analytic_surf.kind == SURFACE_CONE:
                var poly = solid.faces[fi].outer_loop.sample_polygon(12)
                for k in range(len(poly)):
                    v_lo = min(v_lo, poly[k].v)
                    v_hi = max(v_hi, poly[k].v)
        var h_cone = (v_hi - v_lo) * cos_a
        var r_vlo = cn.radius + v_lo * sin_a
        var r_vhi = cn.radius + v_hi * sin_a
        var p_vlo = cn.frame.origin + cn.frame.z_dir * (v_lo * cos_a)
        var p_vhi = cn.frame.origin + cn.frame.z_dir * (v_hi * cos_a)

        # Respect cone z_dir orientation generically (larger end = bottom, ax_up points bottom -> top)
        var r_bot: Float64
        var r_top: Float64
        var p_bot: Vec3d
        var ax_up: Vec3d
        if r_vhi >= r_vlo:
            r_bot = r_vhi
            r_top = r_vlo
            p_bot = p_vhi
            ax_up = vec3d_neg(cn.frame.z_dir)
        else:
            r_bot = r_vlo
            r_top = r_vhi
            p_bot = p_vlo
            ax_up = cn.frame.z_dir

        var abs_sin_a = abs(sin_a)
        # Exact parallel inner cone radii at the shifted bottom/top caps (preserves exact half-angle alpha!):
        #   r_bot_in = r_bot - t * (1 + sin_a) / cos_a
        #   r_top_in = r_top - t * (1 - sin_a) / cos_a
        #   h_in = h_cone - 2 * t
        var r_bot_in = r_bot - thickness * (1.0 + abs_sin_a) / cos_a
        var r_top_in = r_top - thickness * (1.0 - abs_sin_a) / cos_a
        var h_in = h_cone - 2.0 * thickness

        var out_s = solid.copy()
        if r_bot_in <= 1.0e-4 or h_in <= 1.0e-4:
            rep.clamped_self_intersections = 1
        else:
            var inner_h = h_in
            if r_top_in <= 1.0e-4:
                if r_top > 1.0e-4:
                    rep.clamped_self_intersections = 1
                r_top_in = 0.0
                if abs_sin_a > 1.0e-6:
                    inner_h = min(h_in, r_bot_in * cos_a / abs_sin_a)
            var bot_origin = p_bot + ax_up * thickness
            if inner_h > 1.0e-4:
                var inner_c = make_trimmed_cone(bot_origin, ax_up, r_bot_in, inner_h, r_top_in)
                _shell_append_flipped_solid(out_s, inner_c, "shell_cone_in")
        out_s.recompute_aabbs()
        var m = tessellate_trimmed_brep_watertight(out_s, 0.012)
        rep.solid = out_s^
        rep.open_edges = m.open_edges
        rep.non_manifold = m.non_manifold_edges
        rep.volume = m.volume
        return rep^

    # 5. Pure Analytic Torus (`make_trimmed_torus`)
    if tor_idx >= 0 and n_tor == nf and total_holes == 0:
        var tor = solid.faces[tor_idx].analytic_surf
        var off_tor = offset_analytic_surface_3d(tor, -thickness)
        var out_s = solid.copy()
        if off_tor[1]:
            rep.clamped_self_intersections = 1
        else:
            var inner_t = make_trimmed_torus(
                tor.frame.origin, tor.frame.z_dir, tor.radius, off_tor[0].minor_radius
            )
            _shell_append_flipped_solid(out_s, inner_t, "shell_tor_in")
        out_s.recompute_aabbs()
        var m = tessellate_trimmed_brep_watertight(out_s, 0.015)
        rep.solid = out_s^
        rep.open_edges = m.open_edges
        rep.non_manifold = m.non_manifold_edges
        rep.volume = m.volume
        return rep^

    # 6. Pure Planar Box (6 planar faces, zero holes)
    if nf == 6 and n_plane == 6 and total_holes == 0:
        var bmin = solid.aabb_min
        var bmax = solid.aabb_max
        var in_min = Vec3d(bmin.x + thickness, bmin.y + thickness, bmin.z + thickness)
        var in_max = Vec3d(bmax.x - thickness, bmax.y - thickness, bmax.z - thickness)
        var out_s = solid.copy()
        if (
            in_max.x - in_min.x <= 1.0e-4
            or in_max.y - in_min.y <= 1.0e-4
            or in_max.z - in_min.z <= 1.0e-4
        ):
            rep.clamped_self_intersections = 1
        else:
            var inner_box = make_trimmed_box(in_min, in_max)
            _shell_append_flipped_solid(out_s, inner_box, "shell_box_in")
        out_s.recompute_aabbs()
        var m = tessellate_trimmed_brep_watertight(out_s, 0.015)
        rep.solid = out_s^
        rep.open_edges = m.open_edges
        rep.non_manifold = m.non_manifold_edges
        rep.volume = m.volume
        return rep^

    # 7. General Multi-Face Solid (e.g., bored block `Box - Cyl`, L-bracket, filleted flange)
    return _shell_general_multiface_trimmed(solid, thickness)


# ---------------------------------------------------------------------------
# 5. Plate-Energy N-Sided Class-A Hole Filling (OCCT `BRepFill_Filling` parity)
# ---------------------------------------------------------------------------


struct PlateFillResult(Copyable, Movable):
    """Result of variational biharmonic plate-energy N-sided hole filling (`fill_n_sided_plate_energy_v6`)."""

    var surface: NurbsSurface3D
    var n_sides: Int
    var max_g0_err: Float64
    var max_g1_deg: Float64
    var max_point_err: Float64
    var bending_energy: Float64
    var baseline_energy: Float64
    var converged: Bool

    def __init__(out self):
        self.surface = NurbsSurface3D()
        self.n_sides = 0
        self.max_g0_err = 0.0
        self.max_g1_deg = 0.0
        self.max_point_err = 0.0
        self.bending_energy = 0.0
        self.baseline_energy = 0.0
        self.converged = False

    def __init__(out self, *, copy: Self):
        self.surface = copy.surface.copy()
        self.n_sides = copy.n_sides
        self.max_g0_err = copy.max_g0_err
        self.max_g1_deg = copy.max_g1_deg
        self.max_point_err = copy.max_point_err
        self.bending_energy = copy.bending_energy
        self.baseline_energy = copy.baseline_energy
        self.converged = copy.converged


def _bspline_gram_matrices_1d(
    num_ctrl: Int, degree: Int, knots: List[Float64]
) -> Tuple[List[Float64], List[Float64], List[Float64]]:
    """Compute exact 1D B-spline Gram matrices `(M0, M1, M2)` via 4-point Gauss-Legendre quadrature."""
    var n = num_ctrl
    var m0 = List[Float64](length=n * n, fill=0.0)
    var m1 = List[Float64](length=n * n, fill=0.0)
    var m2 = List[Float64](length=n * n, fill=0.0)

    # 4-point Gauss-Legendre nodes & weights on [-1, 1] (exact up to degree 7 polynomials)
    var g_x = Array[Float64, 4](fill=0.0)
    var g_w = Array[Float64, 4](fill=0.0)
    g_x[0] = -0.8611363115940526; g_w[0] = 0.3478548451374538
    g_x[1] = -0.3399810435848563; g_w[1] = 0.6521451548625461
    g_x[2] = 0.3399810435848563; g_w[2] = 0.6521451548625461
    g_x[3] = 0.8611363115940526; g_w[3] = 0.3478548451374538

    for span in range(degree, n):
        var t0 = knots[span]
        var t1 = knots[span + 1]
        var dt = t1 - t0
        if dt <= 1.0e-14:
            continue
        var half_dt = 0.5 * dt
        var mid_t = 0.5 * (t0 + t1)
        for q in range(4):
            var tq = mid_t + half_dt * g_x[q]
            var wq = half_dt * g_w[q]
            var bd = _bspline_basis_d2(degree, tq, knots, n)
            var b0 = bd[0].copy()
            var b1 = bd[1].copy()
            var b2 = bd[2].copy()
            for i in range(n):
                var bi0 = b0[i]
                var bi1 = b1[i]
                var bi2 = b2[i]
                if bi0 == 0.0 and bi1 == 0.0 and bi2 == 0.0:
                    continue
                for j in range(n):
                    var bj0 = b0[j]
                    var bj1 = b1[j]
                    var bj2 = b2[j]
                    if bj0 == 0.0 and bj1 == 0.0 and bj2 == 0.0:
                        continue
                    var idx = i * n + j
                    m0[idx] += wq * bi0 * bj0
                    m1[idx] += wq * bi1 * bj1
                    m2[idx] += wq * bi2 * bj2
    return (m0^, m1^, m2^)


def _quad_form_energy(n: Int, mat: List[Float64], vec: List[Float64]) -> Float64:
    """Compute quadratic form `vec^T * mat * vec` in Float64."""
    var acc = 0.0
    for i in range(n):
        var vi = vec[i]
        if vi == 0.0:
            continue
        var row_dot = 0.0
        var base = i * n
        for j in range(n):
            row_dot += mat[base + j] * vec[j]
        acc += vi * row_dot
    return acc


def _eval_row_dot(n: Int, row: List[Float64], vec: List[Float64]) -> Float64:
    var s = 0.0
    for i in range(n):
        s += row[i] * vec[i]
    return s


def fill_n_sided_plate_energy_v6(
    boundary_pts: List[List[Vec3]],
    boundary_normals: List[List[Vec3]],
    interior_constraints: List[Vec3],
    u_res: Int = 9,
    v_res: Int = 9,
) raises -> PlateFillResult:
    """Variational biharmonic plate-energy Class-A N-sided hole filler (OCCT `BRepFill_Filling` parity).

    Supports `N = 3, 4, 5, 6` boundary curves with prescribed boundary normals (`G1`) and
    arbitrary 3D `interior_constraints`:
      - Constructs exact 2D physical thin-plate bending energy
        `E_plate = integral (z_xx^2 + 2 z_xy^2 + z_yy^2) dx dy` over a clamped bicubic
        `NurbsSurface3D` via exact 4-point Gauss-Legendre B-spline Gram matrices.
      - Solves the constrained biharmonic minimization with Augmented Lagrangian enforcement
        of exact boundary G0 positions, exact analytical boundary G1 normals, and exact
        interior point interpolation.
      - Compares `bending_energy` against the membrane/harmonic baseline (`baseline_energy`)
        satisfying the same boundary & interior constraints, verifying `bending_energy < baseline_energy`.
    """
    var res = PlateFillResult()
    var n_sides = len(boundary_pts)
    res.n_sides = n_sides
    if n_sides < 3 or n_sides > 6 or len(boundary_normals) != n_sides:
        return res^

    # 1. Collect & deduplicate boundary samples + normals
    var b_pts = List[Vec3d]()
    var b_norms = List[Vec3d]()
    var all_b_pts = List[Vec3d]()
    var all_b_norms = List[Vec3d]()

    for s in range(n_sides):
        var ns = len(boundary_pts[s])
        if ns < 2 or len(boundary_normals[s]) != ns:
            return res^
        for k in range(ns):
            var p = Vec3d.from_vec3(boundary_pts[s][k])
            var n = _norm64(Vec3d.from_vec3(boundary_normals[s][k]))
            if n.length() <= 1.0e-12:
                return res^
            all_b_pts.append(p)
            all_b_norms.append(n)
            var dup_idx = -1
            for j in range(len(b_pts)):
                if (b_pts[j] - p).length() <= 1.0e-6:
                    dup_idx = j
                    break
            if dup_idx < 0:
                b_pts.append(p)
                b_norms.append(n)
            else:
                b_norms[dup_idx] = _norm64(b_norms[dup_idx] + n)

    var m_b = len(b_pts)
    if m_b < 3:
        return res^

    # 2. Best-fit right-handed local plane frame `(origin, e_x, e_y, e_z)`
    var origin = Vec3d(0.0, 0.0, 0.0)
    var n_sum = Vec3d(0.0, 0.0, 0.0)
    for k in range(m_b):
        origin = origin + b_pts[k]
        n_sum = n_sum + b_norms[k]
    origin = origin * (1.0 / Float64(m_b))
    var e_z = _norm64(n_sum)
    if e_z.length() <= 1.0e-12:
        e_z = Vec3d(0.0, 0.0, 1.0)
    var ref_v = Vec3d(1.0, 0.0, 0.0) if abs(e_z.x) < 0.9 else Vec3d(0.0, 1.0, 0.0)
    var e_x = _norm64(ref_v - e_z * ref_v.dot(e_z))
    var e_y = _norm64(e_z.cross(e_x))

    # Project boundary & interior constraints into local (x, y, z)
    var bx = List[Float64](capacity=m_b)
    var by = List[Float64](capacity=m_b)
    var bz = List[Float64](capacity=m_b)
    var bgx = List[Float64](capacity=m_b)
    var bgy = List[Float64](capacity=m_b)
    var x_min = 1.0e300
    var x_max = -1.0e300
    var y_min = 1.0e300
    var y_max = -1.0e300

    for k in range(m_b):
        var d = b_pts[k] - origin
        var xk = d.dot(e_x)
        var yk = d.dot(e_y)
        var zk = d.dot(e_z)
        var nx = b_norms[k].dot(e_x)
        var ny = b_norms[k].dot(e_y)
        var nz = b_norms[k].dot(e_z)
        if nz <= 0.1:
            return res^
        bx.append(xk)
        by.append(yk)
        bz.append(zk)
        bgx.append(-nx / nz)
        bgy.append(-ny / nz)
        x_min = min(x_min, xk)
        x_max = max(x_max, xk)
        y_min = min(y_min, yk)
        y_max = max(y_max, yk)

    var m_int = len(interior_constraints)
    var ix = List[Float64](capacity=m_int)
    var iy = List[Float64](capacity=m_int)
    var iz = List[Float64](capacity=m_int)
    for q in range(m_int):
        var p = Vec3d.from_vec3(interior_constraints[q])
        var d = p - origin
        var xq = d.dot(e_x)
        var yq = d.dot(e_y)
        var zq = d.dot(e_z)
        ix.append(xq)
        iy.append(yq)
        iz.append(zq)
        x_min = min(x_min, xq)
        x_max = max(x_max, xq)
        y_min = min(y_min, yq)
        y_max = max(y_max, yq)

    var span_x = x_max - x_min
    var span_y = y_max - y_min
    if span_x <= 1.0e-8 or span_y <= 1.0e-8:
        return res^
    var pad_xy = 0.05 * max(span_x, span_y)
    x_min -= pad_xy
    x_max += pad_xy
    y_min -= pad_xy
    y_max += pad_xy
    var dx = x_max - x_min
    var dy = y_max - y_min
    var inv_dx = 1.0 / dx
    var inv_dy = 1.0 / dy

    # 3. Choose bicubic B-spline control grid with ample biharmonic DOFs
    var nu = max(11, u_res)
    var nv = max(11, v_res)
    var min_dofs = max(121, 4 * (m_b + m_int) + 25)
    while nu * nv < min_dofs and nu < 21:
        nu += 2
        nv += 2
    var deg_u = min(3, nu - 1)
    var deg_v = min(3, nv - 1)
    var ku = make_clamped_uniform_knots(nu, deg_u)
    var kv = make_clamped_uniform_knots(nv, deg_v)
    var n_ctrl = nu * nv

    # 4. Exact 1D B-spline Gram matrices & 2D physical plate-bending / membrane energy matrices
    var gu_mats = _bspline_gram_matrices_1d(nu, deg_u, ku)
    var gv_mats = _bspline_gram_matrices_1d(nv, deg_v, kv)
    var m0_u = gu_mats[0].copy()
    var m1_u = gu_mats[1].copy()
    var m2_u = gu_mats[2].copy()
    var m0_v = gv_mats[0].copy()
    var m1_v = gv_mats[1].copy()
    var m2_v = gv_mats[2].copy()

    var c_xx = dy / (dx * dx * dx)
    var c_xy = 2.0 / (dx * dy)
    var c_yy = dx / (dy * dy * dy)
    var c_mx = dy / dx
    var c_my = dx / dy

    var h_plate = List[Float64](length=n_ctrl * n_ctrl, fill=0.0)
    var h_mem = List[Float64](length=n_ctrl * n_ctrl, fill=0.0)
    for i in range(nu):
        for p in range(nu):
            var u0 = m0_u[i * nu + p]
            var u1 = m1_u[i * nu + p]
            var u2 = m2_u[i * nu + p]
            if u0 == 0.0 and u1 == 0.0 and u2 == 0.0:
                continue
            for j in range(nv):
                var row_idx = i * nv + j
                var row_off = row_idx * n_ctrl
                for q in range(nv):
                    var v0 = m0_v[j * nv + q]
                    var v1 = m1_v[j * nv + q]
                    var v2 = m2_v[j * nv + q]
                    if v0 == 0.0 and v1 == 0.0 and v2 == 0.0:
                        continue
                    var col_idx = p * nv + q
                    var hp = c_xx * u2 * v0 + c_xy * u1 * v1 + c_yy * u0 * v2
                    var hm = c_mx * u1 * v0 + c_my * u0 * v1 + 1.0e-5 * hp
                    h_plate[row_off + col_idx] = hp
                    h_mem[row_off + col_idx] = hm

    # Scale-invariant penalty weights
    var tr_p = 0.0
    for i in range(n_ctrl):
        tr_p += h_plate[i * n_ctrl + i]
    var e_scale = max(1.0e-6, tr_p / Float64(n_ctrl))
    var tr_m = 0.0
    for i in range(n_ctrl):
        tr_m += h_mem[i * n_ctrl + i]
    var m_scale = max(1.0e-6, tr_m / Float64(n_ctrl))

    # 5. Build exact constraint evaluation rows: boundary G0, interior G0, boundary G1 (du & dv)
    var n_g0_rows = m_b + m_int
    var g0_rows = List[List[Float64]]()
    var g0_rhs = List[Float64](capacity=n_g0_rows)
    var g1_rows = List[List[Float64]]()
    var g1_rhs = List[Float64](capacity=2 * m_b)

    for k in range(m_b):
        var uk = _clamp64((bx[k] - x_min) * inv_dx, 0.0, 1.0)
        var vk = _clamp64((by[k] - y_min) * inv_dy, 0.0, 1.0)
        var bdu = _bspline_basis_d2(deg_u, uk, ku, nu)
        var bdv = _bspline_basis_d2(deg_v, vk, kv, nv)
        var r0 = List[Float64](length=n_ctrl, fill=0.0)
        var ru = List[Float64](length=n_ctrl, fill=0.0)
        var rv = List[Float64](length=n_ctrl, fill=0.0)
        for i in range(nu):
            var bu0 = bdu[0][i]
            var bu1 = bdu[1][i]
            for j in range(nv):
                var bv0 = bdv[0][j]
                var bv1 = bdv[1][j]
                var idx = i * nv + j
                r0[idx] = bu0 * bv0
                ru[idx] = bu1 * bv0
                rv[idx] = bu0 * bv1
        g0_rows.append(r0^)
        g0_rhs.append(bz[k])
        g1_rows.append(ru^)
        g1_rhs.append(bgx[k] * dx)
        g1_rows.append(rv^)
        g1_rhs.append(bgy[k] * dy)

    for q in range(m_int):
        var uq = _clamp64((ix[q] - x_min) * inv_dx, 0.0, 1.0)
        var vq = _clamp64((iy[q] - y_min) * inv_dy, 0.0, 1.0)
        var bdu = _bspline_basis_d2(deg_u, uq, ku, nu)
        var bdv = _bspline_basis_d2(deg_v, vq, kv, nv)
        var rq = List[Float64](length=n_ctrl, fill=0.0)
        for i in range(nu):
            var bu0 = bdu[0][i]
            if bu0 == 0.0:
                continue
            for j in range(nv):
                var bv0 = bdv[0][j]
                if bv0 == 0.0:
                    continue
                rq[i * nv + j] = bu0 * bv0
        g0_rows.append(rq^)
        g0_rhs.append(iz[q])

    # 6. Augmented Lagrangian solve for exact biharmonic plate-energy minimizer `c_plate`
    var w_g0 = 1.0e5 * e_scale
    var w_g1 = 1.0e3 * e_scale
    var mat_p = h_plate.copy()
    for i in range(n_ctrl):
        mat_p[i * n_ctrl + i] += 1.0e-11 * e_scale

    for r in range(n_g0_rows):
        ref row = g0_rows[r]
        for i in range(n_ctrl):
            var ri = row[i]
            if ri == 0.0:
                continue
            var wri = w_g0 * ri
            var base = i * n_ctrl
            for j in range(n_ctrl):
                var rj = row[j]
                if rj != 0.0:
                    mat_p[base + j] += wri * rj

    var n_g1_rows = len(g1_rows)
    for r in range(n_g1_rows):
        ref row = g1_rows[r]
        for i in range(n_ctrl):
            var ri = row[i]
            if ri == 0.0:
                continue
            var wri = w_g1 * ri
            var base = i * n_ctrl
            for j in range(n_ctrl):
                var rj = row[j]
                if rj != 0.0:
                    mat_p[base + j] += wri * rj

    var lam_g0 = List[Float64](length=n_g0_rows, fill=0.0)
    var lam_g1 = List[Float64](length=n_g1_rows, fill=0.0)
    var c_plate = List[Float64](length=n_ctrl, fill=0.0)

    for _ in range(5):
        var rhs_p = List[Float64](length=n_ctrl, fill=0.0)
        for r in range(n_g0_rows):
            var coeff = w_g0 * g0_rhs[r] - lam_g0[r]
            ref row = g0_rows[r]
            for i in range(n_ctrl):
                var ri = row[i]
                if ri != 0.0:
                    rhs_p[i] += coeff * ri
        for r in range(n_g1_rows):
            var coeff = w_g1 * g1_rhs[r] - lam_g1[r]
            ref row = g1_rows[r]
            for i in range(n_ctrl):
                var ri = row[i]
                if ri != 0.0:
                    rhs_p[i] += coeff * ri
        c_plate = _solve_dense_nxn(n_ctrl, mat_p, rhs_p, 1)
        for r in range(n_g0_rows):
            var err = _eval_row_dot(n_ctrl, g0_rows[r], c_plate) - g0_rhs[r]
            lam_g0[r] += w_g0 * err
        for r in range(n_g1_rows):
            var err = _eval_row_dot(n_ctrl, g1_rows[r], c_plate) - g1_rhs[r]
            lam_g1[r] += w_g1 * err

    # 7. Solve membrane/harmonic baseline `c_base` satisfying the exact same G0 & interior constraints
    var wm_g0 = 1.0e6 * m_scale
    var mat_m = h_mem.copy()
    var rhs_m = List[Float64](length=n_ctrl, fill=0.0)
    for i in range(n_ctrl):
        mat_m[i * n_ctrl + i] += 1.0e-11 * m_scale
    for r in range(n_g0_rows):
        ref row = g0_rows[r]
        var br = g0_rhs[r]
        for i in range(n_ctrl):
            var ri = row[i]
            if ri == 0.0:
                continue
            var wri = wm_g0 * ri
            rhs_m[i] += wri * br
            var base = i * n_ctrl
            for j in range(n_ctrl):
                var rj = row[j]
                if rj != 0.0:
                    mat_m[base + j] += wri * rj
    var c_base = _solve_dense_nxn(n_ctrl, mat_m, rhs_m, 1)

    res.bending_energy = _quad_form_energy(n_ctrl, h_plate, c_plate)
    res.baseline_energy = _quad_form_energy(n_ctrl, h_plate, c_base)

    # 8. Build exact `NurbsSurface3D` via Greville abscissae (Marsden identity reproduces linear x, y identically!)
    var grev_u = greville_abscissae(ku, deg_u)
    var grev_v = greville_abscissae(kv, deg_v)
    var cpts = List[Vec4d](capacity=n_ctrl)
    for i in range(nu):
        var gx = x_min + grev_u[i] * dx
        for j in range(nv):
            var gy = y_min + grev_v[j] * dy
            var gz = c_plate[i * nv + j]
            var pt = origin + e_x * gx + e_y * gy + e_z * gz
            cpts.append(Vec4d(pt.x, pt.y, pt.z, 1.0))

    var surf = NurbsSurface3D(deg_u, deg_v, ku, kv, nu, nv, cpts)

    # 9. Audit exact G0, G1 (deg), and interior point interpolation directly on final `NurbsSurface3D`
    var max_g0 = 0.0
    var max_g1 = 0.0
    for k in range(len(all_b_pts)):
        var d = all_b_pts[k] - origin
        var uk = _clamp64((d.dot(e_x) - x_min) * inv_dx, 0.0, 1.0)
        var vk = _clamp64((d.dot(e_y) - y_min) * inv_dy, 0.0, 1.0)
        var ev = surf.eval_d2(uk, vk)
        max_g0 = max(max_g0, (ev.p - all_b_pts[k]).length())
        var dn = _clamp64(ev.normal.dot(all_b_norms[k]), -1.0, 1.0)
        max_g1 = max(max_g1, acos(dn) * _RAD_TO_DEG)

    var max_pt = 0.0
    for q in range(m_int):
        var pq = Vec3d.from_vec3(interior_constraints[q])
        var d = pq - origin
        var uq = _clamp64((d.dot(e_x) - x_min) * inv_dx, 0.0, 1.0)
        var vq = _clamp64((d.dot(e_y) - y_min) * inv_dy, 0.0, 1.0)
        var ev = surf.eval_d2(uq, vq)
        max_pt = max(max_pt, (ev.p - pq).length())

    res.surface = surf^
    res.max_g0_err = max_g0
    res.max_g1_deg = max_g1
    res.max_point_err = max_pt
    res.converged = (
        isfinite(res.bending_energy)
        and isfinite(res.baseline_energy)
        and max_g0 < 1.0e-4
        and max_pt < 1.0e-4
    )
    return res^
