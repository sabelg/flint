"""Pure-Mojo 1.3 Differential Geometry, NURBS & Trimmed B-Rep Face Kernel (`flint.procedural.geom_kernel`).

Clean-room industrial CAD geometric kernel in 100% Pure Mojo 1.3:
  - Precision `Float64` differential geometry types (`Vec2d`, `Vec4d`, `Frame3d`, `SurfEval`).
  - Zero-heap stack-allocated Piegl & Tiller B-spline math:
      * `find_span` (Algorithm A2.1)
      * `basis_funs` (Algorithm A2.2, `Array[Float64, 8]`)
      * `ders_basis_funs` (Algorithm A2.3, `Array[Float64, 64]`, `MAX_P = 7`)
  - Exact rational `NurbsCurve3D` (`eval_d2`, Boehm `insert_knot` A5.1, `refine_knots` A5.4,
    degree elevation, Newton `project_point`) and `NurbsSurface3D` (`eval_d2 -> SurfEval` exact
    rational quotient derivatives, `insert_knot_u/v`, `refine_knots_u/v`, `decompose_bezier` A5.7
    returning `List[BezierPatch]` with convex-hull AABB + exact Gauss-map normal cone).
  - Constructive NURBS surface builders:
      * `nurbs_loft_sections` (exact section-interpolating skinning)
      * `nurbs_coons_patch` (exact bilinearly blended Coons patch `L_u + L_v - B_uv`)
      * `nurbs_gordon_surface` (exact bidirectional curve-network Gordon surface `S_u + S_v - S_uv`)
  - Full-frame `AnalyticSurf3D` (`Plane`, `Cylinder`, `Sphere`, `Cone`, `Torus`) with exact
    `eval_d2(u, v) -> SurfEval` and `project(p) -> Vec2d`.
  - Trimmed face topology (`NurbsCurve2D`, `PCurve2D`, `CoEdge`, `UVLoop`, `TrimmedFace`)
    with UV point-in-face winding test (outer + inner holes) and `same_parameter` deviation
    audit `max || S(c(t)) - C(t) ||`.
"""

from std.collections import List
from std.math import abs, acos, asin, atan2, cos, isfinite, max, min, sin, sqrt

from flint.procedural.brep import (
    SURFACE_CONE,
    SURFACE_CYLINDER,
    SURFACE_PLANE,
    SURFACE_SPHERE,
    SURFACE_TORUS,
    AnalyticSurface,
    Vec3d,
)

comptime GEOM_PI: Float64 = 3.14159265358979323846
comptime GEOM_TAU: Float64 = 6.28318530717958647692
comptime GEOM_HALF_PI: Float64 = 1.57079632679489661923
comptime MAX_P: Int = 7
comptime _KNOT_EPS: Float64 = 1.0e-12


# ============================================================================
# 1. Core Value Types & Vec3d Utilities
# ============================================================================


@always_inline
def clamp_f64(x: Float64, lo: Float64, hi: Float64) -> Float64:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


@always_inline
def wrap_angle_tau(a: Float64) -> Float64:
    """Wrap angle into `[0, 2*pi)`."""
    var r = a
    while r < 0.0:
        r += GEOM_TAU
    while r >= GEOM_TAU:
        r -= GEOM_TAU
    return r


@always_inline
def vec3d_neg(v: Vec3d) -> Vec3d:
    return Vec3d(-v.x, -v.y, -v.z)


@always_inline
def vec3d_dist_sq(a: Vec3d, b: Vec3d) -> Float64:
    var d = a - b
    return d.dot(d)


@always_inline
def vec3d_dist(a: Vec3d, b: Vec3d) -> Float64:
    return (a - b).length()


@always_inline
def vec3d_normalize(v: Vec3d) -> Vec3d:
    var l = v.length()
    if l <= 1.0e-15:
        return Vec3d(0.0, 0.0, 1.0)
    return v * (1.0 / l)


@always_inline
def vec3d_lerp(a: Vec3d, b: Vec3d, t: Float64) -> Vec3d:
    return a * (1.0 - t) + b * t


@fieldwise_init
struct Vec2d(Copyable, ImplicitlyCopyable, Movable):
    """Precision Float64 2D parametric UV coordinate vector."""
    var u: Float64
    var v: Float64

    def __add__(self, o: Vec2d) -> Vec2d:
        return Vec2d(self.u + o.u, self.v + o.v)

    def __sub__(self, o: Vec2d) -> Vec2d:
        return Vec2d(self.u - o.u, self.v - o.v)

    def __mul__(self, s: Float64) -> Vec2d:
        return Vec2d(self.u * s, self.v * s)

    def dot(self, o: Vec2d) -> Float64:
        return self.u * o.u + self.v * o.v

    def cross(self, o: Vec2d) -> Float64:
        return self.u * o.v - self.v * o.u

    def length_sq(self) -> Float64:
        return self.u * self.u + self.v * self.v

    def length(self) -> Float64:
        return sqrt(self.u * self.u + self.v * self.v)

    def normalized(self) -> Vec2d:
        var l = self.length()
        if l <= 1.0e-15:
            return Vec2d(1.0, 0.0)
        return Vec2d(self.u / l, self.v / l)


@fieldwise_init
struct Vec4d(Copyable, ImplicitlyCopyable, Movable):
    """Precision Float64 homogeneous 3D point `(w*x, w*y, w*z, w)`."""
    var x: Float64
    var y: Float64
    var z: Float64
    var w: Float64

    @staticmethod
    def from_point_weight(p: Vec3d, w: Float64 = 1.0) -> Vec4d:
        return Vec4d(p.x * w, p.y * w, p.z * w, w)

    def xyz(self) -> Vec3d:
        return Vec3d(self.x, self.y, self.z)

    def to_vec3d(self) -> Vec3d:
        if abs(self.w) <= 1.0e-15:
            return Vec3d(self.x, self.y, self.z)
        var inv_w = 1.0 / self.w
        return Vec3d(self.x * inv_w, self.y * inv_w, self.z * inv_w)

    def __add__(self, o: Vec4d) -> Vec4d:
        return Vec4d(self.x + o.x, self.y + o.y, self.z + o.z, self.w + o.w)

    def __sub__(self, o: Vec4d) -> Vec4d:
        return Vec4d(self.x - o.x, self.y - o.y, self.z - o.z, self.w - o.w)

    def __mul__(self, s: Float64) -> Vec4d:
        return Vec4d(self.x * s, self.y * s, self.z * s, self.w * s)


@fieldwise_init
struct Frame3d(Copyable, ImplicitlyCopyable, Movable):
    """Right-handed orthonormal 3D coordinate frame."""
    var origin: Vec3d
    var x_dir: Vec3d
    var y_dir: Vec3d
    var z_dir: Vec3d

    @staticmethod
    def identity() -> Frame3d:
        return Frame3d(
            Vec3d(0.0, 0.0, 0.0),
            Vec3d(1.0, 0.0, 0.0),
            Vec3d(0.0, 1.0, 0.0),
            Vec3d(0.0, 0.0, 1.0),
        )

    @staticmethod
    def from_origin_z(origin: Vec3d, z_axis: Vec3d) -> Frame3d:
        var z = vec3d_normalize(z_axis)
        var ref_dir = Vec3d(1.0, 0.0, 0.0)
        if abs(z.x) > 0.9:
            ref_dir = Vec3d(0.0, 1.0, 0.0)
        var x = vec3d_normalize(ref_dir - z * ref_dir.dot(z))
        var y = vec3d_normalize(z.cross(x))
        return Frame3d(origin, x, y, z)

    @staticmethod
    def from_origin_xz(origin: Vec3d, x_hint: Vec3d, z_axis: Vec3d) -> Frame3d:
        var z = vec3d_normalize(z_axis)
        var x_proj = x_hint - z * x_hint.dot(z)
        if x_proj.length() <= 1.0e-12:
            return Frame3d.from_origin_z(origin, z)
        var x = vec3d_normalize(x_proj)
        var y = vec3d_normalize(z.cross(x))
        return Frame3d(origin, x, y, z)

    def to_world_point(self, local: Vec3d) -> Vec3d:
        return (
            self.origin
            + self.x_dir * local.x
            + self.y_dir * local.y
            + self.z_dir * local.z
        )

    def to_local_point(self, world: Vec3d) -> Vec3d:
        var d = world - self.origin
        return Vec3d(d.dot(self.x_dir), d.dot(self.y_dir), d.dot(self.z_dir))

    def to_world_vec(self, local: Vec3d) -> Vec3d:
        return self.x_dir * local.x + self.y_dir * local.y + self.z_dir * local.z

    def to_local_vec(self, world: Vec3d) -> Vec3d:
        return Vec3d(
            world.dot(self.x_dir), world.dot(self.y_dir), world.dot(self.z_dir)
        )


@fieldwise_init
struct SurfEval(Copyable, ImplicitlyCopyable, Movable):
    """Exact 2nd-order differential geometry evaluation of a 3D parametric surface."""
    var p: Vec3d
    var du: Vec3d
    var dv: Vec3d
    var duu: Vec3d
    var duv: Vec3d
    var dvv: Vec3d
    var normal: Vec3d
    var E: Float64
    var F: Float64
    var G: Float64
    var L: Float64
    var M: Float64
    var N: Float64
    var gauss_k: Float64
    var mean_h: Float64

    def flipped(self) -> SurfEval:
        return SurfEval(
            self.p,
            self.du,
            self.dv,
            self.duu,
            self.duv,
            self.dvv,
            vec3d_neg(self.normal),
            self.E,
            self.F,
            self.G,
            -self.L,
            -self.M,
            -self.N,
            self.gauss_k,
            -self.mean_h,
        )


def make_surf_eval(
    p: Vec3d,
    du: Vec3d,
    dv: Vec3d,
    duu: Vec3d,
    duv: Vec3d,
    dvv: Vec3d,
    fallback_normal: Vec3d = Vec3d(0.0, 0.0, 1.0),
) -> SurfEval:
    """Build `SurfEval` computing unit normal, I/II fundamental forms, Gaussian `K`, Mean `H`."""
    var n_raw = du.cross(dv)
    var n_len = n_raw.length()
    var normal: Vec3d
    if n_len > 1.0e-15:
        normal = n_raw * (1.0 / n_len)
    else:
        normal = vec3d_normalize(fallback_normal)

    var E = du.dot(du)
    var F = du.dot(dv)
    var G = dv.dot(dv)

    var L = duu.dot(normal)
    var M = duv.dot(normal)
    var N = dvv.dot(normal)

    var denom = E * G - F * F
    var gauss_k = 0.0
    var mean_h = 0.0
    if denom > 1.0e-24:
        gauss_k = (L * N - M * M) / denom
        mean_h = (E * N - 2.0 * F * M + G * L) / (2.0 * denom)

    return SurfEval(
        p, du, dv, duu, duv, dvv, normal, E, F, G, L, M, N, gauss_k, mean_h
    )


@fieldwise_init
struct CurveEval3D(Copyable, ImplicitlyCopyable, Movable):
    """Exact 2nd-order evaluation of a 3D parametric curve."""
    var p: Vec3d
    var d1: Vec3d
    var d2: Vec3d

    def tangent(self) -> Vec3d:
        return vec3d_normalize(self.d1)

    def curvature(self) -> Float64:
        var v_len = self.d1.length()
        if v_len <= 1.0e-15:
            return 0.0
        var c = self.d1.cross(self.d2).length()
        return c / (v_len * v_len * v_len)


@fieldwise_init
struct CurveEval2D(Copyable, ImplicitlyCopyable, Movable):
    """Exact 2nd-order evaluation of a 2D parametric curve."""
    var p: Vec2d
    var d1: Vec2d
    var d2: Vec2d

    def tangent(self) -> Vec2d:
        return self.d1.normalized()


@fieldwise_init
struct CurveProjResult(Copyable, ImplicitlyCopyable, Movable):
    """Point-to-curve projection result."""
    var u: Float64
    var point: Vec3d
    var dist: Float64


@fieldwise_init
struct SurfProjResult(Copyable, ImplicitlyCopyable, Movable):
    """Point-to-surface projection result."""
    var uv: Vec2d
    var point: Vec3d
    var dist: Float64


# ============================================================================
# 2. Zero-Heap Stack-Allocated Piegl & Tiller B-Spline Algorithms (A2.1–A2.3)
# ============================================================================


def find_span(n: Int, p: Int, u: Float64, knots: List[Float64]) -> Int:
    """Piegl & Tiller Algorithm A2.1: binary search for knot span index `i` (`U[i] <= u < U[i+1]`).

    `n` is `num_ctrl_pts - 1`; `len(knots) == n + p + 2`.
    """
    if u >= knots[n + 1]:
        return n
    if u <= knots[p]:
        return p
    var low = p
    var high = n + 1
    var mid = (low + high) >> 1
    while u < knots[mid] or u >= knots[mid + 1]:
        if u < knots[mid]:
            high = mid
        else:
            low = mid
        mid = (low + high) >> 1
    return mid


def basis_funs(
    span: Int, u: Float64, p: Int, knots: List[Float64]
) -> Array[Float64, 8]:
    """Piegl & Tiller Algorithm A2.2: non-vanishing B-spline basis functions `N[0..p]` on stack."""
    var N = Array[Float64, 8](fill=0.0)
    var left = Array[Float64, 8](fill=0.0)
    var right = Array[Float64, 8](fill=0.0)
    N[0] = 1.0
    for j in range(1, p + 1):
        left[j] = u - knots[span + 1 - j]
        right[j] = knots[span + j] - u
        var saved = 0.0
        for r in range(j):
            var denom = right[r + 1] + left[j - r]
            var temp = 0.0
            if abs(denom) > 1.0e-15:
                temp = N[r] / denom
            N[r] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        N[j] = saved
    return N^


def ders_basis_funs(
    span: Int, u: Float64, p: Int, n_ders: Int, knots: List[Float64]
) -> Array[Float64, 64]:
    """Piegl & Tiller Algorithm A2.3: basis functions & derivatives up to order `n_ders` (`p <= MAX_P = 7`).

    Returned flat in row-major order `ders[k * (p + 1) + j]` for derivative `k in 0..n_ders`
    and basis function `j in 0..p`. Zero heap allocations.
    """
    var s = p + 1
    var ders = Array[Float64, 64](fill=0.0)
    var ndu = Array[Float64, 64](fill=0.0)
    var left = Array[Float64, 8](fill=0.0)
    var right = Array[Float64, 8](fill=0.0)
    var a = Array[Float64, 16](fill=0.0)

    ndu[0] = 1.0
    for j in range(1, p + 1):
        left[j] = u - knots[span + 1 - j]
        right[j] = knots[span + j] - u
        var saved = 0.0
        for r in range(j):
            # Lower triangle: knot differences
            var denom = right[r + 1] + left[j - r]
            ndu[j * s + r] = denom
            var temp = 0.0
            if abs(denom) > 1.0e-15:
                temp = ndu[r * s + (j - 1)] / denom
            # Upper triangle: basis functions
            ndu[r * s + j] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        ndu[j * s + j] = saved

    # Load 0th-order basis functions
    for j in range(p + 1):
        ders[j] = ndu[j * s + p]

    var kmax = min(n_ders, p)
    for r in range(p + 1):
        var s1 = 0
        var s2 = 1
        a[0] = 1.0
        for k in range(1, kmax + 1):
            var d = 0.0
            var rk = r - k
            var pk = p - k
            if r >= k:
                var denom0 = ndu[(pk + 1) * s + rk]
                var a0 = 0.0
                if abs(denom0) > 1.0e-15:
                    a0 = a[s1 * s + 0] / denom0
                a[s2 * s + 0] = a0
                d = a0 * ndu[rk * s + pk]
            var j1 = 1 if rk >= -1 else -rk
            var j2 = k - 1 if (r - 1) <= pk else p - r
            for j in range(j1, j2 + 1):
                var denom_j = ndu[(pk + 1) * s + (rk + j)]
                var aj = 0.0
                if abs(denom_j) > 1.0e-15:
                    aj = (a[s1 * s + j] - a[s1 * s + j - 1]) / denom_j
                a[s2 * s + j] = aj
                d += aj * ndu[(rk + j) * s + pk]
            if r <= pk:
                var denom_k = ndu[(pk + 1) * s + r]
                var ak = 0.0
                if abs(denom_k) > 1.0e-15:
                    ak = -a[s1 * s + k - 1] / denom_k
                a[s2 * s + k] = ak
                d += ak * ndu[r * s + pk]
            ders[k * s + r] = d
            var tmp_s = s1
            s1 = s2
            s2 = tmp_s

    # Multiply through by factorial scaling factors
    var r_fac = p
    for k in range(1, kmax + 1):
        var scale = Float64(r_fac)
        for j in range(p + 1):
            ders[k * s + j] *= scale
        r_fac *= p - k

    return ders^


def make_clamped_uniform_knots(num_ctrl: Int, degree: Int) -> List[Float64]:
    """Generate a clamped uniform knot vector on `[0, 1]` of length `num_ctrl + degree + 1`."""
    var knots = List[Float64]()
    var n_int = num_ctrl - degree - 1
    for _ in range(degree + 1):
        knots.append(0.0)
    if n_int > 0:
        for i in range(1, n_int + 1):
            knots.append(Float64(i) / Float64(n_int + 1))
    for _ in range(degree + 1):
        knots.append(1.0)
    return knots^


def make_averaged_knots(params: List[Float64], degree: Int) -> List[Float64]:
    """Piegl & Tiller Eq. 9.8 knot-averaging vector from sorted interpolation parameters."""
    var n = len(params) - 1
    var knots = List[Float64]()
    var t0 = params[0]
    var t1 = params[n]
    for _ in range(degree + 1):
        knots.append(t0)
    for j in range(1, n - degree + 1):
        var acc = 0.0
        for i in range(j, j + degree):
            acc += params[i]
        knots.append(acc / Float64(degree))
    for _ in range(degree + 1):
        knots.append(t1)
    return knots^


def greville_abscissae(knots: List[Float64], degree: Int) -> List[Float64]:
    """Compute Greville abscissae `xi_i = (1/p) * sum_{r=1}^p U[i+r]`."""
    var n_ctrl = len(knots) - degree - 1
    var xi = List[Float64]()
    if degree <= 0:
        for i in range(n_ctrl):
            xi.append(knots[i])
        return xi^
    var inv_p = 1.0 / Float64(degree)
    for i in range(n_ctrl):
        var acc = 0.0
        for r in range(1, degree + 1):
            acc += knots[i + r]
        xi.append(acc * inv_p)
    return xi^


def _sort_f64_list(mut xs: List[Float64]):
    """In-place insertion sort for small/medium knot lists (deterministic, zero alloc)."""
    var n = len(xs)
    for i in range(1, n):
        var key = xs[i]
        var j = i - 1
        while j >= 0 and xs[j] > key:
            xs[j + 1] = xs[j]
            j -= 1
        xs[j + 1] = key


def solve_linear_system(
    a_in: List[Float64], b_in: List[Float64], n: Int
) -> List[Float64]:
    """Solve dense `n x n` linear system `A x = b` via Gaussian elimination with partial pivoting."""
    var A = a_in.copy()
    var b = b_in.copy()
    for col in range(n):
        var pivot_row = col
        var max_val = abs(A[col * n + col])
        for row in range(col + 1, n):
            var v = abs(A[row * n + col])
            if v > max_val:
                max_val = v
                pivot_row = row
        if pivot_row != col:
            for k in range(col, n):
                var tmp = A[col * n + k]
                A[col * n + k] = A[pivot_row * n + k]
                A[pivot_row * n + k] = tmp
            var tb = b[col]
            b[col] = b[pivot_row]
            b[pivot_row] = tb
        var diag = A[col * n + col]
        if abs(diag) <= 1.0e-15:
            continue
        var inv_diag = 1.0 / diag
        for row in range(col + 1, n):
            var factor = A[row * n + col] * inv_diag
            if abs(factor) > 0.0:
                A[row * n + col] = 0.0
                for k in range(col + 1, n):
                    A[row * n + k] -= factor * A[col * n + k]
                b[row] -= factor * b[col]
    var x = List[Float64]()
    for _ in range(n):
        x.append(0.0)
    var row = n - 1
    while row >= 0:
        var sum = b[row]
        for k in range(row + 1, n):
            sum -= A[row * n + k] * x[k]
        var diag = A[row * n + row]
        if abs(diag) > 1.0e-15:
            x[row] = sum / diag
        else:
            x[row] = 0.0
        row -= 1
    return x^


def solve_linear_multi_rhs(
    a_in: List[Float64], b_in: List[Float64], n: Int, nrhs: Int
) -> List[Float64]:
    """Solve `A X = B` for `n x n` `A` and `n x nrhs` row-major `B` via single LU elimination."""
    var A = a_in.copy()
    var B = b_in.copy()
    for col in range(n):
        var pivot_row = col
        var max_val = abs(A[col * n + col])
        for row in range(col + 1, n):
            var v = abs(A[row * n + col])
            if v > max_val:
                max_val = v
                pivot_row = row
        if pivot_row != col:
            for k in range(col, n):
                var tmp = A[col * n + k]
                A[col * n + k] = A[pivot_row * n + k]
                A[pivot_row * n + k] = tmp
            for r in range(nrhs):
                var tb = B[col * nrhs + r]
                B[col * nrhs + r] = B[pivot_row * nrhs + r]
                B[pivot_row * nrhs + r] = tb
        var diag = A[col * n + col]
        if abs(diag) <= 1.0e-15:
            continue
        var inv_diag = 1.0 / diag
        for row in range(col + 1, n):
            var factor = A[row * n + col] * inv_diag
            if abs(factor) > 0.0:
                A[row * n + col] = 0.0
                for k in range(col + 1, n):
                    A[row * n + k] -= factor * A[col * n + k]
                for r in range(nrhs):
                    B[row * nrhs + r] -= factor * B[col * nrhs + r]
    var X = List[Float64]()
    for _ in range(n * nrhs):
        X.append(0.0)
    var row = n - 1
    while row >= 0:
        var diag = A[row * n + row]
        var inv_diag = 1.0 / diag if abs(diag) > 1.0e-15 else 0.0
        for r in range(nrhs):
            var sum = B[row * nrhs + r]
            for k in range(row + 1, n):
                sum -= A[row * n + k] * X[k * nrhs + r]
            X[row * nrhs + r] = sum * inv_diag
        row -= 1
    return X^


# ============================================================================
# 3. Rational 3D NURBS Curve (`NurbsCurve3D`)
# ============================================================================


struct NurbsCurve3D(Copyable, Movable):
    """Exact rational 3D NURBS curve with homogeneous control points `Vec4d(wx, wy, wz, w)`."""
    var degree: Int
    var knots: List[Float64]
    var ctrl_pts: List[Vec4d]

    def __init__(out self):
        self.degree = 1
        self.knots = List[Float64]()
        self.ctrl_pts = List[Vec4d]()

    def __init__(
        out self,
        degree: Int,
        knots: List[Float64],
        ctrl_pts: List[Vec4d],
    ):
        self.degree = degree
        self.knots = knots.copy()
        self.ctrl_pts = ctrl_pts.copy()

    def __init__(out self, *, copy: Self):
        self.degree = copy.degree
        self.knots = copy.knots.copy()
        self.ctrl_pts = copy.ctrl_pts.copy()

    @staticmethod
    def from_points(
        degree: Int, knots: List[Float64], points: List[Vec3d]
    ) -> NurbsCurve3D:
        var cpts = List[Vec4d]()
        for i in range(len(points)):
            cpts.append(Vec4d.from_point_weight(points[i], 1.0))
        return NurbsCurve3D(degree, knots, cpts)

    @staticmethod
    def from_points_weights(
        degree: Int,
        knots: List[Float64],
        points: List[Vec3d],
        weights: List[Float64],
    ) -> NurbsCurve3D:
        var cpts = List[Vec4d]()
        for i in range(len(points)):
            cpts.append(Vec4d.from_point_weight(points[i], weights[i]))
        return NurbsCurve3D(degree, knots, cpts)

    @staticmethod
    def make_line(p0: Vec3d, p1: Vec3d) -> NurbsCurve3D:
        var knots = List[Float64]()
        knots.append(0.0)
        knots.append(0.0)
        knots.append(1.0)
        knots.append(1.0)
        var cpts = List[Vec4d]()
        cpts.append(Vec4d.from_point_weight(p0, 1.0))
        cpts.append(Vec4d.from_point_weight(p1, 1.0))
        return NurbsCurve3D(1, knots, cpts)

    @staticmethod
    def make_circle_arc(
        frame: Frame3d,
        radius: Float64,
        start_angle: Float64 = 0.0,
        end_angle: Float64 = GEOM_TAU,
    ) -> NurbsCurve3D:
        """Piegl & Tiller Algorithm A7.1: exact rational quadratic NURBS circle/arc."""
        var sweep = end_angle - start_angle
        if sweep <= 0.0:
            sweep += GEOM_TAU
        var n_arcs: Int
        if sweep <= GEOM_HALF_PI + 1.0e-12:
            n_arcs = 1
        elif sweep <= GEOM_PI + 1.0e-12:
            n_arcs = 2
        elif sweep <= 1.5 * GEOM_PI + 1.0e-12:
            n_arcs = 3
        else:
            n_arcs = 4

        var dtheta = sweep / Float64(n_arcs)
        var w1 = cos(0.5 * dtheta)
        var cpts = List[Vec4d]()
        var theta = start_angle
        var p0 = frame.origin + (
            frame.x_dir * cos(theta) + frame.y_dir * sin(theta)
        ) * radius
        var t0 = frame.x_dir * (-sin(theta)) + frame.y_dir * cos(theta)
        cpts.append(Vec4d.from_point_weight(p0, 1.0))

        var tan_half = sin(0.5 * dtheta) / w1
        for _ in range(n_arcs):
            var theta_next = theta + dtheta
            var p2 = frame.origin + (
                frame.x_dir * cos(theta_next) + frame.y_dir * sin(theta_next)
            ) * radius
            var p1 = p0 + t0 * (radius * tan_half)
            cpts.append(Vec4d.from_point_weight(p1, w1))
            cpts.append(Vec4d.from_point_weight(p2, 1.0))
            theta = theta_next
            p0 = p2
            t0 = frame.x_dir * (-sin(theta)) + frame.y_dir * cos(theta)

        var knots = List[Float64]()
        for _ in range(3):
            knots.append(0.0)
        for seg in range(1, n_arcs):
            var kv = Float64(seg) / Float64(n_arcs)
            knots.append(kv)
            knots.append(kv)
        for _ in range(3):
            knots.append(1.0)
        return NurbsCurve3D(2, knots, cpts)

    @staticmethod
    def make_ellipse_arc(
        frame: Frame3d,
        a: Float64,
        b: Float64,
        start_angle: Float64 = 0.0,
        end_angle: Float64 = GEOM_TAU,
    ) -> NurbsCurve3D:
        """Exact rational quadratic NURBS ellipse/arc with semi-axes `(a, b)`."""
        var unit_circle = NurbsCurve3D.make_circle_arc(
            Frame3d.identity(), 1.0, start_angle, end_angle
        )
        var cpts = List[Vec4d]()
        for i in range(len(unit_circle.ctrl_pts)):
            var cp = unit_circle.ctrl_pts[i]
            var pt = cp.to_vec3d()
            var wp = (
                frame.origin
                + frame.x_dir * (pt.x * a)
                + frame.y_dir * (pt.y * b)
            )
            cpts.append(Vec4d.from_point_weight(wp, cp.w))
        return NurbsCurve3D(2, unit_circle.knots, cpts)

    def domain(self) -> Vec2d:
        var n = len(self.ctrl_pts) - 1
        return Vec2d(self.knots[self.degree], self.knots[n + 1])

    def normalized_knots(self) -> NurbsCurve3D:
        """Return an equivalent curve reparameterized linearly to domain `[0, 1]`."""
        var dom = self.domain()
        var span = dom.v - dom.u
        var nk = List[Float64]()
        if abs(span) <= 1.0e-15:
            return self.copy()
        var inv_s = 1.0 / span
        for i in range(len(self.knots)):
            nk.append((self.knots[i] - dom.u) * inv_s)
        return NurbsCurve3D(self.degree, nk, self.ctrl_pts)

    def eval_point(self, u: Float64) -> Vec3d:
        var n = len(self.ctrl_pts) - 1
        var p = self.degree
        var span = find_span(n, p, u, self.knots)
        var N = basis_funs(span, u, p, self.knots)
        var cw = Vec4d(0.0, 0.0, 0.0, 0.0)
        for j in range(p + 1):
            cw = cw + self.ctrl_pts[span - p + j] * N[j]
        return cw.to_vec3d()

    def eval_d2(self, u: Float64) -> CurveEval3D:
        """Exact rational 0th, 1st, and 2nd derivatives via Piegl & Tiller Algorithm A4.2."""
        var n = len(self.ctrl_pts) - 1
        var p = self.degree
        var span = find_span(n, p, u, self.knots)
        var ders = ders_basis_funs(span, u, p, 2, self.knots)
        var s = p + 1

        var cw0 = Vec4d(0.0, 0.0, 0.0, 0.0)
        var cw1 = Vec4d(0.0, 0.0, 0.0, 0.0)
        var cw2 = Vec4d(0.0, 0.0, 0.0, 0.0)
        for j in range(p + 1):
            var cp = self.ctrl_pts[span - p + j]
            cw0 = cw0 + cp * ders[0 * s + j]
            cw1 = cw1 + cp * ders[1 * s + j]
            if p >= 2:
                cw2 = cw2 + cp * ders[2 * s + j]

        var inv_w = 1.0 / cw0.w if abs(cw0.w) > 1.0e-15 else 1.0
        var c0 = cw0.xyz() * inv_w
        var c1 = (cw1.xyz() - c0 * cw1.w) * inv_w
        var c2 = (cw2.xyz() - c1 * (2.0 * cw1.w) - c0 * cw2.w) * inv_w
        return CurveEval3D(c0, c1, c2)

    def insert_knot(self, u: Float64, r_times: Int = 1) -> NurbsCurve3D:
        """Boehm knot insertion (Piegl & Tiller Algorithm A5.1)."""
        var n = len(self.ctrl_pts) - 1
        var p = self.degree
        var m = n + p + 1
        var dom = self.domain()
        if u <= dom.u + _KNOT_EPS or u >= dom.v - _KNOT_EPS or r_times <= 0:
            return self.copy()

        var k = find_span(n, p, u, self.knots)
        var s = 0
        var idx = k
        while idx >= 0 and abs(self.knots[idx] - u) <= _KNOT_EPS:
            s += 1
            idx -= 1

        var r = min(r_times, p - s)
        if r <= 0:
            return self.copy()

        var uq = List[Float64]()
        for _ in range(m + r + 1):
            uq.append(0.0)
        for i in range(k + 1):
            uq[i] = self.knots[i]
        for i in range(1, r + 1):
            uq[k + i] = u
        for i in range(k + 1, m + 1):
            uq[i + r] = self.knots[i]

        var qw = List[Vec4d]()
        for _ in range(n + r + 1):
            qw.append(Vec4d(0.0, 0.0, 0.0, 0.0))
        for i in range(k - p + 1):
            qw[i] = self.ctrl_pts[i]
        for i in range(k - s, n + 1):
            qw[i + r] = self.ctrl_pts[i]

        var rw = Array[Vec4d, 8](fill=Vec4d(0.0, 0.0, 0.0, 0.0))
        for i in range(p - s + 1):
            rw[i] = self.ctrl_pts[k - p + i]

        var L = 0
        for j in range(1, r + 1):
            L = k - p + j
            for i in range(p - j - s + 1):
                var denom = self.knots[i + k + 1] - self.knots[L + i]
                var alpha = (u - self.knots[L + i]) / denom if abs(denom) > 1.0e-15 else 0.0
                rw[i] = rw[i + 1] * alpha + rw[i] * (1.0 - alpha)
            qw[L] = rw[0]
            qw[k + r - j - s] = rw[p - j - s]

        for i in range(L + 1, k - s):
            qw[i] = rw[i - L]

        return NurbsCurve3D(p, uq, qw)

    def refine_knots(self, new_knots_in: List[Float64]) -> NurbsCurve3D:
        """Piegl & Tiller Algorithm A5.4: simultaneous multi-knot refinement."""
        var dom = self.domain()
        var X = List[Float64]()
        for i in range(len(new_knots_in)):
            var x = new_knots_in[i]
            if x > dom.u + _KNOT_EPS and x < dom.v - _KNOT_EPS:
                X.append(x)
        if len(X) == 0:
            return self.copy()
        _sort_f64_list(X)

        var n = len(self.ctrl_pts) - 1
        var p = self.degree
        var m = n + p + 1
        var r = len(X) - 1
        var a = find_span(n, p, X[0], self.knots)
        var b = find_span(n, p, X[r], self.knots) + 1

        var qw = List[Vec4d]()
        for _ in range(n + r + 2):
            qw.append(Vec4d(0.0, 0.0, 0.0, 0.0))
        var ubar = List[Float64]()
        for _ in range(m + r + 2):
            ubar.append(0.0)

        for j in range(a - p + 1):
            qw[j] = self.ctrl_pts[j]
        for j in range(b - 1, n + 1):
            qw[j + r + 1] = self.ctrl_pts[j]
        for j in range(a + 1):
            ubar[j] = self.knots[j]
        for j in range(b + p, m + 1):
            ubar[j + r + 1] = self.knots[j]

        var i = b + p - 1
        var k = b + p + r
        var j = r
        while j >= 0:
            while X[j] <= self.knots[i] and i > a:
                qw[k - p - 1] = self.ctrl_pts[i - p - 1]
                ubar[k] = self.knots[i]
                k -= 1
                i -= 1
            qw[k - p - 1] = qw[k - p]
            for l in range(1, p + 1):
                var ind = k - p + l
                var alfa = ubar[k + l] - X[j]
                if abs(alfa) <= 1.0e-15:
                    qw[ind - 1] = qw[ind]
                else:
                    var denom = ubar[k + l] - self.knots[i - p + l]
                    alfa = alfa / denom if abs(denom) > 1.0e-15 else 0.0
                    qw[ind - 1] = qw[ind - 1] * alfa + qw[ind] * (1.0 - alfa)
            ubar[k] = X[j]
            k -= 1
            j -= 1

        return NurbsCurve3D(p, ubar, qw)

    def elevate_degree(self, target_degree: Int) -> NurbsCurve3D:
        """Elevate curve degree to `target_degree` via exact Bézier segment degree elevation."""
        if target_degree <= self.degree:
            return self.copy()
        var cur = self.copy()
        while cur.degree < target_degree:
            cur = _elevate_curve_by_one(cur)
        return cur^

    def project_point(
        self, pt: Vec3d, u_hint: Float64 = -1.0e30
    ) -> CurveProjResult:
        """Newton-Raphson orthogonal point projection onto 3D NURBS curve."""
        var dom = self.domain()
        var u_best = dom.u

        if u_hint > -1.0e20:
            u_best = clamp_f64(u_hint, dom.u, dom.v)
        else:
            var best_dist_sq = 1.0e300
            var n_samples = max(24, len(self.ctrl_pts) * 6)
            for s in range(n_samples + 1):
                var u = dom.u + (dom.v - dom.u) * (
                    Float64(s) / Float64(n_samples)
                )
                var d2 = vec3d_dist_sq(self.eval_point(u), pt)
                if d2 < best_dist_sq:
                    best_dist_sq = d2
                    u_best = u

        var u = u_best
        for _ in range(30):
            var ev = self.eval_d2(u)
            var diff = ev.p - pt
            var f = diff.dot(ev.d1)
            var v_sq = ev.d1.dot(ev.d1)
            if v_sq <= 1.0e-24:
                break
            var fp = v_sq + diff.dot(ev.d2)
            var du: Float64
            if fp > 1.0e-12:
                du = -f / fp
            else:
                du = -f / v_sq
            var u_next = clamp_f64(u + du, dom.u, dom.v)
            # Backtrack if full Newton overshoots
            var cur_d2 = diff.dot(diff)
            var next_d2 = vec3d_dist_sq(self.eval_point(u_next), pt)
            var step_scale = 1.0
            while next_d2 > cur_d2 + 1.0e-18 and step_scale > 1.0e-4:
                step_scale *= 0.5
                u_next = clamp_f64(u + du * step_scale, dom.u, dom.v)
                next_d2 = vec3d_dist_sq(self.eval_point(u_next), pt)
            var delta = abs(u_next - u)
            u = u_next
            if delta < 1.0e-13:
                break

        var p_fin = self.eval_point(u)
        return CurveProjResult(u, p_fin, vec3d_dist(p_fin, pt))


def _elevate_curve_by_one(c: NurbsCurve3D) -> NurbsCurve3D:
    """Exact degree elevation by +1 via Bézier decomposition + Bernstein elevation."""
    var p = c.degree
    var dom = c.domain()
    # Collect distinct interior knots and elevate multiplicity to p
    var to_insert = List[Float64]()
    var unique_knots = List[Float64]()
    var unique_mults = List[Int]()
    var idx = p + 1
    var n = len(c.ctrl_pts) - 1
    while idx <= n:
        var kv = c.knots[idx]
        var mult = 0
        while idx <= n and abs(c.knots[idx] - kv) <= _KNOT_EPS:
            mult += 1
            idx += 1
        if kv > dom.u + _KNOT_EPS and kv < dom.v - _KNOT_EPS:
            unique_knots.append(kv)
            unique_mults.append(mult)
            for _ in range(p - mult):
                to_insert.append(kv)

    var bez = c.refine_knots(to_insert)
    var n_segs = len(unique_knots) + 1
    var new_p = p + 1
    var new_cpts = List[Vec4d]()

    for seg in range(n_segs):
        var base = seg * p
        var start_i = 0 if seg == 0 else 1
        for i in range(start_i, new_p + 1):
            var q: Vec4d
            if i == 0:
                q = bez.ctrl_pts[base]
            elif i == new_p:
                q = bez.ctrl_pts[base + p]
            else:
                var alpha = Float64(i) / Float64(new_p)
                q = bez.ctrl_pts[base + i - 1] * alpha + bez.ctrl_pts[base + i] * (
                    1.0 - alpha
                )
            new_cpts.append(q)

    var new_knots = List[Float64]()
    for _ in range(new_p + 1):
        new_knots.append(dom.u)
    for k in range(len(unique_knots)):
        for _ in range(new_p):
            new_knots.append(unique_knots[k])
    for _ in range(new_p + 1):
        new_knots.append(dom.v)

    return NurbsCurve3D(new_p, new_knots, new_cpts)


def _distinct_interior_knots(
    knots: List[Float64], degree: Int
) -> List[Vec2d]:
    """Return list of `(knot_value, multiplicity)` for distinct interior knots."""
    var n_ctrl = len(knots) - degree - 1
    var u0 = knots[degree]
    var u1 = knots[n_ctrl]
    var res = List[Vec2d]()
    var i = degree + 1
    while i < n_ctrl:
        var kv = knots[i]
        var mult = 0
        while i < n_ctrl and abs(knots[i] - kv) <= _KNOT_EPS:
            mult += 1
            i += 1
        if kv > u0 + _KNOT_EPS and kv < u1 - _KNOT_EPS:
            res.append(Vec2d(kv, Float64(mult)))
    return res^


def _merge_knot_vectors(
    k1: List[Float64], k2: List[Float64], p: Int
) -> List[Float64]:
    """Return knots to insert into `k1` so `k1` contains every interior knot of `k2` with >= mult."""
    var d1 = _distinct_interior_knots(k1, p)
    var d2 = _distinct_interior_knots(k2, p)
    var ins = List[Float64]()
    for j in range(len(d2)):
        var kv = d2[j].u
        var m2 = Int(d2[j].v + 0.5)
        var m1 = 0
        for i in range(len(d1)):
            if abs(d1[i].u - kv) <= _KNOT_EPS:
                m1 = Int(d1[i].v + 0.5)
                break
        if m2 > m1:
            for _ in range(m2 - m1):
                ins.append(kv)
    return ins^


def make_curves_compatible(
    curves_in: List[NurbsCurve3D],
) -> List[NurbsCurve3D]:
    """Normalize domains to `[0, 1]`, elevate to max degree, and unify knot vectors."""
    var m = len(curves_in)
    var res = List[NurbsCurve3D]()
    if m == 0:
        return res^

    var max_deg = 1
    for i in range(m):
        if curves_in[i].degree > max_deg:
            max_deg = curves_in[i].degree

    for i in range(m):
        var c = curves_in[i].normalized_knots()
        if c.degree < max_deg:
            c = c.elevate_degree(max_deg)
        res.append(c^)

    # Build unified interior knot list with max multiplicity across all curves
    var ref_knots = res[0].knots.copy()
    for i in range(1, m):
        var ins = _merge_knot_vectors(ref_knots, res[i].knots, max_deg)
        if len(ins) > 0:
            var tmp = res[0].refine_knots(ins)
            ref_knots = tmp.knots.copy()
            res[0] = tmp^

    for i in range(m):
        var ins = _merge_knot_vectors(res[i].knots, ref_knots, max_deg)
        if len(ins) > 0:
            res[i] = res[i].refine_knots(ins)

    return res^


# ============================================================================
# 4. Rational Bézier Patch & 3D NURBS Surface (`BezierPatch`, `NurbsSurface3D`)
# ============================================================================


struct BezierPatch(Copyable, Movable):
    """Rational Bézier patch with convex-hull AABB and conservative Gauss-map normal cone."""
    var p: Int
    var q: Int
    var u0: Float64
    var u1: Float64
    var v0: Float64
    var v1: Float64
    var ctrl_pts: List[Vec4d]
    var aabb_min: Vec3d
    var aabb_max: Vec3d
    var cone_axis: Vec3d
    var cone_sin_half: Float64
    var cone_half_angle: Float64

    def __init__(out self):
        self.p = 1
        self.q = 1
        self.u0 = 0.0
        self.u1 = 1.0
        self.v0 = 0.0
        self.v1 = 1.0
        self.ctrl_pts = List[Vec4d]()
        self.aabb_min = Vec3d(0.0, 0.0, 0.0)
        self.aabb_max = Vec3d(0.0, 0.0, 0.0)
        self.cone_axis = Vec3d(0.0, 0.0, 1.0)
        self.cone_sin_half = 1.0
        self.cone_half_angle = GEOM_HALF_PI

    def __init__(out self, *, copy: Self):
        self.p = copy.p
        self.q = copy.q
        self.u0 = copy.u0
        self.u1 = copy.u1
        self.v0 = copy.v0
        self.v1 = copy.v1
        self.ctrl_pts = copy.ctrl_pts.copy()
        self.aabb_min = copy.aabb_min
        self.aabb_max = copy.aabb_max
        self.cone_axis = copy.cone_axis
        self.cone_sin_half = copy.cone_sin_half
        self.cone_half_angle = copy.cone_half_angle

    @staticmethod
    def build(
        p: Int,
        q: Int,
        u0: Float64,
        u1: Float64,
        v0: Float64,
        v1: Float64,
        ctrl_pts: List[Vec4d],
    ) -> BezierPatch:
        var patch = BezierPatch()
        patch.p = p
        patch.q = q
        patch.u0 = u0
        patch.u1 = u1
        patch.v0 = v0
        patch.v1 = v1
        patch.ctrl_pts = ctrl_pts.copy()
        patch._compute_bounds_and_cone()
        return patch^

    def _idx(self, i: Int, j: Int) -> Int:
        return i * (self.q + 1) + j

    def eval_local(self, s: Float64, t: Float64) -> Vec3d:
        """Evaluate rational Bézier patch at local `(s, t) in [0, 1]^2` via de Casteljau."""
        var nu = self.p + 1
        var nv = self.q + 1
        var col = Array[Vec4d, 8](fill=Vec4d(0.0, 0.0, 0.0, 0.0))
        var tmp = Array[Vec4d, 8](fill=Vec4d(0.0, 0.0, 0.0, 0.0))
        for i in range(nu):
            for j in range(nv):
                tmp[j] = self.ctrl_pts[i * nv + j]
            for r in range(1, nv):
                for j in range(nv - r):
                    tmp[j] = tmp[j] * (1.0 - t) + tmp[j + 1] * t
            col[i] = tmp[0]
        for r in range(1, nu):
            for i in range(nu - r):
                col[i] = col[i] * (1.0 - s) + col[i + 1] * s
        return col[0].to_vec3d()

    def _compute_bounds_and_cone(mut self):
        var nu = self.p + 1
        var nv = self.q + 1
        var n_pts = nu * nv
        var euc = List[Vec3d]()
        var wts = List[Float64]()
        var bmin = Vec3d(1.0e300, 1.0e300, 1.0e300)
        var bmax = Vec3d(-1.0e300, -1.0e300, -1.0e300)
        var w_ref = self.ctrl_pts[0].w
        var is_rational = False

        for k in range(n_pts):
            var cp = self.ctrl_pts[k]
            var pt = cp.to_vec3d()
            euc.append(pt)
            wts.append(cp.w)
            if abs(cp.w - w_ref) > 1.0e-12:
                is_rational = True
            bmin = Vec3d(min(bmin.x, pt.x), min(bmin.y, pt.y), min(bmin.z, pt.z))
            bmax = Vec3d(max(bmax.x, pt.x), max(bmax.y, pt.y), max(bmax.z, pt.z))

        self.aabb_min = bmin
        self.aabb_max = bmax

        # Collect conservative tangent bounding vectors for S_u and S_v (Floater 1992)
        var u_vecs = List[Vec3d]()
        var v_vecs = List[Vec3d]()
        if not is_rational:
            for i in range(self.p):
                for j in range(nv):
                    var d = euc[(i + 1) * nv + j] - euc[i * nv + j]
                    if d.length() > 1.0e-14:
                        u_vecs.append(vec3d_normalize(d))
            for i in range(nu):
                for j in range(self.q):
                    var d = euc[i * nv + (j + 1)] - euc[i * nv + j]
                    if d.length() > 1.0e-14:
                        v_vecs.append(vec3d_normalize(d))
        else:
            # Rational Floater symmetrized positive-cone tangent generators
            for i in range(1, nu):
                for k in range(i):
                    for j in range(nv):
                        var d_same = (
                            euc[i * nv + j] - euc[k * nv + j]
                        ) * (wts[i * nv + j] * wts[k * nv + j])
                        if d_same.length() > 1.0e-14:
                            u_vecs.append(vec3d_normalize(d_same))
                        for l in range(j + 1, nv):
                            var d_mix = (
                                (euc[i * nv + j] - euc[k * nv + l])
                                * (wts[i * nv + j] * wts[k * nv + l])
                                + (euc[i * nv + l] - euc[k * nv + j])
                                * (wts[i * nv + l] * wts[k * nv + j])
                            )
                            if d_mix.length() > 1.0e-14:
                                u_vecs.append(vec3d_normalize(d_mix))
            for j in range(1, nv):
                for l in range(j):
                    for i in range(nu):
                        var d_same = (
                            euc[i * nv + j] - euc[i * nv + l]
                        ) * (wts[i * nv + j] * wts[i * nv + l])
                        if d_same.length() > 1.0e-14:
                            v_vecs.append(vec3d_normalize(d_same))
                        for k in range(i + 1, nu):
                            var d_mix = (
                                (euc[i * nv + j] - euc[k * nv + l])
                                * (wts[i * nv + j] * wts[k * nv + l])
                                + (euc[k * nv + j] - euc[i * nv + l])
                                * (wts[k * nv + j] * wts[i * nv + l])
                            )
                            if d_mix.length() > 1.0e-14:
                                v_vecs.append(vec3d_normalize(d_mix))

        # Estimate mean normal axis from all non-degenerate cross products
        var axis_sum = Vec3d(0.0, 0.0, 0.0)
        for iu in range(len(u_vecs)):
            for iv in range(len(v_vecs)):
                var cr = u_vecs[iu].cross(v_vecs[iv])
                var cl = cr.length()
                if cl > 1.0e-12:
                    axis_sum = axis_sum + cr * (1.0 / cl)

        if axis_sum.length() <= 1.0e-12:
            self.cone_axis = Vec3d(0.0, 0.0, 1.0)
            self.cone_half_angle = GEOM_HALF_PI
            self.cone_sin_half = 1.0
            return

        var axis = vec3d_normalize(axis_sum)
        var min_cos = 1.0
        for iu in range(len(u_vecs)):
            for iv in range(len(v_vecs)):
                var cr = u_vecs[iu].cross(v_vecs[iv])
                var cl = cr.length()
                if cl > 1.0e-12:
                    var c = (cr * (1.0 / cl)).dot(axis)
                    if c < min_cos:
                        min_cos = c

        self.cone_axis = axis
        if min_cos <= 0.0:
            self.cone_half_angle = GEOM_HALF_PI
            self.cone_sin_half = 1.0
        else:
            var ha = acos(clamp_f64(min_cos, 0.0, 1.0))
            self.cone_half_angle = ha
            self.cone_sin_half = sin(ha)

    def aabb_overlaps(self, other: BezierPatch, pad: Float64 = 1.0e-6) -> Bool:
        if self.aabb_max.x + pad < other.aabb_min.x or other.aabb_max.x + pad < self.aabb_min.x:
            return False
        if self.aabb_max.y + pad < other.aabb_min.y or other.aabb_max.y + pad < self.aabb_min.y:
            return False
        if self.aabb_max.z + pad < other.aabb_min.z or other.aabb_max.z + pad < self.aabb_min.z:
            return False
        return True

    def subdivide_u(self) -> Tuple[BezierPatch, BezierPatch]:
        """Exact de Casteljau midpoint subdivision along u."""
        var nu = self.p + 1
        var nv = self.q + 1
        var left_pts = List[Vec4d]()
        var right_pts = List[Vec4d]()
        for _ in range(nu * nv):
            left_pts.append(Vec4d(0.0, 0.0, 0.0, 0.0))
            right_pts.append(Vec4d(0.0, 0.0, 0.0, 0.0))

        var tmp = Array[Vec4d, 8](fill=Vec4d(0.0, 0.0, 0.0, 0.0))
        for j in range(nv):
            for i in range(nu):
                tmp[i] = self.ctrl_pts[i * nv + j]
            left_pts[0 * nv + j] = tmp[0]
            right_pts[(nu - 1) * nv + j] = tmp[nu - 1]
            for r in range(1, nu):
                for i in range(nu - r):
                    tmp[i] = (tmp[i] + tmp[i + 1]) * 0.5
                left_pts[r * nv + j] = tmp[0]
                right_pts[(nu - 1 - r) * nv + j] = tmp[nu - 1 - r]

        var um = 0.5 * (self.u0 + self.u1)
        var b_left = BezierPatch.build(
            self.p, self.q, self.u0, um, self.v0, self.v1, left_pts
        )
        var b_right = BezierPatch.build(
            self.p, self.q, um, self.u1, self.v0, self.v1, right_pts
        )
        return (b_left^, b_right^)

    def subdivide_v(self) -> Tuple[BezierPatch, BezierPatch]:
        """Exact de Casteljau midpoint subdivision along v."""
        var nu = self.p + 1
        var nv = self.q + 1
        var left_pts = List[Vec4d]()
        var right_pts = List[Vec4d]()
        for _ in range(nu * nv):
            left_pts.append(Vec4d(0.0, 0.0, 0.0, 0.0))
            right_pts.append(Vec4d(0.0, 0.0, 0.0, 0.0))

        var tmp = Array[Vec4d, 8](fill=Vec4d(0.0, 0.0, 0.0, 0.0))
        for i in range(nu):
            for j in range(nv):
                tmp[j] = self.ctrl_pts[i * nv + j]
            left_pts[i * nv + 0] = tmp[0]
            right_pts[i * nv + (nv - 1)] = tmp[nv - 1]
            for r in range(1, nv):
                for j in range(nv - r):
                    tmp[j] = (tmp[j] + tmp[j + 1]) * 0.5
                left_pts[i * nv + r] = tmp[0]
                right_pts[i * nv + (nv - 1 - r)] = tmp[nv - 1 - r]

        var vm = 0.5 * (self.v0 + self.v1)
        var b_left = BezierPatch.build(
            self.p, self.q, self.u0, self.u1, self.v0, vm, left_pts
        )
        var b_right = BezierPatch.build(
            self.p, self.q, self.u0, self.u1, vm, self.v1, right_pts
        )
        return (b_left^, b_right^)


struct NurbsSurface3D(Copyable, Movable):
    """Exact rational tensor-product 3D NURBS surface with row-major `ctrl_pts[i * num_v + j]`."""
    var deg_u: Int
    var deg_v: Int
    var knots_u: List[Float64]
    var knots_v: List[Float64]
    var num_u: Int
    var num_v: Int
    var ctrl_pts: List[Vec4d]

    def __init__(out self):
        self.deg_u = 1
        self.deg_v = 1
        self.knots_u = List[Float64]()
        self.knots_v = List[Float64]()
        self.num_u = 0
        self.num_v = 0
        self.ctrl_pts = List[Vec4d]()

    def __init__(
        out self,
        deg_u: Int,
        deg_v: Int,
        knots_u: List[Float64],
        knots_v: List[Float64],
        num_u: Int,
        num_v: Int,
        ctrl_pts: List[Vec4d],
    ):
        self.deg_u = deg_u
        self.deg_v = deg_v
        self.knots_u = knots_u.copy()
        self.knots_v = knots_v.copy()
        self.num_u = num_u
        self.num_v = num_v
        self.ctrl_pts = ctrl_pts.copy()

    def __init__(out self, *, copy: Self):
        self.deg_u = copy.deg_u
        self.deg_v = copy.deg_v
        self.knots_u = copy.knots_u.copy()
        self.knots_v = copy.knots_v.copy()
        self.num_u = copy.num_u
        self.num_v = copy.num_v
        self.ctrl_pts = copy.ctrl_pts.copy()

    @staticmethod
    def from_grid(
        deg_u: Int,
        deg_v: Int,
        knots_u: List[Float64],
        knots_v: List[Float64],
        num_u: Int,
        num_v: Int,
        points: List[Vec3d],
    ) -> NurbsSurface3D:
        var cpts = List[Vec4d]()
        for i in range(len(points)):
            cpts.append(Vec4d.from_point_weight(points[i], 1.0))
        return NurbsSurface3D(
            deg_u, deg_v, knots_u, knots_v, num_u, num_v, cpts
        )

    @staticmethod
    def from_grid_weights(
        deg_u: Int,
        deg_v: Int,
        knots_u: List[Float64],
        knots_v: List[Float64],
        num_u: Int,
        num_v: Int,
        points: List[Vec3d],
        weights: List[Float64],
    ) -> NurbsSurface3D:
        var cpts = List[Vec4d]()
        for i in range(len(points)):
            cpts.append(Vec4d.from_point_weight(points[i], weights[i]))
        return NurbsSurface3D(
            deg_u, deg_v, knots_u, knots_v, num_u, num_v, cpts
        )

    @staticmethod
    def make_bilinear(
        p00: Vec3d, p10: Vec3d, p01: Vec3d, p11: Vec3d
    ) -> NurbsSurface3D:
        var ku = make_clamped_uniform_knots(2, 1)
        var kv = make_clamped_uniform_knots(2, 1)
        var pts = List[Vec3d]()
        pts.append(p00)
        pts.append(p01)
        pts.append(p10)
        pts.append(p11)
        return NurbsSurface3D.from_grid(1, 1, ku, kv, 2, 2, pts)

    def domain_u(self) -> Vec2d:
        return Vec2d(self.knots_u[self.deg_u], self.knots_u[self.num_u])

    def domain_v(self) -> Vec2d:
        return Vec2d(self.knots_v[self.deg_v], self.knots_v[self.num_v])

    def eval_point(self, u: Float64, v: Float64) -> Vec3d:
        var nu = self.num_u - 1
        var nv = self.num_v - 1
        var p = self.deg_u
        var q = self.deg_v
        var su = find_span(nu, p, u, self.knots_u)
        var sv = find_span(nv, q, v, self.knots_v)
        var Nu = basis_funs(su, u, p, self.knots_u)
        var Nv = basis_funs(sv, v, q, self.knots_v)

        var sw = Vec4d(0.0, 0.0, 0.0, 0.0)
        for i in range(p + 1):
            var row_sum = Vec4d(0.0, 0.0, 0.0, 0.0)
            var row_base = (su - p + i) * self.num_v + (sv - q)
            for j in range(q + 1):
                row_sum = row_sum + self.ctrl_pts[row_base + j] * Nv[j]
            sw = sw + row_sum * Nu[i]
        return sw.to_vec3d()

    def eval_d2(self, u: Float64, v: Float64) -> SurfEval:
        """Exact 2nd-order rational surface derivatives via Piegl & Tiller Algorithm A4.4."""
        var nu = self.num_u - 1
        var nv = self.num_v - 1
        var p = self.deg_u
        var q = self.deg_v
        var su = find_span(nu, p, u, self.knots_u)
        var sv = find_span(nv, q, v, self.knots_v)
        var du_tab = ders_basis_funs(su, u, p, 2, self.knots_u)
        var dv_tab = ders_basis_funs(sv, v, q, 2, self.knots_v)
        var pu1 = p + 1
        var qv1 = q + 1

        # Compute homogeneous partials S^w_{k, l} for k + l <= 2
        var sw00 = Vec4d(0.0, 0.0, 0.0, 0.0)
        var sw10 = Vec4d(0.0, 0.0, 0.0, 0.0)
        var sw01 = Vec4d(0.0, 0.0, 0.0, 0.0)
        var sw20 = Vec4d(0.0, 0.0, 0.0, 0.0)
        var sw11 = Vec4d(0.0, 0.0, 0.0, 0.0)
        var sw02 = Vec4d(0.0, 0.0, 0.0, 0.0)

        for i in range(p + 1):
            var row_base = (su - p + i) * self.num_v + (sv - q)
            var t0 = Vec4d(0.0, 0.0, 0.0, 0.0)
            var t1 = Vec4d(0.0, 0.0, 0.0, 0.0)
            var t2 = Vec4d(0.0, 0.0, 0.0, 0.0)
            for j in range(q + 1):
                var cp = self.ctrl_pts[row_base + j]
                t0 = t0 + cp * dv_tab[0 * qv1 + j]
                t1 = t1 + cp * dv_tab[1 * qv1 + j]
                if q >= 2:
                    t2 = t2 + cp * dv_tab[2 * qv1 + j]
            var nu0 = du_tab[0 * pu1 + i]
            var nu1 = du_tab[1 * pu1 + i]
            var nu2 = du_tab[2 * pu1 + i] if p >= 2 else 0.0
            sw00 = sw00 + t0 * nu0
            sw10 = sw10 + t0 * nu1
            sw01 = sw01 + t1 * nu0
            sw20 = sw20 + t0 * nu2
            sw11 = sw11 + t1 * nu1
            sw02 = sw02 + t2 * nu0

        var inv_w = 1.0 / sw00.w if abs(sw00.w) > 1.0e-15 else 1.0
        var s00 = sw00.xyz() * inv_w
        var s10 = (sw10.xyz() - s00 * sw10.w) * inv_w
        var s01 = (sw01.xyz() - s00 * sw01.w) * inv_w
        var s20 = (sw20.xyz() - s10 * (2.0 * sw10.w) - s00 * sw20.w) * inv_w
        var s11 = (
            sw11.xyz() - s01 * sw10.w - s10 * sw01.w - s00 * sw11.w
        ) * inv_w
        var s02 = (sw02.xyz() - s01 * (2.0 * sw01.w) - s00 * sw02.w) * inv_w

        return make_surf_eval(s00, s10, s01, s20, s11, s02)

    def insert_knot_u(self, u: Float64, r_times: Int = 1) -> NurbsSurface3D:
        """Insert knot `u` into u-direction (`r_times`) across all v-columns."""
        var ins = List[Float64]()
        for _ in range(r_times):
            ins.append(u)
        return self.refine_knots_u(ins)

    def insert_knot_v(self, v: Float64, r_times: Int = 1) -> NurbsSurface3D:
        """Insert knot `v` into v-direction (`r_times`) across all u-rows."""
        var ins = List[Float64]()
        for _ in range(r_times):
            ins.append(v)
        return self.refine_knots_v(ins)

    def refine_knots_u(self, new_knots: List[Float64]) -> NurbsSurface3D:
        """Refine surface along u-direction (Piegl & Tiller Algorithm A5.5 u-pass)."""
        if len(new_knots) == 0:
            return self.copy()
        var new_ku = List[Float64]()
        var new_num_u = 0
        var cols = List[List[Vec4d]]()
        for j in range(self.num_v):
            var col_pts = List[Vec4d]()
            for i in range(self.num_u):
                col_pts.append(self.ctrl_pts[i * self.num_v + j])
            var crv = NurbsCurve3D(self.deg_u, self.knots_u, col_pts)
            var ref_crv = crv.refine_knots(new_knots)
            if j == 0:
                new_ku = ref_crv.knots.copy()
                new_num_u = len(ref_crv.ctrl_pts)
            cols.append(ref_crv.ctrl_pts.copy())

        var out_pts = List[Vec4d]()
        for i in range(new_num_u):
            for j in range(self.num_v):
                out_pts.append(cols[j][i])
        return NurbsSurface3D(
            self.deg_u,
            self.deg_v,
            new_ku,
            self.knots_v,
            new_num_u,
            self.num_v,
            out_pts,
        )

    def refine_knots_v(self, new_knots: List[Float64]) -> NurbsSurface3D:
        """Refine surface along v-direction (Piegl & Tiller Algorithm A5.5 v-pass)."""
        if len(new_knots) == 0:
            return self.copy()
        var new_kv = List[Float64]()
        var new_num_v = 0
        var out_pts = List[Vec4d]()
        for i in range(self.num_u):
            var row_pts = List[Vec4d]()
            for j in range(self.num_v):
                row_pts.append(self.ctrl_pts[i * self.num_v + j])
            var crv = NurbsCurve3D(self.deg_v, self.knots_v, row_pts)
            var ref_crv = crv.refine_knots(new_knots)
            if i == 0:
                new_kv = ref_crv.knots.copy()
                new_num_v = len(ref_crv.ctrl_pts)
            for j in range(len(ref_crv.ctrl_pts)):
                out_pts.append(ref_crv.ctrl_pts[j])
        return NurbsSurface3D(
            self.deg_u,
            self.deg_v,
            self.knots_u,
            new_kv,
            self.num_u,
            new_num_v,
            out_pts,
        )

    def elevate_degree_u(self, target_deg: Int) -> NurbsSurface3D:
        if target_deg <= self.deg_u:
            return self.copy()
        var new_ku = List[Float64]()
        var new_num_u = 0
        var cols = List[List[Vec4d]]()
        for j in range(self.num_v):
            var col_pts = List[Vec4d]()
            for i in range(self.num_u):
                col_pts.append(self.ctrl_pts[i * self.num_v + j])
            var crv = NurbsCurve3D(self.deg_u, self.knots_u, col_pts).elevate_degree(
                target_deg
            )
            if j == 0:
                new_ku = crv.knots.copy()
                new_num_u = len(crv.ctrl_pts)
            cols.append(crv.ctrl_pts.copy())
        var out_pts = List[Vec4d]()
        for i in range(new_num_u):
            for j in range(self.num_v):
                out_pts.append(cols[j][i])
        return NurbsSurface3D(
            target_deg,
            self.deg_v,
            new_ku,
            self.knots_v,
            new_num_u,
            self.num_v,
            out_pts,
        )

    def elevate_degree_v(self, target_deg: Int) -> NurbsSurface3D:
        if target_deg <= self.deg_v:
            return self.copy()
        var new_kv = List[Float64]()
        var new_num_v = 0
        var out_pts = List[Vec4d]()
        for i in range(self.num_u):
            var row_pts = List[Vec4d]()
            for j in range(self.num_v):
                row_pts.append(self.ctrl_pts[i * self.num_v + j])
            var crv = NurbsCurve3D(self.deg_v, self.knots_v, row_pts).elevate_degree(
                target_deg
            )
            if i == 0:
                new_kv = crv.knots.copy()
                new_num_v = len(crv.ctrl_pts)
            for j in range(len(crv.ctrl_pts)):
                out_pts.append(crv.ctrl_pts[j])
        return NurbsSurface3D(
            self.deg_u,
            target_deg,
            self.knots_u,
            new_kv,
            self.num_u,
            new_num_v,
            out_pts,
        )

    def decompose_bezier(self) -> List[BezierPatch]:
        """Piegl & Tiller Algorithm A5.7: exact Bézier patch decomposition with AABB + normal cone."""
        var du = self.domain_u()
        var dv = self.domain_v()
        var int_u = _distinct_interior_knots(self.knots_u, self.deg_u)
        var int_v = _distinct_interior_knots(self.knots_v, self.deg_v)

        var ins_u = List[Float64]()
        var u_breaks = List[Float64]()
        u_breaks.append(du.u)
        for k in range(len(int_u)):
            var kv = int_u[k].u
            var mult = Int(int_u[k].v + 0.5)
            u_breaks.append(kv)
            for _ in range(self.deg_u - mult):
                ins_u.append(kv)
        u_breaks.append(du.v)

        var ins_v = List[Float64]()
        var v_breaks = List[Float64]()
        v_breaks.append(dv.u)
        for k in range(len(int_v)):
            var kv = int_v[k].u
            var mult = Int(int_v[k].v + 0.5)
            v_breaks.append(kv)
            for _ in range(self.deg_v - mult):
                ins_v.append(kv)
        v_breaks.append(dv.v)

        var refined = self.refine_knots_u(ins_u).refine_knots_v(ins_v)
        var n_su = len(u_breaks) - 1
        var n_sv = len(v_breaks) - 1
        var patches = List[BezierPatch]()

        for su in range(n_su):
            for sv in range(n_sv):
                var cpts = List[Vec4d]()
                for i in range(self.deg_u + 1):
                    var ri = su * self.deg_u + i
                    for j in range(self.deg_v + 1):
                        var cj = sv * self.deg_v + j
                        cpts.append(refined.ctrl_pts[ri * refined.num_v + cj])
                var bp = BezierPatch.build(
                    self.deg_u,
                    self.deg_v,
                    u_breaks[su],
                    u_breaks[su + 1],
                    v_breaks[sv],
                    v_breaks[sv + 1],
                    cpts,
                )
                patches.append(bp^)

        return patches^

    def project_point(
        self, pt: Vec3d, u_hint: Float64 = -1.0e30, v_hint: Float64 = -1.0e30
    ) -> SurfProjResult:
        """2D Newton-Raphson orthogonal point projection onto 3D NURBS surface."""
        var du = self.domain_u()
        var dv = self.domain_v()
        var u = 0.5 * (du.u + du.v)
        var v = 0.5 * (dv.u + dv.v)

        if u_hint > -1.0e20 and v_hint > -1.0e20:
            u = clamp_f64(u_hint, du.u, du.v)
            v = clamp_f64(v_hint, dv.u, dv.v)
        else:
            var nu_s = max(8, self.num_u * 3)
            var nv_s = max(8, self.num_v * 3)
            var best_d2 = 1.0e300
            for iu in range(nu_s + 1):
                var uu = du.u + (du.v - du.u) * (Float64(iu) / Float64(nu_s))
                for iv in range(nv_s + 1):
                    var vv = dv.u + (dv.v - dv.u) * (
                        Float64(iv) / Float64(nv_s)
                    )
                    var d2 = vec3d_dist_sq(self.eval_point(uu, vv), pt)
                    if d2 < best_d2:
                        best_d2 = d2
                        u = uu
                        v = vv

        for _ in range(30):
            var ev = self.eval_d2(u, v)
            var r = ev.p - pt
            var f1 = r.dot(ev.du)
            var f2 = r.dot(ev.dv)
            var h11 = ev.E + r.dot(ev.duu)
            var h12 = ev.F + r.dot(ev.duv)
            var h22 = ev.G + r.dot(ev.dvv)
            var det = h11 * h22 - h12 * h12
            var step_u: Float64
            var step_v: Float64
            if det > 1.0e-12 and h11 > 0.0:
                step_u = -(h22 * f1 - h12 * f2) / det
                step_v = -(-h12 * f1 + h11 * f2) / det
            else:
                var gdet = ev.E * ev.G - ev.F * ev.F
                if gdet <= 1.0e-18:
                    break
                step_u = -(ev.G * f1 - ev.F * f2) / gdet
                step_v = -(-ev.F * f1 + ev.E * f2) / gdet

            var cur_d2 = r.dot(r)
            var un = clamp_f64(u + step_u, du.u, du.v)
            var vn = clamp_f64(v + step_v, dv.u, dv.v)
            var next_d2 = vec3d_dist_sq(self.eval_point(un, vn), pt)
            var sc = 1.0
            while next_d2 > cur_d2 + 1.0e-18 and sc > 1.0e-4:
                sc *= 0.5
                un = clamp_f64(u + step_u * sc, du.u, du.v)
                vn = clamp_f64(v + step_v * sc, dv.u, dv.v)
                next_d2 = vec3d_dist_sq(self.eval_point(un, vn), pt)

            var delta = abs(un - u) + abs(vn - v)
            u = un
            v = vn
            if delta < 1.0e-13:
                break

        var pf = self.eval_point(u, v)
        return SurfProjResult(Vec2d(u, v), pf, vec3d_dist(pf, pt))


# ============================================================================
# 5. Constructive NURBS Builders: Loft, Coons Patch, Gordon Surface
# ============================================================================


def _loft_compatible_with_params(
    compat: List[NurbsCurve3D], v_params: List[Float64], deg_v: Int
) -> NurbsSurface3D:
    """Interpolate already-compatible section curves at explicit `v_params`."""
    var k_cnt = len(compat)
    var num_u = len(compat[0].ctrl_pts)
    var deg_u = compat[0].degree
    var ku = compat[0].knots.copy()
    var q = min(deg_v, k_cnt - 1)
    var kv = make_averaged_knots(v_params, q)

    # Assemble k_cnt x k_cnt B-spline collocation matrix along v
    var mat = List[Float64]()
    for _ in range(k_cnt * k_cnt):
        mat.append(0.0)
    for row in range(k_cnt):
        var vt = v_params[row]
        var sp = find_span(k_cnt - 1, q, vt, kv)
        var Nv = basis_funs(sp, vt, q, kv)
        for j in range(q + 1):
            mat[row * k_cnt + (sp - q + j)] = Nv[j]

    # Solve all 4*num_u RHS columns in a single factorization!
    var nrhs = num_u * 4
    var rhs = List[Float64]()
    for _ in range(k_cnt * nrhs):
        rhs.append(0.0)
    for k in range(k_cnt):
        for i in range(num_u):
            var cp = compat[k].ctrl_pts[i]
            var cbase = k * nrhs + i * 4
            rhs[cbase + 0] = cp.x
            rhs[cbase + 1] = cp.y
            rhs[cbase + 2] = cp.z
            rhs[cbase + 3] = cp.w

    var sol = solve_linear_multi_rhs(mat, rhs, k_cnt, nrhs)
    var cpts = List[Vec4d]()
    for i in range(num_u):
        for j in range(k_cnt):
            var cbase = j * nrhs + i * 4
            cpts.append(
                Vec4d(
                    sol[cbase + 0],
                    sol[cbase + 1],
                    sol[cbase + 2],
                    sol[cbase + 3],
                )
            )

    return NurbsSurface3D(deg_u, q, ku, kv, num_u, k_cnt, cpts)


def nurbs_loft_sections(
    sections: List[NurbsCurve3D], deg_v: Int = 3
) -> NurbsSurface3D:
    """Exact NURBS skinning/lofting through an ordered sequence of 3D section curves."""
    var k_cnt = len(sections)
    if k_cnt == 0:
        return NurbsSurface3D()
    if k_cnt == 1:
        var c0 = sections[0].normalized_knots()
        var dup = List[NurbsCurve3D]()
        dup.append(c0.copy())
        dup.append(c0^)
        var vp = List[Float64]()
        vp.append(0.0)
        vp.append(1.0)
        return _loft_compatible_with_params(dup, vp, 1)

    var compat = make_curves_compatible(sections)
    var num_u = len(compat[0].ctrl_pts)

    # Piegl & Tiller Eq. 9.9 chord-length section parameterization
    var v_params = List[Float64]()
    for _ in range(k_cnt):
        v_params.append(0.0)
    v_params[k_cnt - 1] = 1.0

    var d_accum = List[Float64]()
    for _ in range(k_cnt - 1):
        d_accum.append(0.0)

    for i in range(num_u):
        var total = 0.0
        var segs = List[Float64]()
        for k in range(k_cnt - 1):
            var p0 = compat[k].ctrl_pts[i].to_vec3d()
            var p1 = compat[k + 1].ctrl_pts[i].to_vec3d()
            var d = vec3d_dist(p0, p1)
            segs.append(d)
            total += d
        if total > 1.0e-12:
            for k in range(k_cnt - 1):
                d_accum[k] += segs[k] / total
        else:
            for k in range(k_cnt - 1):
                d_accum[k] += 1.0 / Float64(k_cnt - 1)

    for k in range(1, k_cnt - 1):
        v_params[k] = v_params[k - 1] + d_accum[k - 1] / Float64(num_u)

    return _loft_compatible_with_params(compat, v_params, deg_v)


def _unify_two_surfaces(
    s1: NurbsSurface3D, s2: NurbsSurface3D
) -> Tuple[NurbsSurface3D, NurbsSurface3D]:
    """Elevate & knot-refine two `[0,1]^2` NURBS surfaces onto their common tensor-product space."""
    var p = max(s1.deg_u, s2.deg_u)
    var q = max(s1.deg_v, s2.deg_v)
    var a = s1.elevate_degree_u(p).elevate_degree_v(q)
    var b = s2.elevate_degree_u(p).elevate_degree_v(q)

    var ins_u_a = _merge_knot_vectors(a.knots_u, b.knots_u, p)
    if len(ins_u_a) > 0:
        a = a.refine_knots_u(ins_u_a)
    var ins_u_b = _merge_knot_vectors(b.knots_u, a.knots_u, p)
    if len(ins_u_b) > 0:
        b = b.refine_knots_u(ins_u_b)

    var ins_v_a = _merge_knot_vectors(a.knots_v, b.knots_v, q)
    if len(ins_v_a) > 0:
        a = a.refine_knots_v(ins_v_a)
    var ins_v_b = _merge_knot_vectors(b.knots_v, a.knots_v, q)
    if len(ins_v_b) > 0:
        b = b.refine_knots_v(ins_v_b)

    return (a^, b^)


def nurbs_coons_patch(
    c_u0: NurbsCurve3D,
    c_u1: NurbsCurve3D,
    c_v0: NurbsCurve3D,
    c_v1: NurbsCurve3D,
) -> NurbsSurface3D:
    """Exact bilinearly blended Coons patch `S(u,v) = L_u(u,v) + L_v(u,v) - B_uv(u,v)`.

    Boundaries:
      - `c_u0(u)` at `v = 0`, `c_u1(u)` at `v = 1`
      - `c_v0(v)` at `u = 0`, `c_v1(v)` at `u = 1`
    Uses Marsden's Greville identity for exact polynomial boundary interpolation (`< 1e-14`),
    with separable tensor-product interpolation fallback when rational weights vary.
    """
    var u_pair = List[NurbsCurve3D]()
    u_pair.append(c_u0.copy())
    u_pair.append(c_u1.copy())
    var cu = make_curves_compatible(u_pair)

    var v_pair = List[NurbsCurve3D]()
    v_pair.append(c_v0.copy())
    v_pair.append(c_v1.copy())
    var cv = make_curves_compatible(v_pair)

    var p = cu[0].degree
    var q = cv[0].degree
    var ku = cu[0].knots.copy()
    var kv = cv[0].knots.copy()
    var nu = len(cu[0].ctrl_pts)
    var nv = len(cv[0].ctrl_pts)

    var xi = greville_abscissae(ku, p)
    var eta = greville_abscissae(kv, q)

    # Check if all 4 boundary curves are polynomial (unit weights)
    var is_poly = True
    for i in range(nu):
        if abs(cu[0].ctrl_pts[i].w - 1.0) > 1.0e-11 or abs(cu[1].ctrl_pts[i].w - 1.0) > 1.0e-11:
            is_poly = False
    for j in range(nv):
        if abs(cv[0].ctrl_pts[j].w - 1.0) > 1.0e-11 or abs(cv[1].ctrl_pts[j].w - 1.0) > 1.0e-11:
            is_poly = False

    var p00 = cu[0].eval_point(0.0)
    var p10 = cu[0].eval_point(1.0)
    var p01 = cu[1].eval_point(0.0)
    var p11 = cu[1].eval_point(1.0)

    if is_poly:
        var cpts = List[Vec4d]()
        for i in range(nu):
            var u_g = xi[i]
            var pu0 = cu[0].ctrl_pts[i].to_vec3d()
            var pu1 = cu[1].ctrl_pts[i].to_vec3d()
            for j in range(nv):
                var v_g = eta[j]
                var pv0 = cv[0].ctrl_pts[j].to_vec3d()
                var pv1 = cv[1].ctrl_pts[j].to_vec3d()
                var lu = pu0 * (1.0 - v_g) + pu1 * v_g
                var lv = pv0 * (1.0 - u_g) + pv1 * u_g
                var buv = (
                    p00 * ((1.0 - u_g) * (1.0 - v_g))
                    + p10 * (u_g * (1.0 - v_g))
                    + p01 * ((1.0 - u_g) * v_g)
                    + p11 * (u_g * v_g)
                )
                cpts.append(Vec4d.from_point_weight(lu + lv - buv, 1.0))
        return NurbsSurface3D(p, q, ku, kv, nu, nv, cpts)

    # Rational fallback: evaluate exact Euclidean Coons formula on Greville grid & interpolate
    var mat_u = List[Float64]()
    for _ in range(nu * nu):
        mat_u.append(0.0)
    for i in range(nu):
        var sp = find_span(nu - 1, p, xi[i], ku)
        var Nu = basis_funs(sp, xi[i], p, ku)
        for r in range(p + 1):
            mat_u[i * nu + (sp - p + r)] = Nu[r]

    var mat_v = List[Float64]()
    for _ in range(nv * nv):
        mat_v.append(0.0)
    for j in range(nv):
        var sp = find_span(nv - 1, q, eta[j], kv)
        var Nv = basis_funs(sp, eta[j], q, kv)
        for r in range(q + 1):
            mat_v[j * nv + (sp - q + r)] = Nv[r]

    # Step 1: interpolate along u for each Greville v_j
    var rhs_u = List[Float64]()
    for _ in range(nu * nv * 3):
        rhs_u.append(0.0)
    for i in range(nu):
        var uu = xi[i]
        var cu0_p = cu[0].eval_point(uu)
        var cu1_p = cu[1].eval_point(uu)
        for j in range(nv):
            var vv = eta[j]
            var cv0_p = cv[0].eval_point(vv)
            var cv1_p = cv[1].eval_point(vv)
            var val = (
                cu0_p * (1.0 - vv)
                + cu1_p * vv
                + cv0_p * (1.0 - uu)
                + cv1_p * uu
                - (
                    p00 * ((1.0 - uu) * (1.0 - vv))
                    + p10 * (uu * (1.0 - vv))
                    + p01 * ((1.0 - uu) * vv)
                    + p11 * (uu * vv)
                )
            )
            var idx = i * (nv * 3) + j * 3
            rhs_u[idx + 0] = val.x
            rhs_u[idx + 1] = val.y
            rhs_u[idx + 2] = val.z

    var mid = solve_linear_multi_rhs(mat_u, rhs_u, nu, nv * 3)

    # Step 2: interpolate along v for each control row i
    var rhs_v = List[Float64]()
    for _ in range(nv * nu * 3):
        rhs_v.append(0.0)
    for j in range(nv):
        for i in range(nu):
            var src = i * (nv * 3) + j * 3
            var dst = j * (nu * 3) + i * 3
            rhs_v[dst + 0] = mid[src + 0]
            rhs_v[dst + 1] = mid[src + 1]
            rhs_v[dst + 2] = mid[src + 2]

    var sol = solve_linear_multi_rhs(mat_v, rhs_v, nv, nu * 3)
    var cpts = List[Vec4d]()
    for i in range(nu):
        for j in range(nv):
            var idx = j * (nu * 3) + i * 3
            cpts.append(
                Vec4d(sol[idx + 0], sol[idx + 1], sol[idx + 2], 1.0)
            )
    return NurbsSurface3D(p, q, ku, kv, nu, nv, cpts)


def nurbs_gordon_surface(
    u_curves: List[NurbsCurve3D],
    v_params: List[Float64],
    v_curves: List[NurbsCurve3D],
    u_params: List[Float64],
    deg_loft_u: Int = 3,
    deg_loft_v: Int = 3,
) -> NurbsSurface3D:
    """Exact Gordon surface `S(u,v) = S_u(u,v) + S_v(u,v) - S_uv(u,v)` interpolating a curve network.

    `u_curves[k](u)` lie at `v = v_params[k]` (`k = 0..M-1`).
    `v_curves[l](v)` lie at `u = u_params[l]` (`l = 0..N-1`).
    """
    var M = len(u_curves)
    var N = len(v_curves)
    if M < 2 or N < 2:
        return NurbsSurface3D()

    # 1. Loft u_curves across v_params -> S_u(u, v)
    var cu_compat = make_curves_compatible(u_curves)
    var s_u = _loft_compatible_with_params(cu_compat, v_params, deg_loft_v)

    # 2. Loft v_curves across u_params -> S_v_transposed(v, u), then transpose to S_v(u, v)
    var cv_compat = make_curves_compatible(v_curves)
    var s_v_t = _loft_compatible_with_params(cv_compat, u_params, deg_loft_u)
    var sv_cpts = List[Vec4d]()
    for i in range(s_v_t.num_v):
        for j in range(s_v_t.num_u):
            sv_cpts.append(s_v_t.ctrl_pts[j * s_v_t.num_v + i])
    var s_v = NurbsSurface3D(
        s_v_t.deg_v,
        s_v_t.deg_u,
        s_v_t.knots_v,
        s_v_t.knots_u,
        s_v_t.num_v,
        s_v_t.num_u,
        sv_cpts,
    )

    # 3. Interpolate N x M intersection grid P[l, k] -> S_uv(u, v) on (u_params, v_params)
    var p_uv = min(deg_loft_u, N - 1)
    var q_uv = min(deg_loft_v, M - 1)
    var ku_uv = make_averaged_knots(u_params, p_uv)
    var kv_uv = make_averaged_knots(v_params, q_uv)

    var mat_u = List[Float64]()
    for _ in range(N * N):
        mat_u.append(0.0)
    for l in range(N):
        var sp = find_span(N - 1, p_uv, u_params[l], ku_uv)
        var Nu = basis_funs(sp, u_params[l], p_uv, ku_uv)
        for r in range(p_uv + 1):
            mat_u[l * N + (sp - p_uv + r)] = Nu[r]

    var mat_v = List[Float64]()
    for _ in range(M * M):
        mat_v.append(0.0)
    for k in range(M):
        var sp = find_span(M - 1, q_uv, v_params[k], kv_uv)
        var Nv = basis_funs(sp, v_params[k], q_uv, kv_uv)
        for r in range(q_uv + 1):
            mat_v[k * M + (sp - q_uv + r)] = Nv[r]

    var rhs_u = List[Float64]()
    for _ in range(N * M * 3):
        rhs_u.append(0.0)
    for l in range(N):
        for k in range(M):
            var p_int = (
                cu_compat[k].eval_point(u_params[l])
                + cv_compat[l].eval_point(v_params[k])
            ) * 0.5
            var idx = l * (M * 3) + k * 3
            rhs_u[idx + 0] = p_int.x
            rhs_u[idx + 1] = p_int.y
            rhs_u[idx + 2] = p_int.z

    var mid = solve_linear_multi_rhs(mat_u, rhs_u, N, M * 3)
    var rhs_v = List[Float64]()
    for _ in range(M * N * 3):
        rhs_v.append(0.0)
    for k in range(M):
        for l in range(N):
            var src = l * (M * 3) + k * 3
            var dst = k * (N * 3) + l * 3
            rhs_v[dst + 0] = mid[src + 0]
            rhs_v[dst + 1] = mid[src + 1]
            rhs_v[dst + 2] = mid[src + 2]

    var sol = solve_linear_multi_rhs(mat_v, rhs_v, M, N * 3)
    var suv_cpts = List[Vec4d]()
    for l in range(N):
        for k in range(M):
            var idx = k * (N * 3) + l * 3
            suv_cpts.append(
                Vec4d(sol[idx + 0], sol[idx + 1], sol[idx + 2], 1.0)
            )
    var s_uv = NurbsSurface3D(p_uv, q_uv, ku_uv, kv_uv, N, M, suv_cpts)

    # 4. Unify S_u, S_v, S_uv onto common (p, U) x (q, V) and compute S_u + S_v - S_uv
    var pair1 = _unify_two_surfaces(s_u, s_v)
    var u1 = pair1[0].copy()
    var v1 = pair1[1].copy()
    var pair2 = _unify_two_surfaces(u1, s_uv)
    var u2 = pair2[0].copy()
    var uv2 = pair2[1].copy()
    var pair3 = _unify_two_surfaces(v1, u2)
    var v2 = pair3[0].copy()
    var u3 = pair3[1].copy()
    var pair4 = _unify_two_surfaces(uv2, u3)
    var uv3 = pair4[0].copy()
    var u_fin = pair4[1].copy()

    var out_cpts = List[Vec4d]()
    for idx in range(len(u_fin.ctrl_pts)):
        var p_sum = (
            u_fin.ctrl_pts[idx].to_vec3d()
            + v2.ctrl_pts[idx].to_vec3d()
            - uv3.ctrl_pts[idx].to_vec3d()
        )
        out_cpts.append(Vec4d.from_point_weight(p_sum, 1.0))

    return NurbsSurface3D(
        u_fin.deg_u,
        u_fin.deg_v,
        u_fin.knots_u,
        u_fin.knots_v,
        u_fin.num_u,
        u_fin.num_v,
        out_cpts,
    )


# ============================================================================
# 6. Full-Frame Analytic Surfaces (`AnalyticSurf3D`)
# ============================================================================


@fieldwise_init
struct AnalyticSurf3D(Copyable, ImplicitlyCopyable, Movable):
    """Exact analytic CAD surface with full orthonormal `Frame3d`, exact `eval_d2`, and `project`."""
    var kind: Int
    var frame: Frame3d
    var radius: Float64
    var minor_radius: Float64
    var half_angle: Float64

    @staticmethod
    def make_plane(origin: Vec3d, normal: Vec3d) -> AnalyticSurf3D:
        return AnalyticSurf3D(
            SURFACE_PLANE, Frame3d.from_origin_z(origin, normal), 0.0, 0.0, 0.0
        )

    @staticmethod
    def make_plane_frame(frame: Frame3d) -> AnalyticSurf3D:
        return AnalyticSurf3D(SURFACE_PLANE, frame, 0.0, 0.0, 0.0)

    @staticmethod
    def make_cylinder(
        origin: Vec3d, axis: Vec3d, radius: Float64
    ) -> AnalyticSurf3D:
        return AnalyticSurf3D(
            SURFACE_CYLINDER,
            Frame3d.from_origin_z(origin, axis),
            radius,
            0.0,
            0.0,
        )

    @staticmethod
    def make_sphere(center: Vec3d, radius: Float64) -> AnalyticSurf3D:
        return AnalyticSurf3D(
            SURFACE_SPHERE,
            Frame3d.from_origin_z(center, Vec3d(0.0, 0.0, 1.0)),
            radius,
            0.0,
            0.0,
        )

    @staticmethod
    def make_cone(
        origin: Vec3d,
        axis: Vec3d,
        base_radius: Float64,
        half_angle: Float64,
    ) -> AnalyticSurf3D:
        return AnalyticSurf3D(
            SURFACE_CONE,
            Frame3d.from_origin_z(origin, axis),
            base_radius,
            0.0,
            half_angle,
        )

    @staticmethod
    def make_torus(
        center: Vec3d,
        axis: Vec3d,
        major_radius: Float64,
        minor_radius: Float64,
    ) -> AnalyticSurf3D:
        return AnalyticSurf3D(
            SURFACE_TORUS,
            Frame3d.from_origin_z(center, axis),
            major_radius,
            minor_radius,
            0.0,
        )

    @staticmethod
    def from_analytic_surface(s: AnalyticSurface) -> AnalyticSurf3D:
        return AnalyticSurf3D(
            s.kind,
            Frame3d.from_origin_z(s.origin, s.axis),
            s.radius,
            s.minor_radius,
            s.half_angle_rad,
        )

    def eval_d2(self, u: Float64, v: Float64) -> SurfEval:
        """Exact 2nd-order differential geometry evaluation of the analytic surface."""
        var O = self.frame.origin
        var X = self.frame.x_dir
        var Y = self.frame.y_dir
        var Z = self.frame.z_dir
        var zero = Vec3d(0.0, 0.0, 0.0)

        if self.kind == SURFACE_PLANE:
            var p = O + X * u + Y * v
            return make_surf_eval(p, X, Y, zero, zero, zero, Z)

        var cu = cos(u)
        var su = sin(u)
        var er = X * cu + Y * su
        var et = X * (-su) + Y * cu

        if self.kind == SURFACE_CYLINDER:
            var R = self.radius
            var p = O + er * R + Z * v
            var du = et * R
            var dv = Z
            var duu = er * (-R)
            return make_surf_eval(p, du, dv, duu, zero, zero, er)

        if self.kind == SURFACE_SPHERE:
            var R = self.radius
            var cv = cos(v)
            var sv = sin(v)
            var rad = er * cv + Z * sv
            var p = O + rad * R
            var du = et * (R * cv)
            var dv = (er * (-sv) + Z * cv) * R
            var duu = er * (-R * cv)
            var duv = et * (-R * sv)
            var dvv = rad * (-R)
            return make_surf_eval(p, du, dv, duu, duv, dvv, rad)

        if self.kind == SURFACE_CONE:
            var ca = cos(self.half_angle)
            var sa = sin(self.half_angle)
            var rv = self.radius + v * sa
            var p = O + er * rv + Z * (v * ca)
            var du = et * rv
            var dv = er * sa + Z * ca
            var duu = er * (-rv)
            var duv = et * sa
            var n_fb = er * ca - Z * sa
            return make_surf_eval(p, du, dv, duu, duv, zero, n_fb)

        # SURFACE_TORUS
        var R = self.radius
        var r = self.minor_radius
        var cv = cos(v)
        var sv = sin(v)
        var rho = R + r * cv
        var p = O + er * rho + Z * (r * sv)
        var du = et * rho
        var dv = er * (-r * sv) + Z * (r * cv)
        var duu = er * (-rho)
        var duv = et * (-r * sv)
        var dvv = er * (-r * cv) + Z * (-r * sv)
        var n_fb = er * cv + Z * sv
        return make_surf_eval(p, du, dv, duu, duv, dvv, n_fb)

    def eval_point(self, u: Float64, v: Float64) -> Vec3d:
        return self.eval_d2(u, v).p

    def project(self, p: Vec3d) -> Vec2d:
        """Exact closed-form orthogonal projection `p -> (u, v)`."""
        var d = self.frame.to_local_point(p)
        if self.kind == SURFACE_PLANE:
            return Vec2d(d.x, d.y)

        var u = wrap_angle_tau(atan2(d.y, d.x))
        if self.kind == SURFACE_CYLINDER:
            return Vec2d(u, d.z)

        var rho = sqrt(d.x * d.x + d.y * d.y)
        if self.kind == SURFACE_SPHERE:
            var v = atan2(d.z, rho)
            return Vec2d(u, v)

        if self.kind == SURFACE_CONE:
            var sa = sin(self.half_angle)
            var ca = cos(self.half_angle)
            var v = (rho - self.radius) * sa + d.z * ca
            return Vec2d(u, v)

        # SURFACE_TORUS
        var v = wrap_angle_tau(atan2(d.z, rho - self.radius))
        return Vec2d(u, v)

    def distance_to_point(self, p: Vec3d) -> Float64:
        """Exact unsigned distance from 3D point `p` to the analytic surface."""
        var d = self.frame.to_local_point(p)
        if self.kind == SURFACE_PLANE:
            return abs(d.z)
        var rho = sqrt(d.x * d.x + d.y * d.y)
        if self.kind == SURFACE_CYLINDER:
            return abs(rho - self.radius)
        if self.kind == SURFACE_SPHERE:
            return abs(d.length() - self.radius)
        if self.kind == SURFACE_CONE:
            var ca = cos(self.half_angle)
            var sa = sin(self.half_angle)
            if sa <= 1.0e-12:
                return abs(rho - self.radius)
            var z_apex = -self.radius * ca / sa
            return abs(rho * ca - abs(d.z - z_apex) * sa)
        # SURFACE_TORUS
        var dr = rho - self.radius
        return abs(sqrt(dr * dr + d.z * d.z) - self.minor_radius)


# ============================================================================
# 7. Trimmed B-Rep Faces: `NurbsCurve2D`, `PCurve2D`, `CoEdge`, `UVLoop`, `TrimmedFace`
# ============================================================================


struct NurbsCurve2D(Copyable, Movable):
    """Exact rational 2D UV NURBS curve with homogeneous control points `Vec3d(w*u, w*v, w)`."""
    var degree: Int
    var knots: List[Float64]
    var ctrl_pts: List[Vec3d]

    def __init__(out self):
        self.degree = 1
        self.knots = List[Float64]()
        self.ctrl_pts = List[Vec3d]()

    def __init__(
        out self,
        degree: Int,
        knots: List[Float64],
        ctrl_pts: List[Vec3d],
    ):
        self.degree = degree
        self.knots = knots.copy()
        self.ctrl_pts = ctrl_pts.copy()

    def __init__(out self, *, copy: Self):
        self.degree = copy.degree
        self.knots = copy.knots.copy()
        self.ctrl_pts = copy.ctrl_pts.copy()

    @staticmethod
    def from_points(
        degree: Int, knots: List[Float64], points: List[Vec2d]
    ) -> NurbsCurve2D:
        var cpts = List[Vec3d]()
        for i in range(len(points)):
            cpts.append(Vec3d(points[i].u, points[i].v, 1.0))
        return NurbsCurve2D(degree, knots, cpts)

    @staticmethod
    def from_points_weights(
        degree: Int,
        knots: List[Float64],
        points: List[Vec2d],
        weights: List[Float64],
    ) -> NurbsCurve2D:
        var cpts = List[Vec3d]()
        for i in range(len(points)):
            var w = weights[i]
            cpts.append(Vec3d(points[i].u * w, points[i].v * w, w))
        return NurbsCurve2D(degree, knots, cpts)

    @staticmethod
    def make_line(p0: Vec2d, p1: Vec2d) -> NurbsCurve2D:
        var knots = List[Float64]()
        knots.append(0.0)
        knots.append(0.0)
        knots.append(1.0)
        knots.append(1.0)
        var cpts = List[Vec3d]()
        cpts.append(Vec3d(p0.u, p0.v, 1.0))
        cpts.append(Vec3d(p1.u, p1.v, 1.0))
        return NurbsCurve2D(1, knots, cpts)

    @staticmethod
    def make_circle_arc(
        center: Vec2d,
        radius: Float64,
        start_angle: Float64 = 0.0,
        end_angle: Float64 = GEOM_TAU,
    ) -> NurbsCurve2D:
        var c3 = NurbsCurve3D.make_circle_arc(
            Frame3d(
                Vec3d(center.u, center.v, 0.0),
                Vec3d(1.0, 0.0, 0.0),
                Vec3d(0.0, 1.0, 0.0),
                Vec3d(0.0, 0.0, 1.0),
            ),
            radius,
            start_angle,
            end_angle,
        )
        var cpts = List[Vec3d]()
        for i in range(len(c3.ctrl_pts)):
            var cp = c3.ctrl_pts[i]
            cpts.append(Vec3d(cp.x, cp.y, cp.w))
        return NurbsCurve2D(c3.degree, c3.knots, cpts)

    def domain(self) -> Vec2d:
        var n = len(self.ctrl_pts) - 1
        return Vec2d(self.knots[self.degree], self.knots[n + 1])

    def eval_point(self, t: Float64) -> Vec2d:
        var n = len(self.ctrl_pts) - 1
        var p = self.degree
        var span = find_span(n, p, t, self.knots)
        var N = basis_funs(span, t, p, self.knots)
        var cw = Vec3d(0.0, 0.0, 0.0)
        for j in range(p + 1):
            cw = cw + self.ctrl_pts[span - p + j] * N[j]
        var inv_w = 1.0 / cw.z if abs(cw.z) > 1.0e-15 else 1.0
        return Vec2d(cw.x * inv_w, cw.y * inv_w)

    def eval_d2(self, t: Float64) -> CurveEval2D:
        var n = len(self.ctrl_pts) - 1
        var p = self.degree
        var span = find_span(n, p, t, self.knots)
        var ders = ders_basis_funs(span, t, p, 2, self.knots)
        var s = p + 1

        var cw0 = Vec3d(0.0, 0.0, 0.0)
        var cw1 = Vec3d(0.0, 0.0, 0.0)
        var cw2 = Vec3d(0.0, 0.0, 0.0)
        for j in range(p + 1):
            var cp = self.ctrl_pts[span - p + j]
            cw0 = cw0 + cp * ders[0 * s + j]
            cw1 = cw1 + cp * ders[1 * s + j]
            if p >= 2:
                cw2 = cw2 + cp * ders[2 * s + j]

        var inv_w = 1.0 / cw0.z if abs(cw0.z) > 1.0e-15 else 1.0
        var c0 = Vec2d(cw0.x * inv_w, cw0.y * inv_w)
        var c1 = Vec2d(
            (cw1.x - c0.u * cw1.z) * inv_w, (cw1.y - c0.v * cw1.z) * inv_w
        )
        var c2 = Vec2d(
            (cw2.x - 2.0 * cw1.z * c1.u - cw2.z * c0.u) * inv_w,
            (cw2.y - 2.0 * cw1.z * c1.v - cw2.z * c0.v) * inv_w,
        )
        return CurveEval2D(c0, c1, c2)


struct PCurve2D(Copyable, Movable):
    """2D parameter-space curve on a surface domain with active range `[t0, t1]`."""
    var curve: NurbsCurve2D
    var t0: Float64
    var t1: Float64

    def __init__(out self):
        self.curve = NurbsCurve2D()
        self.t0 = 0.0
        self.t1 = 1.0

    def __init__(out self, curve: NurbsCurve2D):
        var dom = curve.domain()
        self.curve = curve.copy()
        self.t0 = dom.u
        self.t1 = dom.v

    def __init__(out self, curve: NurbsCurve2D, t0: Float64, t1: Float64):
        self.curve = curve.copy()
        self.t0 = t0
        self.t1 = t1

    def __init__(out self, *, copy: Self):
        self.curve = copy.curve.copy()
        self.t0 = copy.t0
        self.t1 = copy.t1

    def eval(self, t: Float64) -> Vec2d:
        return self.curve.eval_point(t)

    def eval_d2(self, t: Float64) -> CurveEval2D:
        return self.curve.eval_d2(t)


struct CoEdge(Copyable, Movable):
    """Oriented edge use pairing a 3D curve `C(t)` with its face UV `PCurve2D` `c(t)`."""
    var edge_id: Int
    var curve_3d: NurbsCurve3D
    var pcurve: PCurve2D
    var same_sense: Bool
    var t0: Float64
    var t1: Float64
    var tolerance: Float64

    def __init__(
        out self,
        edge_id: Int,
        curve_3d: NurbsCurve3D,
        pcurve: PCurve2D,
        same_sense: Bool = True,
        tolerance: Float64 = 1.0e-6,
    ):
        self.edge_id = edge_id
        self.curve_3d = curve_3d.copy()
        self.pcurve = pcurve.copy()
        self.same_sense = same_sense
        self.t0 = pcurve.t0
        self.t1 = pcurve.t1
        self.tolerance = tolerance

    def __init__(out self, *, copy: Self):
        self.edge_id = copy.edge_id
        self.curve_3d = copy.curve_3d.copy()
        self.pcurve = copy.pcurve.copy()
        self.same_sense = copy.same_sense
        self.t0 = copy.t0
        self.t1 = copy.t1
        self.tolerance = copy.tolerance


struct UVLoop(Copyable, Movable):
    """Closed parametric boundary loop (outer boundary or inner hole) of `CoEdge`s."""
    var coedges: List[CoEdge]
    var is_outer: Bool

    def __init__(out self, is_outer: Bool = True):
        self.coedges = List[CoEdge]()
        self.is_outer = is_outer

    def __init__(out self, *, copy: Self):
        self.coedges = copy.coedges.copy()
        self.is_outer = copy.is_outer

    def add_coedge(mut self, ce: CoEdge):
        self.coedges.append(ce.copy())

    def sample_polygon(self, samples_per_edge: Int = 24) -> List[Vec2d]:
        """Sample the closed UV loop respecting each coedge's `same_sense` orientation."""
        var poly = List[Vec2d]()
        var n_edges = len(self.coedges)
        var segs = max(2, samples_per_edge)
        for e in range(n_edges):
            var ce = self.coedges[e].copy()
            var a = ce.t0 if ce.same_sense else ce.t1
            var b = ce.t1 if ce.same_sense else ce.t0
            for s in range(segs):
                var frac = Float64(s) / Float64(segs)
                var t = a + (b - a) * frac
                poly.append(ce.pcurve.eval(t))
        return poly^

    def signed_area(self, samples_per_edge: Int = 24) -> Float64:
        var poly = self.sample_polygon(samples_per_edge)
        var n = len(poly)
        if n < 3:
            return 0.0
        var acc = 0.0
        for i in range(n):
            var p0 = poly[i]
            var p1 = poly[(i + 1) % n]
            acc += p0.u * p1.v - p1.u * p0.v
        return 0.5 * acc

    def winding_number(self, pt: Vec2d, samples_per_edge: Int = 32) -> Int:
        """Exact 2D Dan Sunday winding number test in UV parameter space."""
        var poly = self.sample_polygon(samples_per_edge)
        var n = len(poly)
        if n < 3:
            return 0
        var wn = 0
        for i in range(n):
            var p0 = poly[i]
            var p1 = poly[(i + 1) % n]
            if p0.v <= pt.v:
                if p1.v > pt.v:
                    var is_left = (p1.u - p0.u) * (pt.v - p0.v) - (
                        pt.u - p0.u
                    ) * (p1.v - p0.v)
                    if is_left > 0.0:
                        wn += 1
            else:
                if p1.v <= pt.v:
                    var is_left = (p1.u - p0.u) * (pt.v - p0.v) - (
                        pt.u - p0.u
                    ) * (p1.v - p0.v)
                    if is_left < 0.0:
                        wn -= 1
        return wn


struct TrimmedFace(Copyable, Movable):
    """Trimmed B-Rep face carrying either an `AnalyticSurf3D` or `NurbsSurface3D`, outer & hole loops."""
    var use_nurbs: Bool
    var analytic_surf: AnalyticSurf3D
    var nurbs_surf: NurbsSurface3D
    var outer_loop: UVLoop
    var inner_loops: List[UVLoop]
    var same_sense: Bool

    def __init__(out self, surf: AnalyticSurf3D, same_sense: Bool = True):
        self.use_nurbs = False
        self.analytic_surf = surf
        self.nurbs_surf = NurbsSurface3D()
        self.outer_loop = UVLoop(True)
        self.inner_loops = List[UVLoop]()
        self.same_sense = same_sense

    def __init__(out self, surf: NurbsSurface3D, same_sense: Bool = True):
        self.use_nurbs = True
        self.analytic_surf = AnalyticSurf3D.make_plane(
            Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0)
        )
        self.nurbs_surf = surf.copy()
        self.outer_loop = UVLoop(True)
        self.inner_loops = List[UVLoop]()
        self.same_sense = same_sense

    def __init__(out self, *, copy: Self):
        self.use_nurbs = copy.use_nurbs
        self.analytic_surf = copy.analytic_surf
        self.nurbs_surf = copy.nurbs_surf.copy()
        self.outer_loop = copy.outer_loop.copy()
        self.inner_loops = copy.inner_loops.copy()
        self.same_sense = copy.same_sense

    def set_outer_loop(mut self, loop: UVLoop):
        self.outer_loop = loop.copy()
        self.outer_loop.is_outer = True

    def add_inner_loop(mut self, loop: UVLoop):
        var h = loop.copy()
        h.is_outer = False
        self.inner_loops.append(h^)

    def eval_d2(self, u: Float64, v: Float64) -> SurfEval:
        var ev: SurfEval
        if self.use_nurbs:
            ev = self.nurbs_surf.eval_d2(u, v)
        else:
            ev = self.analytic_surf.eval_d2(u, v)
        if not self.same_sense:
            return ev.flipped()
        return ev

    def eval_point(self, u: Float64, v: Float64) -> Vec3d:
        if self.use_nurbs:
            return self.nurbs_surf.eval_point(u, v)
        return self.analytic_surf.eval_point(u, v)

    def contains_uv(self, uv: Vec2d, samples_per_edge: Int = 32) -> Bool:
        """Exact UV point-in-trimmed-face winding test (inside outer loop, outside all inner holes)."""
        if self.outer_loop.winding_number(uv, samples_per_edge) == 0:
            return False
        for i in range(len(self.inner_loops)):
            if self.inner_loops[i].winding_number(uv, samples_per_edge) != 0:
                return False
        return True

    def _loop_same_param_dev(
        self, loop: UVLoop, samples_per_edge: Int
    ) -> Float64:
        var max_err = 0.0
        var n_s = max(4, samples_per_edge)
        for e in range(len(loop.coedges)):
            var ce = loop.coedges[e].copy()
            for s in range(n_s + 1):
                var t = ce.t0 + (ce.t1 - ce.t0) * (Float64(s) / Float64(n_s))
                var uv = ce.pcurve.eval(t)
                var ps = self.eval_point(uv.u, uv.v)
                var pc = ce.curve_3d.eval_point(t)
                var err = vec3d_dist(ps, pc)
                if err > max_err:
                    max_err = err
        return max_err

    def same_parameter_deviation(self, samples_per_edge: Int = 32) -> Float64:
        """Compute `max || S(c(t)) - C(t) ||` across all outer and inner loop coedges."""
        var max_err = self._loop_same_param_dev(
            self.outer_loop, samples_per_edge
        )
        for i in range(len(self.inner_loops)):
            var h_err = self._loop_same_param_dev(
                self.inner_loops[i], samples_per_edge
            )
            if h_err > max_err:
                max_err = h_err
        return max_err

    def check_same_parameter(
        self, tol: Float64 = 1.0e-5, samples_per_edge: Int = 32
    ) -> Bool:
        return self.same_parameter_deviation(samples_per_edge) <= tol
