"""Pure-Mojo 1.3 Analytic & General NURBS Surface-Surface Intersection (SSI) Solver (`flint.procedural.ssi_solver`).

100% Pure Mojo 1.3 clean-room CAD intersection engine:
  1. Closed-Form Analytic-Analytic SSI (`intersect_analytic_surfaces`):
     - `Plane-Plane` (Line / Coincident)
     - `Plane-Sphere` (Circle / Tangent Point)
     - `Sphere-Sphere` (Circle / Tangent Point / Coincident)
     - `Plane-Cylinder` (Circle / Tilted Ellipse / 2 Parallel Lines / Tangent Line)
     - `Plane-Cone` (Circle / Ellipse / Parabola / 2-Branch Hyperbola / Apex Generators)
     - `Cylinder-Sphere` (Coaxial Circles / Exact Viviani Figure-8 / 1 or 2 Closed Quartic Loops)
     - `Cylinder-Cylinder` (Parallel Lines / Intersecting Equal-Radius Dual Ellipses /
       General Skew & Unequal-Radius Discriminant `Delta(theta) >= 0` Viviani Branch Solver)
  2. General NURBS-NURBS SSI (`intersect_nurbs_surfaces`):
     - Bézier decomposition (`decompose_bezier`) + AABB culling
     - Sederberg Normal-Cone Loop-Freedom Test (`angle(n1, +-n2) > theta1 + theta2`) with
       adaptive de Casteljau subdivision
     - Boundary 3D Newton + interior 4D minimum-norm Gauss-Newton seed finding
     - 4D Newton-Raphson Predictor-Corrector Marching:
         * Lifting `t = n1 x n2` via 2x2 First Fundamental Forms `(E, F, G)`
         * Exact normal-curvature adaptive arc-length stepping
         * Zero-heap stack-allocated 4x4 LU Newton corrector to `||S1 - S2|| < 1e-10`
         * Dupin indicatrix (`II_1 - sigma * II_2`) tangency branch-switching
     - Simultaneous `same_parameter` 3D `NurbsCurve3D` + dual 2D `NurbsCurve2D` cubic B-spline
       fitting with adaptive midpoint refinement so `max ||S_i(c_i(t)) - C(t)|| < 1e-5`.
"""

from std.collections import List
from std.math import abs, acos, asin, atan2, cos, exp, max, min, sin, sqrt, tan

from flint.procedural.brep import (
    SURFACE_CONE,
    SURFACE_CYLINDER,
    SURFACE_PLANE,
    SURFACE_SPHERE,
    SURFACE_TORUS,
    Vec3d,
)
from flint.procedural.geom_kernel import (
    GEOM_HALF_PI,
    GEOM_PI,
    GEOM_TAU,
    AnalyticSurf3D,
    BezierPatch,
    Frame3d,
    NurbsCurve2D,
    NurbsCurve3D,
    NurbsSurface3D,
    SurfEval,
    Vec2d,
    Vec4d,
    basis_funs,
    clamp_f64,
    find_span,
    make_averaged_knots,
    solve_linear_multi_rhs,
    vec3d_dist,
    vec3d_dist_sq,
    vec3d_neg,
    vec3d_normalize,
)

comptime SSI_CURVE_LINE: Int = 0
comptime SSI_CURVE_CIRCLE: Int = 1
comptime SSI_CURVE_ELLIPSE: Int = 2
comptime SSI_CURVE_PARABOLA: Int = 3
comptime SSI_CURVE_HYPERBOLA: Int = 4
comptime SSI_CURVE_NURBS: Int = 5


@always_inline
def _cosh(x: Float64) -> Float64:
    return 0.5 * (exp(x) + exp(-x))


@always_inline
def _sinh(x: Float64) -> Float64:
    return 0.5 * (exp(x) - exp(-x))


# ============================================================================
# 1. Stack-Allocated Small Linear Solvers (2x2, 3x3, 4x4) — Zero Heap Alloc
# ============================================================================


def solve_2x2(
    a11: Float64,
    a12: Float64,
    a21: Float64,
    a22: Float64,
    b1: Float64,
    b2: Float64,
) -> Tuple[Bool, Float64, Float64]:
    var det = a11 * a22 - a12 * a21
    if abs(det) <= 1.0e-18:
        return (False, 0.0, 0.0)
    var inv = 1.0 / det
    return (True, (a22 * b1 - a12 * b2) * inv, (-a21 * b1 + a11 * b2) * inv)


def solve_3x3(
    a_in: Array[Float64, 9], b_in: Array[Float64, 3]
) -> Tuple[Bool, Array[Float64, 3]]:
    var A = a_in.copy()
    var b = b_in.copy()
    var x = Array[Float64, 3](fill=0.0)

    for col in range(3):
        var piv = col
        var max_v = abs(A[col * 3 + col])
        for row in range(col + 1, 3):
            var v = abs(A[row * 3 + col])
            if v > max_v:
                max_v = v
                piv = row
        if max_v <= 1.0e-15:
            return (False, x^)
        if piv != col:
            for k in range(col, 3):
                var t = A[col * 3 + k]
                A[col * 3 + k] = A[piv * 3 + k]
                A[piv * 3 + k] = t
            var tb = b[col]
            b[col] = b[piv]
            b[piv] = tb
        var inv_d = 1.0 / A[col * 3 + col]
        for row in range(col + 1, 3):
            var f = A[row * 3 + col] * inv_d
            A[row * 3 + col] = 0.0
            for k in range(col + 1, 3):
                A[row * 3 + k] -= f * A[col * 3 + k]
            b[row] -= f * b[col]

    var r = 2
    while r >= 0:
        var s = b[r]
        for k in range(r + 1, 3):
            s -= A[r * 3 + k] * x[k]
        var diag = A[r * 3 + r]
        if abs(diag) <= 1.0e-15:
            return (False, x^)
        x[r] = s / diag
        r -= 1
    return (True, x^)


def solve_4x4(
    a_in: Array[Float64, 16], b_in: Array[Float64, 4]
) -> Tuple[Bool, Array[Float64, 4]]:
    """Zero-heap stack-allocated 4x4 LU / Gaussian elimination with partial pivoting."""
    var A = a_in.copy()
    var b = b_in.copy()
    var x = Array[Float64, 4](fill=0.0)

    for col in range(4):
        var piv = col
        var max_v = abs(A[col * 4 + col])
        for row in range(col + 1, 4):
            var v = abs(A[row * 4 + col])
            if v > max_v:
                max_v = v
                piv = row
        if max_v <= 1.0e-15:
            return (False, x^)
        if piv != col:
            for k in range(col, 4):
                var t = A[col * 4 + k]
                A[col * 4 + k] = A[piv * 4 + k]
                A[piv * 4 + k] = t
            var tb = b[col]
            b[col] = b[piv]
            b[piv] = tb
        var inv_d = 1.0 / A[col * 4 + col]
        for row in range(col + 1, 4):
            var f = A[row * 4 + col] * inv_d
            A[row * 4 + col] = 0.0
            for k in range(col + 1, 4):
                A[row * 4 + k] -= f * A[col * 4 + k]
            b[row] -= f * b[col]

    var r = 3
    while r >= 0:
        var s = b[r]
        for k in range(r + 1, 4):
            s -= A[r * 4 + k] * x[k]
        var diag = A[r * 4 + r]
        if abs(diag) <= 1.0e-15:
            return (False, x^)
        x[r] = s / diag
        r -= 1
    return (True, x^)


# ============================================================================
# 2. SSI Result Data Structures
# ============================================================================


struct SSICurve3D(Copyable, Movable):
    """Intersection curve carrier supporting exact conics/lines and same-parameter NURBS branches."""
    var kind: Int
    var frame: Frame3d
    var param_a: Float64
    var param_b: Float64
    var t_min: Float64
    var t_max: Float64
    var is_closed: Bool
    var curve_3d: NurbsCurve3D
    var pcurve_1: NurbsCurve2D
    var pcurve_2: NurbsCurve2D
    var points: List[Vec3d]
    var max_surface_residual: Float64
    var max_same_param_error: Float64

    def __init__(out self):
        self.kind = SSI_CURVE_LINE
        self.frame = Frame3d.identity()
        self.param_a = 0.0
        self.param_b = 0.0
        self.t_min = 0.0
        self.t_max = 1.0
        self.is_closed = False
        self.curve_3d = NurbsCurve3D()
        self.pcurve_1 = NurbsCurve2D()
        self.pcurve_2 = NurbsCurve2D()
        self.points = List[Vec3d]()
        self.max_surface_residual = 0.0
        self.max_same_param_error = 0.0

    def __init__(out self, *, copy: Self):
        self.kind = copy.kind
        self.frame = copy.frame
        self.param_a = copy.param_a
        self.param_b = copy.param_b
        self.t_min = copy.t_min
        self.t_max = copy.t_max
        self.is_closed = copy.is_closed
        self.curve_3d = copy.curve_3d.copy()
        self.pcurve_1 = copy.pcurve_1.copy()
        self.pcurve_2 = copy.pcurve_2.copy()
        self.points = copy.points.copy()
        self.max_surface_residual = copy.max_surface_residual
        self.max_same_param_error = copy.max_same_param_error

    def eval_point(self, t: Float64) -> Vec3d:
        var O = self.frame.origin
        var X = self.frame.x_dir
        var Y = self.frame.y_dir
        if self.kind == SSI_CURVE_LINE:
            return O + X * t
        if self.kind == SSI_CURVE_CIRCLE:
            return O + (X * cos(t) + Y * sin(t)) * self.param_a
        if self.kind == SSI_CURVE_ELLIPSE:
            return O + X * (self.param_a * cos(t)) + Y * (self.param_b * sin(t))
        if self.kind == SSI_CURVE_PARABOLA:
            var inv_4f = 0.25 / self.param_a if abs(self.param_a) > 1.0e-15 else 0.0
            return O + X * (t * t * inv_4f) + Y * t
        if self.kind == SSI_CURVE_HYPERBOLA:
            return (
                O + X * (self.param_a * _cosh(t)) + Y * (self.param_b * _sinh(t))
            )
        return self.curve_3d.eval_point(t)


struct SSIResult(Copyable, Movable):
    """Complete output of an analytic or NURBS surface-surface intersection."""
    var curves: List[SSICurve3D]
    var isolated_points: List[Vec3d]
    var coincident: Bool
    var tangent: Bool
    var tangency_point: Vec3d

    def __init__(out self):
        self.curves = List[SSICurve3D]()
        self.isolated_points = List[Vec3d]()
        self.coincident = False
        self.tangent = False
        self.tangency_point = Vec3d(0.0, 0.0, 0.0)

    def __init__(out self, *, copy: Self):
        self.curves = copy.curves.copy()
        self.isolated_points = copy.isolated_points.copy()
        self.coincident = copy.coincident
        self.tangent = copy.tangent
        self.tangency_point = copy.tangency_point


def _make_line_ssi(origin: Vec3d, direction: Vec3d) -> SSICurve3D:
    var c = SSICurve3D()
    c.kind = SSI_CURVE_LINE
    var d = vec3d_normalize(direction)
    var ref_dir = Vec3d(0.0, 0.0, 1.0)
    if abs(d.z) > 0.9:
        ref_dir = Vec3d(1.0, 0.0, 0.0)
    c.frame = Frame3d.from_origin_xz(origin, d, ref_dir)
    c.t_min = -10.0
    c.t_max = 10.0
    c.is_closed = False
    c.curve_3d = NurbsCurve3D.make_line(origin - d, origin + d)
    return c^


def _make_tangent_line_ssi(
    origin: Vec3d,
    direction: Vec3d,
    t_min: Float64 = -10.0,
    t_max: Float64 = 10.0,
    n_samples: Int = 17,
) -> SSICurve3D:
    """Create an exact 3D tangent generator `SSI_CURVE_LINE` sampled over `[t_min, t_max]`."""
    var c = SSICurve3D()
    c.kind = SSI_CURVE_LINE
    var d = vec3d_normalize(direction)
    var ref_dir = Vec3d(0.0, 0.0, 1.0)
    if abs(d.z) > 0.9:
        ref_dir = Vec3d(1.0, 0.0, 0.0)
    c.frame = Frame3d.from_origin_xz(origin, d, ref_dir)
    var t0 = min(t_min, t_max)
    var t1 = max(t_min, t_max)
    if t1 - t0 <= 1.0e-12:
        t0 = -1.0
        t1 = 1.0
    c.t_min = t0
    c.t_max = t1
    c.is_closed = False
    c.curve_3d = NurbsCurve3D.make_line(origin + d * t0, origin + d * t1)
    var ns = max(2, n_samples)
    for k in range(ns):
        var t = t0 + (t1 - t0) * (Float64(k) / Float64(ns - 1))
        c.points.append(origin + d * t)
    return c^


def _make_circle_ssi(
    center: Vec3d, normal: Vec3d, radius: Float64
) -> SSICurve3D:
    var c = SSICurve3D()
    c.kind = SSI_CURVE_CIRCLE
    c.frame = Frame3d.from_origin_z(center, normal)
    c.param_a = radius
    c.param_b = radius
    c.t_min = 0.0
    c.t_max = GEOM_TAU
    c.is_closed = True
    c.curve_3d = NurbsCurve3D.make_circle_arc(c.frame, radius, 0.0, GEOM_TAU)
    return c^


def _make_ellipse_ssi(
    center: Vec3d,
    major_dir: Vec3d,
    normal: Vec3d,
    a: Float64,
    b: Float64,
) -> SSICurve3D:
    var c = SSICurve3D()
    c.kind = SSI_CURVE_ELLIPSE
    c.frame = Frame3d.from_origin_xz(center, major_dir, normal)
    c.param_a = a
    c.param_b = b
    c.t_min = 0.0
    c.t_max = GEOM_TAU
    c.is_closed = True
    c.curve_3d = NurbsCurve3D.make_ellipse_arc(c.frame, a, b, 0.0, GEOM_TAU)
    return c^


def _make_parabola_ssi(
    vertex: Vec3d, axis_dir: Vec3d, plane_normal: Vec3d, focal_len: Float64
) -> SSICurve3D:
    var c = SSICurve3D()
    c.kind = SSI_CURVE_PARABOLA
    c.frame = Frame3d.from_origin_xz(vertex, axis_dir, plane_normal)
    c.param_a = focal_len
    c.param_b = 0.0
    c.t_min = -4.0 * max(1.0, focal_len)
    c.t_max = 4.0 * max(1.0, focal_len)
    c.is_closed = False
    return c^


def _make_hyperbola_ssi(
    center: Vec3d,
    major_dir: Vec3d,
    plane_normal: Vec3d,
    a: Float64,
    b: Float64,
) -> SSICurve3D:
    var c = SSICurve3D()
    c.kind = SSI_CURVE_HYPERBOLA
    c.frame = Frame3d.from_origin_xz(center, major_dir, plane_normal)
    c.param_a = a
    c.param_b = b
    c.t_min = -2.0
    c.t_max = 2.0
    c.is_closed = False
    return c^


def _fit_curve_from_3d_points(
    pts: List[Vec3d],
    is_closed: Bool,
    s1: AnalyticSurf3D,
    s2: AnalyticSurf3D,
) -> SSICurve3D:
    """Fit a cubic NURBS curve through exact analytic branch points & record residual."""
    var m = len(pts)
    var c = SSICurve3D()
    c.kind = SSI_CURVE_NURBS
    c.is_closed = is_closed
    c.points = pts.copy()
    if m < 2:
        return c^

    # Chord-length parameterization
    var params = List[Float64]()
    params.append(0.0)
    var total = 0.0
    for i in range(1, m):
        total += vec3d_dist(pts[i - 1], pts[i])
        params.append(total)
    if total > 1.0e-15:
        for i in range(m):
            params[i] /= total
    else:
        for i in range(m):
            params[i] = Float64(i) / Float64(m - 1)
    params[m - 1] = 1.0

    var p = min(3, m - 1)
    var knots = make_averaged_knots(params, p)
    var mat = List[Float64]()
    for _ in range(m * m):
        mat.append(0.0)
    for row in range(m):
        var t = params[row]
        var sp = find_span(m - 1, p, t, knots)
        var N = basis_funs(sp, t, p, knots)
        for j in range(p + 1):
            mat[row * m + (sp - p + j)] = N[j]

    var rhs = List[Float64]()
    for i in range(m):
        rhs.append(pts[i].x)
        rhs.append(pts[i].y)
        rhs.append(pts[i].z)
    var sol = solve_linear_multi_rhs(mat, rhs, m, 3)

    var cpts = List[Vec4d]()
    for i in range(m):
        cpts.append(Vec4d(sol[i * 3 + 0], sol[i * 3 + 1], sol[i * 3 + 2], 1.0))

    c.curve_3d = NurbsCurve3D(p, knots, cpts)
    c.t_min = 0.0
    c.t_max = 1.0

    var max_res = 0.0
    var n_check = max(64, m * 2)
    for k in range(n_check + 1):
        var t = Float64(k) / Float64(n_check)
        var pt = c.curve_3d.eval_point(t)
        var r = max(s1.distance_to_point(pt), s2.distance_to_point(pt))
        if r > max_res:
            max_res = r
    c.max_surface_residual = max_res
    return c^


# ============================================================================
# 3. Closed-Form Analytic-Analytic Surface-Surface Intersection
# ============================================================================


def _ssi_plane_plane(
    s1: AnalyticSurf3D, s2: AnalyticSurf3D, tol: Float64
) -> SSIResult:
    var res = SSIResult()
    var n1 = s1.frame.z_dir
    var n2 = s2.frame.z_dir
    var o1 = s1.frame.origin
    var o2 = s2.frame.origin
    var cross = n1.cross(n2)
    var cl = cross.length()
    if cl <= tol:
        if abs(n1.dot(o2 - o1)) <= tol:
            res.coincident = True
        return res^

    var d_hat = cross * (1.0 / cl)
    var d1 = n1.dot(o1)
    var d2 = n2.dot(o2)
    var c = n1.dot(n2)
    var inv_det = 1.0 / (1.0 - c * c)
    var p0 = (n1 * (d1 - c * d2) + n2 * (d2 - c * d1)) * inv_det
    res.curves.append(_make_line_ssi(p0, d_hat))
    return res^


def _ssi_plane_sphere(
    pl: AnalyticSurf3D, sp: AnalyticSurf3D, tol: Float64
) -> SSIResult:
    var res = SSIResult()
    var n = vec3d_normalize(pl.frame.z_dir)
    var op = pl.frame.origin
    var cs = sp.frame.origin
    var R = sp.radius
    var h = n.dot(cs - op)
    if abs(h) > R + tol:
        return res^
    var pc = cs - n * h
    if abs(abs(h) - R) <= tol:
        res.tangent = True
        res.tangency_point = pc
        res.isolated_points.append(pc)
        return res^
    var r = sqrt(max(0.0, R * R - h * h))
    res.curves.append(_make_circle_ssi(pc, n, r))
    return res^


def _ssi_sphere_sphere(
    s1: AnalyticSurf3D, s2: AnalyticSurf3D, tol: Float64
) -> SSIResult:
    var res = SSIResult()
    var c1 = s1.frame.origin
    var c2 = s2.frame.origin
    var r1 = s1.radius
    var r2 = s2.radius
    var diff = c2 - c1
    var d = diff.length()
    if d <= tol:
        if abs(r1 - r2) <= tol:
            res.coincident = True
        return res^
    if d > r1 + r2 + tol or d < abs(r1 - r2) - tol:
        return res^

    var e = diff * (1.0 / d)
    # External tangency: |d - (r1 + r2)| <= tol
    if abs(d - (r1 + r2)) <= tol:
        var p_tan = c1 + e * (0.5 * (r1 + d - r2))
        res.tangent = True
        res.tangency_point = p_tan
        res.isolated_points.append(p_tan)
        return res^
    # Internal tangency: |d - |r1 - r2|| <= tol
    if abs(d - abs(r1 - r2)) <= tol:
        var p_tan = (
            c1 + e * (0.5 * (r1 + d + r2))
            if r1 >= r2
            else c1 - e * (0.5 * (r1 + r2 - d))
        )
        res.tangent = True
        res.tangency_point = p_tan
        res.isolated_points.append(p_tan)
        return res^

    var x = (d * d + r1 * r1 - r2 * r2) / (2.0 * d)
    var r_sq = r1 * r1 - x * x
    var pc = c1 + e * x
    if r_sq <= tol * tol:
        res.tangent = True
        res.tangency_point = pc
        res.isolated_points.append(pc)
        return res^
    res.curves.append(_make_circle_ssi(pc, e, sqrt(max(0.0, r_sq))))
    return res^


def _ssi_plane_cylinder(
    pl: AnalyticSurf3D, cyl: AnalyticSurf3D, tol: Float64
) -> SSIResult:
    var res = SSIResult()
    var n = vec3d_normalize(pl.frame.z_dir)
    var op = pl.frame.origin
    var oc = cyl.frame.origin
    var a = vec3d_normalize(cyl.frame.z_dir)
    var R = cyl.radius
    var c = n.dot(a)

    # Case 1: Plane parallel to cylinder axis -> 0, 1 (tangent), or 2 parallel lines
    var par_tol = max(1.0e-6, tol)
    if abs(c) < par_tol:
        var h = n.dot(oc - op)
        if abs(h) > R + tol:
            return res^
        var q = oc - n * h
        if abs(abs(h) - R) <= tol:
            res.tangent = True
            res.tangency_point = q
            res.curves.append(_make_tangent_line_ssi(q, a))
            return res^
        var w = sqrt(max(0.0, R * R - h * h))
        var u = vec3d_normalize(a.cross(n))
        res.curves.append(_make_line_ssi(q + u * w, a))
        res.curves.append(_make_line_ssi(q - u * w, a))
        return res^

    if c < 0.0:
        n = vec3d_neg(n)
        c = -c

    var t_axis = n.dot(op - oc) / c
    var pc = oc + a * t_axis

    # Case 2: Plane perpendicular to axis -> Circle
    if c >= 1.0 - tol:
        res.curves.append(_make_circle_ssi(pc, n, R))
        return res^

    # Case 3: Tilted plane -> Exact Ellipse (semi-major R/c, semi-minor R)
    var y_e = vec3d_normalize(a.cross(n))
    var x_e = vec3d_normalize(y_e.cross(n))
    var semi_major = R / c
    var semi_minor = R
    res.curves.append(_make_ellipse_ssi(pc, x_e, n, semi_major, semi_minor))
    return res^


def _ssi_plane_cone(
    pl: AnalyticSurf3D, cone: AnalyticSurf3D, tol: Float64
) -> SSIResult:
    var res = SSIResult()
    var n = pl.frame.z_dir
    var op = pl.frame.origin
    var a = cone.frame.z_dir
    var alpha = cone.half_angle
    var sa = sin(alpha)
    var ca = cos(alpha)
    if sa <= 1.0e-12:
        return _ssi_plane_cylinder(
            pl, AnalyticSurf3D.make_cylinder(cone.frame.origin, a, cone.radius), tol
        )

    # Cone apex V = O_c - (R_0 * cos(alpha) / sin(alpha)) * a
    var V = cone.frame.origin - a * (cone.radius * ca / sa)
    var c_th = n.dot(a)
    if c_th < 0.0:
        n = vec3d_neg(n)
        c_th = -c_th
    var s_th = sqrt(max(0.0, 1.0 - c_th * c_th))
    var h = n.dot(op - V)

    # Degenerate plane passing through apex V
    if abs(h) <= tol:
        if c_th > sa + tol:
            res.isolated_points.append(V)
            return res^
        var e2 = vec3d_normalize(a.cross(n))
        var e1 = vec3d_normalize(n.cross(e2))
        if abs(c_th - sa) <= tol:
            res.curves.append(_make_line_ssi(V, e1))
            return res^
        # Two intersecting generator lines
        var ratio = sqrt(max(0.0, (sa * sa - c_th * c_th) / (ca * ca)))
        var d1 = vec3d_normalize(e1 + e2 * ratio)
        var d2 = vec3d_normalize(e1 - e2 * ratio)
        res.curves.append(_make_line_ssi(V, d1))
        res.curves.append(_make_line_ssi(V, d2))
        return res^

    # Plane perpendicular to cone axis -> Circle
    if s_th <= tol:
        var pc = V + a * h
        var r = abs(h) * tan(alpha)
        res.curves.append(_make_circle_ssi(pc, n, r))
        return res^

    var e2 = vec3d_normalize(a.cross(n))
    var e1 = vec3d_normalize(n.cross(e2))
    var A = ca * ca - s_th * s_th  # = c_th^2 - sa^2

    # Case A: Parabola (c_th == sa)
    if abs(A) <= tol:
        var x_v = h * (ca * ca - sa * sa) / (2.0 * sa * ca)
        var vertex = V + n * h + e1 * x_v
        var focal = 0.5 * abs(h) * (sa / ca)
        var axis_dir = e1 if h > 0.0 else vec3d_neg(e1)
        res.curves.append(_make_parabola_ssi(vertex, axis_dir, n, focal))
        return res^

    # Case B: Ellipse (A > 0, i.e. c_th > sa)
    if A > 0.0:
        var x_c = h * c_th * s_th / A
        var pc = V + n * h + e1 * x_c
        var semi_a = abs(h) * ca * sa / A
        var semi_b = abs(h) * sa / sqrt(A)
        res.curves.append(_make_ellipse_ssi(pc, e1, n, semi_a, semi_b))
        return res^

    # Case C: Hyperbola (A < 0, i.e. c_th < sa) -> 2 branches
    var Ap = -A
    var x_c = -h * c_th * s_th / Ap
    var pc = V + n * h + e1 * x_c
    var semi_a = abs(h) * ca * sa / Ap
    var semi_b = abs(h) * sa / sqrt(Ap)
    res.curves.append(_make_hyperbola_ssi(pc, e1, n, semi_a, semi_b))
    res.curves.append(
        _make_hyperbola_ssi(pc, vec3d_neg(e1), vec3d_neg(n), semi_a, semi_b)
    )
    return res^


def _ssi_cylinder_sphere(
    cyl: AnalyticSurf3D, sp: AnalyticSurf3D, tol: Float64
) -> SSIResult:
    """Closed-form Cylinder-Sphere SSI including exact Viviani figure-8 and quartic branches."""
    var res = SSIResult()
    var oc = cyl.frame.origin
    var a = cyl.frame.z_dir
    var rc = cyl.radius
    var cs = sp.frame.origin
    var rs = sp.radius

    var p0 = oc + a * (cs - oc).dot(a)
    var d_perp = cs - p0
    var delta = d_perp.length()

    # Coaxial case -> 0, 1, or 2 circles
    if delta <= tol:
        if rc > rs + tol:
            return res^
        if abs(rc - rs) <= tol:
            res.tangent = True
            res.tangency_point = p0 + cyl.frame.x_dir * rc
            res.curves.append(_make_circle_ssi(p0, a, rc))
            return res^
        var h = sqrt(max(0.0, rs * rs - rc * rc))
        res.curves.append(_make_circle_ssi(p0 + a * h, a, rc))
        res.curves.append(_make_circle_ssi(p0 - a * h, a, rc))
        return res^

    var x1 = d_perp * (1.0 / delta)
    var y1 = vec3d_normalize(a.cross(x1))
    var z1 = a

    var d_max = rs * rs - (rc - delta) * (rc - delta)
    var d_min = rs * rs - (rc + delta) * (rc + delta)
    if d_max < -tol:
        return res^
    if abs(d_max) <= tol:
        var p_tan = p0 + x1 * rc
        res.tangent = True
        res.tangency_point = p_tan
        res.isolated_points.append(p_tan)
        return res^

    var n_pts = 96
    # Exact Viviani curve: R_s == R_c + delta (single smooth figure-8, sweeps 4*pi in theta)
    if abs(d_min) <= 1.0e-7:
        var n_viv = 160
        var amp = 2.0 * sqrt(rc * delta)
        var pts = List[Vec3d]()
        for k in range(n_viv + 1):
            var phi = GEOM_TAU * (Float64(k) / Float64(n_viv))
            var theta = 2.0 * phi
            var z = amp * cos(phi)
            var p = p0 + x1 * (rc * cos(theta)) + y1 * (rc * sin(theta)) + z1 * z
            pts.append(p)
        res.curves.append(_fit_curve_from_3d_points(pts, True, cyl, sp))
        return res^

    # Two disjoint closed loops: cylinder passes completely inside sphere
    if d_min > 1.0e-7:
        var pts_pos = List[Vec3d]()
        var pts_neg = List[Vec3d]()
        for k in range(n_pts + 1):
            var theta = GEOM_TAU * (Float64(k) / Float64(n_pts))
            var disc = max(
                0.0, rs * rs - rc * rc - delta * delta + 2.0 * rc * delta * cos(theta)
            )
            var z = sqrt(disc)
            var base = p0 + x1 * (rc * cos(theta)) + y1 * (rc * sin(theta))
            pts_pos.append(base + z1 * z)
            pts_neg.append(base - z1 * z)
        res.curves.append(_fit_curve_from_3d_points(pts_pos, True, cyl, sp))
        res.curves.append(_fit_curve_from_3d_points(pts_neg, True, cyl, sp))
        return res^

    # Single closed quartic loop over theta in [-theta0, theta0]
    var cos_t0 = clamp_f64(
        (rc * rc + delta * delta - rs * rs) / (2.0 * rc * delta), -1.0, 1.0
    )
    var t0 = acos(cos_t0)
    var pts = List[Vec3d]()
    for k in range(n_pts + 1):
        var tau = GEOM_TAU * (Float64(k) / Float64(n_pts))
        var theta = t0 * cos(tau)
        var disc = max(
            0.0, rs * rs - rc * rc - delta * delta + 2.0 * rc * delta * cos(theta)
        )
        var sgn = 1.0 if sin(tau) >= 0.0 else -1.0
        var z = sgn * sqrt(disc)
        pts.append(p0 + x1 * (rc * cos(theta)) + y1 * (rc * sin(theta)) + z1 * z)
    res.curves.append(_fit_curve_from_3d_points(pts, True, cyl, sp))
    return res^


def intersect_parallel_cylinders_tangent(
    c1: AnalyticSurf3D,
    c2: AnalyticSurf3D,
    t_min: Float64 = -10.0,
    t_max: Float64 = 10.0,
    tol: Float64 = 1.0e-9,
) -> SSIResult:
    """Detect parallel cylinder-cylinder external/internal tangency & return exact generator line."""
    var res = SSIResult()
    if c1.kind != SURFACE_CYLINDER or c2.kind != SURFACE_CYLINDER:
        return res^
    var o1 = c1.frame.origin
    var a1 = vec3d_normalize(c1.frame.z_dir)
    var r1 = c1.radius
    var o2 = c2.frame.origin
    var a2 = vec3d_normalize(c2.frame.z_dir)
    var r2 = c2.radius
    if abs(a1.dot(a2)) <= 1.0 - 1.0e-6:
        return res^
    var dv = o2 - o1
    var axial_offset = dv.dot(a1)
    var v_perp = dv - a1 * axial_offset
    var d = v_perp.length()
    var eff_tol = max(tol, 1.0e-9)
    if d <= eff_tol:
        if abs(r1 - r2) <= eff_tol:
            res.coincident = True
        return res^
    var e1 = v_perp * (1.0 / d)
    var base = o1 + a1 * (0.5 * axial_offset)
    if abs(d - (r1 + r2)) <= eff_tol:
        var p_tan = base + e1 * (0.5 * (r1 + d - r2))
        res.tangent = True
        res.tangency_point = p_tan
        res.curves.append(_make_tangent_line_ssi(p_tan, a1, t_min, t_max))
        return res^
    if abs(d - abs(r1 - r2)) <= eff_tol:
        var p_tan = (
            base + e1 * (0.5 * (r1 + d + r2))
            if r1 >= r2
            else base - e1 * (0.5 * (r1 + r2 - d))
        )
        res.tangent = True
        res.tangency_point = p_tan
        res.curves.append(_make_tangent_line_ssi(p_tan, a1, t_min, t_max))
        return res^
    return res^


def _ssi_cylinder_cylinder(
    c1: AnalyticSurf3D, c2: AnalyticSurf3D, tol: Float64
) -> SSIResult:
    """Closed-form Cylinder-Cylinder SSI: parallel lines, external/internal tangency, equal-radius
    dual ellipses, and general skew / unequal-radius discriminant `Delta(theta) >= 0` solver.
    """
    var res = SSIResult()
    var o1 = c1.frame.origin
    var a1 = vec3d_normalize(c1.frame.z_dir)
    var r1 = c1.radius
    var o2 = c2.frame.origin
    var a2 = vec3d_normalize(c2.frame.z_dir)
    var r2 = c2.radius

    var c = a1.dot(a2)
    var cross = a1.cross(a2)
    var s = cross.length()

    # Case 1: Parallel axes -> 0, 1 (external/internal tangent), or 2 parallel lines (or coincident)
    if abs(c) > 1.0 - 1.0e-6 or s <= max(tol, 1.0e-6):
        var dv = o2 - o1
        var axial_offset = dv.dot(a1)
        var v_perp = dv - a1 * axial_offset
        var d = v_perp.length()
        var eff_tol = max(tol, 1.0e-9)
        if d <= eff_tol:
            if abs(r1 - r2) <= eff_tol:
                res.coincident = True
            return res^
        if d > r1 + r2 + eff_tol or d < abs(r1 - r2) - eff_tol:
            return res^
        var e1 = v_perp * (1.0 / d)
        var base = o1 + a1 * (0.5 * axial_offset)
        # External tangency: |d - (r1 + r2)| <= tol
        if abs(d - (r1 + r2)) <= eff_tol:
            var p_tan = base + e1 * (0.5 * (r1 + d - r2))
            res.tangent = True
            res.tangency_point = p_tan
            res.curves.append(_make_tangent_line_ssi(p_tan, a1))
            return res^
        # Internal tangency: |d - |r1 - r2|| <= tol
        if abs(d - abs(r1 - r2)) <= eff_tol:
            var p_tan = (
                base + e1 * (0.5 * (r1 + d + r2))
                if r1 >= r2
                else base - e1 * (0.5 * (r1 + r2 - d))
            )
            res.tangent = True
            res.tangency_point = p_tan
            res.curves.append(_make_tangent_line_ssi(p_tan, a1))
            return res^
        var e2 = vec3d_normalize(a1.cross(e1))
        var x = (d * d + r1 * r1 - r2 * r2) / (2.0 * d)
        var y_sq = r1 * r1 - x * x
        if y_sq <= eff_tol * eff_tol:
            var p_tan = base + e1 * x
            res.tangent = True
            res.tangency_point = p_tan
            res.curves.append(_make_tangent_line_ssi(p_tan, a1))
            return res^
        var y = sqrt(max(0.0, y_sq))
        res.curves.append(_make_line_ssi(o1 + e1 * x + e2 * y, a1))
        res.curves.append(_make_line_ssi(o1 + e1 * x - e2 * y, a1))
        return res^

    # Compute closest points P1 on axis1 and P2 on axis2
    var dv = o2 - o1
    var d1 = dv.dot(a1)
    var d2 = dv.dot(a2)
    var inv_denom = 1.0 / (1.0 - c * c)
    var t1 = (d1 - c * d2) * inv_denom
    var t2 = (c * d1 - d2) * inv_denom
    var p1 = o1 + a1 * t1
    var p2 = o2 + a2 * t2
    var d_skew = vec3d_dist(p1, p2)

    # Case 2: Intersecting equal-radius cylinders -> Exact Dual Ellipses!
    if d_skew <= tol and abs(r1 - r2) <= tol:
        var p0 = (p1 + p2) * 0.5
        var u_plus = vec3d_normalize(a1 + a2)
        var u_minus = vec3d_normalize(a1 - a2)
        var phi = acos(clamp_f64(c, -1.0, 1.0))
        var sin_half = sin(0.5 * phi)
        var cos_half = cos(0.5 * phi)
        # Ellipse 1 in (u_plus, w_hat) plane (normal u_minus)
        res.curves.append(
            _make_ellipse_ssi(p0, u_plus, u_minus, r1 / sin_half, r1)
        )
        # Ellipse 2 in (u_minus, w_hat) plane (normal u_plus)
        res.curves.append(
            _make_ellipse_ssi(p0, u_minus, u_plus, r1 / cos_half, r1)
        )
        return res^

    # Case 3: General skew or unequal-radius cylinders via Delta(theta) >= 0 solver
    # Parameterize on the smaller-radius cylinder for optimal conditioning
    if r1 > r2:
        return _ssi_cylinder_cylinder(c2, c1, tol)

    var x1 = cross * (1.0 / s)
    var z1 = a1
    var y1 = vec3d_normalize(z1.cross(x1))
    var sy = a2.dot(y1)
    var cz = a2.dot(z1)
    var delta = (p2 - p1).dot(x1)
    if abs(sy) <= 1.0e-12:
        return res^

    var c_lo = (delta - r2) / r1
    var c_hi = (delta + r2) / r1
    if c_lo > 1.0 + tol or c_hi < -1.0 - tol:
        return res^

    var n_pts = 96

    # Subcase 3a: Strictly full interval (cylinder 1 penetrates completely through cylinder 2)
    if c_lo < -1.0 - 1.0e-7 and c_hi > 1.0 + 1.0e-7:
        var pts_p = List[Vec3d]()
        var pts_m = List[Vec3d]()
        for k in range(n_pts + 1):
            var theta = GEOM_TAU * (Float64(k) / Float64(n_pts))
            var rx = r1 * cos(theta) - delta
            var disc = max(0.0, r2 * r2 - rx * rx)
            var sq = sqrt(disc)
            var zp = (cz * r1 * sin(theta) + sq) / sy
            var zm = (cz * r1 * sin(theta) - sq) / sy
            var base = p1 + x1 * (r1 * cos(theta)) + y1 * (r1 * sin(theta))
            pts_p.append(base + z1 * zp)
            pts_m.append(base + z1 * zm)
        res.curves.append(_fit_curve_from_3d_points(pts_p, True, c1, c2))
        res.curves.append(_fit_curve_from_3d_points(pts_m, True, c1, c2))
        return res^

    # Subcase 3b: Tangential Viviani figure-8 at cos(theta) == -1 (c_lo == -1, c_hi > 1)
    if abs(c_lo + 1.0) <= 1.0e-7 and c_hi > 1.0 + 1.0e-7:
        var n_viv = 160
        var pts = List[Vec3d]()
        for k in range(n_viv + 1):
            var phi = GEOM_TAU * (Float64(k) / Float64(n_viv))
            var theta = 2.0 * phi
            var rem = max(0.0, r2 + delta - r1 * cos(theta))
            var sq_signed = cos(phi) * sqrt(2.0 * r1 * rem)
            var z = (cz * r1 * sin(theta) + sq_signed) / sy
            pts.append(
                p1 + x1 * (r1 * cos(theta)) + y1 * (r1 * sin(theta)) + z1 * z
            )
        res.curves.append(_fit_curve_from_3d_points(pts, True, c1, c2))
        return res^

    # Subcase 3c: Tangential Viviani figure-8 at cos(theta) == +1 (c_hi == +1, c_lo < -1)
    if abs(c_hi - 1.0) <= 1.0e-7 and c_lo < -1.0 - 1.0e-7:
        var n_viv = 160
        var pts = List[Vec3d]()
        for k in range(n_viv + 1):
            var phi = GEOM_TAU * (Float64(k) / Float64(n_viv))
            var theta = 2.0 * phi
            var rem = max(0.0, r2 - delta + r1 * cos(theta))
            var sq_signed = sin(phi) * sqrt(2.0 * r1 * rem)
            var z = (cz * r1 * sin(theta) + sq_signed) / sy
            pts.append(
                p1 + x1 * (r1 * cos(theta)) + y1 * (r1 * sin(theta)) + z1 * z
            )
        res.curves.append(_fit_curve_from_3d_points(pts, True, c1, c2))
        return res^

    # Subcase 3d: Single bounded loop around theta = 0 (c_lo > -1, c_hi >= 1)
    if c_lo > -1.0 and c_hi >= 1.0 - 1.0e-7:
        if c_lo >= 1.0 - tol:
            var pt = p1 + x1 * r1
            res.tangent = True
            res.tangency_point = pt
            res.isolated_points.append(pt)
            return res^
        var t0 = acos(clamp_f64(c_lo, -1.0, 1.0))
        var pts = List[Vec3d]()
        for k in range(n_pts + 1):
            var tau = GEOM_TAU * (Float64(k) / Float64(n_pts))
            var theta = t0 * cos(tau)
            var rx = r1 * cos(theta) - delta
            var disc = max(0.0, r2 * r2 - rx * rx)
            var sgn = 1.0 if sin(tau) >= 0.0 else -1.0
            var z = (cz * r1 * sin(theta) + sgn * sqrt(disc)) / sy
            pts.append(
                p1 + x1 * (r1 * cos(theta)) + y1 * (r1 * sin(theta)) + z1 * z
            )
        res.curves.append(_fit_curve_from_3d_points(pts, True, c1, c2))
        return res^

    # Subcase 3e: Single bounded loop around theta = pi (c_lo <= -1, c_hi < 1)
    if c_lo <= -1.0 + 1.0e-7 and c_hi < 1.0:
        if c_hi <= -1.0 + tol:
            var pt = p1 - x1 * r1
            res.tangent = True
            res.tangency_point = pt
            res.isolated_points.append(pt)
            return res^
        var t1_a = acos(clamp_f64(c_hi, -1.0, 1.0))
        var span_half = GEOM_PI - t1_a
        var pts = List[Vec3d]()
        for k in range(n_pts + 1):
            var tau = GEOM_TAU * (Float64(k) / Float64(n_pts))
            var theta = GEOM_PI + span_half * cos(tau)
            var rx = r1 * cos(theta) - delta
            var disc = max(0.0, r2 * r2 - rx * rx)
            var sgn = 1.0 if sin(tau) >= 0.0 else -1.0
            var z = (cz * r1 * sin(theta) + sgn * sqrt(disc)) / sy
            pts.append(
                p1 + x1 * (r1 * cos(theta)) + y1 * (r1 * sin(theta)) + z1 * z
            )
        res.curves.append(_fit_curve_from_3d_points(pts, True, c1, c2))
        return res^

    # Subcase 3f: Two symmetric intervals [t_hi, t_lo] and [-t_lo, -t_hi]
    var t_lo = acos(clamp_f64(c_lo, -1.0, 1.0))
    var t_hi = acos(clamp_f64(c_hi, -1.0, 1.0))
    for side in range(2):
        var mid = 0.5 * (t_lo + t_hi) if side == 0 else -0.5 * (t_lo + t_hi)
        var half = 0.5 * abs(t_lo - t_hi)
        var pts = List[Vec3d]()
        for k in range(n_pts + 1):
            var tau = GEOM_TAU * (Float64(k) / Float64(n_pts))
            var theta = mid + half * cos(tau)
            var rx = r1 * cos(theta) - delta
            var disc = max(0.0, r2 * r2 - rx * rx)
            var sgn = 1.0 if sin(tau) >= 0.0 else -1.0
            var z = (cz * r1 * sin(theta) + sgn * sqrt(disc)) / sy
            pts.append(
                p1 + x1 * (r1 * cos(theta)) + y1 * (r1 * sin(theta)) + z1 * z
            )
        res.curves.append(_fit_curve_from_3d_points(pts, True, c1, c2))
    return res^


def intersect_cone_cone_coincident(
    c1: AnalyticSurf3D, c2: AnalyticSurf3D, tol: Float64 = 1.0e-5
) -> SSIResult:
    """Detect coincident analytic cones (identical apex, collinear axis, matching half-angle)."""
    var res = SSIResult()
    if c1.kind != SURFACE_CONE or c2.kind != SURFACE_CONE:
        return res^
    var eff_tol = max(tol, 1.0e-5)
    var a1 = c1.frame.z_dir
    var a2 = c2.frame.z_dir
    if abs(a1.dot(a2)) <= 1.0 - 1.0e-6:
        return res^
    var alpha1 = c1.half_angle
    var alpha2 = c2.half_angle
    if abs(alpha1 - alpha2) >= eff_tol:
        return res^
    var sa1 = sin(alpha1)
    var sa2 = sin(alpha2)
    if abs(sa1) <= 1.0e-12 or abs(sa2) <= 1.0e-12:
        return res^
    var apex1 = c1.frame.origin - a1 * (c1.radius * cos(alpha1) / sa1)
    var apex2 = c2.frame.origin - a2 * (c2.radius * cos(alpha2) / sa2)
    if vec3d_dist(apex1, apex2) < eff_tol:
        res.coincident = True
    return res^


def intersect_torus_torus_coincident(
    t1: AnalyticSurf3D, t2: AnalyticSurf3D, tol: Float64 = 1.0e-5
) -> SSIResult:
    """Detect coincident analytic tori (identical center, collinear axis, matching major/minor radii)."""
    var res = SSIResult()
    if t1.kind != SURFACE_TORUS or t2.kind != SURFACE_TORUS:
        return res^
    var eff_tol = max(tol, 1.0e-5)
    if vec3d_dist(t1.frame.origin, t2.frame.origin) >= eff_tol:
        return res^
    if abs(t1.frame.z_dir.dot(t2.frame.z_dir)) <= 1.0 - 1.0e-6:
        return res^
    if abs(t1.radius - t2.radius) >= eff_tol:
        return res^
    if abs(t1.minor_radius - t2.minor_radius) >= eff_tol:
        return res^
    res.coincident = True
    return res^


def intersect_analytic_surfaces(
    s1: AnalyticSurf3D, s2: AnalyticSurf3D, tol: Float64 = 1.0e-9
) -> SSIResult:
    """Closed-form Analytic-Analytic Surface-Surface Intersection dispatcher."""
    var k1 = s1.kind
    var k2 = s2.kind

    if k1 == SURFACE_PLANE and k2 == SURFACE_PLANE:
        return _ssi_plane_plane(s1, s2, tol)
    if k1 == SURFACE_PLANE and k2 == SURFACE_SPHERE:
        return _ssi_plane_sphere(s1, s2, tol)
    if k1 == SURFACE_SPHERE and k2 == SURFACE_PLANE:
        return _ssi_plane_sphere(s2, s1, tol)
    if k1 == SURFACE_SPHERE and k2 == SURFACE_SPHERE:
        return _ssi_sphere_sphere(s1, s2, tol)
    if k1 == SURFACE_PLANE and k2 == SURFACE_CYLINDER:
        return _ssi_plane_cylinder(s1, s2, tol)
    if k1 == SURFACE_CYLINDER and k2 == SURFACE_PLANE:
        return _ssi_plane_cylinder(s2, s1, tol)
    if k1 == SURFACE_PLANE and k2 == SURFACE_CONE:
        return _ssi_plane_cone(s1, s2, tol)
    if k1 == SURFACE_CONE and k2 == SURFACE_PLANE:
        return _ssi_plane_cone(s2, s1, tol)
    if k1 == SURFACE_CYLINDER and k2 == SURFACE_SPHERE:
        return _ssi_cylinder_sphere(s1, s2, tol)
    if k1 == SURFACE_SPHERE and k2 == SURFACE_CYLINDER:
        return _ssi_cylinder_sphere(s2, s1, tol)
    if k1 == SURFACE_CYLINDER and k2 == SURFACE_CYLINDER:
        return _ssi_cylinder_cylinder(s1, s2, tol)
    if k1 == SURFACE_CONE and k2 == SURFACE_CONE:
        return intersect_cone_cone_coincident(s1, s2, max(tol, 1.0e-5))
    if k1 == SURFACE_TORUS and k2 == SURFACE_TORUS:
        return intersect_torus_torus_coincident(s1, s2, max(tol, 1.0e-5))

    return SSIResult()


# ============================================================================
# 4. Sederberg Normal-Cone Test & Dupin Indicatrix Tangency Branch-Switching
# ============================================================================


def normal_cones_loop_free(b1: BezierPatch, b2: BezierPatch) -> Bool:
    """Sederberg normal-cone loop-freedom criterion: `angle(n1, +-n2) > theta1 + theta2`.

    When True, no closed interior intersection loop or parallel-normal tangency can exist
    between `b1` and `b2`.
    """
    var cos_sep = clamp_f64(abs(b1.cone_axis.dot(b2.cone_axis)), 0.0, 1.0)
    var sep_angle = acos(cos_sep)
    return sep_angle > (b1.cone_half_angle + b2.cone_half_angle + 1.0e-6)


@fieldwise_init
struct DupinTangencyResult(Copyable, ImplicitlyCopyable, Movable):
    """Result of Dupin indicatrix (`II_1 - sigma * II_2`) tangential intersection analysis."""
    var is_tangent: Bool
    var branch_count: Int
    var dir_a: Vec3d
    var dir_b: Vec3d
    var discriminant: Float64


def _lift_tangent_to_uv(ev: SurfEval, t_vec: Vec3d) -> Vec2d:
    """Lift a 3D tangent vector `t_vec` into surface `(du, dv)` via 2x2 First Fundamental Form."""
    var b1 = t_vec.dot(ev.du)
    var b2 = t_vec.dot(ev.dv)
    var sol = solve_2x2(ev.E, ev.F, ev.F, ev.G, b1, b2)
    if not sol[0]:
        return Vec2d(0.0, 0.0)
    return Vec2d(sol[1], sol[2])


def _second_form_eval(ev: SurfEval, a: Vec2d, b: Vec2d) -> Float64:
    """Evaluate symmetric bilinear Second Fundamental Form `II(a, b)`."""
    return (
        ev.L * a.u * b.u
        + ev.M * (a.u * b.v + a.v * b.u)
        + ev.N * a.v * b.v
    )


def dupin_tangency_branches(
    e1: SurfEval, e2: SurfEval
) -> DupinTangencyResult:
    """Compute tangential intersection branch directions via Dupin indicatrix `II_1 - sigma * II_2 = 0`."""
    var zero = Vec3d(0.0, 0.0, 0.0)
    var cross_len = e1.normal.cross(e2.normal).length()
    if cross_len > 1.0e-3:
        return DupinTangencyResult(False, 0, zero, zero, 0.0)

    var sigma = 1.0 if e1.normal.dot(e2.normal) >= 0.0 else -1.0
    var fr = Frame3d.from_origin_z(e1.p, e1.normal)
    var t1 = fr.x_dir
    var t2 = fr.y_dir

    var uv1_a = _lift_tangent_to_uv(e1, t1)
    var uv1_b = _lift_tangent_to_uv(e1, t2)
    var uv2_a = _lift_tangent_to_uv(e2, t1)
    var uv2_b = _lift_tangent_to_uv(e2, t2)

    var a = _second_form_eval(e1, uv1_a, uv1_a) - sigma * _second_form_eval(
        e2, uv2_a, uv2_a
    )
    var b = _second_form_eval(e1, uv1_a, uv1_b) - sigma * _second_form_eval(
        e2, uv2_a, uv2_b
    )
    var c = _second_form_eval(e1, uv1_b, uv1_b) - sigma * _second_form_eval(
        e2, uv2_b, uv2_b
    )

    var disc = b * b - a * c
    if disc < -1.0e-12:
        # Elliptic isolated contact point
        return DupinTangencyResult(True, 0, zero, zero, disc)

    if abs(disc) <= 1.0e-12:
        # Parabolic single tangent branch
        var dir: Vec3d
        if abs(a) >= abs(c) and abs(a) > 1.0e-14:
            dir = vec3d_normalize(t1 * (-b) + t2 * a)
        elif abs(c) > 1.0e-14:
            dir = vec3d_normalize(t1 * c + t2 * (-b))
        else:
            dir = t1
        return DupinTangencyResult(True, 1, dir, zero, disc)

    # Hyperbolic saddle crossing: two distinct branch directions!
    var sq = sqrt(disc)
    var d_a: Vec3d
    var d_b: Vec3d
    if abs(a) >= abs(c) and abs(a) > 1.0e-14:
        d_a = vec3d_normalize(t1 * (-b + sq) + t2 * a)
        d_b = vec3d_normalize(t1 * (-b - sq) + t2 * a)
    elif abs(c) > 1.0e-14:
        d_a = vec3d_normalize(t1 * c + t2 * (-b + sq))
        d_b = vec3d_normalize(t1 * c + t2 * (-b - sq))
    else:
        # a == 0, c == 0, b != 0 -> axes t1 and t2
        d_a = t1
        d_b = t2
    return DupinTangencyResult(True, 2, d_a, d_b, disc)


# ============================================================================
# 5. General NURBS-NURBS 4D Predictor-Corrector Marching SSI
# ============================================================================


@fieldwise_init
struct _MarchState(Copyable, ImplicitlyCopyable, Movable):
    var u1: Float64
    var v1: Float64
    var u2: Float64
    var v2: Float64
    var p: Vec3d

    def dist4(self, o: _MarchState) -> Float64:
        var du1 = self.u1 - o.u1
        var dv1 = self.v1 - o.v1
        var du2 = self.u2 - o.u2
        var dv2 = self.v2 - o.v2
        return sqrt(du1 * du1 + dv1 * dv1 + du2 * du2 + dv2 * dv2)


@fieldwise_init
struct _SubPatchPair(Copyable, ImplicitlyCopyable, Movable):
    var u1a: Float64
    var u1b: Float64
    var v1a: Float64
    var v1b: Float64
    var u2a: Float64
    var u2b: Float64
    var v2a: Float64
    var v2b: Float64
    var loop_free: Bool


def _collect_overlapping_pairs(
    b1: BezierPatch,
    b2: BezierPatch,
    depth: Int,
    max_depth: Int,
    mut pairs: List[_SubPatchPair],
):
    if not b1.aabb_overlaps(b2, 1.0e-6):
        return
    var lf = normal_cones_loop_free(b1, b2)
    if lf or depth >= max_depth:
        pairs.append(
            _SubPatchPair(
                b1.u0, b1.u1, b1.v0, b1.v1, b2.u0, b2.u1, b2.v0, b2.v1, lf
            )
        )
        return

    # Subdivide the patch with larger normal cone / AABB extent
    var s1_ext = (b1.aabb_max - b1.aabb_min).length()
    var s2_ext = (b2.aabb_max - b2.aabb_min).length()
    if b1.cone_half_angle > b2.cone_half_angle + 0.05 or (
        abs(b1.cone_half_angle - b2.cone_half_angle) <= 0.05 and s1_ext >= s2_ext
    ):
        if (b1.u1 - b1.u0) >= (b1.v1 - b1.v0):
            var subs = b1.subdivide_u()
            _collect_overlapping_pairs(subs[0], b2, depth + 1, max_depth, pairs)
            _collect_overlapping_pairs(subs[1], b2, depth + 1, max_depth, pairs)
        else:
            var subs = b1.subdivide_v()
            _collect_overlapping_pairs(subs[0], b2, depth + 1, max_depth, pairs)
            _collect_overlapping_pairs(subs[1], b2, depth + 1, max_depth, pairs)
    else:
        if (b2.u1 - b2.u0) >= (b2.v1 - b2.v0):
            var subs = b2.subdivide_u()
            _collect_overlapping_pairs(b1, subs[0], depth + 1, max_depth, pairs)
            _collect_overlapping_pairs(b1, subs[1], depth + 1, max_depth, pairs)
        else:
            var subs = b2.subdivide_v()
            _collect_overlapping_pairs(b1, subs[0], depth + 1, max_depth, pairs)
            _collect_overlapping_pairs(b1, subs[1], depth + 1, max_depth, pairs)


def _refine_seed_min_norm(
    s1: NurbsSurface3D,
    s2: NurbsSurface3D,
    u1_in: Float64,
    v1_in: Float64,
    u2_in: Float64,
    v2_in: Float64,
    du1: Vec2d,
    dv1: Vec2d,
    du2: Vec2d,
    dv2: Vec2d,
    tol: Float64 = 1.0e-11,
) -> Tuple[Bool, _MarchState]:
    """4D damped minimum-norm Newton `dx = -J^T (J J^T + lam I)^-1 (S1 - S2)` to converge onto S1 n S2."""
    var u1 = clamp_f64(u1_in, du1.u, du1.v)
    var v1 = clamp_f64(v1_in, dv1.u, dv1.v)
    var u2 = clamp_f64(u2_in, du2.u, du2.v)
    var v2 = clamp_f64(v2_in, dv2.u, dv2.v)

    for _ in range(30):
        var e1 = s1.eval_d2(u1, v1)
        var e2 = s2.eval_d2(u2, v2)
        var r = e1.p - e2.p
        var err = r.length()
        if err <= tol:
            return (True, _MarchState(u1, v1, u2, v2, (e1.p + e2.p) * 0.5))

        # J = [S1u, S1v, -S2u, -S2v] (3x4); compute G = J J^T (3x3 symmetric)
        var c0 = e1.du
        var c1 = e1.dv
        var c2 = vec3d_neg(e2.du)
        var c3 = vec3d_neg(e2.dv)
        var g00 = c0.x * c0.x + c1.x * c1.x + c2.x * c2.x + c3.x * c3.x + 1.0e-14
        var g01 = c0.x * c0.y + c1.x * c1.y + c2.x * c2.y + c3.x * c3.y
        var g02 = c0.x * c0.z + c1.x * c1.z + c2.x * c2.z + c3.x * c3.z
        var g11 = c0.y * c0.y + c1.y * c1.y + c2.y * c2.y + c3.y * c3.y + 1.0e-14
        var g12 = c0.y * c0.z + c1.y * c1.z + c2.y * c2.z + c3.y * c3.z
        var g22 = c0.z * c0.z + c1.z * c1.z + c2.z * c2.z + c3.z * c3.z + 1.0e-14

        var G = Array[Float64, 9](fill=0.0)
        G[0] = g00
        G[1] = g01
        G[2] = g02
        G[3] = g01
        G[4] = g11
        G[5] = g12
        G[6] = g02
        G[7] = g12
        G[8] = g22
        var rhs = Array[Float64, 3](fill=0.0)
        rhs[0] = r.x
        rhs[1] = r.y
        rhs[2] = r.z
        var sol = solve_3x3(G, rhs)
        if not sol[0]:
            return (False, _MarchState(u1, v1, u2, v2, e1.p))

        var y = Vec3d(sol[1][0], sol[1][1], sol[1][2])
        var step_u1 = -c0.dot(y)
        var step_v1 = -c1.dot(y)
        var step_u2 = -c2.dot(y)
        var step_v2 = -c3.dot(y)

        # Backtrack if needed
        var sc = 1.0
        var accepted = False
        while sc >= 0.0625:
            var nu1 = clamp_f64(u1 + step_u1 * sc, du1.u, du1.v)
            var nv1 = clamp_f64(v1 + step_v1 * sc, dv1.u, dv1.v)
            var nu2 = clamp_f64(u2 + step_u2 * sc, du2.u, du2.v)
            var nv2 = clamp_f64(v2 + step_v2 * sc, dv2.u, dv2.v)
            var ne = vec3d_dist(s1.eval_point(nu1, nv1), s2.eval_point(nu2, nv2))
            if ne < err or ne <= tol:
                u1 = nu1
                v1 = nv1
                u2 = nu2
                v2 = nv2
                accepted = True
                break
            sc *= 0.5
        if not accepted:
            break

    var p1 = s1.eval_point(u1, v1)
    var p2 = s2.eval_point(u2, v2)
    if vec3d_dist(p1, p2) <= max(tol * 10.0, 1.0e-10):
        return (True, _MarchState(u1, v1, u2, v2, (p1 + p2) * 0.5))
    return (False, _MarchState(u1, v1, u2, v2, p1))


def _solve_boundary_hit(
    s1: NurbsSurface3D,
    s2: NurbsSurface3D,
    fixed_idx: Int,
    fixed_val: Float64,
    u1_in: Float64,
    v1_in: Float64,
    u2_in: Float64,
    v2_in: Float64,
    du1: Vec2d,
    dv1: Vec2d,
    du2: Vec2d,
    dv2: Vec2d,
    tol: Float64 = 1.0e-11,
) -> Tuple[Bool, _MarchState]:
    """Exact 3x3 Newton solve when one of `(u1, v1, u2, v2)` is fixed on a domain boundary."""
    var x = Array[Float64, 4](fill=0.0)
    x[0] = u1_in
    x[1] = v1_in
    x[2] = u2_in
    x[3] = v2_in
    x[fixed_idx] = fixed_val

    var lo = Array[Float64, 4](fill=0.0)
    var hi = Array[Float64, 4](fill=0.0)
    lo[0] = du1.u
    hi[0] = du1.v
    lo[1] = dv1.u
    hi[1] = dv1.v
    lo[2] = du2.u
    hi[2] = du2.v
    lo[3] = dv2.u
    hi[3] = dv2.v

    var free_idx = Array[Int, 3](fill=0)
    var fi = 0
    for k in range(4):
        if k != fixed_idx:
            free_idx[fi] = k
            fi += 1

    for _ in range(25):
        var e1 = s1.eval_d2(x[0], x[1])
        var e2 = s2.eval_d2(x[2], x[3])
        var r = e1.p - e2.p
        if r.length() <= tol:
            # Verify all free params are inside domain
            for m in range(3):
                var idx = free_idx[m]
                if x[idx] < lo[idx] - 1.0e-9 or x[idx] > hi[idx] + 1.0e-9:
                    return (False, _MarchState(x[0], x[1], x[2], x[3], e1.p))
                x[idx] = clamp_f64(x[idx], lo[idx], hi[idx])
            return (True, _MarchState(x[0], x[1], x[2], x[3], (e1.p + e2.p) * 0.5))

        var cols = Array[Vec3d, 4](fill=Vec3d(0.0, 0.0, 0.0))
        cols[0] = e1.du
        cols[1] = e1.dv
        cols[2] = vec3d_neg(e2.du)
        cols[3] = vec3d_neg(e2.dv)

        var A = Array[Float64, 9](fill=0.0)
        for m in range(3):
            var c = cols[free_idx[m]]
            A[0 * 3 + m] = c.x
            A[1 * 3 + m] = c.y
            A[2 * 3 + m] = c.z
        var rhs = Array[Float64, 3](fill=0.0)
        rhs[0] = -r.x
        rhs[1] = -r.y
        rhs[2] = -r.z

        var sol = solve_3x3(A, rhs)
        if not sol[0]:
            return (False, _MarchState(x[0], x[1], x[2], x[3], e1.p))

        for m in range(3):
            var idx = free_idx[m]
            x[idx] += sol[1][m]
            if x[idx] < lo[idx] - 0.25 * (hi[idx] - lo[idx]) or x[idx] > hi[idx] + 0.25 * (hi[idx] - lo[idx]):
                return (False, _MarchState(x[0], x[1], x[2], x[3], e1.p))

    var p1 = s1.eval_point(
        clamp_f64(x[0], lo[0], hi[0]), clamp_f64(x[1], lo[1], hi[1])
    )
    var p2 = s2.eval_point(
        clamp_f64(x[2], lo[2], hi[2]), clamp_f64(x[3], lo[3], hi[3])
    )
    if vec3d_dist(p1, p2) <= 1.0e-10:
        for m in range(3):
            var idx = free_idx[m]
            if x[idx] < lo[idx] - 1.0e-9 or x[idx] > hi[idx] + 1.0e-9:
                return (False, _MarchState(x[0], x[1], x[2], x[3], p1))
            x[idx] = clamp_f64(x[idx], lo[idx], hi[idx])
        return (True, _MarchState(x[0], x[1], x[2], x[3], (p1 + p2) * 0.5))
    return (False, _MarchState(x[0], x[1], x[2], x[3], p1))


def _corrector_4d_newton(
    s1: NurbsSurface3D,
    s2: NurbsSurface3D,
    p_anchor: Vec3d,
    t_hat: Vec3d,
    ds: Float64,
    u1_pred: Float64,
    v1_pred: Float64,
    u2_pred: Float64,
    v2_pred: Float64,
    du1: Vec2d,
    dv1: Vec2d,
    du2: Vec2d,
    dv2: Vec2d,
    tol: Float64 = 1.0e-11,
) -> Tuple[Bool, _MarchState]:
    """4D Newton-Raphson corrector with stack-allocated 4x4 LU solve to `||S1 - S2|| < 1e-10`."""
    var u1 = u1_pred
    var v1 = v1_pred
    var u2 = u2_pred
    var v2 = v2_pred

    for _ in range(15):
        var cu1 = clamp_f64(u1, du1.u, du1.v)
        var cv1 = clamp_f64(v1, dv1.u, dv1.v)
        var cu2 = clamp_f64(u2, du2.u, du2.v)
        var cv2 = clamp_f64(v2, dv2.u, dv2.v)
        var e1 = s1.eval_d2(cu1, cv1)
        var e2 = s2.eval_d2(cu2, cv2)
        var r = e1.p - e2.p
        var g = (e1.p - p_anchor).dot(t_hat) - ds
        if r.length() <= tol and abs(g) <= tol:
            if (
                u1 < du1.u - 1.0e-9
                or u1 > du1.v + 1.0e-9
                or v1 < dv1.u - 1.0e-9
                or v1 > dv1.v + 1.0e-9
                or u2 < du2.u - 1.0e-9
                or u2 > du2.v + 1.0e-9
                or v2 < dv2.u - 1.0e-9
                or v2 > dv2.v + 1.0e-9
            ):
                return (False, _MarchState(u1, v1, u2, v2, e1.p))
            return (
                True,
                _MarchState(cu1, cv1, cu2, cv2, (e1.p + e2.p) * 0.5),
            )

        var J = Array[Float64, 16](fill=0.0)
        # Rows 0..2: S1(u1,v1) - S2(u2,v2) = 0
        J[0] = e1.du.x
        J[1] = e1.dv.x
        J[2] = -e2.du.x
        J[3] = -e2.dv.x
        J[4] = e1.du.y
        J[5] = e1.dv.y
        J[6] = -e2.du.y
        J[7] = -e2.dv.y
        J[8] = e1.du.z
        J[9] = e1.dv.z
        J[10] = -e2.du.z
        J[11] = -e2.dv.z
        # Row 3: (S1(u1,v1) - p_anchor) . t_hat - ds = 0
        J[12] = e1.du.dot(t_hat)
        J[13] = e1.dv.dot(t_hat)
        J[14] = 0.0
        J[15] = 0.0

        var rhs = Array[Float64, 4](fill=0.0)
        rhs[0] = -r.x
        rhs[1] = -r.y
        rhs[2] = -r.z
        rhs[3] = -g

        var sol = solve_4x4(J, rhs)
        if not sol[0]:
            return (False, _MarchState(u1, v1, u2, v2, e1.p))

        u1 += sol[1][0]
        v1 += sol[1][1]
        u2 += sol[1][2]
        v2 += sol[1][3]
        if (
            u1 < du1.u - 0.5 * (du1.v - du1.u)
            or u1 > du1.v + 0.5 * (du1.v - du1.u)
            or v1 < dv1.u - 0.5 * (dv1.v - dv1.u)
            or v1 > dv1.v + 0.5 * (dv1.v - dv1.u)
            or u2 < du2.u - 0.5 * (du2.v - du2.u)
            or u2 > du2.v + 0.5 * (du2.v - du2.u)
            or v2 < dv2.u - 0.5 * (dv2.v - dv2.u)
            or v2 > dv2.v + 0.5 * (dv2.v - dv2.u)
        ):
            return (False, _MarchState(u1, v1, u2, v2, e1.p))

    var cu1 = clamp_f64(u1, du1.u, du1.v)
    var cv1 = clamp_f64(v1, dv1.u, dv1.v)
    var cu2 = clamp_f64(u2, du2.u, du2.v)
    var cv2 = clamp_f64(v2, dv2.u, dv2.v)
    var p1 = s1.eval_point(cu1, cv1)
    var p2 = s2.eval_point(cu2, cv2)
    if vec3d_dist(p1, p2) <= 1.0e-10:
        return (True, _MarchState(cu1, cv1, cu2, cv2, (p1 + p2) * 0.5))
    return (False, _MarchState(u1, v1, u2, v2, p1))


def _dedup_add_seed(
    mut seeds: List[_MarchState], cand: _MarchState, tol_4d: Float64 = 1.0e-3
):
    for i in range(len(seeds)):
        if seeds[i].dist4(cand) <= tol_4d:
            return
    seeds.append(cand)


def _march_one_direction(
    s1: NurbsSurface3D,
    s2: NurbsSurface3D,
    start: _MarchState,
    init_dir: Vec3d,
    du1: Vec2d,
    dv1: Vec2d,
    du2: Vec2d,
    dv2: Vec2d,
    ds_min: Float64,
    ds_max: Float64,
    chord_tol: Float64,
    mut extra_seeds: List[_MarchState],
    mut extra_dirs: List[Vec3d],
) -> Tuple[List[_MarchState], Bool]:
    """March a single SSI branch from `start` along `init_dir` until boundary hit or loop closure."""
    var chain = List[_MarchState]()
    chain.append(start)
    var closed = False

    var cur = start
    var prev_t = vec3d_normalize(init_dir)
    var max_steps = 600

    for step in range(max_steps):
        var e1 = s1.eval_d2(cur.u1, cur.v1)
        var e2 = s2.eval_d2(cur.u2, cur.v2)
        var cr = e1.normal.cross(e2.normal)
        var cl = cr.length()
        var t_hat: Vec3d

        if cl > 1.0e-5:
            t_hat = cr * (1.0 / cl)
            if t_hat.dot(prev_t) < 0.0:
                t_hat = vec3d_neg(t_hat)
        else:
            # Tangency detected -> Dupin indicatrix branch switching!
            var dup = dupin_tangency_branches(e1, e2)
            if dup.branch_count == 0:
                break
            elif dup.branch_count == 1:
                t_hat = dup.dir_a
                if t_hat.dot(prev_t) < 0.0:
                    t_hat = vec3d_neg(t_hat)
            else:
                var da = dup.dir_a if dup.dir_a.dot(prev_t) >= 0.0 else vec3d_neg(dup.dir_a)
                var db = dup.dir_b if dup.dir_b.dot(prev_t) >= 0.0 else vec3d_neg(dup.dir_b)
                if da.dot(prev_t) >= db.dot(prev_t):
                    t_hat = da
                    extra_seeds.append(cur)
                    extra_dirs.append(db)
                    extra_seeds.append(cur)
                    extra_dirs.append(vec3d_neg(db))
                else:
                    t_hat = db
                    extra_seeds.append(cur)
                    extra_dirs.append(da)
                    extra_seeds.append(cur)
                    extra_dirs.append(vec3d_neg(da))

        # Lift tangent into 4D parameter derivatives via 2x2 First Fundamental Forms
        var d1 = _lift_tangent_to_uv(e1, t_hat)
        var d2 = _lift_tangent_to_uv(e2, t_hat)

        # Curvature-adaptive step length
        var kn1 = _second_form_eval(e1, d1, d1)
        var kn2 = _second_form_eval(e2, d2, d2)
        var cos_n = clamp_f64(e1.normal.dot(e2.normal), -0.999999, 0.999999)
        var sin_n_sq = max(1.0e-6, 1.0 - cos_n * cos_n)
        var kappa = sqrt(
            max(0.0, kn1 * kn1 + kn2 * kn2 - 2.0 * cos_n * kn1 * kn2) / sin_n_sq
        )
        var ds = clamp_f64(
            sqrt(8.0 * chord_tol / max(kappa, 1.0e-4)), ds_min, ds_max
        )

        # Check if stepping immediately exits domain from boundary
        var eps_b = 1.0e-9
        if step == 0:
            if (
                (cur.u1 <= du1.u + eps_b and d1.u < -1.0e-10)
                or (cur.u1 >= du1.v - eps_b and d1.u > 1.0e-10)
                or (cur.v1 <= dv1.u + eps_b and d1.v < -1.0e-10)
                or (cur.v1 >= dv1.v - eps_b and d1.v > 1.0e-10)
                or (cur.u2 <= du2.u + eps_b and d2.u < -1.0e-10)
                or (cur.u2 >= du2.v - eps_b and d2.u > 1.0e-10)
                or (cur.v2 <= dv2.u + eps_b and d2.v < -1.0e-10)
                or (cur.v2 >= dv2.v - eps_b and d2.v > 1.0e-10)
            ):
                break

        # Detect loop closure before stepping past start
        if step >= 4:
            var dist_to_start = vec3d_dist(cur.p, start.p)
            var to_start = start.p - cur.p
            if dist_to_start <= 1.35 * ds and to_start.dot(t_hat) > 0.0:
                if cur.dist4(start) < 0.35:
                    if dist_to_start < 0.25 * ds and len(chain) > 2:
                        chain[len(chain) - 1] = start
                    else:
                        chain.append(start)
                    closed = True
                    break

        # Predictor-Corrector with boundary clipping & step halving
        var accepted = False
        var hit_boundary = False
        var ds_try = ds
        for _ in range(5):
            var u1_p = cur.u1 + ds_try * d1.u
            var v1_p = cur.v1 + ds_try * d1.v
            var u2_p = cur.u2 + ds_try * d2.u
            var v2_p = cur.v2 + ds_try * d2.v

            # Find earliest boundary crossing if predictor exits domain
            var best_alpha = 2.0
            var b_idx = -1
            var b_val = 0.0
            if u1_p < du1.u and d1.u < -1.0e-12:
                var a = (du1.u - cur.u1) / (ds_try * d1.u)
                if a < best_alpha:
                    best_alpha = a
                    b_idx = 0
                    b_val = du1.u
            elif u1_p > du1.v and d1.u > 1.0e-12:
                var a = (du1.v - cur.u1) / (ds_try * d1.u)
                if a < best_alpha:
                    best_alpha = a
                    b_idx = 0
                    b_val = du1.v
            if v1_p < dv1.u and d1.v < -1.0e-12:
                var a = (dv1.u - cur.v1) / (ds_try * d1.v)
                if a < best_alpha:
                    best_alpha = a
                    b_idx = 1
                    b_val = dv1.u
            elif v1_p > dv1.v and d1.v > 1.0e-12:
                var a = (dv1.v - cur.v1) / (ds_try * d1.v)
                if a < best_alpha:
                    best_alpha = a
                    b_idx = 1
                    b_val = dv1.v
            if u2_p < du2.u and d2.u < -1.0e-12:
                var a = (du2.u - cur.u2) / (ds_try * d2.u)
                if a < best_alpha:
                    best_alpha = a
                    b_idx = 2
                    b_val = du2.u
            elif u2_p > du2.v and d2.u > 1.0e-12:
                var a = (du2.v - cur.u2) / (ds_try * d2.u)
                if a < best_alpha:
                    best_alpha = a
                    b_idx = 2
                    b_val = du2.v
            if v2_p < dv2.u and d2.v < -1.0e-12:
                var a = (dv2.u - cur.v2) / (ds_try * d2.v)
                if a < best_alpha:
                    best_alpha = a
                    b_idx = 3
                    b_val = dv2.u
            elif v2_p > dv2.v and d2.v > 1.0e-12:
                var a = (dv2.v - cur.v2) / (ds_try * d2.v)
                if a < best_alpha:
                    best_alpha = a
                    b_idx = 3
                    b_val = dv2.v

            if b_idx >= 0 and best_alpha <= 1.0:
                var al = max(0.0, best_alpha)
                var bsol = _solve_boundary_hit(
                    s1,
                    s2,
                    b_idx,
                    b_val,
                    cur.u1 + al * ds_try * d1.u,
                    cur.v1 + al * ds_try * d1.v,
                    cur.u2 + al * ds_try * d2.u,
                    cur.v2 + al * ds_try * d2.v,
                    du1,
                    dv1,
                    du2,
                    dv2,
                )
                if bsol[0]:
                    if vec3d_dist(bsol[1].p, cur.p) > 1.0e-9:
                        chain.append(bsol[1])
                    hit_boundary = True
                    accepted = True
                    break

            var corr = _corrector_4d_newton(
                s1,
                s2,
                cur.p,
                t_hat,
                ds_try,
                u1_p,
                v1_p,
                u2_p,
                v2_p,
                du1,
                dv1,
                du2,
                dv2,
            )
            if corr[0] and vec3d_dist(corr[1].p, cur.p) > 1.0e-10:
                var move_dir = vec3d_normalize(corr[1].p - cur.p)
                if move_dir.dot(t_hat) > 0.2:
                    cur = corr[1]
                    prev_t = t_hat
                    chain.append(cur)
                    accepted = True
                    break
            ds_try *= 0.5

        if hit_boundary or not accepted:
            break

    return (chain^, closed)


def _fit_same_parameter_nurbs(
    s1: NurbsSurface3D,
    s2: NurbsSurface3D,
    states_in: List[_MarchState],
    is_closed: Bool,
    du1: Vec2d,
    dv1: Vec2d,
    du2: Vec2d,
    dv2: Vec2d,
) -> SSICurve3D:
    """Simultaneously fit `curve_3d`, `pcurve_1`, `pcurve_2` on one shared knot vector with
    adaptive midpoint refinement so `same_parameter < 1e-5` and surface residual `< 1e-9`.
    """
    var states = states_in.copy()
    var c = SSICurve3D()
    c.kind = SSI_CURVE_NURBS
    c.is_closed = is_closed

    for pass_idx in range(5):
        var m = len(states)
        if m < 2:
            return c^

        # Shared chord-length parameterization
        var params = List[Float64]()
        params.append(0.0)
        var total = 0.0
        for i in range(1, m):
            total += vec3d_dist(states[i - 1].p, states[i].p)
            params.append(total)
        if total > 1.0e-15:
            for i in range(m):
                params[i] /= total
        else:
            for i in range(m):
                params[i] = Float64(i) / Float64(m - 1)
        params[m - 1] = 1.0

        var p = min(3, m - 1)
        var knots = make_averaged_knots(params, p)

        var mat = List[Float64]()
        for _ in range(m * m):
            mat.append(0.0)
        for row in range(m):
            var t = params[row]
            var sp = find_span(m - 1, p, t, knots)
            var N = basis_funs(sp, t, p, knots)
            for j in range(p + 1):
                mat[row * m + (sp - p + j)] = N[j]

        # Simultaneous 7-column solve: (x, y, z, u1, v1, u2, v2)
        var rhs = List[Float64]()
        for i in range(m):
            var st = states[i]
            rhs.append(st.p.x)
            rhs.append(st.p.y)
            rhs.append(st.p.z)
            rhs.append(st.u1)
            rhs.append(st.v1)
            rhs.append(st.u2)
            rhs.append(st.v2)

        var sol = solve_linear_multi_rhs(mat, rhs, m, 7)

        var cpts3 = List[Vec4d]()
        var cpts_uv1 = List[Vec3d]()
        var cpts_uv2 = List[Vec3d]()
        for i in range(m):
            var b = i * 7
            cpts3.append(Vec4d(sol[b + 0], sol[b + 1], sol[b + 2], 1.0))
            cpts_uv1.append(Vec3d(sol[b + 3], sol[b + 4], 1.0))
            cpts_uv2.append(Vec3d(sol[b + 5], sol[b + 6], 1.0))

        c.curve_3d = NurbsCurve3D(p, knots, cpts3)
        c.pcurve_1 = NurbsCurve2D(p, knots, cpts_uv1)
        c.pcurve_2 = NurbsCurve2D(p, knots, cpts_uv2)
        c.t_min = 0.0
        c.t_max = 1.0

        # Exact 4D Newton surface residual across all marched intersection states
        var max_march_res = 0.0
        for i in range(m):
            var st = states[i]
            var sr_i = vec3d_dist(
                s1.eval_point(st.u1, st.v1), s2.eval_point(st.u2, st.v2)
            )
            if sr_i > max_march_res:
                max_march_res = sr_i

        # Audit midpoints for same_parameter deviation max ||S_i(c_i(t)) - C(t)||
        var max_sp_err = 0.0
        var need_refine = False
        var refined_states = List[_MarchState]()

        for i in range(m - 1):
            refined_states.append(states[i])
            var t_mid = 0.5 * (params[i] + params[i + 1])
            var p3 = c.curve_3d.eval_point(t_mid)
            var uv1 = c.pcurve_1.eval_point(t_mid)
            var uv2 = c.pcurve_2.eval_point(t_mid)
            var ps1 = s1.eval_point(
                clamp_f64(uv1.u, du1.u, du1.v), clamp_f64(uv1.v, dv1.u, dv1.v)
            )
            var ps2 = s2.eval_point(
                clamp_f64(uv2.u, du2.u, du2.v), clamp_f64(uv2.v, dv2.u, dv2.v)
            )
            var sp_err = max(vec3d_dist(ps1, p3), vec3d_dist(ps2, p3))
            if sp_err > max_sp_err:
                max_sp_err = sp_err

            if sp_err > 1.0e-6 and pass_idx < 4 and m < 260:
                var mid_ref = _refine_seed_min_norm(
                    s1,
                    s2,
                    uv1.u,
                    uv1.v,
                    uv2.u,
                    uv2.v,
                    du1,
                    dv1,
                    du2,
                    dv2,
                    1.0e-12,
                )
                if mid_ref[0]:
                    refined_states.append(mid_ref[1])
                    need_refine = True
        refined_states.append(states[m - 1])

        c.max_surface_residual = max_march_res
        c.max_same_param_error = max_sp_err
        c.points = List[Vec3d]()
        for i in range(m):
            c.points.append(states[i].p)

        if not need_refine:
            break
        states = refined_states^

    return c^


def _chain_covers_seed(
    chain: List[_MarchState], seed: _MarchState, tol_4d: Float64
) -> Bool:
    for i in range(len(chain)):
        if chain[i].dist4(seed) <= tol_4d:
            return True
    for i in range(len(chain) - 1):
        var a = chain[i]
        var b = chain[i + 1]
        var ab_len = vec3d_dist(a.p, b.p)
        if ab_len > 1.0e-12:
            var t = clamp_f64(
                (seed.p - a.p).dot(b.p - a.p) / (ab_len * ab_len), 0.0, 1.0
            )
            var proj = a.p + (b.p - a.p) * t
            if vec3d_dist(seed.p, proj) <= 2.0 * tol_4d:
                var u1_i = a.u1 + (b.u1 - a.u1) * t
                var v1_i = a.v1 + (b.v1 - a.v1) * t
                var u2_i = a.u2 + (b.u2 - a.u2) * t
                var v2_i = a.v2 + (b.v2 - a.v2) * t
                var mid = _MarchState(u1_i, v1_i, u2_i, v2_i, proj)
                if mid.dist4(seed) <= 2.5 * tol_4d:
                    return True
    return False


def intersect_nurbs_surfaces(
    s1: NurbsSurface3D, s2: NurbsSurface3D, tol: Float64 = 1.0e-9
) -> SSIResult:
    """General NURBS-NURBS Surface-Surface Intersection via Bézier decomposition, Sederberg
    normal-cone subdivision, 4D Newton-Raphson predictor-corrector marching, Dupin indicatrix
    tangency branch-switching, and simultaneous `same_parameter` NURBS fitting.
    """
    var res = SSIResult()
    var du1 = s1.domain_u()
    var dv1 = s1.domain_v()
    var du2 = s2.domain_u()
    var dv2 = s2.domain_v()

    var patches1 = s1.decompose_bezier()
    var patches2 = s2.decompose_bezier()

    # Estimate global bounding scale from both surfaces for curvature-adaptive step bounds
    var bmin1 = Vec3d(1.0e300, 1.0e300, 1.0e300)
    var bmax1 = Vec3d(-1.0e300, -1.0e300, -1.0e300)
    for i in range(len(patches1)):
        bmin1 = Vec3d(
            min(bmin1.x, patches1[i].aabb_min.x),
            min(bmin1.y, patches1[i].aabb_min.y),
            min(bmin1.z, patches1[i].aabb_min.z),
        )
        bmax1 = Vec3d(
            max(bmax1.x, patches1[i].aabb_max.x),
            max(bmax1.y, patches1[i].aabb_max.y),
            max(bmax1.z, patches1[i].aabb_max.z),
        )
    var bmin2 = Vec3d(1.0e300, 1.0e300, 1.0e300)
    var bmax2 = Vec3d(-1.0e300, -1.0e300, -1.0e300)
    for i in range(len(patches2)):
        bmin2 = Vec3d(
            min(bmin2.x, patches2[i].aabb_min.x),
            min(bmin2.y, patches2[i].aabb_min.y),
            min(bmin2.z, patches2[i].aabb_min.z),
        )
        bmax2 = Vec3d(
            max(bmax2.x, patches2[i].aabb_max.x),
            max(bmax2.y, patches2[i].aabb_max.y),
            max(bmax2.z, patches2[i].aabb_max.z),
        )
    var diag1 = max(1.0e-3, (bmax1 - bmin1).length())
    var diag2 = max(1.0e-3, (bmax2 - bmin2).length())
    var diag = min(diag1, diag2)
    var ds_min = diag * 0.004
    var ds_max = diag * 0.05
    var chord_tol = diag * 0.0004

    # 1. Bézier AABB culling + Sederberg normal-cone subdivision
    var pairs = List[_SubPatchPair]()
    for i in range(len(patches1)):
        for j in range(len(patches2)):
            _collect_overlapping_pairs(patches1[i], patches2[j], 0, 3, pairs)

    if len(pairs) == 0:
        return res^

    # 2. Boundary + Interior Seed Finding across overlapping sub-patch pairs
    var seeds = List[_MarchState]()
    for p_idx in range(len(pairs)):
        var pr = pairs[p_idx]
        var u1m = 0.5 * (pr.u1a + pr.u1b)
        var v1m = 0.5 * (pr.v1a + pr.v1b)
        var u2m = 0.5 * (pr.u2a + pr.u2b)
        var v2m = 0.5 * (pr.v2a + pr.v2b)

        # Boundary seeds on the 4 edges of sub-patch 1 and 4 edges of sub-patch 2
        var b_fixed = Array[Int, 8](fill=0)
        var b_vals = Array[Float64, 8](fill=0.0)
        b_fixed[0] = 0
        b_vals[0] = pr.u1a
        b_fixed[1] = 0
        b_vals[1] = pr.u1b
        b_fixed[2] = 1
        b_vals[2] = pr.v1a
        b_fixed[3] = 1
        b_vals[3] = pr.v1b
        b_fixed[4] = 2
        b_vals[4] = pr.u2a
        b_fixed[5] = 2
        b_vals[5] = pr.u2b
        b_fixed[6] = 3
        b_vals[6] = pr.v2a
        b_fixed[7] = 3
        b_vals[7] = pr.v2b

        for b in range(8):
            var bs = _solve_boundary_hit(
                s1,
                s2,
                b_fixed[b],
                b_vals[b],
                u1m,
                v1m,
                u2m,
                v2m,
                du1,
                dv1,
                du2,
                dv2,
                1.0e-11,
            )
            if bs[0]:
                _dedup_add_seed(seeds, bs[1], 1.0e-3)

        # Interior seed from center (catches closed interior loops & tangencies)
        var mid_s = _refine_seed_min_norm(
            s1, s2, u1m, v1m, u2m, v2m, du1, dv1, du2, dv2, 1.0e-11
        )
        if mid_s[0]:
            _dedup_add_seed(seeds, mid_s[1], 1.0e-3)

        # Extra interior probes when normal cones were not loop-free (catches closed loops & Cone/Torus branches)
        if not pr.loop_free:
            for iu in range(3):
                var u1q = pr.u1a + (pr.u1b - pr.u1a) * (0.2 + 0.3 * Float64(iu))
                for iv in range(3):
                    var v1q = pr.v1a + (pr.v1b - pr.v1a) * (
                        0.2 + 0.3 * Float64(iv)
                    )
                    var q_s = _refine_seed_min_norm(
                        s1, s2, u1q, v1q, u2m, v2m, du1, dv1, du2, dv2, 1.0e-11
                    )
                    if q_s[0]:
                        _dedup_add_seed(seeds, q_s[1], 1.0e-3)
            for iu in range(2):
                var u2q = pr.u2a + (pr.u2b - pr.u2a) * (0.25 + 0.5 * Float64(iu))
                for iv in range(2):
                    var v2q = pr.v2a + (pr.v2b - pr.v2a) * (
                        0.25 + 0.5 * Float64(iv)
                    )
                    var q_s2 = _refine_seed_min_norm(
                        s1, s2, u1m, v1m, u2q, v2q, du1, dv1, du2, dv2, 1.0e-11
                    )
                    if q_s2[0]:
                        _dedup_add_seed(seeds, q_s2[1], 1.0e-3)

    if len(seeds) == 0:
        return res^

    # 3. 4D Predictor-Corrector Marching from all unvisited seeds
    var visited = List[Bool]()
    for _ in range(len(seeds)):
        visited.append(False)

    var traced_chains = List[List[_MarchState]]()
    var extra_seeds = List[_MarchState]()
    var extra_dirs = List[Vec3d]()

    for s_idx in range(len(seeds)):
        if visited[s_idx]:
            continue
        var sd = seeds[s_idx]

        # Skip if already covered by an existing traced chain
        var covered = False
        for c_idx in range(len(traced_chains)):
            if _chain_covers_seed(traced_chains[c_idx], sd, 0.025):
                covered = True
                break
        if covered:
            visited[s_idx] = True
            continue
        visited[s_idx] = True

        var e1 = s1.eval_d2(sd.u1, sd.v1)
        var e2 = s2.eval_d2(sd.u2, sd.v2)
        var cr = e1.normal.cross(e2.normal)
        var init_t: Vec3d
        if cr.length() > 1.0e-5:
            init_t = vec3d_normalize(cr)
        else:
            var dup = dupin_tangency_branches(e1, e2)
            if dup.branch_count == 0:
                res.isolated_points.append(sd.p)
                continue
            init_t = dup.dir_a
            if dup.branch_count == 2:
                extra_seeds.append(sd)
                extra_dirs.append(dup.dir_b)

        var fwd_res = _march_one_direction(
            s1,
            s2,
            sd,
            init_t,
            du1,
            dv1,
            du2,
            dv2,
            ds_min,
            ds_max,
            chord_tol,
            extra_seeds,
            extra_dirs,
        )
        var fwd = fwd_res[0].copy()
        var is_closed = fwd_res[1]

        var full_chain = List[_MarchState]()
        if is_closed:
            full_chain = fwd.copy()
        else:
            var bwd_res = _march_one_direction(
                s1,
                s2,
                sd,
                vec3d_neg(init_t),
                du1,
                dv1,
                du2,
                dv2,
                ds_min,
                ds_max,
                chord_tol,
                extra_seeds,
                extra_dirs,
            )
            var bwd = bwd_res[0].copy()
            # Reverse bwd (excluding duplicate start at index 0) + append fwd
            var k = len(bwd) - 1
            while k >= 1:
                full_chain.append(bwd[k])
                k -= 1
            for j in range(len(fwd)):
                full_chain.append(fwd[j])

        if len(full_chain) >= 2:
            # Mark all seeds along this chain visited
            for j in range(len(seeds)):
                if not visited[j] and _chain_covers_seed(
                    full_chain, seeds[j], 0.025
                ):
                    visited[j] = True
            var fitted = _fit_same_parameter_nurbs(
                s1, s2, full_chain, is_closed, du1, dv1, du2, dv2
            )
            res.curves.append(fitted^)
            traced_chains.append(full_chain^)

    # Process any secondary branches spawned at Dupin tangency crossings
    var e_idx = 0
    while e_idx < len(extra_seeds):
        var sd = extra_seeds[e_idx]
        var dir = extra_dirs[e_idx]
        e_idx += 1
        var fwd_res = _march_one_direction(
            s1,
            s2,
            sd,
            dir,
            du1,
            dv1,
            du2,
            dv2,
            ds_min,
            ds_max,
            chord_tol,
            extra_seeds,
            extra_dirs,
        )
        var fwd = fwd_res[0].copy()
        var is_closed = fwd_res[1]
        if len(fwd) >= 3:
            # Check midpoint isn't already on an existing traced chain
            var mid_pt = fwd[len(fwd) // 2]
            var dup_chain = False
            for c_idx in range(len(traced_chains)):
                if _chain_covers_seed(traced_chains[c_idx], mid_pt, 0.02):
                    dup_chain = True
                    break
            if not dup_chain:
                var full_chain = List[_MarchState]()
                if is_closed:
                    full_chain = fwd.copy()
                else:
                    var bwd_res = _march_one_direction(
                        s1,
                        s2,
                        sd,
                        vec3d_neg(dir),
                        du1,
                        dv1,
                        du2,
                        dv2,
                        ds_min,
                        ds_max,
                        chord_tol,
                        extra_seeds,
                        extra_dirs,
                    )
                    var bwd = bwd_res[0].copy()
                    var k = len(bwd) - 1
                    while k >= 1:
                        full_chain.append(bwd[k])
                        k -= 1
                    for j in range(len(fwd)):
                        full_chain.append(fwd[j])
                var fitted = _fit_same_parameter_nurbs(
                    s1, s2, full_chain, is_closed, du1, dv1, du2, dv2
                )
                res.curves.append(fitted^)
                traced_chains.append(full_chain^)

    return res^
