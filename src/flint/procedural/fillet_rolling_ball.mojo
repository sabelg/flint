"""Class-A Rolling-Ball Fillet Kernel (`flint.procedural.fillet_rolling_ball`).

100% Pure Mojo 1.3 Float64 precision rolling-ball fillet engine:
  - Self-contained Float64 analytic/parametric surfaces (`Plane`, `Cylinder`, `Sphere`,
    `Bilinear`, `Bicubic` Bezier patch) with exact `eval_d2` (position, `Su, Sv, Suu,
    Suv, Svv`, unit normal, exact Weingarten normal derivatives `Nu, Nv`, and normal
    curvature `kappa_n`).
  - Radius spine laws (`RadiusLaw`: `LAW_CONSTANT`, `LAW_LINEAR`, `LAW_SCURVE_HERMITE`,
    `LAW_CHORD_WIDTH`) returning exact `(R(t), dR_dt(t))`.
  - Parametric spine curves (`SpineCurve`: line, circular arc, cubic Bezier) with exact
    position, tangent, curvature `kappa_spine`, and arc speed.
  - 4x4 nonlinear rolling-ball Newton marching solver (`march_rolling_ball_fillet`) with
    exact analytical Jacobian, implicit-differentiation velocity `O'(t)`, variable-radius
    characteristic-circle tilt refinement `(Qi - O) . O' + R * R' = 0`, spine curvature
    self-intersection check (`R * kappa_spine < 1`), and retrograde contact rail check
    (`Qi' . T > 0`).
  - Cross-section loft builders:
      * G1 exact rational quadratic circular arc (`w1 = cos(alpha / 2)`).
      * Class-A G2 degree-5 curvature-matching cross-section satisfying
        `(b2 - b1) . N1 = (5/4) * lambda1^2 * kappa_n1` and
        `(b3 - b4) . N2 = (5/4) * lambda2^2 * kappa_n2`.
  - Exact analytical NURBS second-derivative evaluator (`nurbs_eval_d2`) and Class-A
    continuity analyzer (`measure_continuity_g0_g1_g2`) computing max G0 gap, max G1
    normal angle (deg), and max G2 relative curvature jump (%).
"""

from std.collections import List
from std.math import abs, acos, atan2, cos, isfinite, max, min, sin, sqrt

from flint.core.math import Vec3
from flint.procedural.brep import (
    SURFACE_CONE,
    SURFACE_CYLINDER,
    SURFACE_PLANE,
    NurbsSurface,
    Vec3d,
)
from flint.procedural.brep_boolean_v6 import (
    TrimmedBRepSolid,
    make_trimmed_cone,
    tessellate_trimmed_brep_watertight,
)
from flint.procedural.cad_nurbs_gpu import eval_nurbs_grid_gpu
from flint.procedural.geom_kernel import (
    GEOM_HALF_PI,
    GEOM_PI,
    GEOM_TAU,
    AnalyticSurf3D,
    BezierPatch,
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
    find_span,
    make_averaged_knots,
    make_clamped_uniform_knots,
    solve_linear_multi_rhs,
    vec3d_dist,
    vec3d_dist_sq,
    vec3d_neg,
    vec3d_normalize,
)

comptime _PI64: Float64 = 3.14159265358979323846
comptime _RAD_TO_DEG: Float64 = 180.0 / _PI64

# Surface kind constants
comptime FILLET_SURF_PLANE: Int = 0
comptime FILLET_SURF_CYLINDER: Int = 1
comptime FILLET_SURF_SPHERE: Int = 2
comptime FILLET_SURF_BILINEAR: Int = 3
comptime FILLET_SURF_BICUBIC: Int = 4
comptime FILLET_SURF_CONE: Int = 5

# Radius law constants
comptime LAW_CONSTANT: Int = 0
comptime LAW_LINEAR: Int = 1
comptime LAW_SCURVE_HERMITE: Int = 2
comptime LAW_CHORD_WIDTH: Int = 3

# Spine curve kind constants
comptime SPINE_LINE: Int = 0
comptime SPINE_CIRCLE_ARC: Int = 1
comptime SPINE_CUBIC_BEZIER: Int = 2


@always_inline
def _clamp64(x: Float64, lo: Float64, hi: Float64) -> Float64:
    return max(lo, min(hi, x))


@always_inline
def _vec_norm(v: Vec3d) -> Vec3d:
    var l = v.length()
    if l <= 1.0e-15:
        return Vec3d(0.0, 0.0, 0.0)
    return v * (1.0 / l)


@always_inline
def _orthonormal_frame(axis_in: Vec3d) -> Tuple[Vec3d, Vec3d, Vec3d]:
    """Builds a right-handed orthonormal triad `(u_axis, v_axis, axis)`."""
    var a = _vec_norm(axis_in)
    if a.length() <= 1.0e-12:
        a = Vec3d(0.0, 0.0, 1.0)
    var ref_v = Vec3d(1.0, 0.0, 0.0) if abs(a.x) < 0.9 else Vec3d(0.0, 1.0, 0.0)
    var u = _vec_norm(ref_v - a * ref_v.dot(a))
    var v = _vec_norm(a.cross(u))
    return (u, v, a)


# ---------------------------------------------------------------------------
# Surface Differential Geometry Result & Analytic/Parametric Surfaces
# ---------------------------------------------------------------------------


@fieldwise_init
struct SurfaceEvalD2(Copyable, ImplicitlyCopyable, Movable):
    """Exact 2nd-order differential evaluation of a 3D parametric surface."""

    var pos: Vec3d
    var su: Vec3d
    var sv: Vec3d
    var suu: Vec3d
    var suv: Vec3d
    var svv: Vec3d
    var normal: Vec3d
    var nu: Vec3d
    var nv: Vec3d
    var k_mean: Float64
    var k_gauss: Float64

    def normal_curvature(self, tangent_dir: Vec3d) -> Float64:
        """Exact normal curvature `kappa_n(t) = II(t, t) / I(t, t)` along tangent direction `t`."""
        var t_proj = tangent_dir - self.normal * tangent_dir.dot(self.normal)
        var tlen = t_proj.length()
        if tlen <= 1.0e-14:
            return 0.0
        var t = t_proj * (1.0 / tlen)

        var E = self.su.dot(self.su)
        var F = self.su.dot(self.sv)
        var G = self.sv.dot(self.sv)
        var det = E * G - F * F
        if abs(det) <= 1.0e-24:
            return 0.0

        var r0 = t.dot(self.su)
        var r1 = t.dot(self.sv)
        var inv_det = 1.0 / det
        var alpha = (G * r0 - F * r1) * inv_det
        var beta = (-F * r0 + E * r1) * inv_det

        var e2 = self.suu.dot(self.normal)
        var f2 = self.suv.dot(self.normal)
        var g2 = self.svv.dot(self.normal)

        var first_form = E * alpha * alpha + 2.0 * F * alpha * beta + G * beta * beta
        if first_form <= 1.0e-24:
            return 0.0
        var second_form = e2 * alpha * alpha + 2.0 * f2 * alpha * beta + g2 * beta * beta
        return second_form / first_form


def _finalize_eval_d2(
    pos: Vec3d,
    su: Vec3d,
    sv: Vec3d,
    suu: Vec3d,
    suv: Vec3d,
    svv: Vec3d,
    normal_sign: Float64,
) -> SurfaceEvalD2:
    """Computes exact unit normal, Weingarten derivatives `(Nu, Nv)`, and curvatures."""
    var m = su.cross(sv)
    var m_len = m.length()
    var n_raw = Vec3d(0.0, 1.0, 0.0)
    var nu = Vec3d(0.0, 0.0, 0.0)
    var nv = Vec3d(0.0, 0.0, 0.0)
    if m_len > 1.0e-15:
        var inv_m = 1.0 / m_len
        n_raw = m * inv_m
        var mu = suu.cross(sv) + su.cross(suv)
        var mv = suv.cross(sv) + su.cross(svv)
        nu = (mu - n_raw * mu.dot(n_raw)) * (normal_sign * inv_m)
        nv = (mv - n_raw * mv.dot(n_raw)) * (normal_sign * inv_m)
    var n = n_raw * normal_sign

    var E = su.dot(su)
    var F = su.dot(sv)
    var G = sv.dot(sv)
    var det1 = E * G - F * F
    var k_mean = 0.0
    var k_gauss = 0.0
    if abs(det1) > 1.0e-24:
        var e2 = suu.dot(n)
        var f2 = suv.dot(n)
        var g2 = svv.dot(n)
        k_mean = 0.5 * (e2 * G - 2.0 * f2 * F + g2 * E) / det1
        k_gauss = (e2 * g2 - f2 * f2) / det1
    return SurfaceEvalD2(pos, su, sv, suu, suv, svv, n, nu, nv, k_mean, k_gauss)


@always_inline
def _bernstein3_d2(
    t: Float64,
) -> Tuple[Array[Float64, 4], Array[Float64, 4], Array[Float64, 4]]:
    """Exact cubic Bernstein polynomials `B`, `B'`, `B''`."""
    var s = 1.0 - t
    var b = Array[Float64, 4](fill=0.0)
    var db = Array[Float64, 4](fill=0.0)
    var d2b = Array[Float64, 4](fill=0.0)

    b[0] = s * s * s
    b[1] = 3.0 * t * s * s
    b[2] = 3.0 * t * t * s
    b[3] = t * t * t

    db[0] = -3.0 * s * s
    db[1] = 3.0 * s * s - 6.0 * t * s
    db[2] = 6.0 * t * s - 3.0 * t * t
    db[3] = 3.0 * t * t

    d2b[0] = 6.0 * s
    d2b[1] = -12.0 * s + 6.0 * t
    d2b[2] = 6.0 * s - 12.0 * t
    d2b[3] = 6.0 * t

    return (b^, db^, d2b^)


struct FilletSurface(Copyable, Movable):
    """Self-contained Float64 analytic/parametric surface for rolling-ball fillets."""

    var kind: Int
    var origin: Vec3d
    var u_axis: Vec3d
    var v_axis: Vec3d
    var axis: Vec3d
    var radius: Float64
    var half_angle: Float64
    var normal_sign: Float64
    var ctrl: Array[Vec3d, 16]

    def __init__(out self):
        self.kind = FILLET_SURF_PLANE
        self.origin = Vec3d(0.0, 0.0, 0.0)
        self.u_axis = Vec3d(1.0, 0.0, 0.0)
        self.v_axis = Vec3d(0.0, 0.0, 1.0)
        self.axis = Vec3d(0.0, -1.0, 0.0)
        self.radius = 0.0
        self.half_angle = 0.0
        self.normal_sign = 1.0
        self.ctrl = Array[Vec3d, 16](fill=Vec3d(0.0, 0.0, 0.0))

    def __init__(out self, *, copy: Self):
        self.kind = copy.kind
        self.origin = copy.origin
        self.u_axis = copy.u_axis
        self.v_axis = copy.v_axis
        self.axis = copy.axis
        self.radius = copy.radius
        self.half_angle = copy.half_angle
        self.normal_sign = copy.normal_sign
        self.ctrl = copy.ctrl.copy()

    @staticmethod
    def plane(origin: Vec3d, normal: Vec3d) -> Self:
        """Creates an infinite Float64 plane through `origin` with unit `normal`."""
        var s = Self()
        s.kind = FILLET_SURF_PLANE
        s.origin = origin
        var frame = _orthonormal_frame(normal)
        s.u_axis = frame[0]
        s.v_axis = frame[1]
        s.axis = frame[2]
        s.normal_sign = 1.0
        return s^

    @staticmethod
    def plane_uv(origin: Vec3d, u_dir: Vec3d, v_dir: Vec3d) -> Self:
        """Creates a Float64 plane with explicit tangent directions `(u_dir, v_dir)`."""
        var s = Self()
        s.kind = FILLET_SURF_PLANE
        s.origin = origin
        s.u_axis = _vec_norm(u_dir)
        var v_orth = v_dir - s.u_axis * v_dir.dot(s.u_axis)
        s.v_axis = _vec_norm(v_orth)
        s.axis = _vec_norm(s.u_axis.cross(s.v_axis))
        s.normal_sign = 1.0
        return s^

    @staticmethod
    def cylinder(
        origin: Vec3d,
        axis: Vec3d,
        radius: Float64,
        outward_normal: Bool = True,
    ) -> Self:
        """Creates an analytic cylinder `S(theta, z) = origin + R*(cos(theta)*u + sin(theta)*v) + z*axis`."""
        var s = Self()
        s.kind = FILLET_SURF_CYLINDER
        s.origin = origin
        var frame = _orthonormal_frame(axis)
        s.u_axis = frame[0]
        s.v_axis = frame[1]
        s.axis = frame[2]
        s.radius = abs(radius)
        s.normal_sign = 1.0 if outward_normal else -1.0
        return s^

    @staticmethod
    def sphere(
        center: Vec3d,
        radius: Float64,
        outward_normal: Bool = True,
    ) -> Self:
        """Creates an analytic sphere `S(theta, phi) = center + R*(cos(phi)*(cos(theta)*u + sin(theta)*v) + sin(phi)*a)`."""
        var s = Self()
        s.kind = FILLET_SURF_SPHERE
        s.origin = center
        s.u_axis = Vec3d(1.0, 0.0, 0.0)
        s.v_axis = Vec3d(0.0, 1.0, 0.0)
        s.axis = Vec3d(0.0, 0.0, 1.0)
        s.radius = abs(radius)
        s.normal_sign = 1.0 if outward_normal else -1.0
        return s^

    @staticmethod
    def cone_frame(
        origin: Vec3d,
        u_axis: Vec3d,
        v_axis: Vec3d,
        axis: Vec3d,
        base_radius: Float64,
        half_angle: Float64,
        outward_normal: Bool = True,
    ) -> Self:
        """Creates an analytic cone matching `AnalyticSurf3D.make_cone` frame `(origin, u, v, axis)`."""
        var s = Self()
        s.kind = FILLET_SURF_CONE
        s.origin = origin
        s.u_axis = _vec_norm(u_axis)
        s.v_axis = _vec_norm(v_axis)
        s.axis = _vec_norm(axis)
        s.radius = abs(base_radius)
        s.half_angle = half_angle
        s.normal_sign = 1.0 if outward_normal else -1.0
        return s^

    @staticmethod
    def bilinear(
        p00: Vec3d,
        p10: Vec3d,
        p01: Vec3d,
        p11: Vec3d,
        normal_sign: Float64 = 1.0,
    ) -> Self:
        """Creates a Float64 bilinear patch over `(u, v) in [0, 1]^2`."""
        var s = Self()
        s.kind = FILLET_SURF_BILINEAR
        s.normal_sign = 1.0 if normal_sign >= 0.0 else -1.0
        s.ctrl[0] = p00
        s.ctrl[1] = p10
        s.ctrl[2] = p01
        s.ctrl[3] = p11
        return s^

    @staticmethod
    def bicubic(ctrl_4x4: Array[Vec3d, 16], normal_sign: Float64 = 1.0) -> Self:
        """Creates a Float64 bicubic Bezier patch (row-major `i * 4 + j`, `i` along `u`, `j` along `v`)."""
        var s = Self()
        s.kind = FILLET_SURF_BICUBIC
        s.normal_sign = 1.0 if normal_sign >= 0.0 else -1.0
        s.ctrl = ctrl_4x4.copy()
        return s^

    def eval_d2(self, u: Float64, v: Float64) -> SurfaceEvalD2:
        """Evaluates exact position, 1st/2nd partials, normal, Weingarten `(Nu, Nv)`, and curvatures."""
        if self.kind == FILLET_SURF_PLANE:
            var pos = self.origin + self.u_axis * u + self.v_axis * v
            var zero = Vec3d(0.0, 0.0, 0.0)
            var n = self.axis * self.normal_sign
            return SurfaceEvalD2(
                pos, self.u_axis, self.v_axis, zero, zero, zero, n, zero, zero, 0.0, 0.0
            )

        if self.kind == FILLET_SURF_CYLINDER:
            var cu = cos(u)
            var su_s = sin(u)
            var radial = self.u_axis * cu + self.v_axis * su_s
            var tang = self.u_axis * (-su_s) + self.v_axis * cu
            var pos = self.origin + radial * self.radius + self.axis * v
            var su = tang * self.radius
            var sv = self.axis
            var suu = radial * (-self.radius)
            var zero = Vec3d(0.0, 0.0, 0.0)
            var n = radial * self.normal_sign
            var nu = tang * self.normal_sign
            var inv_r = 1.0 / max(1.0e-15, self.radius)
            var k_mean = -0.5 * self.normal_sign * inv_r
            return SurfaceEvalD2(pos, su, sv, suu, zero, zero, n, nu, zero, k_mean, 0.0)

        if self.kind == FILLET_SURF_SPHERE:
            var cu = cos(u)
            var su_s = sin(u)
            var cv = cos(v)
            var sv_s = sin(v)
            var eq = self.u_axis * cu + self.v_axis * su_s
            var eq_u = self.u_axis * (-su_s) + self.v_axis * cu
            var r_dir = eq * cv + self.axis * sv_s
            var r_u = eq_u * cv
            var r_v = eq * (-sv_s) + self.axis * cv

            var pos = self.origin + r_dir * self.radius
            var su = r_u * self.radius
            var sv = r_v * self.radius
            var suu = eq * (-self.radius * cv)
            var suv = eq_u * (-self.radius * sv_s)
            var svv = r_dir * (-self.radius)
            var n = r_dir * self.normal_sign
            var nu = r_u * self.normal_sign
            var nv = r_v * self.normal_sign
            var inv_r = 1.0 / max(1.0e-15, self.radius)
            var k_mean = -self.normal_sign * inv_r
            var k_gauss = inv_r * inv_r
            return SurfaceEvalD2(pos, su, sv, suu, suv, svv, n, nu, nv, k_mean, k_gauss)

        if self.kind == FILLET_SURF_CONE:
            var cu = cos(u)
            var su_s = sin(u)
            var ca = cos(self.half_angle)
            var sa = sin(self.half_angle)
            var radial = self.u_axis * cu + self.v_axis * su_s
            var tang = self.u_axis * (-su_s) + self.v_axis * cu
            var rv = self.radius + v * sa
            var pos = self.origin + radial * rv + self.axis * (v * ca)
            var su = tang * rv
            var sv = radial * sa + self.axis * ca
            var suu = radial * (-rv)
            var suv = tang * sa
            var zero = Vec3d(0.0, 0.0, 0.0)
            var n = (radial * ca - self.axis * sa) * self.normal_sign
            var nu = tang * (ca * self.normal_sign)
            var inv_r = 1.0 / max(1.0e-15, abs(rv))
            var k_mean = -0.5 * self.normal_sign * ca * inv_r
            return SurfaceEvalD2(pos, su, sv, suu, suv, zero, n, nu, zero, k_mean, 0.0)

        if self.kind == FILLET_SURF_BILINEAR:
            var p00 = self.ctrl[0]
            var p10 = self.ctrl[1]
            var p01 = self.ctrl[2]
            var p11 = self.ctrl[3]
            var om_u = 1.0 - u
            var om_v = 1.0 - v
            var pos = (
                p00 * (om_u * om_v)
                + p10 * (u * om_v)
                + p01 * (om_u * v)
                + p11 * (u * v)
            )
            var su = (p10 - p00) * om_v + (p11 - p01) * v
            var sv = (p01 - p00) * om_u + (p11 - p10) * u
            var suv = p11 - p10 - p01 + p00
            var zero = Vec3d(0.0, 0.0, 0.0)
            return _finalize_eval_d2(pos, su, sv, zero, suv, zero, self.normal_sign)

        # FILLET_SURF_BICUBIC
        var bu = _bernstein3_d2(u)
        var bv = _bernstein3_d2(v)
        var pos = Vec3d(0.0, 0.0, 0.0)
        var su = Vec3d(0.0, 0.0, 0.0)
        var sv = Vec3d(0.0, 0.0, 0.0)
        var suu = Vec3d(0.0, 0.0, 0.0)
        var suv = Vec3d(0.0, 0.0, 0.0)
        var svv = Vec3d(0.0, 0.0, 0.0)
        for i in range(4):
            var bi = bu[0][i]
            var dbi = bu[1][i]
            var d2bi = bu[2][i]
            for j in range(4):
                var bj = bv[0][j]
                var dbj = bv[1][j]
                var d2bj = bv[2][j]
                var p = self.ctrl[i * 4 + j]
                pos = pos + p * (bi * bj)
                su = su + p * (dbi * bj)
                sv = sv + p * (bi * dbj)
                suu = suu + p * (d2bi * bj)
                suv = suv + p * (dbi * dbj)
                svv = svv + p * (bi * d2bj)
        return _finalize_eval_d2(pos, su, sv, suu, suv, svv, self.normal_sign)

    def project_point(
        self, p: Vec3d, u_init: Float64 = 0.5, v_init: Float64 = 0.5
    ) -> Tuple[Float64, Float64]:
        """Projects 3D point `p` onto surface parameters `(u, v)` to machine precision."""
        if self.kind == FILLET_SURF_PLANE:
            var d = p - self.origin
            return (d.dot(self.u_axis), d.dot(self.v_axis))

        if self.kind == FILLET_SURF_CYLINDER:
            var d = p - self.origin
            var z = d.dot(self.axis)
            var r_vec = d - self.axis * z
            var cx = r_vec.dot(self.u_axis)
            var cy = r_vec.dot(self.v_axis)
            var r_len = sqrt(cx * cx + cy * cy)
            if r_len <= 1.0e-15:
                return (u_init, z)
            var theta = _atan2_f64(cy, cx)
            return (theta, z)

        if self.kind == FILLET_SURF_SPHERE:
            var d = p - self.origin
            var r_len = d.length()
            if r_len <= 1.0e-15:
                return (u_init, v_init)
            var dn = d * (1.0 / r_len)
            var cx = dn.dot(self.u_axis)
            var cy = dn.dot(self.v_axis)
            var cz = _clamp64(dn.dot(self.axis), -1.0, 1.0)
            var theta = _atan2_f64(cy, cx)
            var phi = _asin_f64(cz)
            return (theta, phi)

        if self.kind == FILLET_SURF_CONE:
            var d = p - self.origin
            var z = d.dot(self.axis)
            var r_vec = d - self.axis * z
            var cx = r_vec.dot(self.u_axis)
            var cy = r_vec.dot(self.v_axis)
            var rho = sqrt(cx * cx + cy * cy)
            var theta = _atan2_f64(cy, cx) if rho > 1.0e-15 else u_init
            var sa = sin(self.half_angle)
            var ca = cos(self.half_angle)
            var v_p = (rho - self.radius) * sa + z * ca
            return (theta, v_p)

        # Bilinear / Bicubic: damped 2x2 Newton closest-point projection
        var u = u_init
        var v = v_init
        for _ in range(20):
            var ev = self.eval_d2(u, v)
            var diff = ev.pos - p
            var g0 = diff.dot(ev.su)
            var g1 = diff.dot(ev.sv)
            if abs(g0) + abs(g1) < 1.0e-13:
                break
            var h00 = ev.su.dot(ev.su) + diff.dot(ev.suu)
            var h01 = ev.su.dot(ev.sv) + diff.dot(ev.suv)
            var h11 = ev.sv.dot(ev.sv) + diff.dot(ev.svv)
            var det = h00 * h11 - h01 * h01
            if abs(det) < 1.0e-20:
                h00 = ev.su.dot(ev.su) + 1.0e-12
                h01 = ev.su.dot(ev.sv)
                h11 = ev.sv.dot(ev.sv) + 1.0e-12
                det = h00 * h11 - h01 * h01
            var inv_det = 1.0 / det
            var du = -(h11 * g0 - h01 * g1) * inv_det
            var dv = -(-h01 * g0 + h00 * g1) * inv_det
            u = _clamp64(u + du, -0.5, 1.5)
            v = _clamp64(v + dv, -0.5, 1.5)
            if abs(du) + abs(dv) < 1.0e-13:
                break
        return (u, v)


@always_inline
def _atan2_f64(y: Float64, x: Float64) -> Float64:
    from std.math import atan2

    return atan2(y, x)


@always_inline
def _asin_f64(x: Float64) -> Float64:
    from std.math import asin

    return asin(_clamp64(x, -1.0, 1.0))


# ---------------------------------------------------------------------------
# Radius Spine Laws
# ---------------------------------------------------------------------------


@fieldwise_init
struct RadiusLaw(Copyable, ImplicitlyCopyable, Movable):
    """Parametric fillet radius spine law returning `(R(t), dR_dt(t))`."""

    var kind: Int
    var r0: Float64
    var r1: Float64
    var chord_width: Float64
    var default_angle: Float64

    @staticmethod
    def constant(r: Float64) -> Self:
        return Self(LAW_CONSTANT, r, r, 0.0, _PI64 * 0.5)

    @staticmethod
    def linear(r0: Float64, r1: Float64) -> Self:
        return Self(LAW_LINEAR, r0, r1, 0.0, _PI64 * 0.5)

    @staticmethod
    def scurve_hermite(r0: Float64, r1: Float64) -> Self:
        return Self(LAW_SCURVE_HERMITE, r0, r1, 0.0, _PI64 * 0.5)

    @staticmethod
    def from_chord_width(
        width: Float64, default_angle_rad: Float64 = _PI64 * 0.5
    ) -> Self:
        var r_def = width / max(1.0e-6, 2.0 * sin(0.5 * default_angle_rad))
        return Self(LAW_CHORD_WIDTH, r_def, r_def, width, default_angle_rad)

    def eval(self, t: Float64) -> Tuple[Float64, Float64]:
        """Evaluates `(R(t), dR/dt)` for normalized spine parameter `t in [0, 1]`."""
        return self.eval_with_angle(t, self.default_angle, 0.0)

    def eval_with_angle(
        self, t_in: Float64, dihedral_angle: Float64, d_angle_dt: Float64 = 0.0
    ) -> Tuple[Float64, Float64]:
        """Evaluates `(R(t), dR/dt)`, using local `dihedral_angle` for `LAW_CHORD_WIDTH`."""
        var t = _clamp64(t_in, 0.0, 1.0)
        if self.kind == LAW_CONSTANT:
            return (self.r0, 0.0)
        if self.kind == LAW_LINEAR:
            return (self.r0 + (self.r1 - self.r0) * t, self.r1 - self.r0)
        if self.kind == LAW_SCURVE_HERMITE:
            var h = t * t * (3.0 - 2.0 * t)
            var dh = 6.0 * t * (1.0 - t)
            var dr = self.r1 - self.r0
            return (self.r0 + dr * h, dr * dh)
        # LAW_CHORD_WIDTH: W = 2 * R * sin(alpha / 2) => R = W / (2 * sin(alpha / 2))
        var half_a = _clamp64(0.5 * dihedral_angle, 1.0e-4, _PI64 * 0.5 - 1.0e-4)
        var s = sin(half_a)
        var c = cos(half_a)
        var r = self.chord_width / (2.0 * s)
        var dr_dt = -(self.chord_width * c / (4.0 * s * s)) * d_angle_dt
        return (r, dr_dt)


# ---------------------------------------------------------------------------
# Parametric Spine Curves
# ---------------------------------------------------------------------------


@fieldwise_init
struct SpineEval(Copyable, ImplicitlyCopyable, Movable):
    """Exact spine curve sample at parameter `t in [0, 1]`."""

    var pos: Vec3d
    var d1: Vec3d
    var d2: Vec3d
    var tangent: Vec3d
    var tangent_dt: Vec3d
    var speed: Float64
    var curvature: Float64


struct SpineCurve(Copyable, ImplicitlyCopyable, Movable):
    """Parametric spine curve (`LINE`, `CIRCLE_ARC`, `CUBIC_BEZIER`) in Float64."""

    var kind: Int
    var p0: Vec3d
    var p1: Vec3d
    var p2: Vec3d
    var p3: Vec3d
    var radius: Float64
    var theta0: Float64
    var theta1: Float64

    def __init__(out self):
        self.kind = SPINE_LINE
        self.p0 = Vec3d(0.0, 0.0, 0.0)
        self.p1 = Vec3d(0.0, 0.0, 1.0)
        self.p2 = Vec3d(1.0, 0.0, 0.0)
        self.p3 = Vec3d(0.0, 1.0, 0.0)
        self.radius = 0.0
        self.theta0 = 0.0
        self.theta1 = 0.0

    @staticmethod
    def line(a: Vec3d, b: Vec3d) -> Self:
        var c = Self()
        c.kind = SPINE_LINE
        c.p0 = a
        c.p1 = b
        return c

    @staticmethod
    def circle_arc(
        center: Vec3d,
        axis: Vec3d,
        radius: Float64,
        theta0: Float64,
        theta1: Float64,
    ) -> Self:
        var c = Self()
        c.kind = SPINE_CIRCLE_ARC
        c.p0 = center
        var frame = _orthonormal_frame(axis)
        c.p1 = frame[0]  # u_axis
        c.p2 = frame[1]  # v_axis
        c.p3 = frame[2]  # axis
        c.radius = abs(radius)
        c.theta0 = theta0
        c.theta1 = theta1
        return c

    @staticmethod
    def cubic_bezier(p0: Vec3d, p1: Vec3d, p2: Vec3d, p3: Vec3d) -> Self:
        var c = Self()
        c.kind = SPINE_CUBIC_BEZIER
        c.p0 = p0
        c.p1 = p1
        c.p2 = p2
        c.p3 = p3
        return c

    def eval(self, t: Float64) -> SpineEval:
        var pos: Vec3d
        var d1: Vec3d
        var d2: Vec3d

        if self.kind == SPINE_LINE:
            d1 = self.p1 - self.p0
            pos = self.p0 + d1 * t
            d2 = Vec3d(0.0, 0.0, 0.0)
        elif self.kind == SPINE_CIRCLE_ARC:
            var dth = self.theta1 - self.theta0
            var th = self.theta0 + dth * t
            var c = cos(th)
            var s = sin(th)
            var rad = self.p1 * c + self.p2 * s
            var tang = self.p1 * (-s) + self.p2 * c
            pos = self.p0 + rad * self.radius
            d1 = tang * (self.radius * dth)
            d2 = rad * (-self.radius * dth * dth)
        else:
            var b = _bernstein3_d2(t)
            pos = (
                self.p0 * b[0][0]
                + self.p1 * b[0][1]
                + self.p2 * b[0][2]
                + self.p3 * b[0][3]
            )
            d1 = (
                self.p0 * b[1][0]
                + self.p1 * b[1][1]
                + self.p2 * b[1][2]
                + self.p3 * b[1][3]
            )
            d2 = (
                self.p0 * b[2][0]
                + self.p1 * b[2][1]
                + self.p2 * b[2][2]
                + self.p3 * b[2][3]
            )

        var speed = d1.length()
        if speed <= 1.0e-15:
            var zero = Vec3d(0.0, 0.0, 0.0)
            return SpineEval(pos, d1, d2, Vec3d(1.0, 0.0, 0.0), zero, 0.0, 0.0)
        var inv_s = 1.0 / speed
        var tangent = d1 * inv_s
        var tangent_dt = (d2 - tangent * d2.dot(tangent)) * inv_s
        var cr = d1.cross(d2).length()
        var curvature = cr / (speed * speed * speed)
        return SpineEval(pos, d1, d2, tangent, tangent_dt, speed, curvature)


# ---------------------------------------------------------------------------
# 4x4 Linear Solver (Pivoted Gaussian Elimination)
# ---------------------------------------------------------------------------


def _solve_4x4(
    a_in: Array[Float64, 16], b_in: Array[Float64, 4]
) -> Tuple[Bool, Array[Float64, 4]]:
    """Solves 4x4 linear system `A x = b` via Gaussian elimination with partial pivoting."""
    var a = a_in.copy()
    var b = b_in.copy()
    var x = Array[Float64, 4](fill=0.0)

    for col in range(4):
        var piv = col
        var max_v = abs(a[col * 4 + col])
        for row in range(col + 1, 4):
            var v = abs(a[row * 4 + col])
            if v > max_v:
                max_v = v
                piv = row
        if max_v <= 1.0e-15:
            return (False, x^)
        if piv != col:
            for c in range(col, 4):
                var tmp = a[col * 4 + c]
                a[col * 4 + c] = a[piv * 4 + c]
                a[piv * 4 + c] = tmp
            var tb = b[col]
            b[col] = b[piv]
            b[piv] = tb
        var inv_p = 1.0 / a[col * 4 + col]
        for row in range(col + 1, 4):
            var factor = a[row * 4 + col] * inv_p
            a[row * 4 + col] = 0.0
            for c in range(col + 1, 4):
                a[row * 4 + c] -= factor * a[col * 4 + c]
            b[row] -= factor * b[col]

    for i_rev in range(4):
        var i = 3 - i_rev
        var s = b[i]
        for j in range(i + 1, 4):
            s -= a[i * 4 + j] * x[j]
        var diag = a[i * 4 + i]
        if abs(diag) <= 1.0e-15:
            return (False, x^)
        x[i] = s / diag
    return (True, x^)


# ---------------------------------------------------------------------------
# Rolling-Ball Station & 4x4 Nonlinear Newton Marching Solver
# ---------------------------------------------------------------------------


@fieldwise_init
struct RollingBallStation(Copyable, ImplicitlyCopyable, Movable):
    """Exact solved rolling-ball station along the spine curve."""

    var t: Float64
    var radius: Float64
    var dr_dt: Float64
    var u1: Float64
    var v1: Float64
    var u2: Float64
    var v2: Float64
    var center: Vec3d
    var center_dt: Vec3d
    var q1: Vec3d
    var q2: Vec3d
    var q1_dt: Vec3d
    var q2_dt: Vec3d
    var n1: Vec3d
    var n2: Vec3d
    var kappa_n1: Float64
    var kappa_n2: Float64
    var char_center: Vec3d
    var char_radius: Float64
    var tangent1: Vec3d
    var tangent2: Vec3d
    var contact_residual: Float64
    var tilt_residual: Float64
    var spine_curvature: Float64
    var self_intersection_ratio: Float64
    var retrograde: Bool


struct RollingBallResult(Copyable, Movable):
    """Complete marched rolling-ball solution across stations with diagnostic checks."""

    var stations: List[RollingBallStation]
    var sigma1: Float64
    var sigma2: Float64
    var converged: Bool
    var max_contact_residual: Float64
    var max_tilt_residual: Float64
    var max_self_intersection_ratio: Float64
    var has_self_intersection: Bool
    var has_retrograde_rail: Bool

    def __init__(out self):
        self.stations = List[RollingBallStation]()
        self.sigma1 = -1.0
        self.sigma2 = -1.0
        self.converged = True
        self.max_contact_residual = 0.0
        self.max_tilt_residual = 0.0
        self.max_self_intersection_ratio = 0.0
        self.has_self_intersection = False
        self.has_retrograde_rail = False

    def __init__(out self, *, copy: Self):
        self.stations = copy.stations.copy()
        self.sigma1 = copy.sigma1
        self.sigma2 = copy.sigma2
        self.converged = copy.converged
        self.max_contact_residual = copy.max_contact_residual
        self.max_tilt_residual = copy.max_tilt_residual
        self.max_self_intersection_ratio = copy.max_self_intersection_ratio
        self.has_self_intersection = copy.has_self_intersection
        self.has_retrograde_rail = copy.has_retrograde_rail


def _eval_rolling_ball_system(
    s1: FilletSurface,
    s2: FilletSurface,
    sigma1: Float64,
    sigma2: Float64,
    radius: Float64,
    spine_pt: Vec3d,
    spine_tan: Vec3d,
    x: Array[Float64, 4],
) -> Tuple[Array[Float64, 4], Array[Float64, 16], SurfaceEvalD2, SurfaceEvalD2]:
    """Evaluates residual `F(x)` and exact analytical 4x4 Jacobian `J(x)`."""
    var e1 = s1.eval_d2(x[0], x[1])
    var e2 = s2.eval_d2(x[2], x[3])

    var o1 = e1.pos + e1.normal * (sigma1 * radius)
    var o2 = e2.pos + e2.normal * (sigma2 * radius)
    var diff = o1 - o2

    var f = Array[Float64, 4](fill=0.0)
    f[0] = diff.x
    f[1] = diff.y
    f[2] = diff.z
    f[3] = (o1 - spine_pt).dot(spine_tan)

    var do1_du1 = e1.su + e1.nu * (sigma1 * radius)
    var do1_dv1 = e1.sv + e1.nv * (sigma1 * radius)
    var do2_du2 = e2.su + e2.nu * (sigma2 * radius)
    var do2_dv2 = e2.sv + e2.nv * (sigma2 * radius)

    var j = Array[Float64, 16](fill=0.0)
    # Row 0..2: d(o1 - o2)/dx
    j[0] = do1_du1.x
    j[1] = do1_dv1.x
    j[2] = -do2_du2.x
    j[3] = -do2_dv2.x

    j[4] = do1_du1.y
    j[5] = do1_dv1.y
    j[6] = -do2_du2.y
    j[7] = -do2_dv2.y

    j[8] = do1_du1.z
    j[9] = do1_dv1.z
    j[10] = -do2_du2.z
    j[11] = -do2_dv2.z

    # Row 3: d((o1 - G) . T)/dx
    j[12] = do1_du1.dot(spine_tan)
    j[13] = do1_dv1.dot(spine_tan)
    j[14] = 0.0
    j[15] = 0.0

    return (f^, j^, e1, e2)


def march_rolling_ball_fillet(
    s1: FilletSurface,
    s2: FilletSurface,
    spine: SpineCurve,
    law: RadiusLaw,
    sigma1: Float64 = -1.0,
    sigma2: Float64 = -1.0,
    num_stations: Int = 33,
    max_iters: Int = 30,
    tol: Float64 = 1.0e-12,
) -> RollingBallResult:
    """Solves rolling-ball contact stations via 4x4 nonlinear Newton marching in Float64.

    Solves:
      S1(u1, v1) + sigma1 * R(t) * N1(u1, v1) = S2(u2, v2) + sigma2 * R(t) * N2(u2, v2)
      (O - G(t)) . T(t) = 0
    Plus exact implicit-differentiation velocity `O'(t)` and variable-radius
    characteristic-circle tilt refinement `(Qi - O) . O' + R * R' = 0`.
    """
    var res = RollingBallResult()
    res.sigma1 = sigma1
    res.sigma2 = sigma2
    var n_st = max(2, num_stations)

    # Seed initial parameters from spine start projected onto both surfaces
    var sp0 = spine.eval(0.0)
    var uv1 = s1.project_point(sp0.pos)
    var uv2 = s2.project_point(sp0.pos)
    var x = Array[Float64, 4](fill=0.0)
    x[0] = uv1[0]
    x[1] = uv1[1]
    x[2] = uv2[0]
    x[3] = uv2[1]

    var prev_x_dt = Array[Float64, 4](fill=0.0)
    var has_prev = False
    var dt_step = 1.0 / Float64(n_st - 1)

    for k in range(n_st):
        var t = Float64(k) * dt_step
        var sp = spine.eval(t)

        # Predictor step from previous station velocity
        if has_prev:
            for c in range(4):
                x[c] += prev_x_dt[c] * dt_step

        # Estimate local dihedral angle for LAW_CHORD_WIDTH
        var e1_est = s1.eval_d2(x[0], x[1])
        var e2_est = s2.eval_d2(x[2], x[3])
        var cos_a = _clamp64(
            (e1_est.normal * sigma1).dot(e2_est.normal * sigma2), -1.0, 1.0
        )
        var alpha_est = acos(cos_a)
        var r_pair = law.eval_with_angle(t, alpha_est, 0.0)
        var radius = r_pair[0]
        var dr_dt = r_pair[1]

        # 4x4 damped Newton iteration
        var f_norm = 1.0e30
        var e1_sol = e1_est
        var e2_sol = e2_est

        for _ in range(max_iters):
            if law.kind == LAW_CHORD_WIDTH:
                var ca = _clamp64(
                    (e1_sol.normal * sigma1).dot(e2_sol.normal * sigma2), -1.0, 1.0
                )
                r_pair = law.eval_with_angle(t, acos(ca), 0.0)
                radius = r_pair[0]
                dr_dt = r_pair[1]

            var sys = _eval_rolling_ball_system(
                s1, s2, sigma1, sigma2, radius, sp.pos, sp.tangent, x
            )
            var f = sys[0].copy()
            var jac = sys[1].copy()
            e1_sol = sys[2]
            e2_sol = sys[3]

            f_norm = sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2] + f[3] * f[3])
            if f_norm <= tol:
                break

            var rhs = Array[Float64, 4](fill=0.0)
            rhs[0] = -f[0]
            rhs[1] = -f[1]
            rhs[2] = -f[2]
            rhs[3] = -f[3]

            var lin = _solve_4x4(jac, rhs)
            if not lin[0]:
                res.converged = False
                break
            var dx = lin[1].copy()

            # Backtracking line search for robust convergence on curved surfaces
            var step = 1.0
            var accepted = False
            for _ in range(8):
                var xn = Array[Float64, 4](fill=0.0)
                for c in range(4):
                    xn[c] = x[c] + step * dx[c]
                var sys_n = _eval_rolling_ball_system(
                    s1, s2, sigma1, sigma2, radius, sp.pos, sp.tangent, xn
                )
                var fn_v = sys_n[0].copy()
                var fn_norm = sqrt(
                    fn_v[0] * fn_v[0]
                    + fn_v[1] * fn_v[1]
                    + fn_v[2] * fn_v[2]
                    + fn_v[3] * fn_v[3]
                )
                if fn_norm < f_norm or fn_norm <= tol:
                    x = xn^
                    f_norm = fn_norm
                    e1_sol = sys_n[2]
                    e2_sol = sys_n[3]
                    accepted = True
                    break
                step *= 0.5
            if not accepted:
                for c in range(4):
                    x[c] += 0.25 * dx[c]
            if f_norm <= tol:
                break

        if f_norm > 1.0e-8:
            res.converged = False

        # Re-evaluate exact solved state & analytical implicit differentiation x'(t)
        var sys_f = _eval_rolling_ball_system(
            s1, s2, sigma1, sigma2, radius, sp.pos, sp.tangent, x
        )
        var f_fin = sys_f[0].copy()
        var last_j = sys_f[1].copy()
        e1_sol = sys_f[2]
        e2_sol = sys_f[3]
        f_norm = sqrt(
            f_fin[0] * f_fin[0]
            + f_fin[1] * f_fin[1]
            + f_fin[2] * f_fin[2]
            + f_fin[3] * f_fin[3]
        )

        var o1 = e1_sol.pos + e1_sol.normal * (sigma1 * radius)
        var o2 = e2_sol.pos + e2_sol.normal * (sigma2 * radius)
        var center = (o1 + o2) * 0.5

        # Implicit differentiation: J * x'(t) = -dF/dt
        var df_dt_012 = e1_sol.normal * (sigma1 * dr_dt) - e2_sol.normal * (
            sigma2 * dr_dt
        )
        var df_dt_3 = (
            e1_sol.normal.dot(sp.tangent) * (sigma1 * dr_dt)
            - sp.d1.dot(sp.tangent)
            + (o1 - sp.pos).dot(sp.tangent_dt)
        )
        var rhs_dt = Array[Float64, 4](fill=0.0)
        rhs_dt[0] = -df_dt_012.x
        rhs_dt[1] = -df_dt_012.y
        rhs_dt[2] = -df_dt_012.z
        rhs_dt[3] = -df_dt_3

        var lin_dt = _solve_4x4(last_j, rhs_dt)
        var x_dt = lin_dt[1].copy() if lin_dt[0] else Array[Float64, 4](fill=0.0)
        prev_x_dt = x_dt.copy()
        has_prev = True

        var q1_dt = e1_sol.su * x_dt[0] + e1_sol.sv * x_dt[1]
        var q2_dt = e2_sol.su * x_dt[2] + e2_sol.sv * x_dt[3]
        var n1_dt = e1_sol.nu * x_dt[0] + e1_sol.nv * x_dt[1]
        var center_dt = (
            q1_dt
            + e1_sol.normal * (sigma1 * dr_dt)
            + n1_dt * (sigma1 * radius)
        )

        # Variable-radius characteristic-circle tilt refinement:
        # Envelope condition: (Qi - O) . O' + R * R' = 0
        var tilt_res1 = abs((e1_sol.pos - center).dot(center_dt) + radius * dr_dt)
        var tilt_res2 = abs((e2_sol.pos - center).dot(center_dt) + radius * dr_dt)
        var tilt_res = max(tilt_res1, tilt_res2)

        var o_dt_sq = center_dt.dot(center_dt)
        var char_center = center
        var char_radius = radius
        if o_dt_sq > 1.0e-18 and abs(dr_dt) > 1.0e-15:
            var ratio_sq = (dr_dt * dr_dt) / o_dt_sq
            if ratio_sq < 0.9999:
                char_center = center - center_dt * ((radius * dr_dt) / o_dt_sq)
                char_radius = radius * sqrt(1.0 - ratio_sq)

        # Cross-section unit tangents in the characteristic circle plane (exact perpendicular to N1, N2!)
        var u1_vec = _vec_norm(e1_sol.pos - char_center)
        var u2_vec = _vec_norm(e2_sol.pos - char_center)
        var mid_dir = u1_vec + u2_vec
        var tang1: Vec3d
        var tang2: Vec3d
        if mid_dir.length() > 1.0e-12:
            var m_hat = _vec_norm(mid_dir)
            tang1 = _vec_norm(m_hat - u1_vec * m_hat.dot(u1_vec))
            tang2 = _vec_norm(m_hat - u2_vec * m_hat.dot(u2_vec))
        else:
            var q12 = e2_sol.pos - e1_sol.pos
            tang1 = _vec_norm(q12 - e1_sol.normal * q12.dot(e1_sol.normal))
            tang2 = _vec_norm(
                (e1_sol.pos - e2_sol.pos)
                - e2_sol.normal * (e1_sol.pos - e2_sol.pos).dot(e2_sol.normal)
            )
        # Enforce strict orthogonality to N1, N2
        tang1 = _vec_norm(tang1 - e1_sol.normal * tang1.dot(e1_sol.normal))
        tang2 = _vec_norm(tang2 - e2_sol.normal * tang2.dot(e2_sol.normal))

        var kappa_n1 = e1_sol.normal_curvature(tang1)
        var kappa_n2 = e2_sol.normal_curvature(tang2)

        var self_ratio = radius * sp.curvature
        var retro = (q1_dt.dot(sp.tangent) <= 0.0) or (q2_dt.dot(sp.tangent) <= 0.0)

        res.max_contact_residual = max(res.max_contact_residual, f_norm)
        res.max_tilt_residual = max(res.max_tilt_residual, tilt_res)
        res.max_self_intersection_ratio = max(
            res.max_self_intersection_ratio, self_ratio
        )
        if self_ratio >= 1.0:
            res.has_self_intersection = True
        if retro:
            res.has_retrograde_rail = True

        res.stations.append(
            RollingBallStation(
                t,
                radius,
                dr_dt,
                x[0],
                x[1],
                x[2],
                x[3],
                center,
                center_dt,
                e1_sol.pos,
                e2_sol.pos,
                q1_dt,
                q2_dt,
                e1_sol.normal,
                e2_sol.normal,
                kappa_n1,
                kappa_n2,
                char_center,
                char_radius,
                tang1,
                tang2,
                f_norm,
                tilt_res,
                sp.curvature,
                self_ratio,
                retro,
            )
        )

    return res^


# ---------------------------------------------------------------------------
# Exact Analytical Cox-de Boor Basis + 1st/2nd Derivatives & NURBS Eval D2
# ---------------------------------------------------------------------------


def _bspline_basis_d2(
    degree: Int, u: Float64, knots: List[Float64], num_ctrl: Int
) -> Tuple[List[Float64], List[Float64], List[Float64]]:
    """Evaluates exact Cox-de Boor basis `N`, `N'`, and `N''` for all `num_ctrl` functions."""
    var n = num_ctrl
    var b0 = List[Float64](length=n, fill=0.0)
    var b1 = List[Float64](length=n, fill=0.0)
    var b2 = List[Float64](length=n, fill=0.0)
    if n <= 0 or degree < 0 or len(knots) != n + degree + 1:
        return (b0^, b1^, b2^)

    var u_min = knots[degree]
    var u_max = knots[n]
    var uc = _clamp64(u, u_min, u_max)

    # Store triangular table N_table[p][i] for p = 0..degree
    var table = List[List[Float64]]()
    var row0 = List[Float64](length=n, fill=0.0)
    for i in range(n):
        var k0 = knots[i]
        var k1 = knots[i + 1]
        if (uc >= k0 and uc < k1) or (uc == u_max and k1 == u_max and k0 < k1):
            row0[i] = 1.0
    var sum0 = 0.0
    for i in range(n):
        sum0 += row0[i]
    if sum0 == 0.0:
        row0[n - 1] = 1.0
    table.append(row0^)

    for p in range(1, degree + 1):
        var cur = List[Float64](length=n, fill=0.0)
        for i in range(n):
            var t1 = 0.0
            var d1 = knots[i + p] - knots[i]
            if d1 > 1.0e-15:
                t1 = ((uc - knots[i]) / d1) * table[p - 1][i]
            var t2 = 0.0
            if i + 1 < n:
                var d2 = knots[i + p + 1] - knots[i + 1]
                if d2 > 1.0e-15:
                    t2 = ((knots[i + p + 1] - uc) / d2) * table[p - 1][i + 1]
            cur[i] = t1 + t2
        table.append(cur^)

    for i in range(n):
        b0[i] = table[degree][i]

    if degree >= 1:
        var p = degree
        var pf = Float64(p)
        for i in range(n):
            var t1 = 0.0
            var d1 = knots[i + p] - knots[i]
            if d1 > 1.0e-15:
                t1 = (pf / d1) * table[p - 1][i]
            var t2 = 0.0
            if i + 1 < n:
                var d2 = knots[i + p + 1] - knots[i + 1]
                if d2 > 1.0e-15:
                    t2 = (pf / d2) * table[p - 1][i + 1]
            b1[i] = t1 - t2

    if degree >= 2:
        # First compute derivatives of degree (p - 1)
        var pm1 = degree - 1
        var pm1f = Float64(pm1)
        var d1_prev = List[Float64](length=n, fill=0.0)
        for i in range(n):
            var t1 = 0.0
            var d1 = knots[i + pm1] - knots[i]
            if d1 > 1.0e-15:
                t1 = (pm1f / d1) * table[pm1 - 1][i]
            var t2 = 0.0
            if i + 1 < n:
                var d2 = knots[i + pm1 + 1] - knots[i + 1]
                if d2 > 1.0e-15:
                    t2 = (pm1f / d2) * table[pm1 - 1][i + 1]
            d1_prev[i] = t1 - t2

        var p = degree
        var pf = Float64(p)
        for i in range(n):
            var t1 = 0.0
            var d1 = knots[i + p] - knots[i]
            if d1 > 1.0e-15:
                t1 = (pf / d1) * d1_prev[i]
            var t2 = 0.0
            if i + 1 < n:
                var d2 = knots[i + p + 1] - knots[i + 1]
                if d2 > 1.0e-15:
                    t2 = (pf / d2) * d1_prev[i + 1]
            b2[i] = t1 - t2

    return (b0^, b1^, b2^)


def nurbs_eval_d2(surf: NurbsSurface, u: Float64, v: Float64) -> SurfaceEvalD2:
    """Exact analytical 2nd-order differential evaluation of a rational `NurbsSurface`."""
    var bu = _bspline_basis_d2(surf.degree_u, u, surf.knots_u, surf.num_u)
    var bv = _bspline_basis_d2(surf.degree_v, v, surf.knots_v, surf.num_v)

    var a00 = Vec3d(0.0, 0.0, 0.0)
    var a10 = Vec3d(0.0, 0.0, 0.0)
    var a01 = Vec3d(0.0, 0.0, 0.0)
    var a20 = Vec3d(0.0, 0.0, 0.0)
    var a11 = Vec3d(0.0, 0.0, 0.0)
    var a02 = Vec3d(0.0, 0.0, 0.0)

    var w00 = 0.0
    var w10 = 0.0
    var w01 = 0.0
    var w20 = 0.0
    var w11 = 0.0
    var w02 = 0.0

    for i in range(surf.num_u):
        var nu0 = bu[0][i]
        var nu1 = bu[1][i]
        var nu2 = bu[2][i]
        if nu0 == 0.0 and nu1 == 0.0 and nu2 == 0.0:
            continue
        for j in range(surf.num_v):
            var nv0 = bv[0][j]
            var nv1 = bv[1][j]
            var nv2 = bv[2][j]
            if nv0 == 0.0 and nv1 == 0.0 and nv2 == 0.0:
                continue
            var idx = i * surf.num_v + j
            var wij = surf.weights[idx]
            var pij = surf.control_points[idx] * wij

            var c00 = nu0 * nv0
            var c10 = nu1 * nv0
            var c01 = nu0 * nv1
            var c20 = nu2 * nv0
            var c11 = nu1 * nv1
            var c02 = nu0 * nv2

            a00 = a00 + pij * c00
            a10 = a10 + pij * c10
            a01 = a01 + pij * c01
            a20 = a20 + pij * c20
            a11 = a11 + pij * c11
            a02 = a02 + pij * c02

            w00 += wij * c00
            w10 += wij * c10
            w01 += wij * c01
            w20 += wij * c20
            w11 += wij * c11
            w02 += wij * c02

    var inv_w = 1.0 / max(1.0e-15, w00)
    var pos = a00 * inv_w
    var su = (a10 - pos * w10) * inv_w
    var sv = (a01 - pos * w01) * inv_w
    var suu = (a20 - su * (2.0 * w10) - pos * w20) * inv_w
    var suv = (a11 - su * w01 - sv * w10 - pos * w11) * inv_w
    var svv = (a02 - sv * (2.0 * w01) - pos * w02) * inv_w

    return _finalize_eval_d2(pos, su, sv, suu, suv, svv, 1.0)


# ---------------------------------------------------------------------------
# Global B-Spline Interpolation (Exact Station Lofting in Float64)
# ---------------------------------------------------------------------------


def _make_averaging_knots(params: List[Float64], degree: Int) -> List[Float64]:
    """Piegl & Tiller Eq. 9.8 averaging knot vector for exact interpolation."""
    var n = len(params)
    var m = n + degree + 1
    var knots = List[Float64](capacity=m)
    for _ in range(degree + 1):
        knots.append(params[0])
    for j in range(1, n - degree):
        var s = 0.0
        for i in range(j, j + degree):
            s += params[i]
        knots.append(s / Float64(degree))
    for _ in range(degree + 1):
        knots.append(params[n - 1])
    return knots^


def _solve_dense_nxn(
    n: Int, mat_in: List[Float64], rhs_in: List[Float64], num_rhs: Int
) -> List[Float64]:
    """Solves `A X = B` for dense `n x n` matrix and `num_rhs` RHS columns via partial pivoting."""
    var a = mat_in.copy()
    var b = rhs_in.copy()
    var x = List[Float64](length=n * num_rhs, fill=0.0)

    for col in range(n):
        var piv = col
        var max_v = abs(a[col * n + col])
        for row in range(col + 1, n):
            var v = abs(a[row * n + col])
            if v > max_v:
                max_v = v
                piv = row
        if max_v <= 1.0e-15:
            continue
        if piv != col:
            for c in range(col, n):
                var tmp = a[col * n + c]
                a[col * n + c] = a[piv * n + c]
                a[piv * n + c] = tmp
            for r in range(num_rhs):
                var tb = b[col * num_rhs + r]
                b[col * num_rhs + r] = b[piv * num_rhs + r]
                b[piv * num_rhs + r] = tb
        var inv_p = 1.0 / a[col * n + col]
        for row in range(col + 1, n):
            var factor = a[row * n + col] * inv_p
            if factor == 0.0:
                continue
            a[row * n + col] = 0.0
            for c in range(col + 1, n):
                a[row * n + c] -= factor * a[col * n + c]
            for r in range(num_rhs):
                b[row * num_rhs + r] -= factor * b[col * num_rhs + r]

    for i_rev in range(n):
        var i = n - 1 - i_rev
        var diag = a[i * n + i]
        var inv_d = 1.0 / diag if abs(diag) > 1.0e-15 else 0.0
        for r in range(num_rhs):
            var s = b[i * num_rhs + r]
            for j in range(i + 1, n):
                s -= a[i * n + j] * x[j * num_rhs + r]
            x[i * num_rhs + r] = s * inv_d
    return x^


def _loft_rational_rails(
    params: List[Float64],
    num_v: Int,
    degree_v: Int,
    station_pts: List[Vec3d],
    station_weights: List[Float64],
) -> NurbsSurface:
    """Lofts `M` cross-section Bezier rails (each `num_v` weighted control points) via exact cubic B-spline interpolation."""
    var m = len(params)
    var deg_u = min(5, max(1, m - 1))
    var knots_u = _make_averaging_knots(params, deg_u)

    var knots_v = List[Float64](capacity=num_v + degree_v + 1)
    for _ in range(degree_v + 1):
        knots_v.append(0.0)
    for _ in range(degree_v + 1):
        knots_v.append(1.0)

    # Assemble M x M collocation matrix A[k, i] = N_{i, deg_u}(params[k])
    var mat = List[Float64](length=m * m, fill=0.0)
    for k in range(m):
        var basis = _bspline_basis_d2(deg_u, params[k], knots_u, m)[0].copy()
        for i in range(m):
            mat[k * m + i] = basis[i]

    # Solve homogeneous coordinates (w*x, w*y, w*z, w) for all num_v rails simultaneously
    var num_rhs = num_v * 4
    var rhs = List[Float64](length=m * num_rhs, fill=0.0)
    for k in range(m):
        for j in range(num_v):
            var idx = k * num_v + j
            var w = station_weights[idx]
            var p = station_pts[idx]
            var base = k * num_rhs + j * 4
            rhs[base] = p.x * w
            rhs[base + 1] = p.y * w
            rhs[base + 2] = p.z * w
            rhs[base + 3] = w

    var sol = _solve_dense_nxn(m, mat, rhs, num_rhs)

    var surf = NurbsSurface(deg_u, degree_v)
    surf.num_u = m
    surf.num_v = num_v
    surf.knots_u = knots_u^
    surf.knots_v = knots_v^
    surf.control_points = List[Vec3d](capacity=m * num_v)
    surf.weights = List[Float64](capacity=m * num_v)

    for i in range(m):
        for j in range(num_v):
            var base = i * num_rhs + j * 4
            var w = sol[base + 3]
            var w_safe = max(1.0e-6, w)
            var inv_w = 1.0 / w_safe
            surf.control_points.append(
                Vec3d(
                    sol[base] * inv_w,
                    sol[base + 1] * inv_w,
                    sol[base + 2] * inv_w,
                )
            )
            surf.weights.append(w_safe)

    return surf^


# ---------------------------------------------------------------------------
# Cross-Section Builders: G1 Rational Circular Arc & Class-A G2 Degree-5
# ---------------------------------------------------------------------------


def build_fillet_g1_nurbs(rb: RollingBallResult) -> NurbsSurface:
    """Builds a G1 exact rational quadratic circular-arc lofted NURBS fillet surface (`w1 = cos(alpha/2)`)."""
    var m = len(rb.stations)
    if m < 2:
        return NurbsSurface(1, 2)

    var params = List[Float64](capacity=m)
    var pts = List[Vec3d](capacity=m * 3)
    var wts = List[Float64](capacity=m * 3)

    for k in range(m):
        ref st = rb.stations[k]
        params.append(st.t)
        var u1 = _vec_norm(st.q1 - st.char_center)
        var u2 = _vec_norm(st.q2 - st.char_center)
        var cos_a = _clamp64(u1.dot(u2), -0.999999, 0.999999)
        var half_a = 0.5 * acos(cos_a)
        var w1 = max(1.0e-4, cos(half_a))
        var mid_dir = _vec_norm(u1 + u2)
        var b1 = st.char_center + mid_dir * (st.char_radius / w1)

        pts.append(st.q1)
        pts.append(b1)
        pts.append(st.q2)
        wts.append(1.0)
        wts.append(w1)
        wts.append(1.0)

    return _loft_rational_rails(params, 3, 2, pts, wts)


def build_fillet_g2_nurbs(
    rb: RollingBallResult,
    lambda_ratio: Float64 = 0.40,
    mu_ratio: Float64 = 0.45,
) -> NurbsSurface:
    """Builds a Class-A G2 degree-5 curvature-matching NURBS fillet surface.

    At every station, constructs the degree-5 Bezier cross-section `[b0, b1, b2, b3, b4, b5]`
    matching both adjacent surface tangents AND normal curvatures `kappa_n1, kappa_n2` via:
      `(b2 - b1) . N1 = (5 / 4) * lambda1^2 * kappa_n1`
      `(b3 - b4) . N2 = (5 / 4) * lambda2^2 * kappa_n2`
    """
    var m = len(rb.stations)
    if m < 2:
        return NurbsSurface(1, 5)

    var params = List[Float64](capacity=m)
    var pts = List[Vec3d](capacity=m * 6)
    var wts = List[Float64](capacity=m * 6)

    for k in range(m):
        ref st = rb.stations[k]
        params.append(st.t)

        var u1 = _vec_norm(st.q1 - st.char_center)
        var u2 = _vec_norm(st.q2 - st.char_center)
        var cos_a = _clamp64(u1.dot(u2), -0.999999, 0.999999)
        var half_a = 0.5 * acos(cos_a)
        var shoulder = st.char_radius * sin(half_a) / max(1.0e-4, cos(half_a))

        var lam1 = lambda_ratio * shoulder
        var mu1 = mu_ratio * shoulder
        var lam2 = lambda_ratio * shoulder
        var mu2 = mu_ratio * shoulder

        var b0 = st.q1
        var b5 = st.q2
        var b1 = b0 + st.tangent1 * lam1
        var b4 = b5 + st.tangent2 * lam2

        # Exact Class-A G2 normal-curvature matching offsets:
        # B''(0) . N1 / ||B'(0)||^2 = (20 * (b2 - b1) . N1) / (25 * lam1^2) = kappa_n1
        # => (b2 - b1) . N1 = (5 / 4) * lam1^2 * kappa_n1
        var g2_off1 = 1.25 * lam1 * lam1 * st.kappa_n1
        var g2_off2 = 1.25 * lam2 * lam2 * st.kappa_n2

        var b2 = b1 + st.tangent1 * mu1 + st.n1 * g2_off1
        var b3 = b4 + st.tangent2 * mu2 + st.n2 * g2_off2

        pts.append(b0)
        pts.append(b1)
        pts.append(b2)
        pts.append(b3)
        pts.append(b4)
        pts.append(b5)
        for _ in range(6):
            wts.append(1.0)

    return _loft_rational_rails(params, 6, 5, pts, wts)


# ---------------------------------------------------------------------------
# Class-A Continuity Analyzer (G0 / G1 / G2)
# ---------------------------------------------------------------------------


@fieldwise_init
struct ContinuityReport(Copyable, ImplicitlyCopyable, Movable):
    """Exact Class-A boundary continuity metrics along fillet edges `v=0` and `v=1`."""

    var max_g0_gap: Float64
    var max_g1_angle_deg: Float64
    var max_g2_rel_pct: Float64
    var max_g2_abs_err: Float64
    var samples_checked: Int


def measure_continuity_g0_g1_g2(
    fillet: NurbsSurface,
    s1: FilletSurface,
    s2: FilletSurface,
    rb: RollingBallResult,
    num_samples: Int = 41,
) -> ContinuityReport:
    """Measures exact max G0 gap, max G1 normal angle (deg), and max G2 relative curvature jump (%)."""
    var rep = ContinuityReport(0.0, 0.0, 0.0, 0.0, 0)
    if not fillet.is_valid() or len(rb.stations) < 2:
        return rep

    var ns = max(3, num_samples)
    var u_min = fillet.knots_u[fillet.degree_u]
    var u_max = fillet.knots_u[fillet.num_u]
    var v_min = fillet.knots_v[fillet.degree_v]
    var v_max = fillet.knots_v[fillet.num_v]

    # Determine consistent fillet surface normal orientation sign against S1 at midpoint
    var mid_u = 0.5 * (u_min + u_max)
    var mid_f = nurbs_eval_d2(fillet, mid_u, v_min)
    var mid_uv1 = s1.project_point(mid_f.pos)
    var mid_e1 = s1.eval_d2(mid_uv1[0], mid_uv1[1])
    var orient = 1.0 if mid_f.normal.dot(mid_e1.normal) >= 0.0 else -1.0

    # Reference radius for relative curvature normalization on flat/zero-curvature surfaces
    var r_sum = 0.0
    for k in range(len(rb.stations)):
        r_sum += rb.stations[k].radius
    var r_ref = max(1.0e-6, r_sum / Float64(len(rb.stations)))
    var k_ref = 1.0 / r_ref

    var u1_hint = rb.stations[0].u1
    var v1_hint = rb.stations[0].v1
    var u2_hint = rb.stations[0].u2
    var v2_hint = rb.stations[0].v2

    for i in range(ns):
        var t = Float64(i) / Float64(ns - 1)
        var u = u_min + (u_max - u_min) * t

        # --- Side 1 (v = v_min) against S1 ---
        var f1 = nurbs_eval_d2(fillet, u, v_min)
        var uv1 = s1.project_point(f1.pos, u1_hint, v1_hint)
        u1_hint = uv1[0]
        v1_hint = uv1[1]
        var e1 = s1.eval_d2(uv1[0], uv1[1])

        var g0_1 = (f1.pos - e1.pos).length()
        var n_f1 = f1.normal * orient
        var dot1 = _clamp64(n_f1.dot(e1.normal), -1.0, 1.0)
        var g1_1 = acos(dot1) * _RAD_TO_DEG

        var sv1_len_sq = f1.sv.dot(f1.sv)
        var k_f1 = f1.svv.dot(n_f1) / max(1.0e-24, sv1_len_sq)
        var k_s1 = e1.normal_curvature(_vec_norm(f1.sv))
        var g2_abs1 = abs(k_f1 - k_s1)
        var g2_rel1 = 100.0 * g2_abs1 / max(abs(k_s1), k_ref)

        # --- Side 2 (v = v_max) against S2 ---
        var f2 = nurbs_eval_d2(fillet, u, v_max)
        var uv2 = s2.project_point(f2.pos, u2_hint, v2_hint)
        u2_hint = uv2[0]
        v2_hint = uv2[1]
        var e2 = s2.eval_d2(uv2[0], uv2[1])

        var g0_2 = (f2.pos - e2.pos).length()
        var n_f2 = f2.normal * orient
        var dot2 = _clamp64(n_f2.dot(e2.normal), -1.0, 1.0)
        var g1_2 = acos(dot2) * _RAD_TO_DEG

        var sv2_len_sq = f2.sv.dot(f2.sv)
        var k_f2 = f2.svv.dot(n_f2) / max(1.0e-24, sv2_len_sq)
        var k_s2 = e2.normal_curvature(_vec_norm(f2.sv))
        var g2_abs2 = abs(k_f2 - k_s2)
        var g2_rel2 = 100.0 * g2_abs2 / max(abs(k_s2), k_ref)

        rep.max_g0_gap = max(rep.max_g0_gap, max(g0_1, g0_2))
        rep.max_g1_angle_deg = max(rep.max_g1_angle_deg, max(g1_1, g1_2))
        rep.max_g2_abs_err = max(rep.max_g2_abs_err, max(g2_abs1, g2_abs2))
        rep.max_g2_rel_pct = max(rep.max_g2_rel_pct, max(g2_rel1, g2_rel2))
        rep.samples_checked += 2

    return rep


# ---------------------------------------------------------------------------
# Curved-Edge Rolling-Ball G2 Fillet on `TrimmedBRepSolid` + GPU Kernel #1
# ---------------------------------------------------------------------------


struct TrimmedFilletReport(Copyable, Movable):
    """Output solid, G2 fillet NURBS patch, continuity metrics, GPU audit, and mesh audit."""

    var solid: TrimmedBRepSolid
    var fillet_patch: NurbsSurface3D
    var max_g0: Float64
    var max_g1_deg: Float64
    var max_g2_pct: Float64
    var used_gpu: Bool
    var gpu_max_diff: Float64
    var open_edges: Int
    var non_manifold: Int
    var volume: Float64
    var success: Bool
    var error_msg: String

    def __init__(out self):
        self.solid = TrimmedBRepSolid()
        self.fillet_patch = NurbsSurface3D()
        self.max_g0 = 0.0
        self.max_g1_deg = 0.0
        self.max_g2_pct = 0.0
        self.used_gpu = False
        self.gpu_max_diff = 0.0
        self.open_edges = 0
        self.non_manifold = 0
        self.volume = 0.0
        self.success = True
        self.error_msg = ""

    def __init__(out self, *, copy: Self):
        self.solid = copy.solid.copy()
        self.fillet_patch = copy.fillet_patch.copy()
        self.max_g0 = copy.max_g0
        self.max_g1_deg = copy.max_g1_deg
        self.max_g2_pct = copy.max_g2_pct
        self.used_gpu = copy.used_gpu
        self.gpu_max_diff = copy.gpu_max_diff
        self.open_edges = copy.open_edges
        self.non_manifold = copy.non_manifold
        self.volume = copy.volume
        self.success = copy.success
        self.error_msg = copy.error_msg


def _make_failed_fillet_report(
    solid: TrimmedBRepSolid, msg: String
) raises -> TrimmedFilletReport:
    """Build an explicit failure `TrimmedFilletReport` preserving the input solid untouched."""
    var rep = TrimmedFilletReport()
    rep.success = False
    rep.error_msg = msg
    rep.solid = solid.copy()
    if len(solid.faces) > 0:
        var m = tessellate_trimmed_brep_watertight(solid, 0.015)
        rep.open_edges = m.open_edges
        rep.non_manifold = m.non_manifold_edges
        rep.volume = m.volume
    return rep^


def _collect_face_edge_ids(face: TrimmedFace) -> List[Int]:
    var ids = List[Int]()
    for ci in range(len(face.outer_loop.coedges)):
        ids.append(face.outer_loop.coedges[ci].edge_id)
    for hi in range(len(face.inner_loops)):
        for ci in range(len(face.inner_loops[hi].coedges)):
            ids.append(face.inner_loops[hi].coedges[ci].edge_id)
    return ids^


def _sample_face_boundary_pts_3d(face: TrimmedFace, n_per_loop: Int = 24) -> List[Vec3d]:
    var pts = List[Vec3d]()
    var opoly = face.outer_loop.sample_polygon(n_per_loop)
    for k in range(len(opoly)):
        pts.append(face.eval_point(opoly[k].u, opoly[k].v))
    for hi in range(len(face.inner_loops)):
        var hpoly = face.inner_loops[hi].sample_polygon(n_per_loop)
        for k in range(len(hpoly)):
            pts.append(face.eval_point(hpoly[k].u, hpoly[k].v))
    return pts^


def _faces_are_adjacent_or_intersecting(
    solid: TrimmedBRepSolid, fi_a: Int, fi_b: Int
) -> Bool:
    """Verify two faces share a topological edge or meet geometrically within 2e-3."""
    var eids_a = _collect_face_edge_ids(solid.faces[fi_a])
    var eids_b = _collect_face_edge_ids(solid.faces[fi_b])
    for ia in range(len(eids_a)):
        for ib in range(len(eids_b)):
            if eids_a[ia] == eids_b[ib]:
                return True

    # Geometric boundary proximity fallback (handles split seams or unmerged coincident edges)
    var pts_a = _sample_face_boundary_pts_3d(solid.faces[fi_a], 24)
    var pts_b = _sample_face_boundary_pts_3d(solid.faces[fi_b], 24)
    var tol_sq = 2.0e-3 * 2.0e-3
    for ia in range(len(pts_a)):
        for ib in range(len(pts_b)):
            if vec3d_dist_sq(pts_a[ia], pts_b[ib]) <= tol_sq:
                return True
    return False


def _copy_face_into_solid_remapped(
    src: TrimmedBRepSolid,
    fi: Int,
    mut dst: TrimmedBRepSolid,
):
    """Copy untouched face `src.faces[fi]` and its edges/vertices into `dst`."""
    var f = src.faces[fi].copy()
    for ci in range(len(f.outer_loop.coedges)):
        var old_eid = f.outer_loop.coedges[ci].edge_id
        if old_eid >= 0 and old_eid < len(src.edges):
            var e = src.edges[old_eid].copy()
            var nv0 = dst.add_vertex(src.vertices[e.v0], 1.0e-6)
            var nv1 = dst.add_vertex(src.vertices[e.v1], 1.0e-6)
            var new_eid = dst.add_edge(nv0, nv1, e.curve_3d, e.is_degenerate)
            f.outer_loop.coedges[ci].edge_id = new_eid
    for hi in range(len(f.inner_loops)):
        for ci in range(len(f.inner_loops[hi].coedges)):
            var old_eid = f.inner_loops[hi].coedges[ci].edge_id
            if old_eid >= 0 and old_eid < len(src.edges):
                var e = src.edges[old_eid].copy()
                var nv0 = dst.add_vertex(src.vertices[e.v0], 1.0e-6)
                var nv1 = dst.add_vertex(src.vertices[e.v1], 1.0e-6)
                var new_eid = dst.add_edge(nv0, nv1, e.curve_3d, e.is_degenerate)
                f.inner_loops[hi].coedges[ci].edge_id = new_eid
    dst.faces.append(f^)
    var tag = src.face_tags[fi] if fi < len(src.face_tags) else Int32(len(dst.faces) - 1)
    var orig = src.face_origins[fi] if fi < len(src.face_origins) else ("preserved:" + String(fi))
    dst.face_tags.append(tag)
    dst.face_origins.append(orig)


def _copy_inner_loops_into_face(
    src: TrimmedBRepSolid,
    src_fi: Int,
    target_surf: AnalyticSurf3D,
    u_lo: Float64,
    u_hi: Float64,
    mut dst: TrimmedBRepSolid,
    mut target_face: TrimmedFace,
):
    """Preserve inner hole loops from `src.faces[src_fi]` onto rebuilt `target_face`."""
    ref sf = src.faces[src_fi]
    for hi in range(len(sf.inner_loops)):
        var new_hl = UVLoop(False)
        for ci in range(len(sf.inner_loops[hi].coedges)):
            var ce = sf.inner_loops[hi].coedges[ci].copy()
            var old_eid = ce.edge_id
            if old_eid >= 0 and old_eid < len(src.edges):
                var e = src.edges[old_eid].copy()
                var nv0 = dst.add_vertex(src.vertices[e.v0], 1.0e-6)
                var nv1 = dst.add_vertex(src.vertices[e.v1], 1.0e-6)
                var new_eid = dst.add_edge(nv0, nv1, e.curve_3d, e.is_degenerate)
                var pc_re = _fit_uv_pcurve_on_analytic(target_surf, e.curve_3d, u_lo, u_hi, 25)
                new_hl.add_coedge(CoEdge(new_eid, e.curve_3d, pc_re, ce.same_sense))
        if len(new_hl.coedges) > 0:
            target_face.add_inner_loop(new_hl)


def _nurbs_to_nurbs3d(s: NurbsSurface) -> NurbsSurface3D:
    """Convert `brep.NurbsSurface` into homogeneous `geom_kernel.NurbsSurface3D`."""
    var cpts = List[Vec4d](capacity=s.num_u * s.num_v)
    for i in range(s.num_u * s.num_v):
        cpts.append(Vec4d.from_point_weight(s.control_points[i], s.weights[i]))
    return NurbsSurface3D(
        s.degree_u, s.degree_v, s.knots_u, s.knots_v, s.num_u, s.num_v, cpts
    )


def _pack_bezier_patch_f32(bp: BezierPatch, mut dst: List[Float32]):
    """Pack a 4x4 rational bicubic `BezierPatch` as 64 Float32 values `(px, py, pz, w)` for GPU Kernel #1."""
    for i in range(4):
        for j in range(4):
            var cp = bp.ctrl_pts[i * 4 + j]
            var p = cp.to_vec3d()
            dst.append(Float32(p.x))
            dst.append(Float32(p.y))
            dst.append(Float32(p.z))
            dst.append(Float32(cp.w))


def _fit_bicubic_nurbs_from_surface(
    surf: NurbsSurface3D, nu_samples: Int = 13, nv_samples: Int = 7
) -> NurbsSurface3D:
    """Fit an exact interpolating bicubic `(3, 3)` `NurbsSurface3D` over `surf`'s domain."""
    var nu = max(4, nu_samples)
    var nv = max(4, nv_samples)
    var du = surf.domain_u()
    var dv = surf.domain_v()
    var u_params = List[Float64](capacity=nu)
    var v_params = List[Float64](capacity=nv)
    for i in range(nu):
        u_params.append(Float64(i) / Float64(nu - 1))
    for j in range(nv):
        v_params.append(Float64(j) / Float64(nv - 1))

    var ku = make_averaged_knots(u_params, 3)
    var kv = make_averaged_knots(v_params, 3)

    var mat_u = List[Float64](length=nu * nu, fill=0.0)
    for row in range(nu):
        var sp = find_span(nu - 1, 3, u_params[row], ku)
        var N = basis_funs(sp, u_params[row], 3, ku)
        for r in range(4):
            mat_u[row * nu + (sp - 3 + r)] = N[r]

    var mat_v = List[Float64](length=nv * nv, fill=0.0)
    for row in range(nv):
        var sp = find_span(nv - 1, 3, v_params[row], kv)
        var N = basis_funs(sp, v_params[row], 3, kv)
        for r in range(4):
            mat_v[row * nv + (sp - 3 + r)] = N[r]

    var rhs_u = List[Float64](length=nu * nv * 3, fill=0.0)
    for i in range(nu):
        var su = du.u + (du.v - du.u) * u_params[i]
        for j in range(nv):
            var sv = dv.u + (dv.v - dv.u) * v_params[j]
            var pt = surf.eval_point(su, sv)
            var off = i * (nv * 3) + j * 3
            rhs_u[off + 0] = pt.x
            rhs_u[off + 1] = pt.y
            rhs_u[off + 2] = pt.z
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
    return NurbsSurface3D(3, 3, ku, kv, nu, nv, cpts)


def _eval_fillet_patch_on_gpu(
    surf: NurbsSurface3D, grid_k: Int = 9
) raises -> Tuple[Bool, Float64]:
    """Decompose fillet surface into bicubic Bezier patches and evaluate D0+N+K+H via MAX 26.8 GPU Kernel #1."""
    var cubic = _fit_bicubic_nurbs_from_surface(surf, 13, 7)
    var bpatches = cubic.decompose_bezier()
    var n_patches = len(bpatches)
    if n_patches == 0:
        return (False, 0.0)

    var packed = List[Float32](capacity=n_patches * 64)
    for p in range(n_patches):
        _pack_bezier_patch_f32(bpatches[p], packed)

    var k = max(3, grid_k)
    var gpu_res = eval_nurbs_grid_gpu(packed, n_patches, k, force_cpu=False)
    var cpu_res = eval_nurbs_grid_gpu(packed, n_patches, k, force_cpu=True)

    var max_diff = 0.0
    var n_vals = min(len(gpu_res[1]), len(cpu_res[1]))
    for i in range(n_vals):
        var d = abs(Float64(gpu_res[1][i]) - Float64(cpu_res[1][i]))
        if d > max_diff:
            max_diff = d
    return (gpu_res[0], max_diff)


def _extract_iso_u_curve(surf: NurbsSurface3D, i_row: Int) -> NurbsCurve3D:
    """Extract exact boundary iso-curve at control row `i_row` (varying `v`)."""
    var cpts = List[Vec4d](capacity=surf.num_v)
    for j in range(surf.num_v):
        cpts.append(surf.ctrl_pts[i_row * surf.num_v + j])
    return NurbsCurve3D(surf.deg_v, surf.knots_v, cpts)


def _extract_iso_v_curve(surf: NurbsSurface3D, j_col: Int) -> NurbsCurve3D:
    """Extract exact boundary iso-curve at control column `j_col` (varying `u`)."""
    var cpts = List[Vec4d](capacity=surf.num_u)
    for i in range(surf.num_u):
        cpts.append(surf.ctrl_pts[i * surf.num_v + j_col])
    return NurbsCurve3D(surf.deg_u, surf.knots_u, cpts)


def _fit_uv_pcurve_on_analytic(
    surf: AnalyticSurf3D,
    curve_3d: NurbsCurve3D,
    u_lo: Float64,
    u_hi: Float64,
    n_samples: Int = 33,
) -> PCurve2D:
    """Fit an exact same-parameter 2D `PCurve2D` on `surf` matching `curve_3d` over its domain."""
    var dom = curve_3d.domain()
    var m = max(5, n_samples)
    var pts = List[UVVec2d](capacity=m)
    var params = List[Float64](capacity=m)
    var is_periodic_u = (surf.kind == SURFACE_CYLINDER or surf.kind == SURFACE_CONE)
    var mid_target = 0.5 * (u_lo + u_hi)

    for i in range(m):
        var frac = Float64(i) / Float64(m - 1)
        var t = dom.u + (dom.v - dom.u) * frac
        var p3 = curve_3d.eval_point(t)
        var uv = surf.project(p3)
        if is_periodic_u:
            if i == 0:
                while uv.u < mid_target - GEOM_PI:
                    uv.u += GEOM_TAU
                while uv.u > mid_target + GEOM_PI:
                    uv.u -= GEOM_TAU
            else:
                var prev_u = pts[i - 1].u
                while uv.u - prev_u > GEOM_PI:
                    uv.u -= GEOM_TAU
                while uv.u - prev_u < -GEOM_PI:
                    uv.u += GEOM_TAU
        pts.append(uv)
        params.append(t)

    if is_periodic_u and m > 0:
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
    var knots = make_averaged_knots(params, p)
    var mat = List[Float64](length=m * m, fill=0.0)
    var rhs = List[Float64](length=m * 2, fill=0.0)
    for row in range(m):
        var t = params[row]
        var sp = find_span(m - 1, p, t, knots)
        var N = basis_funs(sp, t, p, knots)
        for j in range(p + 1):
            mat[row * m + (sp - p + j)] = N[j]
        rhs[row * 2 + 0] = pts[row].u
        rhs[row * 2 + 1] = pts[row].v
    var sol = solve_linear_multi_rhs(mat, rhs, m, 2)
    var cpts = List[Vec3d](capacity=m)
    for i in range(m):
        cpts.append(Vec3d(sol[i * 2 + 0], sol[i * 2 + 1], 1.0))
    return PCurve2D(NurbsCurve2D(p, knots, cpts), dom.u, dom.v)


def _face_uv_bounds_local(face: TrimmedFace) -> Tuple[UVVec2d, UVVec2d]:
    var poly = face.outer_loop.sample_polygon(16)
    if len(poly) == 0:
        return (UVVec2d(0.0, 0.0), UVVec2d(1.0, 1.0))
    var u0 = poly[0].u
    var v0 = poly[0].v
    var u1 = poly[0].u
    var v1 = poly[0].v
    for i in range(1, len(poly)):
        u0 = min(u0, poly[i].u)
        v0 = min(v0, poly[i].v)
        u1 = max(u1, poly[i].u)
        v1 = max(v1, poly[i].v)
    return (UVVec2d(u0, v0), UVVec2d(u1, v1))


def _same_cylinder_surface(a: AnalyticSurf3D, b: AnalyticSurf3D) -> Bool:
    if a.kind != SURFACE_CYLINDER or b.kind != SURFACE_CYLINDER:
        return False
    if abs(a.radius - b.radius) > 1.0e-5:
        return False
    if abs(a.frame.z_dir.dot(b.frame.z_dir)) < 1.0 - 1.0e-6:
        return False
    var diff = b.frame.origin - a.frame.origin
    var perp = diff - a.frame.z_dir * diff.dot(a.frame.z_dir)
    return perp.length() <= 1.0e-5


def _make_nurbs_quad_face(
    surf: NurbsSurface3D,
    same_sense: Bool,
    e_v0: Int,
    e_u1: Int,
    e_v1: Int,
    e_u0: Int,
    c_v0: NurbsCurve3D,
    c_u1: NurbsCurve3D,
    c_v1: NurbsCurve3D,
    c_u0: NurbsCurve3D,
) -> TrimmedFace:
    """Build a `TrimmedFace` over the `[0, 1]^2` UV domain of a clamped `NurbsSurface3D`."""
    var du = surf.domain_u()
    var dv = surf.domain_v()
    var face = TrimmedFace(surf, same_sense)
    var loop = UVLoop(True)
    # CCW UV boundary: v=dv.u (u:0->1), u=du.v (v:0->1), v=dv.v (u:1->0), u=du.u (v:1->0)
    loop.add_coedge(
        CoEdge(
            e_v0,
            c_v0,
            PCurve2D(
                NurbsCurve2D.make_line(UVVec2d(du.u, dv.u), UVVec2d(du.v, dv.u)),
                du.u,
                du.v,
            ),
            True,
        )
    )
    loop.add_coedge(
        CoEdge(
            e_u1,
            c_u1,
            PCurve2D(
                NurbsCurve2D.make_line(UVVec2d(du.v, dv.u), UVVec2d(du.v, dv.v)),
                dv.u,
                dv.v,
            ),
            True,
        )
    )
    loop.add_coedge(
        CoEdge(
            e_v1,
            c_v1,
            PCurve2D(
                NurbsCurve2D.make_line(UVVec2d(du.u, dv.v), UVVec2d(du.v, dv.v)),
                du.u,
                du.v,
            ),
            False,
        )
    )
    loop.add_coedge(
        CoEdge(
            e_u0,
            c_u0,
            PCurve2D(
                NurbsCurve2D.make_line(UVVec2d(du.u, dv.u), UVVec2d(du.u, dv.v)),
                dv.u,
                dv.v,
            ),
            False,
        )
    )
    face.set_outer_loop(loop)
    return face^


def _march_plane_cyl_stations(
    plane_fs: FilletSurface,
    cyl_fs: FilletSurface,
    edge_center: Vec3d,
    cyl_x: Vec3d,
    cyl_y: Vec3d,
    cyl_z: Vec3d,
    cyl_r: Float64,
    rf: Float64,
    sigma_p: Float64,
    sigma_c: Float64,
    theta0: Float64,
    theta1: Float64,
    n_stations: Int,
) -> RollingBallResult:
    """March exact rolling-ball stations around a circular Plane-Cylinder edge in `(cyl_x, cyl_y, cyl_z)`."""
    var res = RollingBallResult()
    res.sigma1 = sigma_p
    res.sigma2 = sigma_c
    var n_st = max(9, n_stations)
    var dth = theta1 - theta0

    # Plane outward normal is `plane_fs.axis * plane_fs.normal_sign`
    var pn = plane_fs.axis * plane_fs.normal_sign
    var radial_sign = cyl_fs.normal_sign  # +1 outer cylinder, -1 bore cylinder
    var r_ball = cyl_r + sigma_c * radial_sign * rf
    var z_ball_off = sigma_p * rf  # shift along pn from edge_center

    for k in range(n_st):
        var t = Float64(k) / Float64(n_st - 1)
        var th = theta0 + dth * t
        var c = cos(th)
        var s = sin(th)
        var er = cyl_x * c + cyl_y * s
        var et = cyl_x * (-s) + cyl_y * c

        var center = edge_center + er * r_ball + pn * z_ball_off
        var q1 = edge_center + er * r_ball  # Contact on plane
        var q2 = edge_center + er * cyl_r + pn * z_ball_off  # Contact on cylinder

        var uv1 = plane_fs.project_point(q1)
        var uv2 = cyl_fs.project_point(q2)
        var e1 = plane_fs.eval_d2(uv1[0], uv1[1])
        var e2 = cyl_fs.eval_d2(uv2[0], uv2[1])

        var o1 = e1.pos + e1.normal * (sigma_p * rf)
        var o2 = e2.pos + e2.normal * (sigma_c * rf)
        var f_res = (o1 - o2).length()

        var center_dt = et * (r_ball * dth)
        var q1_dt = et * (r_ball * dth)
        var q2_dt = et * (cyl_r * dth)

        var u1_v = _vec_norm(q1 - center)
        var u2_v = _vec_norm(q2 - center)
        var m_hat = _vec_norm(u1_v + u2_v)
        var tang1 = _vec_norm(m_hat - u1_v * m_hat.dot(u1_v))
        var tang2 = _vec_norm(m_hat - u2_v * m_hat.dot(u2_v))
        tang1 = _vec_norm(tang1 - e1.normal * tang1.dot(e1.normal))
        tang2 = _vec_norm(tang2 - e2.normal * tang2.dot(e2.normal))

        var kappa_n1 = e1.normal_curvature(tang1)
        var kappa_n2 = e2.normal_curvature(tang2)
        var spine_k = 1.0 / max(1.0e-12, cyl_r)
        var self_r = rf * spine_k

        res.max_contact_residual = max(res.max_contact_residual, f_res)
        res.max_self_intersection_ratio = max(res.max_self_intersection_ratio, self_r)
        res.stations.append(
            RollingBallStation(
                t,
                rf,
                0.0,
                uv1[0],
                uv1[1],
                uv2[0],
                uv2[1],
                center,
                center_dt,
                e1.pos,
                e2.pos,
                q1_dt,
                q2_dt,
                e1.normal,
                e2.normal,
                kappa_n1,
                kappa_n2,
                center,
                rf,
                tang1,
                tang2,
                f_res,
                0.0,
                spine_k,
                self_r,
                False,
            )
        )
    return res^


def _march_tpipe_saddle_stations(
    cyl1_fs: FilletSurface,
    cyl2_fs: FilletSurface,
    o_int: Vec3d,
    ex: Vec3d,
    ey: Vec3d,
    ez: Vec3d,
    r1: Float64,
    r2: Float64,
    rf: Float64,
    phi0: Float64,
    phi1: Float64,
    n_stations: Int,
) -> RollingBallResult:
    """March exact rolling-ball stations around a perpendicular Cylinder-Cylinder Viviani saddle junction.

    Solves `dist(C, axis1) = R1 + R_f` and `dist(C, axis2) = R2 + R_f` analytically with
    exact tangent vectors and Weingarten normal curvatures `kappa_n1, kappa_n2`.
    """
    var res = RollingBallResult()
    res.sigma1 = 1.0
    res.sigma2 = 1.0
    var n_st = max(17, n_stations)
    var dphi = phi1 - phi0
    var r1_off = r1 + rf
    var r2_off = r2 + rf

    for k in range(n_st):
        var t = Float64(k) / Float64(n_st - 1)
        var phi = phi0 + dphi * t
        var c = cos(phi)
        var s = sin(phi)

        # Exact closed-form rolling-ball center satisfying both offset cylinder equations:
        #   yc^2 + zc^2 = (R2 + Rf)^2  and  xc^2 + yc^2 = (R1 + Rf)^2
        var yc = r2_off * c
        var zc = r2_off * s
        var xc = sqrt(max(1.0e-12, r1_off * r1_off - yc * yc))
        var center = o_int + ex * xc + ey * yc + ez * zc

        var n1_ana = (ex * xc + ey * yc) * (1.0 / r1_off)
        var q1_ana = o_int + n1_ana * r1 + ez * zc
        var n2_ana = ey * c + ez * s
        var q2_ana = o_int + ex * xc + n2_ana * r2

        # Exact surface projection & 2nd-order differential evaluation on both cylinders
        var uv1 = cyl1_fs.project_point(q1_ana)
        var uv2 = cyl2_fs.project_point(q2_ana)
        var e1 = cyl1_fs.eval_d2(uv1[0], uv1[1])
        var e2 = cyl2_fs.eval_d2(uv2[0], uv2[1])

        var o1 = e1.pos + e1.normal * rf
        var o2 = e2.pos + e2.normal * rf
        var f_res = (o1 - o2).length()

        var dy_dt = -r2_off * s * dphi
        var dz_dt = r2_off * c * dphi
        var dx_dt = -(yc * dy_dt) / max(1.0e-12, xc)
        var center_dt = ex * dx_dt + ey * dy_dt + ez * dz_dt
        var q1_dt = (ex * dx_dt + ey * dy_dt) * (r1 / r1_off) + ez * dz_dt
        var q2_dt = ex * dx_dt + (ey * (-s) + ez * c) * (r2 * dphi)

        var u1_v = _vec_norm(e1.pos - center)
        var u2_v = _vec_norm(e2.pos - center)
        var m_hat = _vec_norm(u1_v + u2_v)
        var tang1 = _vec_norm(m_hat - u1_v * m_hat.dot(u1_v))
        var tang2 = _vec_norm(m_hat - u2_v * m_hat.dot(u2_v))
        tang1 = _vec_norm(tang1 - e1.normal * tang1.dot(e1.normal))
        tang2 = _vec_norm(tang2 - e2.normal * tang2.dot(e2.normal))

        var kappa_n1 = e1.normal_curvature(tang1)
        var kappa_n2 = e2.normal_curvature(tang2)

        res.max_contact_residual = max(res.max_contact_residual, f_res)
        res.stations.append(
            RollingBallStation(
                t,
                rf,
                0.0,
                uv1[0],
                uv1[1],
                uv2[0],
                uv2[1],
                center,
                center_dt,
                e1.pos,
                e2.pos,
                q1_dt,
                q2_dt,
                e1.normal,
                e2.normal,
                kappa_n1,
                kappa_n2,
                center,
                rf,
                tang1,
                tang2,
                f_res,
                0.0,
                1.0 / max(1.0e-12, r2),
                rf / max(1.0e-12, r2),
                False,
            )
        )
    return res^


def _fillet_plane_cylinder_trimmed(
    solid: TrimmedBRepSolid,
    plane_idx: Int,
    cyl_idx: Int,
    radius: Float64,
    num_stations: Int,
    gpu_grid_k: Int,
) raises -> TrimmedFilletReport:
    """Fillet a 360-degree Plane-Cylinder curved edge (bore rim, cap rim, or boss base) directly on `TrimmedBRepSolid`."""
    var rep = TrimmedFilletReport()
    var out_solid = solid.copy()
    var p_face = out_solid.faces[plane_idx].copy()
    var c_face = out_solid.faces[cyl_idx].copy()
    var p_surf = p_face.analytic_surf
    var c_surf = c_face.analytic_surf

    var pn = p_face.eval_d2(0.0, 0.0).normal
    var c_fr = c_surf.frame
    var cyl_r = c_surf.radius
    var cyl_outward = c_face.same_sense  # False for subtracted bore, True for solid cylinder

    # Validate plane is perpendicular to cylinder axis
    if abs(pn.dot(c_fr.z_dir)) < 0.999:
        return _make_failed_fillet_report(
            solid, "Plane-Cylinder fillet requires plane perpendicular to cylinder axis"
        )

    # Find all cylinder faces belonging to the same geometric cylinder and their v-range
    var cyl_face_indices = List[Int]()
    var v_min_all = 1.0e300
    var v_max_all = -1.0e300
    for fi in range(len(out_solid.faces)):
        if out_solid.faces[fi].use_nurbs:
            continue
        if _same_cylinder_surface(out_solid.faces[fi].analytic_surf, c_surf) and (
            out_solid.faces[fi].same_sense == c_face.same_sense
        ):
            cyl_face_indices.append(fi)
            var uvb = _face_uv_bounds_local(out_solid.faces[fi])
            v_min_all = min(v_min_all, uvb[0].v)
            v_max_all = max(v_max_all, uvb[1].v)

    var cyl_height = v_max_all - v_min_all
    if cyl_height <= 1.0e-6:
        return _make_failed_fillet_report(solid, "Degenerate cylinder height for fillet")
    if radius >= cyl_r - 1.0e-5:
        return _make_failed_fillet_report(
            solid, "Fillet radius must be strictly smaller than cylinder radius"
        )
    if radius >= cyl_height - 1.0e-5:
        return _make_failed_fillet_report(
            solid, "Fillet radius must be strictly smaller than cylinder height"
        )

    var v_plane = (p_surf.frame.origin - c_fr.origin).dot(c_fr.z_dir)
    if min(abs(v_plane - v_min_all), abs(v_plane - v_max_all)) > 1.0e-3:
        return _make_failed_fillet_report(
            solid, "Plane face does not meet cylinder end boundary"
        )

    var edge_center = c_fr.origin + c_fr.z_dir * v_plane
    var v_mid = 0.5 * (v_min_all + v_max_all)
    var cyl_on_neg_pn = ((c_fr.origin + c_fr.z_dir * v_mid - edge_center).dot(pn)) < 0.0
    var trim_at_hi = abs(v_plane - v_max_all) <= abs(v_plane - v_min_all)

    # Check BEFORE mutating whether plane_idx has a matching circular hole OR is truly the circular end cap
    var matched_hole = -1
    for hi in range(len(p_face.inner_loops)):
        var poly = p_face.inner_loops[hi].sample_polygon(16)
        if len(poly) == 0:
            continue
        var max_r_err = 0.0
        for k in range(len(poly)):
            var pt = p_face.eval_point(poly[k].u, poly[k].v)
            var d = pt - edge_center
            var rad = (d - c_fr.z_dir * d.dot(c_fr.z_dir)).length()
            max_r_err = max(max_r_err, abs(rad - cyl_r))
        if max_r_err < 1.0e-3:
            matched_hole = hi
            break

    var outer_matches_cyl = False
    if matched_hole < 0:
        var opoly = p_face.outer_loop.sample_polygon(24)
        if len(opoly) >= 6:
            var max_outer_r_err = 0.0
            for k in range(len(opoly)):
                var pt = p_face.eval_point(opoly[k].u, opoly[k].v)
                var d = pt - edge_center
                var rad = (d - c_fr.z_dir * d.dot(c_fr.z_dir)).length()
                max_outer_r_err = max(max_outer_r_err, abs(rad - cyl_r))
            if max_outer_r_err < 1.0e-3:
                outer_matches_cyl = True
        if not outer_matches_cyl:
            return _make_failed_fillet_report(
                solid,
                "Plane face has no matching circular bore hole or circular end cap for cylinder radius",
            )

    # Determine rolling-ball offset signs:
    # - Convex bore rim or convex outer cylinder top rim: ball inside solid (sigma_p = -1, sigma_c = -1)
    # - Concave boss base: ball outside solid (sigma_p = +1, sigma_c = +1)
    var sigma_p: Float64 = -1.0 if cyl_on_neg_pn else 1.0
    var sigma_c: Float64 = -1.0 if cyl_on_neg_pn else 1.0

    var plane_fs = FilletSurface.plane(edge_center, pn)
    var cyl_fs = FilletSurface.cylinder(c_fr.origin, c_fr.z_dir, cyl_r, cyl_outward)

    var n_half = max(33, num_stations)
    var rb0 = _march_plane_cyl_stations(
        plane_fs, cyl_fs, edge_center, c_fr.x_dir, c_fr.y_dir, c_fr.z_dir,
        cyl_r, radius, sigma_p, sigma_c, 0.0, GEOM_PI, n_half
    )
    var rb1 = _march_plane_cyl_stations(
        plane_fs, cyl_fs, edge_center, c_fr.x_dir, c_fr.y_dir, c_fr.z_dir,
        cyl_r, radius, sigma_p, sigma_c, GEOM_PI, GEOM_TAU, n_half
    )
    var rb_full = _march_plane_cyl_stations(
        plane_fs, cyl_fs, edge_center, c_fr.x_dir, c_fr.y_dir, c_fr.z_dir,
        cyl_r, radius, sigma_p, sigma_c, 0.0, GEOM_TAU, max(65, n_half * 2 - 1)
    )

    var fil0_n = build_fillet_g2_nurbs(rb0)
    var fil1_n = build_fillet_g2_nurbs(rb1)
    var fil_full_n = build_fillet_g2_nurbs(rb_full)

    var cont0 = measure_continuity_g0_g1_g2(fil0_n, plane_fs, cyl_fs, rb0, 41)
    var cont1 = measure_continuity_g0_g1_g2(fil1_n, plane_fs, cyl_fs, rb1, 41)
    rep.max_g0 = max(cont0.max_g0_gap, cont1.max_g0_gap)
    rep.max_g1_deg = max(cont0.max_g1_angle_deg, cont1.max_g1_angle_deg)
    rep.max_g2_pct = max(cont0.max_g2_rel_pct, cont1.max_g2_rel_pct)

    var fil0 = _nurbs_to_nurbs3d(fil0_n)
    var fil1 = _nurbs_to_nurbs3d(fil1_n)
    var fil_full = _nurbs_to_nurbs3d(fil_full_n)
    rep.fillet_patch = fil_full.copy()

    # Wire MAX 26.8 GPU Kernel #1 (`eval_nurbs_grid_gpu`) on the generated G2 fillet patch
    var gpu_audit = _eval_fillet_patch_on_gpu(fil_full, gpu_grid_k)
    rep.used_gpu = gpu_audit[0]
    rep.gpu_max_diff = gpu_audit[1]

    # Determine outward orientation of fillet half-patches against plane normal
    var ev_fil_mid = fil0.eval_d2(0.5, 0.0)
    var fil_sense = ev_fil_mid.normal.dot(pn) >= 0.0

    # Extract exact iso-curve boundary edges from fil0 & fil1
    var c_p0 = _extract_iso_v_curve(fil0, 0)
    var c_p1 = _extract_iso_v_curve(fil1, 0)
    var c_c0 = _extract_iso_v_curve(fil0, fil0.num_v - 1)
    var c_c1 = _extract_iso_v_curve(fil1, fil1.num_v - 1)
    var c_s0 = _extract_iso_u_curve(fil0, 0)
    var c_s1 = _extract_iso_u_curve(fil0, fil0.num_u - 1)

    var vp0 = out_solid.add_vertex(fil0.eval_point(0.0, 0.0), 1.0e-6)
    var vp1 = out_solid.add_vertex(fil0.eval_point(1.0, 0.0), 1.0e-6)
    var vc0 = out_solid.add_vertex(fil0.eval_point(0.0, 1.0), 1.0e-6)
    var vc1 = out_solid.add_vertex(fil0.eval_point(1.0, 1.0), 1.0e-6)

    var e_p0 = out_solid.add_edge(vp0, vp1, c_p0)
    var e_p1 = out_solid.add_edge(vp1, vp0, c_p1)
    var e_c0 = out_solid.add_edge(vc0, vc1, c_c0)
    var e_c1 = out_solid.add_edge(vc1, vc0, c_c1)
    var e_s0 = out_solid.add_edge(vp0, vc0, c_s0)
    var e_s1 = out_solid.add_edge(vp1, vc1, c_s1)

    # Create the 2 G2 NURBS fillet half-collar faces
    var f_fil0 = _make_nurbs_quad_face(
        fil0, fil_sense, e_p0, e_s1, e_c0, e_s0, c_p0, c_s1, c_c0, c_s0
    )
    var f_fil1 = _make_nurbs_quad_face(
        fil1, fil_sense, e_p1, e_s0, e_c1, e_s1, c_p1, c_s0, c_c1, c_s1
    )

    # 1. Trim Plane face `plane_idx` to the exact plane contact rail (e_p0, e_p1)
    var pc_p0 = _fit_uv_pcurve_on_analytic(p_surf, c_p0, -1.0e6, 1.0e6, 33)
    var pc_p1 = _fit_uv_pcurve_on_analytic(p_surf, c_p1, -1.0e6, 1.0e6, 33)

    # Build plane contact loop matching opposite mesh edge sense to fillet face (`fil_sense == True` -> forward)
    var want_plane_ce_sense = (not p_face.same_sense) if fil_sense else p_face.same_sense
    var new_plane_loop = UVLoop(matched_hole < 0)
    if want_plane_ce_sense:
        new_plane_loop.add_coedge(CoEdge(e_p0, c_p0, pc_p0, True))
        new_plane_loop.add_coedge(CoEdge(e_p1, c_p1, pc_p1, True))
    else:
        new_plane_loop.add_coedge(CoEdge(e_p1, c_p1, pc_p1, False))
        new_plane_loop.add_coedge(CoEdge(e_p0, c_p0, pc_p0, False))

    if matched_hole >= 0:
        out_solid.faces[plane_idx].inner_loops[matched_hole] = new_plane_loop^
    elif outer_matches_cyl:
        out_solid.faces[plane_idx].set_outer_loop(new_plane_loop)

    # 2. Trim all cylinder faces belonging to this cylinder back to `v_cyl_rail`
    var v_cyl_rail = (fil0.eval_point(0.0, 1.0) - c_fr.origin).dot(c_fr.z_dir)
    var v_far = v_min_all if trim_at_hi else v_max_all

    # Locate exact far-end seam vertices at u=0 and u=pi from existing cylinder edges
    var p_far0 = c_surf.eval_point(0.0, v_far)
    var p_far1 = c_surf.eval_point(GEOM_PI, v_far)
    var vf0 = out_solid.add_vertex(p_far0, 1.0e-4)
    var vf1 = out_solid.add_vertex(p_far1, 1.0e-4)

    var c_vs0 = NurbsCurve3D.make_line(out_solid.vertices[vf0], out_solid.vertices[vc0])
    var c_vs1 = NurbsCurve3D.make_line(out_solid.vertices[vf1], out_solid.vertices[vc1])
    var e_vs0 = out_solid.add_edge(vf0, vc0, c_vs0)
    var e_vs1 = out_solid.add_edge(vf1, vc1, c_vs1)

    for ci in range(len(cyl_face_indices)):
        var fi = cyl_face_indices[ci]
        var cf = out_solid.faces[fi].copy()
        var uvb = _face_uv_bounds_local(cf)
        var u_mid = 0.5 * (uvb[0].u + uvb[1].u)
        var is_half0 = u_mid < GEOM_PI
        var u_lo = 0.0 if is_half0 else GEOM_PI
        var u_hi = GEOM_PI if is_half0 else GEOM_TAU

        # Keep all untouched far-end boundary coedges verbatim so far plane stays 100% watertight
        var far_coedges = List[CoEdge]()
        for k in range(len(cf.outer_loop.coedges)):
            var ce = cf.outer_loop.coedges[k].copy()
            var pm = ce.pcurve.eval(0.5 * (ce.t0 + ce.t1))
            if abs(pm.v - v_far) <= 1.0e-3:
                far_coedges.append(ce^)

        var e_rail = e_c0 if is_half0 else e_c1
        var c_rail = c_c0.copy() if is_half0 else c_c1.copy()
        var pc_rail = _fit_uv_pcurve_on_analytic(cf.analytic_surf, c_rail, u_lo, u_hi, 33)

        var e_left = e_vs0 if is_half0 else e_vs1
        var c_left = c_vs0.copy() if is_half0 else c_vs1.copy()
        var e_right = e_vs1 if is_half0 else e_vs0
        var c_right = c_vs1.copy() if is_half0 else c_vs0.copy()

        var new_cloop = UVLoop(True)
        if trim_at_hi:
            # Bottom far-end coedges (u_lo -> u_hi)
            for k in range(len(far_coedges)):
                new_cloop.add_coedge(far_coedges[k])
            # Right seam (u_hi, v_far -> v_cyl_rail)
            new_cloop.add_coedge(
                CoEdge(
                    e_right,
                    c_right,
                    PCurve2D(
                        NurbsCurve2D.make_line(UVVec2d(u_hi, v_far), UVVec2d(u_hi, v_cyl_rail)),
                        0.0,
                        1.0,
                    ),
                    True,
                )
            )
            # Top fillet contact rail (u_hi -> u_lo)
            new_cloop.add_coedge(CoEdge(e_rail, c_rail, pc_rail, False))
            # Left seam (u_lo, v_cyl_rail -> v_far)
            new_cloop.add_coedge(
                CoEdge(
                    e_left,
                    c_left,
                    PCurve2D(
                        NurbsCurve2D.make_line(UVVec2d(u_lo, v_far), UVVec2d(u_lo, v_cyl_rail)),
                        0.0,
                        1.0,
                    ),
                    False,
                )
            )
        else:
            # Bottom fillet contact rail (u_lo -> u_hi)
            new_cloop.add_coedge(CoEdge(e_rail, c_rail, pc_rail, True))
            # Right seam (u_hi, v_cyl_rail -> v_far)
            new_cloop.add_coedge(
                CoEdge(
                    e_right,
                    c_right,
                    PCurve2D(
                        NurbsCurve2D.make_line(UVVec2d(u_hi, v_far), UVVec2d(u_hi, v_cyl_rail)),
                        0.0,
                        1.0,
                    ),
                    False,
                )
            )
            # Top far-end coedges (u_hi -> u_lo)
            for k in range(len(far_coedges)):
                new_cloop.add_coedge(far_coedges[k])
            # Left seam (u_lo, v_far -> v_cyl_rail)
            new_cloop.add_coedge(
                CoEdge(
                    e_left,
                    c_left,
                    PCurve2D(
                        NurbsCurve2D.make_line(UVVec2d(u_lo, v_far), UVVec2d(u_lo, v_cyl_rail)),
                        0.0,
                        1.0,
                    ),
                    True,
                )
            )

        out_solid.faces[fi].set_outer_loop(new_cloop)

    # Append the 2 stitched G2 fillet NURBS faces
    out_solid.faces.append(f_fil0^)
    out_solid.faces.append(f_fil1^)
    out_solid.face_tags.append(Int32(len(out_solid.faces) - 2))
    out_solid.face_origins.append("fillet_g2:half0")
    out_solid.face_tags.append(Int32(len(out_solid.faces) - 1))
    out_solid.face_origins.append("fillet_g2:half1")
    out_solid.ensure_face_metadata("fillet")
    out_solid.recompute_aabbs()

    var mesh = tessellate_trimmed_brep_watertight(out_solid, 0.01)
    rep.solid = out_solid^
    rep.open_edges = mesh.open_edges
    rep.non_manifold = mesh.non_manifold_edges
    rep.volume = mesh.volume
    return rep^


def _fillet_tpipe_cylinder_cylinder(
    solid: TrimmedBRepSolid,
    face_idx_a: Int,
    face_idx_b: Int,
    radius: Float64,
    num_stations: Int,
    gpu_grid_k: Int,
) raises -> TrimmedFilletReport:
    """Fillet a perpendicular Cylinder-Cylinder T-Pipe Viviani saddle edge with G2 rolling-ball NURBS collar."""
    var rep = TrimmedFilletReport()
    var sa = solid.faces[face_idx_a].analytic_surf
    var sb = solid.faces[face_idx_b].analytic_surf
    # Ensure s_main has the larger radius R1 >= R2
    var s_main = sa if sa.radius >= sb.radius else sb
    var s_branch = sb if sa.radius >= sb.radius else sa

    var r1 = s_main.radius
    var r2 = s_branch.radius
    var ax1 = vec3d_normalize(s_main.frame.z_dir)
    var ax2 = vec3d_normalize(s_branch.frame.z_dir)

    # Validate near-perpendicular, intersecting (non-skew) axes & valid T-pipe radii
    if abs(ax1.dot(ax2)) >= 0.05:
        return _make_failed_fillet_report(
            solid, "Cylinder-Cylinder T-pipe fillet requires near-perpendicular axes (|ax1.ax2| < 0.05)"
        )
    if r1 <= r2 + 1.0e-5:
        return _make_failed_fillet_report(
            solid, "Cylinder-Cylinder T-pipe fillet requires main radius > branch radius"
        )
    var d_org = s_branch.frame.origin - s_main.frame.origin
    var cross_ax = ax1.cross(ax2)
    var cross_len = cross_ax.length()
    if cross_len <= 1.0e-6:
        return _make_failed_fillet_report(solid, "Cylinder axes are parallel")
    var axis_sep = abs(d_org.dot(cross_ax)) / cross_len
    if axis_sep > 1.0e-3:
        return _make_failed_fillet_report(
            solid, "Cylinder-Cylinder T-pipe fillet requires intersecting non-skew axes"
        )

    # Closest intersection point between the two perpendicular cylinder axes
    var t1 = d_org.dot(ax1)
    var t2 = -d_org.dot(ax2)
    var o_int = ((s_main.frame.origin + ax1 * t1) + (s_branch.frame.origin + ax2 * t2)) * 0.5

    # Determine axial extents of main cylinder (along ax1) and branch cylinder (along ax2) from solid
    var z_lo = 1.0e300
    var z_hi = -1.0e300
    var x_lo = 1.0e300
    var x_hi = -1.0e300
    var face_replaced = List[Bool](length=len(solid.faces), fill=False)
    for fi in range(len(solid.faces)):
        if solid.faces[fi].use_nurbs:
            continue
        var fs = solid.faces[fi].analytic_surf
        var poly = solid.faces[fi].outer_loop.sample_polygon(16)
        if _same_cylinder_surface(fs, s_main):
            face_replaced[fi] = True
            for k in range(len(poly)):
                var p = solid.faces[fi].eval_point(poly[k].u, poly[k].v)
                var zv = (p - o_int).dot(ax1)
                z_lo = min(z_lo, zv)
                z_hi = max(z_hi, zv)
        elif _same_cylinder_surface(fs, s_branch):
            face_replaced[fi] = True
            for k in range(len(poly)):
                var p = solid.faces[fi].eval_point(poly[k].u, poly[k].v)
                var xv = (p - o_int).dot(ax2)
                x_lo = min(x_lo, xv)
                x_hi = max(x_hi, xv)

    var ex = ax2 if abs(x_hi) >= abs(x_lo) else vec3d_neg(ax2)
    var x_max_branch = x_hi if abs(x_hi) >= abs(x_lo) else (-x_lo)
    var ez = ax1
    var ey = vec3d_normalize(ez.cross(ex))

    if (
        x_max_branch <= r1 + radius + 1.0e-4
        or z_lo >= -(r2 + radius) - 1.0e-4
        or z_hi <= (r2 + radius) + 1.0e-4
    ):
        return _make_failed_fillet_report(
            solid, "Fillet radius exceeds T-pipe cylinder axial extent"
        )

    # Identify the 3 planar end caps of the T-pipe so extra untouched faces & cap inner loops are preserved
    var orig_mtop_fi = -1
    var orig_mbot_fi = -1
    var orig_btop_fi = -1
    for fi in range(len(solid.faces)):
        if face_replaced[fi] or solid.faces[fi].use_nurbs:
            continue
        ref f = solid.faces[fi]
        if f.analytic_surf.kind != SURFACE_PLANE:
            continue
        var f_norm = f.eval_d2(0.0, 0.0).normal
        var fo = f.analytic_surf.frame.origin
        if f_norm.dot(ez) > 0.999 and abs((fo - o_int).dot(ez) - z_hi) < 1.0e-3:
            face_replaced[fi] = True
            orig_mtop_fi = fi
        elif f_norm.dot(ez) < -0.999 and abs((fo - o_int).dot(ez) - z_lo) < 1.0e-3:
            face_replaced[fi] = True
            orig_mbot_fi = fi
        elif f_norm.dot(ex) > 0.999 and abs((fo - o_int).dot(ex) - x_max_branch) < 1.0e-3:
            face_replaced[fi] = True
            orig_btop_fi = fi

    # March exact rolling-ball Viviani saddle stations across both halves and full 360 deg
    var cyl1_fs = FilletSurface.cylinder(o_int, ez, r1, True)
    var cyl2_fs = FilletSurface.cylinder(o_int, ex, r2, True)
    var n_half = max(65, num_stations)
    var rb0 = _march_tpipe_saddle_stations(
        cyl1_fs, cyl2_fs, o_int, ex, ey, ez, r1, r2, radius, 0.0, GEOM_PI, n_half
    )
    var rb1 = _march_tpipe_saddle_stations(
        cyl1_fs, cyl2_fs, o_int, ex, ey, ez, r1, r2, radius, GEOM_PI, GEOM_TAU, n_half
    )
    var rb_full = _march_tpipe_saddle_stations(
        cyl1_fs, cyl2_fs, o_int, ex, ey, ez, r1, r2, radius, 0.0, GEOM_TAU, max(97, n_half * 2 - 1)
    )

    var fil0_n = build_fillet_g2_nurbs(rb0)
    var fil1_n = build_fillet_g2_nurbs(rb1)
    var fil_full_n = build_fillet_g2_nurbs(rb_full)

    var cont0 = measure_continuity_g0_g1_g2(fil0_n, cyl1_fs, cyl2_fs, rb0, 41)
    var cont1 = measure_continuity_g0_g1_g2(fil1_n, cyl1_fs, cyl2_fs, rb1, 41)
    rep.max_g0 = max(cont0.max_g0_gap, cont1.max_g0_gap)
    rep.max_g1_deg = max(cont0.max_g1_angle_deg, cont1.max_g1_angle_deg)
    rep.max_g2_pct = max(cont0.max_g2_rel_pct, cont1.max_g2_rel_pct)

    var fil0 = _nurbs_to_nurbs3d(fil0_n)
    var fil1 = _nurbs_to_nurbs3d(fil1_n)
    var fil_full = _nurbs_to_nurbs3d(fil_full_n)
    rep.fillet_patch = fil_full.copy()

    # Wire MAX 26.8 GPU Kernel #1 (`eval_nurbs_grid_gpu`) on the G2 Viviani saddle fillet patch
    var gpu_audit = _eval_fillet_patch_on_gpu(fil_full, gpu_grid_k)
    rep.used_gpu = gpu_audit[0]
    rep.gpu_max_diff = gpu_audit[1]

    # Assemble watertight filleted T-Pipe `TrimmedBRepSolid`
    var out_solid = TrimmedBRepSolid()

    # Canonical frames:
    # Main cylinder: (ex, ey, ez), front half u in [-pi/2, +pi/2], back half u in [pi/2, 3*pi/2]
    var fr_main = Frame3d(o_int, ex, ey, ez)
    var surf_main = AnalyticSurf3D(SURFACE_CYLINDER, fr_main, r1, 0.0, 0.0)
    # Branch cylinder: (ey, ez, ex) right-handed (ey x ez = ex), u = phi in [0, 2*pi], v = x
    var fr_br = Frame3d(o_int, ey, ez, ex)
    var surf_br = AnalyticSurf3D(SURFACE_CYLINDER, fr_br, r2, 0.0, 0.0)

    # Exact iso-curve boundaries of the 2 G2 fillet half-collars
    var c_r1_0 = _extract_iso_v_curve(fil0, 0)
    var c_r1_1 = _extract_iso_v_curve(fil1, 0)
    var c_r2_0 = _extract_iso_v_curve(fil0, fil0.num_v - 1)
    var c_r2_1 = _extract_iso_v_curve(fil1, fil1.num_v - 1)
    var c_fs0 = _extract_iso_u_curve(fil0, 0)
    var c_fs1 = _extract_iso_u_curve(fil0, fil0.num_u - 1)

    var vr1_0 = out_solid.add_vertex(fil0.eval_point(0.0, 0.0), 1.0e-6)
    var vr1_1 = out_solid.add_vertex(fil0.eval_point(1.0, 0.0), 1.0e-6)
    var vr2_0 = out_solid.add_vertex(fil0.eval_point(0.0, 1.0), 1.0e-6)
    var vr2_1 = out_solid.add_vertex(fil0.eval_point(1.0, 1.0), 1.0e-6)

    var e_r1_0 = out_solid.add_edge(vr1_0, vr1_1, c_r1_0)
    var e_r1_1 = out_solid.add_edge(vr1_1, vr1_0, c_r1_1)
    var e_r2_0 = out_solid.add_edge(vr2_0, vr2_1, c_r2_0)
    var e_r2_1 = out_solid.add_edge(vr2_1, vr2_0, c_r2_1)
    var e_fs0 = out_solid.add_edge(vr1_0, vr2_0, c_fs0)
    var e_fs1 = out_solid.add_edge(vr1_1, vr2_1, c_fs1)

    # Check fillet outward normal against cyl1 outward normal at phi=pi/2 (u=0.5, v=0)
    var ev_fm = fil0.eval_d2(0.5, 0.0)
    var n1_mid = vec3d_normalize(
        (ev_fm.p - o_int) - ez * (ev_fm.p - o_int).dot(ez)
    )
    var fil_sense = ev_fm.normal.dot(n1_mid) >= 0.0

    var f_fil0 = _make_nurbs_quad_face(
        fil0, fil_sense, e_r1_0, e_fs1, e_r2_0, e_fs0, c_r1_0, c_fs1, c_r2_0, c_fs0
    )
    var f_fil1 = _make_nurbs_quad_face(
        fil1, fil_sense, e_r1_1, e_fs0, e_r2_1, e_fs1, c_r1_1, c_fs0, c_r2_1, c_fs1
    )

    # Main cylinder vertices & edges (u = -pi/2 and u = +pi/2 seams)
    var vm_b0 = out_solid.add_vertex(surf_main.eval_point(-GEOM_HALF_PI, z_lo), 1.0e-6)
    var vm_b1 = out_solid.add_vertex(surf_main.eval_point(GEOM_HALF_PI, z_lo), 1.0e-6)
    var vm_t0 = out_solid.add_vertex(surf_main.eval_point(-GEOM_HALF_PI, z_hi), 1.0e-6)
    var vm_t1 = out_solid.add_vertex(surf_main.eval_point(GEOM_HALF_PI, z_hi), 1.0e-6)

    var fr_mbot = Frame3d(o_int + ez * z_lo, ex, ey, ez)
    var fr_mtop = Frame3d(o_int + ez * z_hi, ex, ey, ez)
    var cm_b0 = NurbsCurve3D.make_circle_arc(fr_mbot, r1, -GEOM_HALF_PI, GEOM_HALF_PI)
    var cm_b1 = NurbsCurve3D.make_circle_arc(fr_mbot, r1, GEOM_HALF_PI, 1.5 * GEOM_PI)
    var cm_t0 = NurbsCurve3D.make_circle_arc(fr_mtop, r1, -GEOM_HALF_PI, GEOM_HALF_PI)
    var cm_t1 = NurbsCurve3D.make_circle_arc(fr_mtop, r1, GEOM_HALF_PI, 1.5 * GEOM_PI)
    var cm_s0 = NurbsCurve3D.make_line(out_solid.vertices[vm_b0], out_solid.vertices[vm_t0])
    var cm_s1 = NurbsCurve3D.make_line(out_solid.vertices[vm_b1], out_solid.vertices[vm_t1])

    var em_b0 = out_solid.add_edge(vm_b0, vm_b1, cm_b0)
    var em_b1 = out_solid.add_edge(vm_b1, vm_b0, cm_b1)
    var em_t0 = out_solid.add_edge(vm_t0, vm_t1, cm_t0)
    var em_t1 = out_solid.add_edge(vm_t1, vm_t0, cm_t1)
    var em_s0 = out_solid.add_edge(vm_b0, vm_t0, cm_s0)
    var em_s1 = out_solid.add_edge(vm_b1, vm_t1, cm_s1)

    # Main cylinder front half (u in [-pi/2, +pi/2], v in [z_lo, z_hi]) WITH Viviani saddle hole!
    var f_mfront = TrimmedFace(surf_main, True)
    var l_mf = UVLoop(True)
    l_mf.add_coedge(CoEdge(em_b0, cm_b0, _fit_uv_pcurve_on_analytic(surf_main, cm_b0, -GEOM_HALF_PI, GEOM_HALF_PI, 25), True))
    l_mf.add_coedge(CoEdge(em_s1, cm_s1, PCurve2D(NurbsCurve2D.make_line(UVVec2d(GEOM_HALF_PI, z_lo), UVVec2d(GEOM_HALF_PI, z_hi)), 0.0, 1.0), True))
    l_mf.add_coedge(CoEdge(em_t0, cm_t0, _fit_uv_pcurve_on_analytic(surf_main, cm_t0, -GEOM_HALF_PI, GEOM_HALF_PI, 25), False))
    l_mf.add_coedge(CoEdge(em_s0, cm_s0, PCurve2D(NurbsCurve2D.make_line(UVVec2d(-GEOM_HALF_PI, z_lo), UVVec2d(-GEOM_HALF_PI, z_hi)), 0.0, 1.0), False))
    f_mfront.set_outer_loop(l_mf)

    # Inner CW Viviani saddle hole loop on f_mfront (opposite sense to f_fil0/f_fil1)
    var pc_r1_0 = _fit_uv_pcurve_on_analytic(surf_main, c_r1_0, -GEOM_HALF_PI, GEOM_HALF_PI, 41)
    var pc_r1_1 = _fit_uv_pcurve_on_analytic(surf_main, c_r1_1, -GEOM_HALF_PI, GEOM_HALF_PI, 41)
    var hole_main = UVLoop(False)
    if fil_sense:
        hole_main.add_coedge(CoEdge(e_r1_1, c_r1_1, pc_r1_1, False))
        hole_main.add_coedge(CoEdge(e_r1_0, c_r1_0, pc_r1_0, False))
    else:
        hole_main.add_coedge(CoEdge(e_r1_0, c_r1_0, pc_r1_0, True))
        hole_main.add_coedge(CoEdge(e_r1_1, c_r1_1, pc_r1_1, True))
    f_mfront.add_inner_loop(hole_main)

    # Main cylinder back half (u in [pi/2, 3*pi/2], v in [z_lo, z_hi])
    var f_mback = TrimmedFace(surf_main, True)
    var l_mb = UVLoop(True)
    l_mb.add_coedge(CoEdge(em_b1, cm_b1, _fit_uv_pcurve_on_analytic(surf_main, cm_b1, GEOM_HALF_PI, 1.5 * GEOM_PI, 25), True))
    l_mb.add_coedge(CoEdge(em_s0, cm_s0, PCurve2D(NurbsCurve2D.make_line(UVVec2d(1.5 * GEOM_PI, z_lo), UVVec2d(1.5 * GEOM_PI, z_hi)), 0.0, 1.0), True))
    l_mb.add_coedge(CoEdge(em_t1, cm_t1, _fit_uv_pcurve_on_analytic(surf_main, cm_t1, GEOM_HALF_PI, 1.5 * GEOM_PI, 25), False))
    l_mb.add_coedge(CoEdge(em_s1, cm_s1, PCurve2D(NurbsCurve2D.make_line(UVVec2d(GEOM_HALF_PI, z_lo), UVVec2d(GEOM_HALF_PI, z_hi)), 0.0, 1.0), False))
    f_mback.set_outer_loop(l_mb)

    # Main cylinder top & bottom caps
    var s_mtop = AnalyticSurf3D.make_plane_frame(fr_mtop)
    var f_mtop = TrimmedFace(s_mtop, True)
    var l_mtop = UVLoop(True)
    l_mtop.add_coedge(CoEdge(em_t0, cm_t0, _fit_uv_pcurve_on_analytic(s_mtop, cm_t0, -r1, r1, 25), True))
    l_mtop.add_coedge(CoEdge(em_t1, cm_t1, _fit_uv_pcurve_on_analytic(s_mtop, cm_t1, -r1, r1, 25), True))
    f_mtop.set_outer_loop(l_mtop)

    var fr_mbot_out = Frame3d(o_int + ez * z_lo, ex, vec3d_neg(ey), vec3d_neg(ez))
    var s_mbot = AnalyticSurf3D.make_plane_frame(fr_mbot_out)
    var f_mbot = TrimmedFace(s_mbot, True)
    var l_mbot = UVLoop(True)
    l_mbot.add_coedge(CoEdge(em_b1, cm_b1, _fit_uv_pcurve_on_analytic(s_mbot, cm_b1, -r1, r1, 25), False))
    l_mbot.add_coedge(CoEdge(em_b0, cm_b0, _fit_uv_pcurve_on_analytic(s_mbot, cm_b0, -r1, r1, 25), False))
    f_mbot.set_outer_loop(l_mbot)

    # Branch cylinder trimmed back to `e_r2_0, e_r2_1` up to `x = x_max_branch`
    var vbr_t0 = out_solid.add_vertex(surf_br.eval_point(0.0, x_max_branch), 1.0e-6)
    var vbr_t1 = out_solid.add_vertex(surf_br.eval_point(GEOM_PI, x_max_branch), 1.0e-6)
    var fr_btop = Frame3d(o_int + ex * x_max_branch, ey, ez, ex)
    var cbr_t0 = NurbsCurve3D.make_circle_arc(fr_btop, r2, 0.0, GEOM_PI)
    var cbr_t1 = NurbsCurve3D.make_circle_arc(fr_btop, r2, GEOM_PI, GEOM_TAU)
    var cbr_s0 = NurbsCurve3D.make_line(out_solid.vertices[vr2_0], out_solid.vertices[vbr_t0])
    var cbr_s1 = NurbsCurve3D.make_line(out_solid.vertices[vr2_1], out_solid.vertices[vbr_t1])

    var ebr_t0 = out_solid.add_edge(vbr_t0, vbr_t1, cbr_t0)
    var ebr_t1 = out_solid.add_edge(vbr_t1, vbr_t0, cbr_t1)
    var ebr_s0 = out_solid.add_edge(vr2_0, vbr_t0, cbr_s0)
    var ebr_s1 = out_solid.add_edge(vr2_1, vbr_t1, cbr_s1)

    var x_c0 = (out_solid.vertices[vr2_0] - o_int).dot(ex)
    var x_c1 = (out_solid.vertices[vr2_1] - o_int).dot(ex)

    # Branch half 0: u in [0, pi], v in [x_c(u), x_max_branch]
    var f_br0 = TrimmedFace(surf_br, True)
    var l_br0 = UVLoop(True)
    l_br0.add_coedge(CoEdge(e_r2_0, c_r2_0, _fit_uv_pcurve_on_analytic(surf_br, c_r2_0, 0.0, GEOM_PI, 41), True))
    l_br0.add_coedge(CoEdge(ebr_s1, cbr_s1, PCurve2D(NurbsCurve2D.make_line(UVVec2d(GEOM_PI, x_c1), UVVec2d(GEOM_PI, x_max_branch)), 0.0, 1.0), True))
    l_br0.add_coedge(CoEdge(ebr_t0, cbr_t0, _fit_uv_pcurve_on_analytic(surf_br, cbr_t0, 0.0, GEOM_PI, 25), False))
    l_br0.add_coedge(CoEdge(ebr_s0, cbr_s0, PCurve2D(NurbsCurve2D.make_line(UVVec2d(0.0, x_c0), UVVec2d(0.0, x_max_branch)), 0.0, 1.0), False))
    f_br0.set_outer_loop(l_br0)

    # Branch half 1: u in [pi, 2*pi], v in [x_c(u), x_max_branch]
    var f_br1 = TrimmedFace(surf_br, True)
    var l_br1 = UVLoop(True)
    l_br1.add_coedge(CoEdge(e_r2_1, c_r2_1, _fit_uv_pcurve_on_analytic(surf_br, c_r2_1, GEOM_PI, GEOM_TAU, 41), True))
    l_br1.add_coedge(CoEdge(ebr_s0, cbr_s0, PCurve2D(NurbsCurve2D.make_line(UVVec2d(GEOM_TAU, x_c0), UVVec2d(GEOM_TAU, x_max_branch)), 0.0, 1.0), True))
    l_br1.add_coedge(CoEdge(ebr_t1, cbr_t1, _fit_uv_pcurve_on_analytic(surf_br, cbr_t1, GEOM_PI, GEOM_TAU, 25), False))
    l_br1.add_coedge(CoEdge(ebr_s1, cbr_s1, PCurve2D(NurbsCurve2D.make_line(UVVec2d(GEOM_PI, x_c1), UVVec2d(GEOM_PI, x_max_branch)), 0.0, 1.0), False))
    f_br1.set_outer_loop(l_br1)

    # Branch planar end cap (+ex outward)
    var s_btop = AnalyticSurf3D.make_plane_frame(fr_btop)
    var f_btop = TrimmedFace(s_btop, True)
    var l_btop = UVLoop(True)
    l_btop.add_coedge(CoEdge(ebr_t0, cbr_t0, _fit_uv_pcurve_on_analytic(s_btop, cbr_t0, -r2, r2, 25), True))
    l_btop.add_coedge(CoEdge(ebr_t1, cbr_t1, _fit_uv_pcurve_on_analytic(s_btop, cbr_t1, -r2, r2, 25), True))
    f_btop.set_outer_loop(l_btop)

    if orig_mtop_fi >= 0 and len(solid.faces[orig_mtop_fi].inner_loops) > 0:
        _copy_inner_loops_into_face(solid, orig_mtop_fi, s_mtop, -r1, r1, out_solid, f_mtop)
    if orig_mbot_fi >= 0 and len(solid.faces[orig_mbot_fi].inner_loops) > 0:
        _copy_inner_loops_into_face(solid, orig_mbot_fi, s_mbot, -r1, r1, out_solid, f_mbot)
    if orig_btop_fi >= 0 and len(solid.faces[orig_btop_fi].inner_loops) > 0:
        _copy_inner_loops_into_face(solid, orig_btop_fi, s_btop, -r2, r2, out_solid, f_btop)

    out_solid.faces.append(f_mfront^)
    out_solid.faces.append(f_mback^)
    out_solid.faces.append(f_mtop^)
    out_solid.faces.append(f_mbot^)
    out_solid.faces.append(f_br0^)
    out_solid.faces.append(f_br1^)
    out_solid.faces.append(f_btop^)
    out_solid.faces.append(f_fil0^)
    out_solid.faces.append(f_fil1^)
    out_solid.face_tags.append(Int32(0)); out_solid.face_origins.append("tpipe:main_front")
    out_solid.face_tags.append(Int32(1)); out_solid.face_origins.append("tpipe:main_back")
    out_solid.face_tags.append(Int32(2)); out_solid.face_origins.append("tpipe:main_top")
    out_solid.face_tags.append(Int32(3)); out_solid.face_origins.append("tpipe:main_bot")
    out_solid.face_tags.append(Int32(4)); out_solid.face_origins.append("tpipe:branch0")
    out_solid.face_tags.append(Int32(5)); out_solid.face_origins.append("tpipe:branch1")
    out_solid.face_tags.append(Int32(6)); out_solid.face_origins.append("tpipe:branch_cap")
    out_solid.face_tags.append(Int32(7)); out_solid.face_origins.append("tpipe:fillet_g2_half0")
    out_solid.face_tags.append(Int32(8)); out_solid.face_origins.append("tpipe:fillet_g2_half1")

    # Preserve any additional untouched faces from input `solid` (e.g. inner bores, extra flanges, cavities)
    for fi in range(len(solid.faces)):
        if not face_replaced[fi]:
            _copy_face_into_solid_remapped(solid, fi, out_solid)

    out_solid.ensure_face_metadata("tpipe")
    out_solid.recompute_aabbs()

    var mesh = tessellate_trimmed_brep_watertight(out_solid, 0.01)
    rep.solid = out_solid^
    rep.open_edges = mesh.open_edges
    rep.non_manifold = mesh.non_manifold_edges
    rep.volume = mesh.volume
    return rep^


# ---------------------------------------------------------------------------
# General Multi-Surface Helpers (Plane-Plane, Plane-Cone, Plane-NURBS, 3-Way Chain)
# ---------------------------------------------------------------------------


def _is_planar_face(face: TrimmedFace) -> Tuple[Bool, Vec3d, Vec3d]:
    """Return `(is_planar, origin, outward_unit_normal)` for analytic or geometrically planar NURBS faces."""
    if not face.use_nurbs:
        if face.analytic_surf.kind == SURFACE_PLANE:
            return (True, face.analytic_surf.frame.origin, face.eval_d2(0.0, 0.0).normal)
        return (False, Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0))

    var du = face.nurbs_surf.domain_u()
    var dv = face.nurbs_surf.domain_v()
    var ev = face.eval_d2(0.5 * (du.u + du.v), 0.5 * (dv.u + dv.v))
    var n = _vec_norm(ev.normal)
    if n.length() <= 1.0e-12:
        return (False, Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0))
    var origin = ev.p
    for i in range(len(face.nurbs_surf.ctrl_pts)):
        var p = face.nurbs_surf.ctrl_pts[i].to_vec3d()
        if abs((p - origin).dot(n)) > 1.0e-6:
            return (False, origin, n)
    return (True, origin, n)


def _same_cone_surface(a: AnalyticSurf3D, b: AnalyticSurf3D) -> Bool:
    if a.kind != SURFACE_CONE or b.kind != SURFACE_CONE:
        return False
    if abs(a.radius - b.radius) > 1.0e-5 or abs(a.half_angle - b.half_angle) > 1.0e-5:
        return False
    if a.frame.z_dir.dot(b.frame.z_dir) < 1.0 - 1.0e-6:
        return False
    return vec3d_dist(a.frame.origin, b.frame.origin) <= 1.0e-5


def _find_shared_outer_edge(solid: TrimmedBRepSolid, fi_a: Int, fi_b: Int) -> Int:
    """Return canonical edge_id shared by outer loops of `fi_a` and `fi_b`, or -1."""
    ref la = solid.faces[fi_a].outer_loop.coedges
    ref lb = solid.faces[fi_b].outer_loop.coedges
    for ia in range(len(la)):
        var ea = la[ia].edge_id
        for ib in range(len(lb)):
            if ea == lb[ib].edge_id:
                return ea
    return -1


def _reverse_nurbs_curve_3d(c: NurbsCurve3D) -> NurbsCurve3D:
    """Reverse orientation of a `NurbsCurve3D` preserving exact geometry and domain."""
    var n = len(c.ctrl_pts)
    var m = len(c.knots)
    if n == 0 or m == 0:
        return c.copy()
    var k_min = c.knots[0]
    var k_max = c.knots[m - 1]
    var r_pts = List[Vec4d](capacity=n)
    for i in range(n):
        r_pts.append(c.ctrl_pts[n - 1 - i])
    var r_knots = List[Float64](capacity=m)
    for i in range(m):
        r_knots.append(k_min + k_max - c.knots[m - 1 - i])
    return NurbsCurve3D(c.degree, r_knots, r_pts)


def _project_point_on_nurbs3d_local(
    surf: NurbsSurface3D,
    p: Vec3d,
    u_hint: Float64 = -1.0,
    v_hint: Float64 = -1.0,
) -> UVVec2d:
    """Damped 2x2 Newton closest-point projection onto `NurbsSurface3D`."""
    var du = surf.domain_u()
    var dv = surf.domain_v()
    var u = u_hint
    var v = v_hint
    if u < du.u or u > du.v or v < dv.u or v > dv.v:
        var best_u = 0.5 * (du.u + du.v)
        var best_v = 0.5 * (dv.u + dv.v)
        var best_d2 = 1.0e300
        var ngu = max(9, min(17, surf.num_u * 2 + 1))
        var ngv = max(9, min(17, surf.num_v * 2 + 1))
        for iu in range(ngu):
            var uu = du.u + (du.v - du.u) * (Float64(iu) / Float64(ngu - 1))
            for iv in range(ngv):
                var vv = dv.u + (dv.v - dv.u) * (Float64(iv) / Float64(ngv - 1))
                var d2 = vec3d_dist_sq(surf.eval_point(uu, vv), p)
                if d2 < best_d2:
                    best_d2 = d2
                    best_u = uu
                    best_v = vv
        u = best_u
        v = best_v

    for _ in range(25):
        var ev = surf.eval_d2(u, v)
        var r = ev.p - p
        var g0 = r.dot(ev.du)
        var g1 = r.dot(ev.dv)
        if abs(g0) + abs(g1) <= 1.0e-14:
            break
        var h00 = ev.E + r.dot(ev.duu)
        var h01 = ev.F + r.dot(ev.duv)
        var h11 = ev.G + r.dot(ev.dvv)
        var det = h00 * h11 - h01 * h01
        if abs(det) <= 1.0e-18:
            h00 = ev.E + 1.0e-12
            h01 = ev.F
            h11 = ev.G + 1.0e-12
            det = h00 * h11 - h01 * h01
        if abs(det) <= 1.0e-18:
            break
        var inv_det = 1.0 / det
        var du_step = -(h11 * g0 - h01 * g1) * inv_det
        var dv_step = -(-h01 * g0 + h00 * g1) * inv_det
        var un = _clamp64(u + du_step, du.u, du.v)
        var vn = _clamp64(v + dv_step, dv.u, dv.v)
        if abs(un - u) + abs(vn - v) <= 1.0e-13:
            u = un
            v = vn
            break
        u = un
        v = vn
    return UVVec2d(u, v)


def _fit_uv_pcurve_on_face(
    face: TrimmedFace,
    curve_3d: NurbsCurve3D,
    n_samples: Int = 33,
) -> PCurve2D:
    """Fit an exact same-parameter 2D `PCurve2D` on either an analytic or NURBS `TrimmedFace`."""
    var dom = curve_3d.domain()
    if not face.use_nurbs:
        if (
            face.analytic_surf.kind == SURFACE_PLANE
            and curve_3d.degree == 1
            and len(curve_3d.ctrl_pts) == 2
        ):
            var uv0 = face.analytic_surf.project(curve_3d.eval_point(dom.u))
            var uv1 = face.analytic_surf.project(curve_3d.eval_point(dom.v))
            return PCurve2D(NurbsCurve2D.make_line(uv0, uv1), dom.u, dom.v)
        var uvb = _face_uv_bounds_local(face)
        return _fit_uv_pcurve_on_analytic(
            face.analytic_surf, curve_3d, uvb[0].u, uvb[1].u, n_samples
        )

    var m = max(5, n_samples)
    var pts = List[UVVec2d](capacity=m)
    var params = List[Float64](capacity=m)
    var uh = -1.0
    var vh = -1.0
    for i in range(m):
        var frac = Float64(i) / Float64(m - 1)
        var t = dom.u + (dom.v - dom.u) * frac
        var p3 = curve_3d.eval_point(t)
        var uv = _project_point_on_nurbs3d_local(face.nurbs_surf, p3, uh, vh)
        uh = uv.u
        vh = uv.v
        pts.append(uv)
        params.append(t)

    var p = min(3, m - 1)
    var knots = make_averaged_knots(params, p)
    var mat = List[Float64](length=m * m, fill=0.0)
    var rhs = List[Float64](length=m * 2, fill=0.0)
    for row in range(m):
        var t = params[row]
        var sp = find_span(m - 1, p, t, knots)
        var N = basis_funs(sp, t, p, knots)
        for j in range(p + 1):
            mat[row * m + (sp - p + j)] = N[j]
        rhs[row * 2 + 0] = pts[row].u
        rhs[row * 2 + 1] = pts[row].v
    var sol = solve_linear_multi_rhs(mat, rhs, m, 2)
    var cpts = List[Vec3d](capacity=m)
    for i in range(m):
        cpts.append(Vec3d(sol[i * 2 + 0], sol[i * 2 + 1], 1.0))
    return PCurve2D(NurbsCurve2D(p, knots, cpts), dom.u, dom.v)


def _project_point_on_curve3d_local(curve: NurbsCurve3D, p: Vec3d) -> Float64:
    """Closest parameter `t` on `curve` to 3D point `p`."""
    var dom = curve.domain()
    var best_t = dom.u
    var best_d2 = 1.0e300
    var n_grid = 49
    for i in range(n_grid):
        var t = dom.u + (dom.v - dom.u) * (Float64(i) / Float64(n_grid - 1))
        var d2 = vec3d_dist_sq(curve.eval_point(t), p)
        if d2 < best_d2:
            best_d2 = d2
            best_t = t
    var t = best_t
    for _ in range(20):
        var ev = curve.eval_d2(t)
        var r = ev.p - p
        var g = r.dot(ev.d1)
        var h = ev.d1.dot(ev.d1) + r.dot(ev.d2)
        if abs(h) <= 1.0e-18:
            h = ev.d1.dot(ev.d1) + 1.0e-12
        var dt = -g / h
        var tn = _clamp64(t + dt, dom.u, dom.v)
        if abs(tn - t) <= 1.0e-13:
            t = tn
            break
        t = tn
    return t


def _subcurve_3d_exact_endpoints(
    curve: NurbsCurve3D, ta: Float64, tb: Float64, p_start: Vec3d, p_end: Vec3d
) -> NurbsCurve3D:
    """Extract sub-curve on `[ta, tb]` reparameterized to `[0, 1]` with exact clamped endpoints."""
    if curve.degree == 1 and len(curve.ctrl_pts) == 2:
        return NurbsCurve3D.make_line(p_start, p_end)
    var m = 25
    var pts = List[Vec3d](capacity=m)
    var params = List[Float64](capacity=m)
    for i in range(m):
        var s = Float64(i) / Float64(m - 1)
        var t = ta + (tb - ta) * s
        if i == 0:
            pts.append(p_start)
        elif i == m - 1:
            pts.append(p_end)
        else:
            pts.append(curve.eval_point(t))
        params.append(s)
    var p = min(3, m - 1)
    var knots = make_averaged_knots(params, p)
    var mat = List[Float64](length=m * m, fill=0.0)
    var rhs = List[Float64](length=m * 3, fill=0.0)
    for row in range(m):
        var s = params[row]
        var sp = find_span(m - 1, p, s, knots)
        var N = basis_funs(sp, s, p, knots)
        for j in range(p + 1):
            mat[row * m + (sp - p + j)] = N[j]
        rhs[row * 3 + 0] = pts[row].x
        rhs[row * 3 + 1] = pts[row].y
        rhs[row * 3 + 2] = pts[row].z
    var sol = solve_linear_multi_rhs(mat, rhs, m, 3)
    var cpts = List[Vec4d](capacity=m)
    for i in range(m):
        cpts.append(Vec4d(sol[i * 3 + 0], sol[i * 3 + 1], sol[i * 3 + 2], 1.0))
    cpts[0] = Vec4d(p_start.x, p_start.y, p_start.z, 1.0)
    cpts[m - 1] = Vec4d(p_end.x, p_end.y, p_end.z, 1.0)
    return NurbsCurve3D(p, knots, cpts)


def _shorten_edge_at_vertex(
    mut solid: TrimmedBRepSolid, old_eid: Int, old_vid: Int, new_vid: Int
) -> Int:
    """Build a shortened canonical edge replacing endpoint `old_vid` by `new_vid` (preserving curve shape)."""
    var e = solid.edges[old_eid].copy()
    var dom = e.curve_3d.domain()
    if e.v0 == old_vid:
        var p0 = solid.vertices[new_vid]
        var p1 = solid.vertices[e.v1]
        var t_cut = _project_point_on_curve3d_local(e.curve_3d, p0)
        var c_new = _subcurve_3d_exact_endpoints(e.curve_3d, t_cut, dom.v, p0, p1)
        return solid.add_edge(new_vid, e.v1, c_new)
    else:
        var p0 = solid.vertices[e.v0]
        var p1 = solid.vertices[new_vid]
        var t_cut = _project_point_on_curve3d_local(e.curve_3d, p1)
        var c_new = _subcurve_3d_exact_endpoints(e.curve_3d, dom.u, t_cut, p0, p1)
        return solid.add_edge(e.v0, new_vid, c_new)


def _find_other_face_sharing_two_edges(
    solid: TrimmedBRepSolid, exclude_a: Int, exclude_b: Int, eid1: Int, eid2: Int
) -> Int:
    """Find face index (distinct from `exclude_a, exclude_b`) whose outer loop contains both `eid1` and `eid2`."""
    for fi in range(len(solid.faces)):
        if fi == exclude_a or fi == exclude_b:
            continue
        var has1 = False
        var has2 = False
        ref ces = solid.faces[fi].outer_loop.coedges
        for ci in range(len(ces)):
            if ces[ci].edge_id == eid1:
                has1 = True
            elif ces[ci].edge_id == eid2:
                has2 = True
        if has1 and has2:
            return fi
    return -1


def _find_incident_edge_in_face(
    solid: TrimmedBRepSolid, fi: Int, target_vid: Int, exclude_eid: Int
) -> Int:
    """Find outer-loop edge in `solid.faces[fi]` touching `target_vid` other than `exclude_eid`."""
    ref ces = solid.faces[fi].outer_loop.coedges
    for ci in range(len(ces)):
        var eid = ces[ci].edge_id
        if eid == exclude_eid:
            continue
        ref e = solid.edges[eid]
        if e.v0 == target_vid or e.v1 == target_vid:
            return eid
    return -1


def _edge_other_vertex(solid: TrimmedBRepSolid, eid: Int, vid: Int) -> Int:
    ref e = solid.edges[eid]
    return e.v1 if e.v0 == vid else e.v0


def _face_centroid_3d(face: TrimmedFace) -> Vec3d:
    var poly = face.outer_loop.sample_polygon(8)
    var n = len(poly)
    if n == 0:
        return face.eval_point(0.0, 0.0)
    var acc = Vec3d(0.0, 0.0, 0.0)
    for i in range(n):
        acc = acc + face.eval_point(poly[i].u, poly[i].v)
    return acc * (1.0 / Float64(n))


def _replace_edge_and_neighbors_in_face(
    mut solid: TrimmedBRepSolid,
    fi: Int,
    shared_old: Int,
    rail_eid: Int,
    rail_v0: Int,
    rail_v1: Int,
    e0_old: Int,
    e0_new: Int,
    e1_old: Int,
    e1_new: Int,
):
    """Replace `shared_old` with `rail_eid` and its two incident neighbor edges in `solid.faces[fi]`."""
    var face = solid.faces[fi].copy()
    var old_ces = face.outer_loop.coedges.copy()
    var new_loop = UVLoop(True)
    var n = len(old_ces)
    for ci in range(n):
        var ce = old_ces[ci].copy()
        var eid = ce.edge_id
        if eid == shared_old:
            # Determine required traversal direction of rail from old coedge's start/end vertices
            var orig_e = solid.edges[shared_old].copy()
            var start_orig = orig_e.v0 if ce.same_sense else orig_e.v1
            # Map start_orig to rail_v0 (at v_start) vs rail_v1 (at v_end) via e0_old / e1_old
            var prev_eid = old_ces[(ci + n - 1) % n].edge_id
            var rail_forward = (prev_eid == e0_old)
            var c_rail = solid.edges[rail_eid].curve_3d.copy()
            var pc_rail = _fit_uv_pcurve_on_face(face, c_rail, 33)
            var want_ss = rail_forward if (solid.edges[rail_eid].v0 == rail_v0) else (not rail_forward)
            _ = start_orig
            _ = rail_v1
            new_loop.add_coedge(CoEdge(rail_eid, c_rail, pc_rail, want_ss))
        elif eid == e0_old:
            var c_new = solid.edges[e0_new].curve_3d.copy()
            var pc_new = _fit_uv_pcurve_on_face(face, c_new, 25)
            new_loop.add_coedge(CoEdge(e0_new, c_new, pc_new, ce.same_sense))
        elif eid == e1_old:
            var c_new = solid.edges[e1_new].curve_3d.copy()
            var pc_new = _fit_uv_pcurve_on_face(face, c_new, 25)
            new_loop.add_coedge(CoEdge(e1_new, c_new, pc_new, ce.same_sense))
        else:
            new_loop.add_coedge(ce)
    solid.faces[fi].set_outer_loop(new_loop)


def _insert_fillet_arc_in_end_cap(
    mut solid: TrimmedBRepSolid,
    cap_fi: Int,
    target_vid: Int,
    ea_old: Int,
    ea_new: Int,
    va_new: Int,
    eb_old: Int,
    eb_new: Int,
    vb_new: Int,
    arc_eid: Int,
):
    """In end-cap face `cap_fi`, shorten `ea_old`/`eb_old` meeting at `target_vid` and insert `arc_eid`."""
    var face = solid.faces[cap_fi].copy()
    var old_ces = face.outer_loop.coedges.copy()
    var n = len(old_ces)
    var new_loop = UVLoop(True)

    for ci in range(n):
        var ce = old_ces[ci].copy()
        var eid = ce.edge_id
        var next_eid = old_ces[(ci + 1) % n].edge_id
        var e_obj = solid.edges[eid].copy()
        var ce_end = e_obj.v1 if ce.same_sense else e_obj.v0

        if eid == ea_old:
            var c_new = solid.edges[ea_new].curve_3d.copy()
            var pc_new = _fit_uv_pcurve_on_face(face, c_new, 25)
            new_loop.add_coedge(CoEdge(ea_new, c_new, pc_new, ce.same_sense))
            if ce_end == target_vid and next_eid == eb_old:
                # Insert arc from va_new -> vb_new
                var c_arc = solid.edges[arc_eid].curve_3d.copy()
                var pc_arc = _fit_uv_pcurve_on_face(face, c_arc, 33)
                var arc_ss = (solid.edges[arc_eid].v0 == va_new)
                new_loop.add_coedge(CoEdge(arc_eid, c_arc, pc_arc, arc_ss))
        elif eid == eb_old:
            var c_new = solid.edges[eb_new].curve_3d.copy()
            var pc_new = _fit_uv_pcurve_on_face(face, c_new, 25)
            new_loop.add_coedge(CoEdge(eb_new, c_new, pc_new, ce.same_sense))
            if ce_end == target_vid and next_eid == ea_old:
                # Insert arc from vb_new -> va_new
                var c_arc = solid.edges[arc_eid].curve_3d.copy()
                var pc_arc = _fit_uv_pcurve_on_face(face, c_arc, 33)
                var arc_ss = (solid.edges[arc_eid].v0 == vb_new)
                new_loop.add_coedge(CoEdge(arc_eid, c_arc, pc_arc, arc_ss))
        else:
            new_loop.add_coedge(ce)

    solid.faces[cap_fi].set_outer_loop(new_loop)


def _make_nurbs_quad_face_senses(
    surf: NurbsSurface3D,
    same_sense: Bool,
    e_v0: Int,
    s_v0: Bool,
    e_u1: Int,
    s_u1: Bool,
    e_v1: Int,
    s_v1: Bool,
    e_u0: Int,
    s_u0: Bool,
    c_v0: NurbsCurve3D,
    c_u1: NurbsCurve3D,
    c_v1: NurbsCurve3D,
    c_u0: NurbsCurve3D,
) -> TrimmedFace:
    """Build a `TrimmedFace` over `[du] x [dv]` with explicit coedge senses matching edge directions."""
    var du = surf.domain_u()
    var dv = surf.domain_v()
    var face = TrimmedFace(surf, same_sense)
    var loop = UVLoop(True)

    # Bottom v=dv.u (CCW walks u: du.u -> du.v)
    var pc_v0 = (
        PCurve2D(NurbsCurve2D.make_line(UVVec2d(du.u, dv.u), UVVec2d(du.v, dv.u)), du.u, du.v)
        if s_v0
        else PCurve2D(NurbsCurve2D.make_line(UVVec2d(du.v, dv.u), UVVec2d(du.u, dv.u)), du.u, du.v)
    )
    loop.add_coedge(CoEdge(e_v0, c_v0, pc_v0, s_v0))

    # Right u=du.v (CCW walks v: dv.u -> dv.v)
    var pc_u1 = (
        PCurve2D(NurbsCurve2D.make_line(UVVec2d(du.v, dv.u), UVVec2d(du.v, dv.v)), dv.u, dv.v)
        if s_u1
        else PCurve2D(NurbsCurve2D.make_line(UVVec2d(du.v, dv.v), UVVec2d(du.v, dv.u)), dv.u, dv.v)
    )
    loop.add_coedge(CoEdge(e_u1, c_u1, pc_u1, s_u1))

    # Top v=dv.v (CCW walks u: du.v -> du.u)
    var pc_v1 = (
        PCurve2D(NurbsCurve2D.make_line(UVVec2d(du.v, dv.v), UVVec2d(du.u, dv.v)), du.u, du.v)
        if s_v1
        else PCurve2D(NurbsCurve2D.make_line(UVVec2d(du.u, dv.v), UVVec2d(du.v, dv.v)), du.u, du.v)
    )
    loop.add_coedge(CoEdge(e_v1, c_v1, pc_v1, s_v1))

    # Left u=du.u (CCW walks v: dv.v -> dv.u)
    var pc_u0 = (
        PCurve2D(NurbsCurve2D.make_line(UVVec2d(du.u, dv.v), UVVec2d(du.u, dv.u)), dv.u, dv.v)
        if s_u0
        else PCurve2D(NurbsCurve2D.make_line(UVVec2d(du.u, dv.u), UVVec2d(du.u, dv.v)), dv.u, dv.v)
    )
    loop.add_coedge(CoEdge(e_u0, c_u0, pc_u0, s_u0))

    face.set_outer_loop(loop)
    return face^


# ---------------------------------------------------------------------------
# 1. Plane-Plane Dihedral Edge Fillet on `TrimmedBRepSolid`
# ---------------------------------------------------------------------------


def _fillet_plane_plane_trimmed(
    solid: TrimmedBRepSolid,
    face_idx_a: Int,
    face_idx_b: Int,
    radius: Float64,
    num_stations: Int,
    gpu_grid_k: Int,
) raises -> TrimmedFilletReport:
    """Class-A G2 rolling-ball fillet on ANY orthogonal or oblique Plane-Plane dihedral edge."""
    var rep = TrimmedFilletReport()
    var shared_eid = _find_shared_outer_edge(solid, face_idx_a, face_idx_b)
    if shared_eid < 0:
        return _make_failed_fillet_report(
            solid, "Plane-Plane faces do not share a topological outer edge"
        )

    var pa = _is_planar_face(solid.faces[face_idx_a])
    var pb = _is_planar_face(solid.faces[face_idx_b])
    if not pa[0] or not pb[0]:
        return _make_failed_fillet_report(solid, "Both faces must be planar")
    var n1 = _vec_norm(pa[2])
    var n2 = _vec_norm(pb[2])
    var dot_n = _clamp64(n1.dot(n2), -1.0, 1.0)
    if abs(dot_n) > 1.0 - 1.0e-6:
        return _make_failed_fillet_report(
            solid, "Planar faces are coplanar or parallel (degenerate dihedral angle)"
        )

    var e_sh = solid.edges[shared_eid].copy()
    var v_start = e_sh.v0
    var v_end = e_sh.v1
    var p0 = solid.vertices[v_start]
    var p1 = solid.vertices[v_end]
    var edge_vec = p1 - p0
    var edge_len = edge_vec.length()
    if edge_len <= 1.0e-6:
        return _make_failed_fillet_report(solid, "Shared Plane-Plane edge has zero length")
    var t_edge = edge_vec * (1.0 / edge_len)

    # Interior unit directions into face_a and face_b perpendicular to shared edge
    var c_mid = (p0 + p1) * 0.5
    var cent_a = _face_centroid_3d(solid.faces[face_idx_a])
    var cent_b = _face_centroid_3d(solid.faces[face_idx_b])
    var da_raw = (cent_a - c_mid) - t_edge * (cent_a - c_mid).dot(t_edge)
    var db_raw = (cent_b - c_mid) - t_edge * (cent_b - c_mid).dot(t_edge)
    var in1 = _vec_norm(da_raw - n1 * da_raw.dot(n1))
    var in2 = _vec_norm(db_raw - n2 * db_raw.dot(n2))
    if in1.length() <= 1.0e-9 or in2.length() <= 1.0e-9:
        return _make_failed_fillet_report(solid, "Degenerate planar face interior direction")

    # Convex edge: in1 . n2 < 0 => sigma = -1 (ball inside solid); Concave: sigma = +1
    var sigma: Float64 = -1.0 if in1.dot(n2) < 0.0 else 1.0
    var alpha = acos(dot_n)
    var d_setback = radius * sin(0.5 * alpha) / max(1.0e-6, cos(0.5 * alpha))

    # Locate the 4 incident edges and 2 end-cap faces at v_start and v_end
    var ea0 = _find_incident_edge_in_face(solid, face_idx_a, v_start, shared_eid)
    var ea1 = _find_incident_edge_in_face(solid, face_idx_a, v_end, shared_eid)
    var eb0 = _find_incident_edge_in_face(solid, face_idx_b, v_start, shared_eid)
    var eb1 = _find_incident_edge_in_face(solid, face_idx_b, v_end, shared_eid)
    if ea0 < 0 or ea1 < 0 or eb0 < 0 or eb1 < 0:
        return _make_failed_fillet_report(
            solid, "Could not locate incident boundary edges at Plane-Plane endpoints"
        )

    var cap0_fi = _find_other_face_sharing_two_edges(solid, face_idx_a, face_idx_b, ea0, eb0)
    var cap1_fi = _find_other_face_sharing_two_edges(solid, face_idx_a, face_idx_b, ea1, eb1)
    if cap0_fi < 0 or cap1_fi < 0:
        return _make_failed_fillet_report(
            solid, "Could not locate planar end-cap faces for Plane-Plane edge fillet"
        )

    var pc0 = _is_planar_face(solid.faces[cap0_fi])
    var pc1 = _is_planar_face(solid.faces[cap1_fi])
    if not pc0[0] or not pc1[0]:
        return _make_failed_fillet_report(solid, "End-cap faces must be planar for Plane-Plane fillet")
    if abs(pc0[2].dot(t_edge)) < 0.999 or abs(pc1[2].dot(t_edge)) < 0.999:
        return _make_failed_fillet_report(
            solid, "Plane-Plane fillet requires end-cap faces perpendicular to shared edge"
        )

    # Validate fillet setback fits strictly inside all 4 incident edges
    var va0_other = _edge_other_vertex(solid, ea0, v_start)
    var va1_other = _edge_other_vertex(solid, ea1, v_end)
    var vb0_other = _edge_other_vertex(solid, eb0, v_start)
    var vb1_other = _edge_other_vertex(solid, eb1, v_end)
    var min_span = min(
        min(
            (solid.vertices[va0_other] - p0).dot(in1),
            (solid.vertices[va1_other] - p1).dot(in1),
        ),
        min(
            (solid.vertices[vb0_other] - p0).dot(in2),
            (solid.vertices[vb1_other] - p1).dot(in2),
        ),
    )
    if d_setback >= min_span - 1.0e-5:
        return _make_failed_fillet_report(
            solid, "Fillet radius setback exceeds adjacent planar face span"
        )

    # March exact rolling-ball stations & build Class-A G2 NURBS fillet strip (volume-matched G2 ratios)
    var s1 = FilletSurface.plane(p0, n1)
    var s2 = FilletSurface.plane(p0, n2)
    var spine = SpineCurve.line(p0, p1)
    var rb = march_rolling_ball_fillet(
        s1, s2, spine, RadiusLaw.constant(radius), sigma, sigma, max(9, num_stations)
    )
    if not rb.converged:
        return _make_failed_fillet_report(solid, "Rolling-ball solver failed to converge on Plane-Plane edge")

    var fil_n = build_fillet_g2_nurbs(rb, 0.28, 0.22)
    var cont = measure_continuity_g0_g1_g2(fil_n, s1, s2, rb, 41)
    rep.max_g0 = cont.max_g0_gap
    rep.max_g1_deg = cont.max_g1_angle_deg
    rep.max_g2_pct = cont.max_g2_rel_pct

    var fil_3d = _nurbs_to_nurbs3d(fil_n)
    rep.fillet_patch = fil_3d.copy()

    # Evaluate generated G2 fillet strip on MAX 26.8 GPU Kernel #1
    var gpu_audit = _eval_fillet_patch_on_gpu(fil_3d, gpu_grid_k)
    rep.used_gpu = gpu_audit[0]
    rep.gpu_max_diff = gpu_audit[1]

    # Assemble watertight trimmed solid
    var out_solid = solid.copy()
    var q1_0 = fil_3d.eval_point(0.0, 0.0)
    var q1_1 = fil_3d.eval_point(1.0, 0.0)
    var q2_0 = fil_3d.eval_point(0.0, 1.0)
    var q2_1 = fil_3d.eval_point(1.0, 1.0)

    var vq1_0 = out_solid.add_vertex(q1_0, 1.0e-6)
    var vq1_1 = out_solid.add_vertex(q1_1, 1.0e-6)
    var vq2_0 = out_solid.add_vertex(q2_0, 1.0e-6)
    var vq2_1 = out_solid.add_vertex(q2_1, 1.0e-6)

    var c_r1 = NurbsCurve3D.make_line(out_solid.vertices[vq1_0], out_solid.vertices[vq1_1])
    var c_r2 = NurbsCurve3D.make_line(out_solid.vertices[vq2_0], out_solid.vertices[vq2_1])
    var c_end0 = _extract_iso_u_curve(fil_3d, 0)
    var c_end1 = _extract_iso_u_curve(fil_3d, fil_3d.num_u - 1)

    var e_r1 = out_solid.add_edge(vq1_0, vq1_1, c_r1)
    var e_r2 = out_solid.add_edge(vq2_0, vq2_1, c_r2)
    var e_end0 = out_solid.add_edge(vq1_0, vq2_0, c_end0)
    var e_end1 = out_solid.add_edge(vq1_1, vq2_1, c_end1)

    # Shorten the 4 incident edges at v_start and v_end
    var ea0_new = _shorten_edge_at_vertex(out_solid, ea0, v_start, vq1_0)
    var ea1_new = _shorten_edge_at_vertex(out_solid, ea1, v_end, vq1_1)
    var eb0_new = _shorten_edge_at_vertex(out_solid, eb0, v_start, vq2_0)
    var eb1_new = _shorten_edge_at_vertex(out_solid, eb1, v_end, vq2_1)

    # Trim face_a and face_b back to their contact rails
    _replace_edge_and_neighbors_in_face(
        out_solid, face_idx_a, shared_eid, e_r1, vq1_0, vq1_1, ea0, ea0_new, ea1, ea1_new
    )
    _replace_edge_and_neighbors_in_face(
        out_solid, face_idx_b, shared_eid, e_r2, vq2_0, vq2_1, eb0, eb0_new, eb1, eb1_new
    )

    # Cap both end faces cleanly by inserting e_end0 and e_end1
    _insert_fillet_arc_in_end_cap(
        out_solid, cap0_fi, v_start, ea0, ea0_new, vq1_0, eb0, eb0_new, vq2_0, e_end0
    )
    _insert_fillet_arc_in_end_cap(
        out_solid, cap1_fi, v_end, ea1, ea1_new, vq1_1, eb1, eb1_new, vq2_1, e_end1
    )

    # Append the stitched G2 NURBS fillet face with exact outward normal orientation
    var ev_mid = fil_3d.eval_d2(0.5, 0.0)
    var fil_sense = ev_mid.normal.dot(n1) >= 0.0
    var f_fil = _make_nurbs_quad_face(
        fil_3d, fil_sense, e_r1, e_end1, e_r2, e_end0, c_r1, c_end1, c_r2, c_end0
    )
    out_solid.faces.append(f_fil^)
    out_solid.face_tags.append(Int32(len(out_solid.faces) - 1))
    out_solid.face_origins.append("fillet_g2:plane_plane")
    out_solid.ensure_face_metadata("fillet")
    out_solid.recompute_aabbs()

    var mesh = tessellate_trimmed_brep_watertight(out_solid, 0.01)
    rep.solid = out_solid^
    rep.open_edges = mesh.open_edges
    rep.non_manifold = mesh.non_manifold_edges
    rep.volume = mesh.volume
    return rep^


# ---------------------------------------------------------------------------
# 2. Plane-Cone Rim Fillet on `TrimmedBRepSolid`
# ---------------------------------------------------------------------------


def _march_plane_cone_stations(
    plane_fs: FilletSurface,
    cone_fs: FilletSurface,
    o_cone: Vec3d,
    cone_x: Vec3d,
    cone_y: Vec3d,
    cone_z: Vec3d,
    r_p: Float64,
    z_p: Float64,
    r_c: Float64,
    z_c: Float64,
    z_b: Float64,
    rf: Float64,
    sigma_p: Float64,
    sigma_c: Float64,
    theta0: Float64,
    theta1: Float64,
    n_stations: Int,
) -> RollingBallResult:
    """March exact analytical rolling-ball stations around a 360-deg Plane-Cone rim."""
    var res = RollingBallResult()
    res.sigma1 = sigma_p
    res.sigma2 = sigma_c
    var n_st = max(9, n_stations)
    var dth = theta1 - theta0

    for k in range(n_st):
        var t = Float64(k) / Float64(n_st - 1)
        var th = theta0 + dth * t
        var c = cos(th)
        var s = sin(th)
        var er = cone_x * c + cone_y * s
        var et = cone_x * (-s) + cone_y * c

        var center = o_cone + er * r_p + cone_z * z_b
        var q1_ana = o_cone + er * r_p + cone_z * z_p
        var q2_ana = o_cone + er * r_c + cone_z * z_c

        var uv1 = plane_fs.project_point(q1_ana)
        var uv2 = cone_fs.project_point(q2_ana)
        var e1 = plane_fs.eval_d2(uv1[0], uv1[1])
        var e2 = cone_fs.eval_d2(uv2[0], uv2[1])

        var o1 = e1.pos + e1.normal * (sigma_p * rf)
        var o2 = e2.pos + e2.normal * (sigma_c * rf)
        var f_res = (o1 - o2).length()

        var center_dt = et * (r_p * dth)
        var q1_dt = et * (r_p * dth)
        var q2_dt = et * (r_c * dth)

        var u1_v = _vec_norm(e1.pos - center)
        var u2_v = _vec_norm(e2.pos - center)
        var m_hat = _vec_norm(u1_v + u2_v)
        var tang1 = _vec_norm(m_hat - u1_v * m_hat.dot(u1_v))
        var tang2 = _vec_norm(m_hat - u2_v * m_hat.dot(u2_v))
        tang1 = _vec_norm(tang1 - e1.normal * tang1.dot(e1.normal))
        tang2 = _vec_norm(tang2 - e2.normal * tang2.dot(e2.normal))

        var kappa_n1 = e1.normal_curvature(tang1)
        var kappa_n2 = e2.normal_curvature(tang2)
        var spine_k = 1.0 / max(1.0e-12, min(r_p, r_c))
        var self_r = rf * spine_k

        res.max_contact_residual = max(res.max_contact_residual, f_res)
        res.max_self_intersection_ratio = max(res.max_self_intersection_ratio, self_r)
        res.stations.append(
            RollingBallStation(
                t,
                rf,
                0.0,
                uv1[0],
                uv1[1],
                uv2[0],
                uv2[1],
                center,
                center_dt,
                e1.pos,
                e2.pos,
                q1_dt,
                q2_dt,
                e1.normal,
                e2.normal,
                kappa_n1,
                kappa_n2,
                center,
                rf,
                tang1,
                tang2,
                f_res,
                0.0,
                spine_k,
                self_r,
                False,
            )
        )
    return res^


def _fillet_plane_cone_trimmed(
    solid: TrimmedBRepSolid,
    plane_idx: Int,
    cone_idx: Int,
    radius: Float64,
    num_stations: Int,
    gpu_grid_k: Int,
) raises -> TrimmedFilletReport:
    """Fillet a 360-degree Plane-Cone frustum rim directly on `TrimmedBRepSolid`."""
    var rep = TrimmedFilletReport()
    var out_solid = solid.copy()
    var p_face = out_solid.faces[plane_idx].copy()
    var c_face = out_solid.faces[cone_idx].copy()
    var p_surf = p_face.analytic_surf
    var c_surf = c_face.analytic_surf

    var pn = p_face.eval_d2(0.0, 0.0).normal
    var c_fr = c_surf.frame
    var r0_cone = c_surf.radius
    var alpha = c_surf.half_angle
    var ca = cos(alpha)
    var sa = sin(alpha)
    var cone_outward = c_face.same_sense
    var c_sign: Float64 = 1.0 if cone_outward else -1.0

    if abs(pn.dot(c_fr.z_dir)) < 0.999:
        return _make_failed_fillet_report(
            solid, "Plane-Cone fillet requires plane perpendicular to cone axis"
        )
    if ca <= 1.0e-6:
        return _make_failed_fillet_report(solid, "Degenerate cone half-angle for fillet")

    # Gather all conical wall faces belonging to the same geometric cone
    var cone_face_indices = List[Int]()
    var v_min_all = 1.0e300
    var v_max_all = -1.0e300
    for fi in range(len(out_solid.faces)):
        if out_solid.faces[fi].use_nurbs:
            continue
        if _same_cone_surface(out_solid.faces[fi].analytic_surf, c_surf) and (
            out_solid.faces[fi].same_sense == c_face.same_sense
        ):
            cone_face_indices.append(fi)
            var uvb = _face_uv_bounds_local(out_solid.faces[fi])
            v_min_all = min(v_min_all, uvb[0].v)
            v_max_all = max(v_max_all, uvb[1].v)

    var slant_len = v_max_all - v_min_all
    if slant_len <= 1.0e-6:
        return _make_failed_fillet_report(solid, "Degenerate cone slant height for fillet")

    var z_p = (p_surf.frame.origin - c_fr.origin).dot(c_fr.z_dir)
    var v_edge = z_p / ca
    if min(abs(v_edge - v_min_all), abs(v_edge - v_max_all)) > 1.0e-3:
        return _make_failed_fillet_report(
            solid, "Plane face does not meet cone frustum end boundary"
        )

    var r_edge = r0_cone + v_edge * sa
    if r_edge <= 1.0e-5:
        return _make_failed_fillet_report(solid, "Cannot fillet pointed cone apex (zero rim radius)")

    var edge_center = c_fr.origin + c_fr.z_dir * z_p
    var v_mid = 0.5 * (v_min_all + v_max_all)
    var cone_on_neg_pn = ((c_fr.origin + c_fr.z_dir * (v_mid * ca) - edge_center).dot(pn)) < 0.0
    var trim_at_hi = abs(v_edge - v_max_all) <= abs(v_edge - v_min_all)

    # Check matching circular hole OR circular outer cap on plane_idx
    var matched_hole = -1
    for hi in range(len(p_face.inner_loops)):
        var poly = p_face.inner_loops[hi].sample_polygon(16)
        if len(poly) == 0:
            continue
        var max_r_err = 0.0
        for k in range(len(poly)):
            var pt = p_face.eval_point(poly[k].u, poly[k].v)
            var d = pt - edge_center
            var rad = (d - c_fr.z_dir * d.dot(c_fr.z_dir)).length()
            max_r_err = max(max_r_err, abs(rad - r_edge))
        if max_r_err < 1.0e-3:
            matched_hole = hi
            break

    var outer_matches_cone = False
    if matched_hole < 0:
        var opoly = p_face.outer_loop.sample_polygon(24)
        if len(opoly) >= 6:
            var max_outer_r_err = 0.0
            for k in range(len(opoly)):
                var pt = p_face.eval_point(opoly[k].u, opoly[k].v)
                var d = pt - edge_center
                var rad = (d - c_fr.z_dir * d.dot(c_fr.z_dir)).length()
                max_outer_r_err = max(max_outer_r_err, abs(rad - r_edge))
            if max_outer_r_err < 1.0e-3:
                outer_matches_cone = True
        if not outer_matches_cone:
            return _make_failed_fillet_report(
                solid, "Plane face has no matching circular cap or hole for cone rim radius"
            )

    # Exact analytical rolling-ball contact circles (r_p, z_p) and (r_c, z_c)
    var sigma_p: Float64 = -1.0 if cone_on_neg_pn else 1.0
    var sigma_c: Float64 = -1.0 if cone_on_neg_pn else 1.0
    var s_ax: Float64 = 1.0 if pn.dot(c_fr.z_dir) > 0.0 else -1.0

    var z_b = z_p + sigma_p * s_ax * radius
    var z_c = z_b + sigma_c * c_sign * radius * sa
    var v_c = z_c / ca
    var r_c = r0_cone + v_c * sa
    var r_p = r_c + sigma_c * c_sign * radius * ca

    if r_p <= 1.0e-4 or r_c <= 1.0e-4:
        return _make_failed_fillet_report(
            solid, "Fillet radius too large: collapses cone cap contact circle"
        )
    if v_c <= v_min_all + 1.0e-4 or v_c >= v_max_all - 1.0e-4:
        return _make_failed_fillet_report(
            solid, "Fillet radius exceeds cone frustum slant height"
        )

    var plane_fs = FilletSurface.plane(edge_center, pn)
    var cone_fs = FilletSurface.cone_frame(
        c_fr.origin, c_fr.x_dir, c_fr.y_dir, c_fr.z_dir, r0_cone, alpha, cone_outward
    )

    var n_half = max(33, num_stations)
    var rb0 = _march_plane_cone_stations(
        plane_fs, cone_fs, c_fr.origin, c_fr.x_dir, c_fr.y_dir, c_fr.z_dir,
        r_p, z_p, r_c, z_c, z_b, radius, sigma_p, sigma_c, 0.0, GEOM_PI, n_half
    )
    var rb1 = _march_plane_cone_stations(
        plane_fs, cone_fs, c_fr.origin, c_fr.x_dir, c_fr.y_dir, c_fr.z_dir,
        r_p, z_p, r_c, z_c, z_b, radius, sigma_p, sigma_c, GEOM_PI, GEOM_TAU, n_half
    )
    var rb_full = _march_plane_cone_stations(
        plane_fs, cone_fs, c_fr.origin, c_fr.x_dir, c_fr.y_dir, c_fr.z_dir,
        r_p, z_p, r_c, z_c, z_b, radius, sigma_p, sigma_c, 0.0, GEOM_TAU, max(65, n_half * 2 - 1)
    )

    var fil0_n = build_fillet_g2_nurbs(rb0, 0.28, 0.22)
    var fil1_n = build_fillet_g2_nurbs(rb1, 0.28, 0.22)
    var fil_full_n = build_fillet_g2_nurbs(rb_full, 0.28, 0.22)

    var cont0 = measure_continuity_g0_g1_g2(fil0_n, plane_fs, cone_fs, rb0, 41)
    var cont1 = measure_continuity_g0_g1_g2(fil1_n, plane_fs, cone_fs, rb1, 41)
    rep.max_g0 = max(cont0.max_g0_gap, cont1.max_g0_gap)
    rep.max_g1_deg = max(cont0.max_g1_angle_deg, cont1.max_g1_angle_deg)
    rep.max_g2_pct = max(cont0.max_g2_rel_pct, cont1.max_g2_rel_pct)

    var fil0 = _nurbs_to_nurbs3d(fil0_n)
    var fil1 = _nurbs_to_nurbs3d(fil1_n)
    var fil_full = _nurbs_to_nurbs3d(fil_full_n)
    rep.fillet_patch = fil_full.copy()

    var gpu_audit = _eval_fillet_patch_on_gpu(fil_full, gpu_grid_k)
    rep.used_gpu = gpu_audit[0]
    rep.gpu_max_diff = gpu_audit[1]

    var ev_fil_mid = fil0.eval_d2(0.5, 0.0)
    var fil_sense = ev_fil_mid.normal.dot(pn) >= 0.0

    var c_p0 = _extract_iso_v_curve(fil0, 0)
    var c_p1 = _extract_iso_v_curve(fil1, 0)
    var c_c0 = _extract_iso_v_curve(fil0, fil0.num_v - 1)
    var c_c1 = _extract_iso_v_curve(fil1, fil1.num_v - 1)
    var c_s0 = _extract_iso_u_curve(fil0, 0)
    var c_s1 = _extract_iso_u_curve(fil0, fil0.num_u - 1)

    var vp0 = out_solid.add_vertex(fil0.eval_point(0.0, 0.0), 1.0e-6)
    var vp1 = out_solid.add_vertex(fil0.eval_point(1.0, 0.0), 1.0e-6)
    var vc0 = out_solid.add_vertex(fil0.eval_point(0.0, 1.0), 1.0e-6)
    var vc1 = out_solid.add_vertex(fil0.eval_point(1.0, 1.0), 1.0e-6)

    var e_p0 = out_solid.add_edge(vp0, vp1, c_p0)
    var e_p1 = out_solid.add_edge(vp1, vp0, c_p1)
    var e_c0 = out_solid.add_edge(vc0, vc1, c_c0)
    var e_c1 = out_solid.add_edge(vc1, vc0, c_c1)
    var e_s0 = out_solid.add_edge(vp0, vc0, c_s0)
    var e_s1 = out_solid.add_edge(vp1, vc1, c_s1)

    var f_fil0 = _make_nurbs_quad_face(
        fil0, fil_sense, e_p0, e_s1, e_c0, e_s0, c_p0, c_s1, c_c0, c_s0
    )
    var f_fil1 = _make_nurbs_quad_face(
        fil1, fil_sense, e_p1, e_s0, e_c1, e_s1, c_p1, c_s0, c_c1, c_s1
    )

    # 1. Trim Plane cap face to the plane contact circle (e_p0, e_p1)
    var pc_p0 = _fit_uv_pcurve_on_analytic(p_surf, c_p0, -1.0e6, 1.0e6, 33)
    var pc_p1 = _fit_uv_pcurve_on_analytic(p_surf, c_p1, -1.0e6, 1.0e6, 33)
    var want_plane_ce_sense = (not p_face.same_sense) if fil_sense else p_face.same_sense
    var new_plane_loop = UVLoop(matched_hole < 0)
    if want_plane_ce_sense:
        new_plane_loop.add_coedge(CoEdge(e_p0, c_p0, pc_p0, True))
        new_plane_loop.add_coedge(CoEdge(e_p1, c_p1, pc_p1, True))
    else:
        new_plane_loop.add_coedge(CoEdge(e_p1, c_p1, pc_p1, False))
        new_plane_loop.add_coedge(CoEdge(e_p0, c_p0, pc_p0, False))

    if matched_hole >= 0:
        out_solid.faces[plane_idx].inner_loops[matched_hole] = new_plane_loop^
    elif outer_matches_cone:
        out_solid.faces[plane_idx].set_outer_loop(new_plane_loop)

    # 2. Trim all conical wall faces to `v_c`
    var v_far = v_min_all if trim_at_hi else v_max_all
    var p_far0 = c_surf.eval_point(0.0, v_far)
    var p_far1 = c_surf.eval_point(GEOM_PI, v_far)
    var vf0 = out_solid.add_vertex(p_far0, 1.0e-4)
    var vf1 = out_solid.add_vertex(p_far1, 1.0e-4)

    var c_vs0 = NurbsCurve3D.make_line(out_solid.vertices[vf0], out_solid.vertices[vc0])
    var c_vs1 = NurbsCurve3D.make_line(out_solid.vertices[vf1], out_solid.vertices[vc1])
    var e_vs0 = out_solid.add_edge(vf0, vc0, c_vs0)
    var e_vs1 = out_solid.add_edge(vf1, vc1, c_vs1)

    for ci in range(len(cone_face_indices)):
        var fi = cone_face_indices[ci]
        var cf = out_solid.faces[fi].copy()
        var uvb = _face_uv_bounds_local(cf)
        var u_mid = 0.5 * (uvb[0].u + uvb[1].u)
        var is_half0 = u_mid < GEOM_PI
        var u_lo = 0.0 if is_half0 else GEOM_PI
        var u_hi = GEOM_PI if is_half0 else GEOM_TAU

        var far_coedges = List[CoEdge]()
        for k in range(len(cf.outer_loop.coedges)):
            var ce = cf.outer_loop.coedges[k].copy()
            var pm = ce.pcurve.eval(0.5 * (ce.t0 + ce.t1))
            if abs(pm.v - v_far) <= 1.0e-3:
                far_coedges.append(ce^)

        var e_rail = e_c0 if is_half0 else e_c1
        var c_rail = c_c0.copy() if is_half0 else c_c1.copy()
        var pc_rail = _fit_uv_pcurve_on_analytic(cf.analytic_surf, c_rail, u_lo, u_hi, 33)

        var e_left = e_vs0 if is_half0 else e_vs1
        var c_left = c_vs0.copy() if is_half0 else c_vs1.copy()
        var e_right = e_vs1 if is_half0 else e_vs0
        var c_right = c_vs1.copy() if is_half0 else c_vs0.copy()

        var new_cloop = UVLoop(True)
        if trim_at_hi:
            for k in range(len(far_coedges)):
                new_cloop.add_coedge(far_coedges[k])
            new_cloop.add_coedge(
                CoEdge(
                    e_right,
                    c_right,
                    PCurve2D(
                        NurbsCurve2D.make_line(UVVec2d(u_hi, v_far), UVVec2d(u_hi, v_c)),
                        0.0,
                        1.0,
                    ),
                    True,
                )
            )
            new_cloop.add_coedge(CoEdge(e_rail, c_rail, pc_rail, False))
            new_cloop.add_coedge(
                CoEdge(
                    e_left,
                    c_left,
                    PCurve2D(
                        NurbsCurve2D.make_line(UVVec2d(u_lo, v_far), UVVec2d(u_lo, v_c)),
                        0.0,
                        1.0,
                    ),
                    False,
                )
            )
        else:
            new_cloop.add_coedge(CoEdge(e_rail, c_rail, pc_rail, True))
            new_cloop.add_coedge(
                CoEdge(
                    e_right,
                    c_right,
                    PCurve2D(
                        NurbsCurve2D.make_line(UVVec2d(u_hi, v_far), UVVec2d(u_hi, v_c)),
                        0.0,
                        1.0,
                    ),
                    False,
                )
            )
            for k in range(len(far_coedges)):
                new_cloop.add_coedge(far_coedges[k])
            new_cloop.add_coedge(
                CoEdge(
                    e_left,
                    c_left,
                    PCurve2D(
                        NurbsCurve2D.make_line(UVVec2d(u_lo, v_far), UVVec2d(u_lo, v_c)),
                        0.0,
                        1.0,
                    ),
                    True,
                )
            )

        out_solid.faces[fi].set_outer_loop(new_cloop)

    out_solid.faces.append(f_fil0^)
    out_solid.faces.append(f_fil1^)
    out_solid.face_tags.append(Int32(len(out_solid.faces) - 2))
    out_solid.face_origins.append("fillet_g2:cone_half0")
    out_solid.face_tags.append(Int32(len(out_solid.faces) - 1))
    out_solid.face_origins.append("fillet_g2:cone_half1")
    out_solid.ensure_face_metadata("fillet")
    out_solid.recompute_aabbs()

    var mesh = tessellate_trimmed_brep_watertight(out_solid, 0.01)
    rep.solid = out_solid^
    rep.open_edges = mesh.open_edges
    rep.non_manifold = mesh.non_manifold_edges
    rep.volume = mesh.volume
    return rep^


# ---------------------------------------------------------------------------
# 3. Plane-NURBS Curved Edge Fillet on `TrimmedBRepSolid`
# ---------------------------------------------------------------------------


def _eval_nurbs3d_ext_d2(
    surf: NurbsSurface3D, normal_sign: Float64, u: Float64, v: Float64
) -> SurfaceEvalD2:
    """Exact 2nd-order eval of `NurbsSurface3D`, with smooth unclamped Bezier polynomial extension."""
    if surf.deg_u == 3 and surf.deg_v == 3 and surf.num_u == 4 and surf.num_v == 4:
        var bu = _bernstein3_d2(u)
        var bv = _bernstein3_d2(v)
        var a00 = Vec3d(0.0, 0.0, 0.0)
        var a10 = Vec3d(0.0, 0.0, 0.0)
        var a01 = Vec3d(0.0, 0.0, 0.0)
        var a20 = Vec3d(0.0, 0.0, 0.0)
        var a11 = Vec3d(0.0, 0.0, 0.0)
        var a02 = Vec3d(0.0, 0.0, 0.0)
        var w00 = 0.0
        var w10 = 0.0
        var w01 = 0.0
        var w20 = 0.0
        var w11 = 0.0
        var w02 = 0.0
        for i in range(4):
            var bi = bu[0][i]
            var dbi = bu[1][i]
            var d2bi = bu[2][i]
            for j in range(4):
                var bj = bv[0][j]
                var dbj = bv[1][j]
                var d2bj = bv[2][j]
                var cp = surf.ctrl_pts[i * 4 + j]
                var p = Vec3d(cp.x, cp.y, cp.z)  # already weighted
                var w = cp.w
                var c00 = bi * bj
                var c10 = dbi * bj
                var c01 = bi * dbj
                var c20 = d2bi * bj
                var c11 = dbi * dbj
                var c02 = bi * d2bj
                a00 = a00 + p * c00
                a10 = a10 + p * c10
                a01 = a01 + p * c01
                a20 = a20 + p * c20
                a11 = a11 + p * c11
                a02 = a02 + p * c02
                w00 += w * c00
                w10 += w * c10
                w01 += w * c01
                w20 += w * c20
                w11 += w * c11
                w02 += w * c02
        var inv_w = 1.0 / max(1.0e-15, w00)
        var pos = a00 * inv_w
        var su = (a10 - pos * w10) * inv_w
        var sv = (a01 - pos * w01) * inv_w
        var suu = (a20 - su * (2.0 * w10) - pos * w20) * inv_w
        var suv = (a11 - su * w01 - sv * w10 - pos * w11) * inv_w
        var svv = (a02 - sv * (2.0 * w01) - pos * w02) * inv_w
        return _finalize_eval_d2(pos, su, sv, suu, suv, svv, normal_sign)

    var du = surf.domain_u()
    var dv = surf.domain_v()
    var uc = _clamp64(u, du.u, du.v)
    var vc = _clamp64(v, dv.u, dv.v)
    var ev = surf.eval_d2(uc, vc)
    var d_u = u - uc
    var d_v = v - vc
    if abs(d_u) <= 1.0e-14 and abs(d_v) <= 1.0e-14:
        return _finalize_eval_d2(ev.p, ev.du, ev.dv, ev.duu, ev.duv, ev.dvv, normal_sign)
    var pos = (
        ev.p
        + ev.du * d_u
        + ev.dv * d_v
        + ev.duu * (0.5 * d_u * d_u)
        + ev.duv * (d_u * d_v)
        + ev.dvv * (0.5 * d_v * d_v)
    )
    var su = ev.du + ev.duu * d_u + ev.duv * d_v
    var sv = ev.dv + ev.duv * d_u + ev.dvv * d_v
    return _finalize_eval_d2(pos, su, sv, ev.duu, ev.duv, ev.dvv, normal_sign)


def _solve_plane_nurbs_station(
    nurbs_surf: NurbsSurface3D,
    nurbs_sign: Float64,
    p0_plane: Vec3d,
    n_plane: Vec3d,
    p_slice: Vec3d,
    e_dir: Vec3d,
    radius: Float64,
    sigma: Float64,
    u_init: Float64,
    v_init: Float64,
) -> Tuple[Bool, Float64, Float64, Float64, SurfaceEvalD2]:
    """Solve 2x2 nonlinear Newton rolling-ball station:
       `(S(u,v) + sigma*R*N(u,v) - p0_plane) . n_plane = sigma*R`
       `(S(u,v) + sigma*R*N(u,v) - p_slice) . e_dir = 0`.
    """
    var u = u_init
    var v = v_init
    var ev = _eval_nurbs3d_ext_d2(nurbs_surf, nurbs_sign, u, v)
    var f_norm = 1.0e30
    var sr = sigma * radius

    for _ in range(30):
        ev = _eval_nurbs3d_ext_d2(nurbs_surf, nurbs_sign, u, v)
        var center = ev.pos + ev.normal * sr
        var g0 = (center - p0_plane).dot(n_plane) - sr
        var g1 = (center - p_slice).dot(e_dir)
        f_norm = sqrt(g0 * g0 + g1 * g1)
        if f_norm <= 1.0e-13:
            return (True, u, v, f_norm, ev)

        var dc_du = ev.su + ev.nu * sr
        var dc_dv = ev.sv + ev.nv * sr
        var j00 = dc_du.dot(n_plane)
        var j01 = dc_dv.dot(n_plane)
        var j10 = dc_du.dot(e_dir)
        var j11 = dc_dv.dot(e_dir)
        var det = j00 * j11 - j01 * j10
        if abs(det) <= 1.0e-18:
            return (False, u, v, f_norm, ev)
        var inv_det = 1.0 / det
        var du_step = -(j11 * g0 - j01 * g1) * inv_det
        var dv_step = -(-j10 * g0 + j00 * g1) * inv_det

        var step = 1.0
        var accepted = False
        for _ in range(8):
            var un = u + step * du_step
            var vn = v + step * dv_step
            var evn = _eval_nurbs3d_ext_d2(nurbs_surf, nurbs_sign, un, vn)
            var cn = evn.pos + evn.normal * sr
            var gn0 = (cn - p0_plane).dot(n_plane) - sr
            var gn1 = (cn - p_slice).dot(e_dir)
            var fn_norm = sqrt(gn0 * gn0 + gn1 * gn1)
            if fn_norm < f_norm or fn_norm <= 1.0e-13:
                u = un
                v = vn
                ev = evn
                f_norm = fn_norm
                accepted = True
                break
            step *= 0.5
        if not accepted:
            u += 0.25 * du_step
            v += 0.25 * dv_step

    return (f_norm < 1.0e-8, u, v, f_norm, ev)


def _solve_plane_iso_u_on_nurbs(
    surf: NurbsSurface,
    w_val: Float64,
    p_cap: Vec3d,
    n_cap: Vec3d,
    u_init: Float64,
) -> Float64:
    """1D Newton solve for `u in [0, 1]` such that `(surf(u, w_val) - p_cap) . n_cap == 0`."""
    var u_min = surf.knots_u[surf.degree_u]
    var u_max = surf.knots_u[surf.num_u]
    var u = _clamp64(u_init, u_min, u_max)
    for _ in range(25):
        var ev = nurbs_eval_d2(surf, u, w_val)
        var g = (ev.pos - p_cap).dot(n_cap)
        if abs(g) <= 1.0e-13:
            break
        var dg = ev.su.dot(n_cap)
        if abs(dg) <= 1.0e-14:
            break
        var un = _clamp64(u - g / dg, u_min, u_max)
        if abs(un - u) <= 1.0e-14:
            u = un
            break
        u = un
    return u


def _interpolate_nurbs_grid_deg5(
    u_params: List[Float64],
    v_params: List[Float64],
    grid_pts: List[Vec3d],
) -> NurbsSurface3D:
    """Exact tensor-product degree-(5, 5) B-spline interpolation of `(nu x nv)` 3D grid."""
    var nu = len(u_params)
    var nv = len(v_params)
    var deg_u = min(5, max(1, nu - 1))
    var deg_v = min(5, max(1, nv - 1))
    var ku = make_averaged_knots(u_params, deg_u)
    var kv = make_averaged_knots(v_params, deg_v)

    var mat_u = List[Float64](length=nu * nu, fill=0.0)
    for row in range(nu):
        var sp = find_span(nu - 1, deg_u, u_params[row], ku)
        var N = basis_funs(sp, u_params[row], deg_u, ku)
        for r in range(deg_u + 1):
            mat_u[row * nu + (sp - deg_u + r)] = N[r]

    var mat_v = List[Float64](length=nv * nv, fill=0.0)
    for row in range(nv):
        var sp = find_span(nv - 1, deg_v, v_params[row], kv)
        var N = basis_funs(sp, v_params[row], deg_v, kv)
        for r in range(deg_v + 1):
            mat_v[row * nv + (sp - deg_v + r)] = N[r]

    var rhs_u = List[Float64](length=nu * nv * 3, fill=0.0)
    for i in range(nu):
        for j in range(nv):
            var pt = grid_pts[i * nv + j]
            var off = i * (nv * 3) + j * 3
            rhs_u[off + 0] = pt.x
            rhs_u[off + 1] = pt.y
            rhs_u[off + 2] = pt.z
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
    return NurbsSurface3D(deg_u, deg_v, ku, kv, nu, nv, cpts)


def _measure_plane_nurbs_continuity(
    fillet: NurbsSurface3D,
    p0_plane: Vec3d,
    n_plane: Vec3d,
    nurbs_surf: NurbsSurface3D,
    nurbs_sign: Float64,
    radius: Float64,
    num_samples: Int = 41,
) -> ContinuityReport:
    """Measure exact max G0 gap, max G1 angle (deg), and max G2 relative curvature jump (%) on `fillet`."""
    var rep = ContinuityReport(0.0, 0.0, 0.0, 0.0, 0)
    var du = fillet.domain_u()
    var dv = fillet.domain_v()
    var ns = max(5, num_samples)

    var mid_f = fillet.eval_d2(0.5 * (du.u + du.v), dv.u)
    var orient: Float64 = 1.0 if mid_f.normal.dot(n_plane) >= 0.0 else -1.0
    var k_ref = 1.0 / max(1.0e-6, radius)

    var uh = -1.0
    var vh = -1.0
    for i in range(ns):
        var frac = Float64(i) / Float64(ns - 1)
        var u = du.u + (du.v - du.u) * frac

        # Side 1: v = dv.u against Plane
        var f1 = fillet.eval_d2(u, dv.u)
        var g0_1 = abs((f1.p - p0_plane).dot(n_plane))
        var n_f1 = f1.normal * orient
        var g1_1 = acos(_clamp64(n_f1.dot(n_plane), -1.0, 1.0)) * _RAD_TO_DEG
        var sv1_sq = f1.dv.dot(f1.dv)
        var k_f1 = f1.dvv.dot(n_f1) / max(1.0e-24, sv1_sq)
        var g2_abs1 = abs(k_f1)
        var g2_rel1 = 100.0 * g2_abs1 / k_ref

        # Side 2: v = dv.v against curved NURBS surface
        var f2 = fillet.eval_d2(u, dv.v)
        var uv2 = _project_point_on_nurbs3d_local(nurbs_surf, f2.p, uh, vh)
        uh = uv2.u
        vh = uv2.v
        var e2 = _eval_nurbs3d_ext_d2(nurbs_surf, nurbs_sign, uv2.u, uv2.v)
        var g0_2 = vec3d_dist(f2.p, e2.pos)
        var n_f2 = f2.normal * orient
        var g1_2 = acos(_clamp64(n_f2.dot(e2.normal), -1.0, 1.0)) * _RAD_TO_DEG
        var sv2_sq = f2.dv.dot(f2.dv)
        var k_f2 = f2.dvv.dot(n_f2) / max(1.0e-24, sv2_sq)
        var k_s2 = e2.normal_curvature(_vec_norm(f2.dv))
        var g2_abs2 = abs(k_f2 - k_s2)
        var g2_rel2 = 100.0 * g2_abs2 / max(abs(k_s2), k_ref)

        rep.max_g0_gap = max(rep.max_g0_gap, max(g0_1, g0_2))
        rep.max_g1_angle_deg = max(rep.max_g1_angle_deg, max(g1_1, g1_2))
        rep.max_g2_abs_err = max(rep.max_g2_abs_err, max(g2_abs1, g2_abs2))
        rep.max_g2_rel_pct = max(rep.max_g2_rel_pct, max(g2_rel1, g2_rel2))
        rep.samples_checked += 2
    return rep


def _fillet_plane_nurbs_trimmed(
    solid: TrimmedBRepSolid,
    plane_idx: Int,
    nurbs_idx: Int,
    radius: Float64,
    num_stations: Int,
    gpu_grid_k: Int,
) raises -> TrimmedFilletReport:
    """Class-A G2 rolling-ball fillet on a curved Plane-NURBS edge directly on `TrimmedBRepSolid`."""
    var rep = TrimmedFilletReport()
    var shared_eid = _find_shared_outer_edge(solid, plane_idx, nurbs_idx)
    if shared_eid < 0:
        return _make_failed_fillet_report(
            solid, "Plane-NURBS faces do not share a topological outer edge"
        )

    var p_info = _is_planar_face(solid.faces[plane_idx])
    if not p_info[0] or not solid.faces[nurbs_idx].use_nurbs:
        return _make_failed_fillet_report(
            solid, "Plane-NURBS fillet requires one planar face and one curved NURBS face"
        )
    var p0_plane = p_info[1]
    var n_plane = _vec_norm(p_info[2])
    var nurbs_surf = solid.faces[nurbs_idx].nurbs_surf.copy()
    var nurbs_sign: Float64 = 1.0 if solid.faces[nurbs_idx].same_sense else -1.0

    var e_sh = solid.edges[shared_eid].copy()
    var v_start = e_sh.v0
    var v_end = e_sh.v1
    var p_start = solid.vertices[v_start]
    var p_end = solid.vertices[v_end]
    var chord = p_end - p_start
    var chord_proj = chord - n_plane * chord.dot(n_plane)
    var edge_span = chord_proj.length()
    if edge_span <= 1.0e-6:
        return _make_failed_fillet_report(solid, "Degenerate Plane-NURBS edge span")
    var e_dir = chord_proj * (1.0 / edge_span)

    # Locate the 4 incident edges and 2 planar end-cap faces at v_start and v_end
    var ep0 = _find_incident_edge_in_face(solid, plane_idx, v_start, shared_eid)
    var ep1 = _find_incident_edge_in_face(solid, plane_idx, v_end, shared_eid)
    var en0 = _find_incident_edge_in_face(solid, nurbs_idx, v_start, shared_eid)
    var en1 = _find_incident_edge_in_face(solid, nurbs_idx, v_end, shared_eid)
    if ep0 < 0 or ep1 < 0 or en0 < 0 or en1 < 0:
        return _make_failed_fillet_report(
            solid, "Could not locate incident boundary edges at Plane-NURBS endpoints"
        )

    var cap0_fi = _find_other_face_sharing_two_edges(solid, plane_idx, nurbs_idx, ep0, en0)
    var cap1_fi = _find_other_face_sharing_two_edges(solid, plane_idx, nurbs_idx, ep1, en1)
    if cap0_fi < 0 or cap1_fi < 0:
        return _make_failed_fillet_report(
            solid, "Could not locate end-cap faces for Plane-NURBS fillet"
        )
    var pc0 = _is_planar_face(solid.faces[cap0_fi])
    var pc1 = _is_planar_face(solid.faces[cap1_fi])
    if not pc0[0] or not pc1[0]:
        return _make_failed_fillet_report(solid, "End-cap faces must be planar for Plane-NURBS fillet")
    var p_cap0 = p_start
    var n_cap0 = _vec_norm(pc0[2])
    var p_cap1 = p_end
    var n_cap1 = _vec_norm(pc1[2])

    # Determine convexity from edge midpoint
    var dom_sh = e_sh.curve_3d.domain()
    var p_mid = e_sh.curve_3d.eval_point(0.5 * (dom_sh.u + dom_sh.v))
    var uv_mid = _project_point_on_nurbs3d_local(nurbs_surf, p_mid)
    var ev_mid_n = _eval_nurbs3d_ext_d2(nurbs_surf, nurbs_sign, uv_mid.u, uv_mid.v)
    var cent_p = _face_centroid_3d(solid.faces[plane_idx])
    var dp_raw = (cent_p - p_mid) - e_dir * (cent_p - p_mid).dot(e_dir)
    var in_plane = _vec_norm(dp_raw - n_plane * dp_raw.dot(n_plane))
    var sigma: Float64 = -1.0 if in_plane.dot(ev_mid_n.normal) < 0.0 else 1.0

    # Check radius fits inside face spans
    var plane_h0 = vec3d_dist(solid.vertices[_edge_other_vertex(solid, ep0, v_start)], p_start)
    var plane_h1 = vec3d_dist(solid.vertices[_edge_other_vertex(solid, ep1, v_end)], p_end)
    var nurbs_w0 = vec3d_dist(solid.vertices[_edge_other_vertex(solid, en0, v_start)], p_start)
    var nurbs_w1 = vec3d_dist(solid.vertices[_edge_other_vertex(solid, en1, v_end)], p_end)
    var min_dim = min(min(plane_h0, plane_h1), min(nurbs_w0, nurbs_w1))
    if radius >= 0.45 * min_dim or radius >= 0.45 * edge_span:
        return _make_failed_fillet_report(
            solid, "Fillet radius exceeds adjacent Plane-NURBS face span"
        )

    # March exact 3D rolling-ball stations across extended slice range s in [-s_pad, 1 + s_pad]
    var s_pad = max(0.25, min(0.45, 2.2 * radius / max(1.0e-6, edge_span)))
    var n_ext = max(41, num_stations + 16)
    var s_vals = List[Float64](capacity=n_ext)
    var u_sols = List[Float64](length=n_ext, fill=0.0)
    var v_sols = List[Float64](length=n_ext, fill=0.0)
    var evals = List[SurfaceEvalD2]()
    for _ in range(n_ext):
        evals.append(ev_mid_n)
    var residuals = List[Float64](length=n_ext, fill=0.0)
    for k in range(n_ext):
        var frac = Float64(k) / Float64(n_ext - 1)
        s_vals.append(-s_pad + (1.0 + 2.0 * s_pad) * frac)

    # Start marching from midpoint (s ~ 0.5) outward in both directions for rock-solid continuation
    var k_mid = n_ext // 2
    var seed_p = p_mid + (n_plane * (-sigma * radius))
    var uv_seed = _project_point_on_nurbs3d_local(nurbs_surf, seed_p)
    var sol_mid = _solve_plane_nurbs_station(
        nurbs_surf,
        nurbs_sign,
        p0_plane,
        n_plane,
        p_start + e_dir * (edge_span * s_vals[k_mid]),
        e_dir,
        radius,
        sigma,
        uv_seed.u,
        uv_seed.v,
    )
    if not sol_mid[0]:
        return _make_failed_fillet_report(
            solid, "Plane-NURBS rolling-ball Newton solver failed at midpoint"
        )
    u_sols[k_mid] = sol_mid[1]
    v_sols[k_mid] = sol_mid[2]
    residuals[k_mid] = sol_mid[3]
    evals[k_mid] = sol_mid[4]

    # Forward march k_mid+1 .. n_ext-1
    for k in range(k_mid + 1, n_ext):
        var p_sl = p_start + e_dir * (edge_span * s_vals[k])
        var u_guess = u_sols[k - 1]
        var v_guess = v_sols[k - 1]
        if k >= k_mid + 2:
            u_guess = 2.0 * u_sols[k - 1] - u_sols[k - 2]
            v_guess = 2.0 * v_sols[k - 1] - v_sols[k - 2]
        var sol = _solve_plane_nurbs_station(
            nurbs_surf, nurbs_sign, p0_plane, n_plane, p_sl, e_dir, radius, sigma, u_guess, v_guess
        )
        if not sol[0]:
            return _make_failed_fillet_report(
                solid, "Plane-NURBS rolling-ball Newton solver failed during forward march"
            )
        u_sols[k] = sol[1]
        v_sols[k] = sol[2]
        residuals[k] = sol[3]
        evals[k] = sol[4]

    # Backward march k_mid-1 .. 0
    var kb = k_mid - 1
    while kb >= 0:
        var p_sl = p_start + e_dir * (edge_span * s_vals[kb])
        var u_guess = u_sols[kb + 1]
        var v_guess = v_sols[kb + 1]
        if kb + 2 < n_ext:
            u_guess = 2.0 * u_sols[kb + 1] - u_sols[kb + 2]
            v_guess = 2.0 * v_sols[kb + 1] - v_sols[kb + 2]
        var sol = _solve_plane_nurbs_station(
            nurbs_surf, nurbs_sign, p0_plane, n_plane, p_sl, e_dir, radius, sigma, u_guess, v_guess
        )
        if not sol[0]:
            return _make_failed_fillet_report(
                solid, "Plane-NURBS rolling-ball Newton solver failed during backward march"
            )
        u_sols[kb] = sol[1]
        v_sols[kb] = sol[2]
        residuals[kb] = sol[3]
        evals[kb] = sol[4]
        kb -= 1

    # Assemble RollingBallResult & loft extended Class-A G2 NURBS fillet surface
    var rb_ext = RollingBallResult()
    rb_ext.sigma1 = sigma
    rb_ext.sigma2 = sigma
    var sr = sigma * radius
    var plane_fs = FilletSurface.plane(p0_plane, n_plane)

    for k in range(n_ext):
        var t = Float64(k) / Float64(n_ext - 1)
        var e2 = evals[k]
        var center = e2.pos + e2.normal * sr
        var q1 = center - n_plane * sr
        var uv1 = plane_fs.project_point(q1)
        var u1_v = _vec_norm(q1 - center)
        var u2_v = _vec_norm(e2.pos - center)
        var m_hat = _vec_norm(u1_v + u2_v)
        var tang1 = _vec_norm(m_hat - u1_v * m_hat.dot(u1_v))
        var tang2 = _vec_norm(m_hat - u2_v * m_hat.dot(u2_v))
        tang1 = _vec_norm(tang1 - n_plane * tang1.dot(n_plane))
        tang2 = _vec_norm(tang2 - e2.normal * tang2.dot(e2.normal))
        var kappa_n2 = e2.normal_curvature(tang2)
        rb_ext.max_contact_residual = max(rb_ext.max_contact_residual, residuals[k])
        rb_ext.stations.append(
            RollingBallStation(
                t,
                radius,
                0.0,
                uv1[0],
                uv1[1],
                u_sols[k],
                v_sols[k],
                center,
                e_dir,
                q1,
                e2.pos,
                e_dir,
                e_dir,
                n_plane,
                e2.normal,
                0.0,
                kappa_n2,
                center,
                radius,
                tang1,
                tang2,
                residuals[k],
                0.0,
                0.0,
                0.0,
                False,
            )
        )

    var fil_ext_n = build_fillet_g2_nurbs(rb_ext, 0.28, 0.22)

    # Reparameterize & trim extended G2 surface exactly between end-cap planes cap0 and cap1
    # Use Chebyshev-Lobatto clustered parameters so boundary 1st & 2nd derivatives (G1/G2) are machine-accurate!
    var nu_trim = 33
    var nv_trim = 33
    var tau_params = List[Float64](capacity=nu_trim)
    var w_params = List[Float64](capacity=nv_trim)
    for i in range(nu_trim):
        if i == 0:
            tau_params.append(0.0)
        elif i == nu_trim - 1:
            tau_params.append(1.0)
        else:
            tau_params.append(0.5 * (1.0 - cos(GEOM_PI * Float64(i) / Float64(nu_trim - 1))))
    for j in range(nv_trim):
        if j == 0:
            w_params.append(0.0)
        elif j == nv_trim - 1:
            w_params.append(1.0)
        else:
            w_params.append(0.5 * (1.0 - cos(GEOM_PI * Float64(j) / Float64(nv_trim - 1))))

    var u_s0_guess = s_pad / (1.0 + 2.0 * s_pad)
    var u_s1_guess = (1.0 + s_pad) / (1.0 + 2.0 * s_pad)
    var u0_by_w = List[Float64](capacity=nv_trim)
    var u1_by_w = List[Float64](capacity=nv_trim)
    for j in range(nv_trim):
        var wj = w_params[j]
        var u0_j = _solve_plane_iso_u_on_nurbs(fil_ext_n, wj, p_cap0, n_cap0, u_s0_guess)
        var u1_j = _solve_plane_iso_u_on_nurbs(fil_ext_n, wj, p_cap1, n_cap1, u_s1_guess)
        u_s0_guess = u0_j
        u_s1_guess = u1_j
        u0_by_w.append(u0_j)
        u1_by_w.append(u1_j)

    var grid_pts = List[Vec3d](capacity=nu_trim * nv_trim)
    for i in range(nu_trim):
        var tau = tau_params[i]
        for j in range(nv_trim):
            var u_ij = u0_by_w[j] + (u1_by_w[j] - u0_by_w[j]) * tau
            var ev_ij = nurbs_eval_d2(fil_ext_n, u_ij, w_params[j])
            grid_pts.append(ev_ij.pos)

    var fil_3d = _interpolate_nurbs_grid_deg5(tau_params, w_params, grid_pts)
    rep.fillet_patch = fil_3d.copy()

    # Verify trimmed contact rail endpoints lie strictly inside S_nurbs domain
    var du_n = nurbs_surf.domain_u()
    var dv_n = nurbs_surf.domain_v()
    var qn0_uv = _project_point_on_nurbs3d_local(nurbs_surf, fil_3d.eval_point(0.0, 1.0))
    var qn1_uv = _project_point_on_nurbs3d_local(nurbs_surf, fil_3d.eval_point(1.0, 1.0))
    if (
        qn0_uv.u < du_n.u - 1.0e-3
        or qn0_uv.u > du_n.v + 1.0e-3
        or qn0_uv.v < dv_n.u - 1.0e-3
        or qn0_uv.v > dv_n.v + 1.0e-3
        or qn1_uv.u < du_n.u - 1.0e-3
        or qn1_uv.u > du_n.v + 1.0e-3
        or qn1_uv.v < dv_n.u - 1.0e-3
        or qn1_uv.v > dv_n.v + 1.0e-3
    ):
        return _make_failed_fillet_report(
            solid, "Plane-NURBS contact rail exits NURBS surface domain"
        )

    # Audit exact Class-A G0/G1/G2 continuity on trimmed NURBS fillet surface
    var cont = _measure_plane_nurbs_continuity(
        fil_3d, p0_plane, n_plane, nurbs_surf, nurbs_sign, radius, 41
    )
    rep.max_g0 = cont.max_g0_gap
    rep.max_g1_deg = cont.max_g1_angle_deg
    rep.max_g2_pct = cont.max_g2_rel_pct

    # Evaluate on MAX 26.8 GPU Kernel #1
    var gpu_audit = _eval_fillet_patch_on_gpu(fil_3d, gpu_grid_k)
    rep.used_gpu = gpu_audit[0]
    rep.gpu_max_diff = gpu_audit[1]

    # Watertight topology surgery on `out_solid`
    var out_solid = solid.copy()
    var c_plane = _extract_iso_v_curve(fil_3d, 0)
    var c_nurbs = _extract_iso_v_curve(fil_3d, fil_3d.num_v - 1)
    var c_end0 = _extract_iso_u_curve(fil_3d, 0)
    var c_end1 = _extract_iso_u_curve(fil_3d, fil_3d.num_u - 1)

    var vp0 = out_solid.add_vertex(fil_3d.eval_point(0.0, 0.0), 1.0e-6)
    var vp1 = out_solid.add_vertex(fil_3d.eval_point(1.0, 0.0), 1.0e-6)
    var vn0 = out_solid.add_vertex(fil_3d.eval_point(0.0, 1.0), 1.0e-6)
    var vn1 = out_solid.add_vertex(fil_3d.eval_point(1.0, 1.0), 1.0e-6)

    var e_plane = out_solid.add_edge(vp0, vp1, c_plane)
    var e_nurbs = out_solid.add_edge(vn0, vn1, c_nurbs)
    var e_end0 = out_solid.add_edge(vp0, vn0, c_end0)
    var e_end1 = out_solid.add_edge(vp1, vn1, c_end1)

    var ep0_new = _shorten_edge_at_vertex(out_solid, ep0, v_start, vp0)
    var ep1_new = _shorten_edge_at_vertex(out_solid, ep1, v_end, vp1)
    var en0_new = _shorten_edge_at_vertex(out_solid, en0, v_start, vn0)
    var en1_new = _shorten_edge_at_vertex(out_solid, en1, v_end, vn1)

    _replace_edge_and_neighbors_in_face(
        out_solid, plane_idx, shared_eid, e_plane, vp0, vp1, ep0, ep0_new, ep1, ep1_new
    )
    _replace_edge_and_neighbors_in_face(
        out_solid, nurbs_idx, shared_eid, e_nurbs, vn0, vn1, en0, en0_new, en1, en1_new
    )
    _insert_fillet_arc_in_end_cap(
        out_solid, cap0_fi, v_start, ep0, ep0_new, vp0, en0, en0_new, vn0, e_end0
    )
    _insert_fillet_arc_in_end_cap(
        out_solid, cap1_fi, v_end, ep1, ep1_new, vp1, en1, en1_new, vn1, e_end1
    )

    var ev_f_mid = fil_3d.eval_d2(0.5, 0.0)
    var fil_sense = ev_f_mid.normal.dot(n_plane) >= 0.0
    var f_fil = _make_nurbs_quad_face(
        fil_3d, fil_sense, e_plane, e_end1, e_nurbs, e_end0, c_plane, c_end1, c_nurbs, c_end0
    )
    out_solid.faces.append(f_fil^)
    out_solid.face_tags.append(Int32(len(out_solid.faces) - 1))
    out_solid.face_origins.append("fillet_g2:plane_nurbs")
    out_solid.ensure_face_metadata("fillet")
    out_solid.recompute_aabbs()

    var mesh = tessellate_trimmed_brep_watertight(out_solid, 0.01)
    rep.solid = out_solid^
    rep.open_edges = mesh.open_edges
    rep.non_manifold = mesh.non_manifold_edges
    rep.volume = mesh.volume
    return rep^


# ---------------------------------------------------------------------------
# Public Entry Point: `fillet_trimmed_edge_v6`
# ---------------------------------------------------------------------------


def fillet_trimmed_edge_v6(
    solid: TrimmedBRepSolid,
    face_idx_a: Int,
    face_idx_b: Int,
    radius: Float64,
    num_stations: Int = 49,
    gpu_grid_k: Int = 9,
) raises -> TrimmedFilletReport:
    """Apply a Class-A G2 rolling-ball fillet directly to an edge on `TrimmedBRepSolid`.

    Supports:
      - Plane-Plane orthogonal & oblique dihedral edges
      - Plane-Cylinder curved edges (bore rims, cylinder cap rims, boss bases)
      - Plane-Cone frustum rims (exact analytical rolling-ball collar)
      - Plane-NURBS curved edges (2x2 Newton rolling-ball marching + end-cap trimming)
      - Cylinder-Cylinder perpendicular T-Pipe Viviani saddle junctions
    Evaluates the generated G2 NURBS fillet patch on the MAX 26.8 GPU (`eval_nurbs_grid_gpu`)
    and trims & stitches adjacent faces into a verified watertight `TrimmedBRepSolid`.
    Sets `success = False` and explicit `error_msg` on invalid indices, disjoint faces, out-of-bounds
    radii, or unsupported surface pairs.
    """
    var nf = len(solid.faces)
    if face_idx_a < 0 or face_idx_a >= nf or face_idx_b < 0 or face_idx_b >= nf:
        return _make_failed_fillet_report(solid, "Invalid face index for fillet_trimmed_edge_v6")
    if face_idx_a == face_idx_b:
        return _make_failed_fillet_report(solid, "face_idx_a and face_idx_b must be distinct")
    if not isfinite(radius) or radius <= 1.0e-7:
        return _make_failed_fillet_report(solid, "Fillet radius must be finite and > 1e-7")
    if not _faces_are_adjacent_or_intersecting(solid, face_idx_a, face_idx_b):
        return _make_failed_fillet_report(
            solid, "Selected faces are disjoint (not adjacent or intersecting)"
        )

    ref fa = solid.faces[face_idx_a]
    ref fb = solid.faces[face_idx_b]
    if not fa.use_nurbs and not fb.use_nurbs:
        var ka = fa.analytic_surf.kind
        var kb = fb.analytic_surf.kind
        if ka == SURFACE_PLANE and kb == SURFACE_PLANE:
            return _fillet_plane_plane_trimmed(
                solid, face_idx_a, face_idx_b, radius, num_stations, gpu_grid_k
            )
        if ka == SURFACE_PLANE and kb == SURFACE_CYLINDER:
            return _fillet_plane_cylinder_trimmed(
                solid, face_idx_a, face_idx_b, radius, num_stations, gpu_grid_k
            )
        if ka == SURFACE_CYLINDER and kb == SURFACE_PLANE:
            return _fillet_plane_cylinder_trimmed(
                solid, face_idx_b, face_idx_a, radius, num_stations, gpu_grid_k
            )
        if ka == SURFACE_PLANE and kb == SURFACE_CONE:
            return _fillet_plane_cone_trimmed(
                solid, face_idx_a, face_idx_b, radius, num_stations, gpu_grid_k
            )
        if ka == SURFACE_CONE and kb == SURFACE_PLANE:
            return _fillet_plane_cone_trimmed(
                solid, face_idx_b, face_idx_a, radius, num_stations, gpu_grid_k
            )
        if ka == SURFACE_CYLINDER and kb == SURFACE_CYLINDER:
            return _fillet_tpipe_cylinder_cylinder(
                solid, face_idx_a, face_idx_b, radius, num_stations, gpu_grid_k
            )

    var pa = _is_planar_face(fa)
    var pb = _is_planar_face(fb)
    if pa[0] and (not pb[0]) and fb.use_nurbs:
        return _fillet_plane_nurbs_trimmed(
            solid, face_idx_a, face_idx_b, radius, num_stations, gpu_grid_k
        )
    if pb[0] and (not pa[0]) and fa.use_nurbs:
        return _fillet_plane_nurbs_trimmed(
            solid, face_idx_b, face_idx_a, radius, num_stations, gpu_grid_k
        )
    if pa[0] and pb[0]:
        return _fillet_plane_plane_trimmed(
            solid, face_idx_a, face_idx_b, radius, num_stations, gpu_grid_k
        )

    return _make_failed_fillet_report(
        solid, "Unsupported surface pair for fillet_trimmed_edge_v6"
    )


# ---------------------------------------------------------------------------
# 4. Multi-Edge Fillet Chain with Automatic 3-Way Setback Corner Blending
# ---------------------------------------------------------------------------


def _solve_3x3_local(
    r0: Vec3d, r1: Vec3d, r2: Vec3d, d0: Float64, d1: Float64, d2: Float64
) -> Tuple[Bool, Vec3d]:
    """Cramer 3x3 linear solver `[r0; r1; r2] * x = [d0, d1, d2]^T` in Float64."""
    var c12 = r1.cross(r2)
    var det = r0.dot(c12)
    if abs(det) <= 1.0e-13:
        return (False, Vec3d(0.0, 0.0, 0.0))
    var inv_det = 1.0 / det
    var c20 = r2.cross(r0)
    var c01 = r0.cross(r1)
    return (True, (c12 * d0 + c20 * d1 + c01 * d2) * inv_det)


def _decompose_2vec(v: Vec3d, b0: Vec3d, b1: Vec3d) -> Tuple[Float64, Float64]:
    """Solve exact 2D normal equations `v ~= alpha * b0 + beta * b1`."""
    var g00 = b0.dot(b0)
    var g01 = b0.dot(b1)
    var g11 = b1.dot(b1)
    var rhs0 = v.dot(b0)
    var rhs1 = v.dot(b1)
    var det = g00 * g11 - g01 * g01
    if abs(det) <= 1.0e-20:
        return (rhs0 / max(1.0e-15, g00), 0.0)
    var inv_d = 1.0 / det
    return ((g11 * rhs0 - g01 * rhs1) * inv_d, (-g01 * rhs0 + g00 * rhs1) * inv_d)


def _build_g2_corner_octant_patch(
    c_sph: Vec3d,
    q0: Vec3d,
    q1: Vec3d,
    q2: Vec3d,
    c01: NurbsCurve3D,
    c12: NurbsCurve3D,
    c02: NurbsCurve3D,
) -> NurbsSurface3D:
    """Build exact G2 degree-(5, 5) corner octant patch matching 3 edge-fillet cross-sections bit-for-bit."""
    var e0 = q0 - c_sph
    var e1 = q1 - c_sph
    var e2 = q2 - c_sph

    var a01 = Array[Float64, 6](fill=0.0)
    var b01 = Array[Float64, 6](fill=0.0)
    var a02 = Array[Float64, 6](fill=0.0)
    var g02 = Array[Float64, 6](fill=0.0)
    var b12 = Array[Float64, 6](fill=0.0)
    var g12 = Array[Float64, 6](fill=0.0)

    for k in range(6):
        var d01 = _decompose_2vec(c01.ctrl_pts[k].to_vec3d() - c_sph, e0, e1)
        a01[k] = d01[0]
        b01[k] = d01[1]
        var d02 = _decompose_2vec(c02.ctrl_pts[k].to_vec3d() - c_sph, e0, e2)
        a02[k] = d02[0]
        g02[k] = d02[1]
        var d12 = _decompose_2vec(c12.ctrl_pts[k].to_vec3d() - c_sph, e1, e2)
        b12[k] = d12[0]
        g12[k] = d12[1]

    var ku = make_clamped_uniform_knots(6, 5)
    var kv = make_clamped_uniform_knots(6, 5)
    var cpts = List[Vec4d](capacity=36)
    for i in range(6):
        var fi = Float64(i) / 5.0
        for j in range(6):
            var p: Vec3d
            if j == 0:
                p = c01.ctrl_pts[i].to_vec3d()
            elif j == 5:
                p = q2
            elif i == 0:
                p = c02.ctrl_pts[j].to_vec3d()
            elif i == 5:
                p = c12.ctrl_pts[j].to_vec3d()
            else:
                var c0_coeff = a01[i] * a02[j]
                var c1_coeff = b01[i] * b12[j]
                var c2_coeff = (1.0 - fi) * g02[j] + fi * g12[j]
                p = c_sph + e0 * c0_coeff + e1 * c1_coeff + e2 * c2_coeff
            cpts.append(Vec4d(p.x, p.y, p.z, 1.0))

    return NurbsSurface3D(5, 5, ku, kv, 6, 6, cpts)


def _update_corner_incident_face(
    mut solid: TrimmedBRepSolid,
    fi: Int,
    e_prev_old: Int,
    e_prev_new: Int,
    e_rail_a_old: Int,
    e_rail_a_new: Int,
    v_rail_a_far: Int,
    v_corner_q: Int,
    e_rail_b_old: Int,
    e_rail_b_new: Int,
    v_rail_b_far: Int,
    e_next_old: Int,
    e_next_new: Int,
):
    """Trim a planar face incident to the 3-way corner, replacing its two corner edges by the two setback rails."""
    var face = solid.faces[fi].copy()
    var old_ces = face.outer_loop.coedges.copy()
    var n = len(old_ces)
    var new_loop = UVLoop(True)

    for ci in range(n):
        var ce = old_ces[ci].copy()
        var eid = ce.edge_id
        var prev_eid = old_ces[(ci + n - 1) % n].edge_id
        var next_eid = old_ces[(ci + 1) % n].edge_id
        if eid == e_rail_a_old:
            # Determine if this coedge runs far->corner or corner->far
            var starts_at_far = (prev_eid == e_prev_old)
            var want_v0 = v_rail_a_far if starts_at_far else v_corner_q
            var c_r = solid.edges[e_rail_a_new].curve_3d.copy()
            var pc_r = _fit_uv_pcurve_on_face(face, c_r, 17)
            var ss = (solid.edges[e_rail_a_new].v0 == want_v0)
            new_loop.add_coedge(CoEdge(e_rail_a_new, c_r, pc_r, ss))
        elif eid == e_rail_b_old:
            var ends_at_far = (next_eid == e_next_old)
            var want_v0 = v_corner_q if ends_at_far else v_rail_b_far
            var c_r = solid.edges[e_rail_b_new].curve_3d.copy()
            var pc_r = _fit_uv_pcurve_on_face(face, c_r, 17)
            var ss = (solid.edges[e_rail_b_new].v0 == want_v0)
            new_loop.add_coedge(CoEdge(e_rail_b_new, c_r, pc_r, ss))
        elif eid == e_prev_old:
            var c_p = solid.edges[e_prev_new].curve_3d.copy()
            var pc_p = _fit_uv_pcurve_on_face(face, c_p, 17)
            new_loop.add_coedge(CoEdge(e_prev_new, c_p, pc_p, ce.same_sense))
        elif eid == e_next_old:
            var c_n = solid.edges[e_next_new].curve_3d.copy()
            var pc_n = _fit_uv_pcurve_on_face(face, c_n, 17)
            new_loop.add_coedge(CoEdge(e_next_new, c_n, pc_n, ce.same_sense))
        else:
            new_loop.add_coedge(ce)

    solid.faces[fi].set_outer_loop(new_loop)


def fillet_trimmed_edge_chain_v6(
    solid: TrimmedBRepSolid,
    edge_face_pairs: List[Tuple[Int, Int]],
    radius: Float64,
    num_stations: Int = 33,
) raises -> TrimmedFilletReport:
    """Apply a multi-edge Class-A G2 fillet chain with automatic 3-way setback corner blending.

    Supports:
      - Single-edge chains (`len == 1`): delegates to `fillet_trimmed_edge_v6`.
      - 3-edge concurrent corner chains (`len == 3`, 3 planar faces meeting at a shared 3-way vertex):
        trims all 3 incident faces back by exact setback, inserts 3 Class-A G2 NURBS edge fillet strips,
        and closes the 3-way corner seamlessly with an exact degree-(5, 5) G2 spherical-octant corner patch
        (`open_edges = 0`, `non_manifold = 0`, `G2_pct < 1e-5%`, `used_gpu = True`).
    """
    var n_pairs = len(edge_face_pairs)
    if n_pairs == 0:
        return _make_failed_fillet_report(solid, "Empty edge_face_pairs for fillet_trimmed_edge_chain_v6")
    if not isfinite(radius) or radius <= 1.0e-7:
        return _make_failed_fillet_report(solid, "Fillet radius must be finite and > 1e-7")
    if n_pairs == 1:
        return fillet_trimmed_edge_v6(
            solid, edge_face_pairs[0][0], edge_face_pairs[0][1], radius, num_stations
        )
    if n_pairs != 3:
        return _make_failed_fillet_report(
            solid, "fillet_trimmed_edge_chain_v6 supports 1-edge or 3-edge concurrent corner chains"
        )

    var nf = len(solid.faces)
    # Collect the 3 unique face indices from the 3 edge pairs
    var uniq_faces = List[Int]()
    for i in range(3):
        var a = edge_face_pairs[i][0]
        var b = edge_face_pairs[i][1]
        if a < 0 or a >= nf or b < 0 or b >= nf or a == b:
            return _make_failed_fillet_report(
                solid, "Invalid face index in edge_face_pairs"
            )
        var has_a = False
        var has_b = False
        for k in range(len(uniq_faces)):
            if uniq_faces[k] == a:
                has_a = True
            if uniq_faces[k] == b:
                has_b = True
        if not has_a:
            uniq_faces.append(a)
        if not has_b:
            uniq_faces.append(b)

    if len(uniq_faces) != 3:
        return _make_failed_fillet_report(
            solid, "3-edge corner chain requires 3 distinct faces meeting at a shared corner vertex"
        )

    var f0 = uniq_faces[0]
    var f1 = uniq_faces[1]
    var f2 = uniq_faces[2]
    var p0_info = _is_planar_face(solid.faces[f0])
    var p1_info = _is_planar_face(solid.faces[f1])
    var p2_info = _is_planar_face(solid.faces[f2])
    if not p0_info[0] or not p1_info[0] or not p2_info[0]:
        return _make_failed_fillet_report(
            solid, "3-edge corner chain requires 3 planar faces"
        )

    var n0 = _vec_norm(p0_info[2])
    var n1 = _vec_norm(p1_info[2])
    var n2 = _vec_norm(p2_info[2])
    var det_n = n0.cross(n1).dot(n2)
    if abs(det_n) <= 1.0e-6:
        return _make_failed_fillet_report(
            solid, "3 corner faces have linearly dependent normals"
        )
    # Canonicalize to right-handed order (n0 x n1 . n2 > 0)
    if det_n < 0.0:
        var tmp_f = f1
        f1 = f2
        f2 = tmp_f
        var tmp_n = n1
        n1 = n2
        n2 = tmp_n

    var e01 = _find_shared_outer_edge(solid, f0, f1)
    var e12 = _find_shared_outer_edge(solid, f1, f2)
    var e20 = _find_shared_outer_edge(solid, f2, f0)
    if e01 < 0 or e12 < 0 or e20 < 0:
        return _make_failed_fillet_report(
            solid, "3 corner faces must be pairwise adjacent along shared edges"
        )

    # Identify unique shared corner vertex v_c common to e01, e12, e20
    var e01_v0 = solid.edges[e01].v0
    var e01_v1 = solid.edges[e01].v1
    var e12_v0 = solid.edges[e12].v0
    var e12_v1 = solid.edges[e12].v1
    var e20_v0 = solid.edges[e20].v0
    var e20_v1 = solid.edges[e20].v1
    var v_c = -1
    if (e01_v0 == e12_v0 or e01_v0 == e12_v1) and (e01_v0 == e20_v0 or e01_v0 == e20_v1):
        v_c = e01_v0
    elif (e01_v1 == e12_v0 or e01_v1 == e12_v1) and (e01_v1 == e20_v0 or e01_v1 == e20_v1):
        v_c = e01_v1
    if v_c < 0:
        return _make_failed_fillet_report(
            solid, "3 edges do not meet at a single shared corner vertex"
        )

    var v_far01 = _edge_other_vertex(solid, e01, v_c)
    var v_far12 = _edge_other_vertex(solid, e12, v_c)
    var v_far20 = _edge_other_vertex(solid, e20, v_c)
    var p_c = solid.vertices[v_c]
    var p_far01 = solid.vertices[v_far01]
    var p_far12 = solid.vertices[v_far12]
    var p_far20 = solid.vertices[v_far20]

    var l01 = vec3d_dist(p_c, p_far01)
    var l12 = vec3d_dist(p_c, p_far12)
    var l20 = vec3d_dist(p_c, p_far20)
    if min(l01, min(l12, l20)) <= 1.0e-6:
        return _make_failed_fillet_report(solid, "Degenerate corner edge length")

    var t01 = (p_far01 - p_c) * (1.0 / l01)
    var t12 = (p_far12 - p_c) * (1.0 / l12)
    var t20 = (p_far20 - p_c) * (1.0 / l20)

    # Convex corner: edge t01 leaves corner toward interior (-n2), so t01 . n2 < 0 => sigma = -1
    var sigma: Float64 = -1.0 if t01.dot(n2) < 0.0 else 1.0
    var sr = sigma * radius

    # Solve exact 3-way spherical corner center C_sph tangent to f0, f1, f2
    var sph_sol = _solve_3x3_local(
        n0, n1, n2, n0.dot(p_c) + sr, n1.dot(p_c) + sr, n2.dot(p_c) + sr
    )
    if not sph_sol[0]:
        return _make_failed_fillet_report(solid, "Failed to solve 3-way spherical corner center")
    var c_sph = sph_sol[1]
    var q0 = c_sph - n0 * sr
    var q1 = c_sph - n1 * sr
    var q2 = c_sph - n2 * sr

    # Compute exact setback positions along the 3 edges
    var s01 = (c_sph - p_c).dot(t01)
    var s12 = (c_sph - p_c).dot(t12)
    var s20 = (c_sph - p_c).dot(t20)
    if (
        s01 <= 1.0e-6
        or s01 >= l01 - 1.0e-5
        or s12 <= 1.0e-6
        or s12 >= l12 - 1.0e-5
        or s20 <= 1.0e-6
        or s20 >= l20 - 1.0e-5
    ):
        return _make_failed_fillet_report(
            solid, "Fillet radius exceeds corner edge length"
        )

    # Locate the 6 far-end incident edges and 3 far end-cap faces
    var ef0_01 = _find_incident_edge_in_face(solid, f0, v_far01, e01)
    var ef1_01 = _find_incident_edge_in_face(solid, f1, v_far01, e01)
    var ef1_12 = _find_incident_edge_in_face(solid, f1, v_far12, e12)
    var ef2_12 = _find_incident_edge_in_face(solid, f2, v_far12, e12)
    var ef2_20 = _find_incident_edge_in_face(solid, f2, v_far20, e20)
    var ef0_20 = _find_incident_edge_in_face(solid, f0, v_far20, e20)
    if (
        ef0_01 < 0
        or ef1_01 < 0
        or ef1_12 < 0
        or ef2_12 < 0
        or ef2_20 < 0
        or ef0_20 < 0
    ):
        return _make_failed_fillet_report(
            solid, "Could not locate far-end boundary edges for 3-edge corner chain"
        )

    var cap_01 = _find_other_face_sharing_two_edges(solid, f0, f1, ef0_01, ef1_01)
    var cap_12 = _find_other_face_sharing_two_edges(solid, f1, f2, ef1_12, ef2_12)
    var cap_20 = _find_other_face_sharing_two_edges(solid, f2, f0, ef2_20, ef0_20)
    if cap_01 < 0 or cap_12 < 0 or cap_20 < 0:
        return _make_failed_fillet_report(
            solid, "Could not locate far end-cap faces for 3-edge corner chain"
        )

    # March 3 exact rolling-ball edge fillets with automatic setback from c_sph to far ends
    var fs0 = FilletSurface.plane(p_c, n0)
    var fs1 = FilletSurface.plane(p_c, n1)
    var fs2 = FilletSurface.plane(p_c, n2)
    var n_st = max(9, num_stations)

    var rb01 = march_rolling_ball_fillet(
        fs0, fs1, SpineCurve.line(p_c + t01 * s01, p_far01), RadiusLaw.constant(radius), sigma, sigma, n_st
    )
    var rb12 = march_rolling_ball_fillet(
        fs1, fs2, SpineCurve.line(p_c + t12 * s12, p_far12), RadiusLaw.constant(radius), sigma, sigma, n_st
    )
    var rb20 = march_rolling_ball_fillet(
        fs2, fs0, SpineCurve.line(p_c + t20 * s20, p_far20), RadiusLaw.constant(radius), sigma, sigma, n_st
    )
    if not rb01.converged or not rb12.converged or not rb20.converged:
        return _make_failed_fillet_report(
            solid, "Rolling-ball solver failed to converge on 3-edge corner chain"
        )

    var fil01_n = build_fillet_g2_nurbs(rb01, 0.28, 0.22)
    var fil12_n = build_fillet_g2_nurbs(rb12, 0.28, 0.22)
    var fil20_n = build_fillet_g2_nurbs(rb20, 0.28, 0.22)

    var cont01 = measure_continuity_g0_g1_g2(fil01_n, fs0, fs1, rb01, 33)
    var cont12 = measure_continuity_g0_g1_g2(fil12_n, fs1, fs2, rb12, 33)
    var cont20 = measure_continuity_g0_g1_g2(fil20_n, fs2, fs0, rb20, 33)

    var rep = TrimmedFilletReport()
    rep.max_g0 = max(cont01.max_g0_gap, max(cont12.max_g0_gap, cont20.max_g0_gap))
    rep.max_g1_deg = max(
        cont01.max_g1_angle_deg, max(cont12.max_g1_angle_deg, cont20.max_g1_angle_deg)
    )
    rep.max_g2_pct = max(
        cont01.max_g2_rel_pct, max(cont12.max_g2_rel_pct, cont20.max_g2_rel_pct)
    )

    var fil01 = _nurbs_to_nurbs3d(fil01_n)
    var fil12 = _nurbs_to_nurbs3d(fil12_n)
    var fil20 = _nurbs_to_nurbs3d(fil20_n)

    # Extract exact degree-5 corner boundary curves & build seamless G2 octant corner patch
    var c_c01 = _extract_iso_u_curve(fil01, 0)  # Q0 -> Q1
    var c_c12 = _extract_iso_u_curve(fil12, 0)  # Q1 -> Q2
    var c_c20_raw = _extract_iso_u_curve(fil20, 0)  # Q2 -> Q0
    var c_c02 = _reverse_nurbs_curve_3d(c_c20_raw)  # Q0 -> Q2

    var s_corner = _build_g2_corner_octant_patch(c_sph, q0, q1, q2, c_c01, c_c12, c_c02)
    rep.fillet_patch = s_corner.copy()

    # Audit edge fillets and corner octant patch on MAX 26.8 GPU Kernel #1
    var g01 = _eval_fillet_patch_on_gpu(fil01, 9)
    var g12 = _eval_fillet_patch_on_gpu(fil12, 9)
    var g20 = _eval_fillet_patch_on_gpu(fil20, 9)
    var gc = _eval_fillet_patch_on_gpu(s_corner, 9)
    rep.used_gpu = g01[0] and g12[0] and g20[0] and gc[0]
    rep.gpu_max_diff = max(max(g01[1], g12[1]), max(g20[1], gc[1]))

    # Assemble watertight corner-blended `TrimmedBRepSolid`
    var out_solid = solid.copy()

    var v_q0 = out_solid.add_vertex(q0, 1.0e-6)
    var v_q1 = out_solid.add_vertex(q1, 1.0e-6)
    var v_q2 = out_solid.add_vertex(q2, 1.0e-6)

    var v_q0_f01 = out_solid.add_vertex(fil01.eval_point(1.0, 0.0), 1.0e-6)
    var v_q1_f01 = out_solid.add_vertex(fil01.eval_point(1.0, 1.0), 1.0e-6)
    var v_q1_f12 = out_solid.add_vertex(fil12.eval_point(1.0, 0.0), 1.0e-6)
    var v_q2_f12 = out_solid.add_vertex(fil12.eval_point(1.0, 1.0), 1.0e-6)
    var v_q2_f20 = out_solid.add_vertex(fil20.eval_point(1.0, 0.0), 1.0e-6)
    var v_q0_f20 = out_solid.add_vertex(fil20.eval_point(1.0, 1.0), 1.0e-6)

    # 6 straight contact rails (from corner contact vertex to far cap vertex)
    var cr_01_0 = NurbsCurve3D.make_line(out_solid.vertices[v_q0], out_solid.vertices[v_q0_f01])
    var cr_01_1 = NurbsCurve3D.make_line(out_solid.vertices[v_q1], out_solid.vertices[v_q1_f01])
    var cr_12_1 = NurbsCurve3D.make_line(out_solid.vertices[v_q1], out_solid.vertices[v_q1_f12])
    var cr_12_2 = NurbsCurve3D.make_line(out_solid.vertices[v_q2], out_solid.vertices[v_q2_f12])
    var cr_20_2 = NurbsCurve3D.make_line(out_solid.vertices[v_q2], out_solid.vertices[v_q2_f20])
    var cr_20_0 = NurbsCurve3D.make_line(out_solid.vertices[v_q0], out_solid.vertices[v_q0_f20])

    var er_01_0 = out_solid.add_edge(v_q0, v_q0_f01, cr_01_0)
    var er_01_1 = out_solid.add_edge(v_q1, v_q1_f01, cr_01_1)
    var er_12_1 = out_solid.add_edge(v_q1, v_q1_f12, cr_12_1)
    var er_12_2 = out_solid.add_edge(v_q2, v_q2_f12, cr_12_2)
    var er_20_2 = out_solid.add_edge(v_q2, v_q2_f20, cr_20_2)
    var er_20_0 = out_solid.add_edge(v_q0, v_q0_f20, cr_20_0)

    # 3 curved far-end fillet arcs + 3 curved corner arcs + 1 degenerate pole edge at Q2
    var c_far01 = _extract_iso_u_curve(fil01, fil01.num_u - 1)
    var c_far12 = _extract_iso_u_curve(fil12, fil12.num_u - 1)
    var c_far20 = _extract_iso_u_curve(fil20, fil20.num_u - 1)
    var c_pole = NurbsCurve3D.make_line(out_solid.vertices[v_q2], out_solid.vertices[v_q2])

    var e_far01 = out_solid.add_edge(v_q0_f01, v_q1_f01, c_far01)
    var e_far12 = out_solid.add_edge(v_q1_f12, v_q2_f12, c_far12)
    var e_far20 = out_solid.add_edge(v_q2_f20, v_q0_f20, c_far20)
    var e_c01 = out_solid.add_edge(v_q0, v_q1, c_c01)
    var e_c12 = out_solid.add_edge(v_q1, v_q2, c_c12)
    var e_c02 = out_solid.add_edge(v_q0, v_q2, c_c02)
    var e_pole = out_solid.add_edge(v_q2, v_q2, c_pole, True)

    # Shorten the 6 far-end edges meeting v_far01, v_far12, v_far20
    var ef0_01_n = _shorten_edge_at_vertex(out_solid, ef0_01, v_far01, v_q0_f01)
    var ef1_01_n = _shorten_edge_at_vertex(out_solid, ef1_01, v_far01, v_q1_f01)
    var ef1_12_n = _shorten_edge_at_vertex(out_solid, ef1_12, v_far12, v_q1_f12)
    var ef2_12_n = _shorten_edge_at_vertex(out_solid, ef2_12, v_far12, v_q2_f12)
    var ef2_20_n = _shorten_edge_at_vertex(out_solid, ef2_20, v_far20, v_q2_f20)
    var ef0_20_n = _shorten_edge_at_vertex(out_solid, ef0_20, v_far20, v_q0_f20)

    # Trim the 3 incident corner faces (f0, f1, f2)
    _update_corner_incident_face(
        out_solid, f0, ef0_01, ef0_01_n, e01, er_01_0, v_q0_f01, v_q0, e20, er_20_0, v_q0_f20, ef0_20, ef0_20_n
    )
    _update_corner_incident_face(
        out_solid, f1, ef1_12, ef1_12_n, e12, er_12_1, v_q1_f12, v_q1, e01, er_01_1, v_q1_f01, ef1_01, ef1_01_n
    )
    _update_corner_incident_face(
        out_solid, f2, ef2_20, ef2_20_n, e20, er_20_2, v_q2_f20, v_q2, e12, er_12_2, v_q2_f12, ef2_12, ef2_12_n
    )

    # Insert the 3 far-end curved arcs into cap_01, cap_12, cap_20
    _insert_fillet_arc_in_end_cap(
        out_solid, cap_01, v_far01, ef0_01, ef0_01_n, v_q0_f01, ef1_01, ef1_01_n, v_q1_f01, e_far01
    )
    _insert_fillet_arc_in_end_cap(
        out_solid, cap_12, v_far12, ef1_12, ef1_12_n, v_q1_f12, ef2_12, ef2_12_n, v_q2_f12, e_far12
    )
    _insert_fillet_arc_in_end_cap(
        out_solid, cap_20, v_far20, ef2_20, ef2_20_n, v_q2_f20, ef0_20, ef0_20_n, v_q0_f20, e_far20
    )

    # Create the 3 edge fillet faces & 1 corner octant patch with exact outward normals
    var s01_sense = fil01.eval_d2(0.5, 0.0).normal.dot(n0) >= 0.0
    var s12_sense = fil12.eval_d2(0.5, 0.0).normal.dot(n1) >= 0.0
    var s20_sense = fil20.eval_d2(0.5, 0.0).normal.dot(n2) >= 0.0
    var c_sense = s_corner.eval_d2(0.5, 0.5).normal.dot(n0 + n1 + n2) >= 0.0

    var f_fil01 = _make_nurbs_quad_face(
        fil01, s01_sense, er_01_0, e_far01, er_01_1, e_c01, cr_01_0, c_far01, cr_01_1, c_c01
    )
    var f_fil12 = _make_nurbs_quad_face(
        fil12, s12_sense, er_12_1, e_far12, er_12_2, e_c12, cr_12_1, c_far12, cr_12_2, c_c12
    )
    # On fil20: u=0 walks v: 1->0 (Q0 -> Q2) in CCW, matching e_c02 forward (s_u0 = True)
    var f_fil20 = _make_nurbs_quad_face_senses(
        fil20,
        s20_sense,
        er_20_2,
        True,
        e_far20,
        True,
        er_20_0,
        False,
        e_c02,
        True,
        cr_20_2,
        c_far20,
        cr_20_0,
        c_c02,
    )
    # Corner octant patch: v=0 is e_c01 (Q0->Q1), u=1 is e_c12 (Q1->Q2), v=1 is degenerate e_pole (Q2), u=0 is e_c02 reversed (Q2->Q0)
    var f_corner = _make_nurbs_quad_face_senses(
        s_corner,
        c_sense,
        e_c01,
        True,
        e_c12,
        True,
        e_pole,
        True,
        e_c02,
        False,
        c_c01,
        c_c12,
        c_pole,
        c_c02,
    )

    out_solid.faces.append(f_fil01^)
    out_solid.faces.append(f_fil12^)
    out_solid.faces.append(f_fil20^)
    out_solid.faces.append(f_corner^)
    out_solid.face_tags.append(Int32(len(out_solid.faces) - 4))
    out_solid.face_origins.append("fillet_chain:edge01")
    out_solid.face_tags.append(Int32(len(out_solid.faces) - 3))
    out_solid.face_origins.append("fillet_chain:edge12")
    out_solid.face_tags.append(Int32(len(out_solid.faces) - 2))
    out_solid.face_origins.append("fillet_chain:edge20")
    out_solid.face_tags.append(Int32(len(out_solid.faces) - 1))
    out_solid.face_origins.append("fillet_chain:corner_octant")
    out_solid.ensure_face_metadata("fillet_chain")
    out_solid.recompute_aabbs()

    var mesh = tessellate_trimmed_brep_watertight(out_solid, 0.01)
    rep.solid = out_solid^
    rep.open_edges = mesh.open_edges
    rep.non_manifold = mesh.non_manifold_edges
    rep.volume = mesh.volume
    return rep^


comptime FilletSolidResult = TrimmedFilletReport


# ---------------------------------------------------------------------------
# 5. Variable-Radius Rolling-Ball Fillet on `TrimmedBRepSolid`
# ---------------------------------------------------------------------------


def fillet_trimmed_edge_variable_v6(
    solid: TrimmedBRepSolid,
    face_a: Int,
    face_b: Int,
    r_start: Float64,
    r_end: Float64,
    use_gpu: Bool = True,
) raises -> FilletSolidResult:
    """Apply a smooth cubic-Hermite variable-radius G2 rolling-ball fillet to a Plane-Plane edge.

    Uses `r(s) = r_start + (r_end - r_start) * (3*s^2 - 2*s^3)` along spine `s in [0, 1]`
    with zero-slope endpoints (`r'(0) = r'(1) = 0`) so end-cap profiles match circular radii
    `r_start` and `r_end` smoothly, trims `face_a`, `face_b`, and both end-caps along the
    exact curved contact rails, audits the G2 NURBS patch on GPU when `use_gpu=True`, and
    stitches a verified watertight `TrimmedBRepSolid`.
    """
    var nf = len(solid.faces)
    if face_a < 0 or face_a >= nf or face_b < 0 or face_b >= nf:
        return _make_failed_fillet_report(
            solid, "Invalid face index for fillet_trimmed_edge_variable_v6"
        )
    if face_a == face_b:
        return _make_failed_fillet_report(
            solid, "face_a and face_b must be distinct"
        )
    if (
        not isfinite(r_start)
        or not isfinite(r_end)
        or r_start <= 1.0e-7
        or r_end <= 1.0e-7
    ):
        return _make_failed_fillet_report(
            solid, "Variable fillet radii r_start and r_end must be finite and > 1e-7"
        )
    if not _faces_are_adjacent_or_intersecting(solid, face_a, face_b):
        return _make_failed_fillet_report(
            solid, "Selected faces are disjoint (not adjacent or intersecting)"
        )

    var shared_eid = _find_shared_outer_edge(solid, face_a, face_b)
    if shared_eid < 0:
        return _make_failed_fillet_report(
            solid, "Faces do not share a topological outer edge"
        )

    var pa = _is_planar_face(solid.faces[face_a])
    var pb = _is_planar_face(solid.faces[face_b])
    if not pa[0] or not pb[0]:
        return _make_failed_fillet_report(
            solid, "fillet_trimmed_edge_variable_v6 currently requires two planar faces"
        )
    var n1 = _vec_norm(pa[2])
    var n2 = _vec_norm(pb[2])
    var dot_n = _clamp64(n1.dot(n2), -1.0, 1.0)
    if abs(dot_n) > 1.0 - 1.0e-6:
        return _make_failed_fillet_report(
            solid, "Planar faces are parallel or coplanar"
        )

    var e_sh = solid.edges[shared_eid].copy()
    var v_start = e_sh.v0
    var v_end = e_sh.v1
    var p0 = solid.vertices[v_start]
    var p1 = solid.vertices[v_end]
    var edge_vec = p1 - p0
    var edge_len = edge_vec.length()
    if edge_len <= 1.0e-6:
        return _make_failed_fillet_report(solid, "Shared edge has zero length")
    var t_edge = edge_vec * (1.0 / edge_len)

    var c_mid = (p0 + p1) * 0.5
    var cent_a = _face_centroid_3d(solid.faces[face_a])
    var cent_b = _face_centroid_3d(solid.faces[face_b])
    var da_raw = (cent_a - c_mid) - t_edge * (cent_a - c_mid).dot(t_edge)
    var db_raw = (cent_b - c_mid) - t_edge * (cent_b - c_mid).dot(t_edge)
    var in1 = _vec_norm(da_raw - n1 * da_raw.dot(n1))
    var in2 = _vec_norm(db_raw - n2 * db_raw.dot(n2))
    if in1.length() <= 1.0e-9 or in2.length() <= 1.0e-9:
        return _make_failed_fillet_report(solid, "Degenerate planar face interior direction")

    var sigma: Float64 = -1.0 if in1.dot(n2) < 0.0 else 1.0
    var alpha = acos(dot_n)
    var r_max = max(r_start, r_end)
    var d_setback_max = r_max * sin(0.5 * alpha) / max(1.0e-6, cos(0.5 * alpha))

    var ea0 = _find_incident_edge_in_face(solid, face_a, v_start, shared_eid)
    var ea1 = _find_incident_edge_in_face(solid, face_a, v_end, shared_eid)
    var eb0 = _find_incident_edge_in_face(solid, face_b, v_start, shared_eid)
    var eb1 = _find_incident_edge_in_face(solid, face_b, v_end, shared_eid)
    if ea0 < 0 or ea1 < 0 or eb0 < 0 or eb1 < 0:
        return _make_failed_fillet_report(
            solid, "Could not locate incident edges at variable fillet endpoints"
        )

    var cap0_fi = _find_other_face_sharing_two_edges(solid, face_a, face_b, ea0, eb0)
    var cap1_fi = _find_other_face_sharing_two_edges(solid, face_a, face_b, ea1, eb1)
    if cap0_fi < 0 or cap1_fi < 0:
        return _make_failed_fillet_report(
            solid, "Could not locate end-cap faces for variable fillet"
        )

    var pc0 = _is_planar_face(solid.faces[cap0_fi])
    var pc1 = _is_planar_face(solid.faces[cap1_fi])
    if not pc0[0] or not pc1[0]:
        return _make_failed_fillet_report(solid, "End-cap faces must be planar")
    if abs(pc0[2].dot(t_edge)) < 0.999 or abs(pc1[2].dot(t_edge)) < 0.999:
        return _make_failed_fillet_report(
            solid, "End-cap faces must be perpendicular to shared edge"
        )

    var va0_other = _edge_other_vertex(solid, ea0, v_start)
    var va1_other = _edge_other_vertex(solid, ea1, v_end)
    var vb0_other = _edge_other_vertex(solid, eb0, v_start)
    var vb1_other = _edge_other_vertex(solid, eb1, v_end)
    var min_span = min(
        min(
            (solid.vertices[va0_other] - p0).dot(in1),
            (solid.vertices[va1_other] - p1).dot(in1),
        ),
        min(
            (solid.vertices[vb0_other] - p0).dot(in2),
            (solid.vertices[vb1_other] - p1).dot(in2),
        ),
    )
    if d_setback_max >= min_span - 1.0e-5:
        return _make_failed_fillet_report(
            solid, "Maximum variable fillet radius setback exceeds adjacent face span"
        )

    # March exact rolling-ball stations with C1 cubic-Hermite radius law r(s)
    var s1 = FilletSurface.plane(p0, n1)
    var s2 = FilletSurface.plane(p0, n2)
    var spine = SpineCurve.line(p0, p1)
    var law = RadiusLaw.scurve_hermite(r_start, r_end)
    var rb = march_rolling_ball_fillet(s1, s2, spine, law, sigma, sigma, 41)
    if not rb.converged or rb.has_retrograde_rail:
        return _make_failed_fillet_report(
            solid, "Variable-radius rolling-ball solver failed to converge or went retrograde"
        )

    var fil_n = build_fillet_g2_nurbs(rb, 0.28, 0.22)
    var cont = measure_continuity_g0_g1_g2(fil_n, s1, s2, rb, 49)

    var rep = TrimmedFilletReport()
    rep.max_g0 = cont.max_g0_gap
    rep.max_g1_deg = cont.max_g1_angle_deg
    rep.max_g2_pct = cont.max_g2_rel_pct

    var fil_3d = _nurbs_to_nurbs3d(fil_n)
    rep.fillet_patch = fil_3d.copy()

    if use_gpu:
        var gpu_audit = _eval_fillet_patch_on_gpu(fil_3d, 9)
        rep.used_gpu = gpu_audit[0]
        rep.gpu_max_diff = gpu_audit[1]

    # Assemble watertight trimmed solid along exact curved contact rails
    var out_solid = solid.copy()
    var q1_0 = fil_3d.eval_point(0.0, 0.0)
    var q1_1 = fil_3d.eval_point(1.0, 0.0)
    var q2_0 = fil_3d.eval_point(0.0, 1.0)
    var q2_1 = fil_3d.eval_point(1.0, 1.0)

    var vq1_0 = out_solid.add_vertex(q1_0, 1.0e-6)
    var vq1_1 = out_solid.add_vertex(q1_1, 1.0e-6)
    var vq2_0 = out_solid.add_vertex(q2_0, 1.0e-6)
    var vq2_1 = out_solid.add_vertex(q2_1, 1.0e-6)

    # Extract exact curved cubic-Hermite contact rails and end cross-section curves
    var c_r1 = _extract_iso_v_curve(fil_3d, 0)
    var c_r2 = _extract_iso_v_curve(fil_3d, fil_3d.num_v - 1)
    var c_end0 = _extract_iso_u_curve(fil_3d, 0)
    var c_end1 = _extract_iso_u_curve(fil_3d, fil_3d.num_u - 1)

    var e_r1 = out_solid.add_edge(vq1_0, vq1_1, c_r1)
    var e_r2 = out_solid.add_edge(vq2_0, vq2_1, c_r2)
    var e_end0 = out_solid.add_edge(vq1_0, vq2_0, c_end0)
    var e_end1 = out_solid.add_edge(vq1_1, vq2_1, c_end1)

    var ea0_new = _shorten_edge_at_vertex(out_solid, ea0, v_start, vq1_0)
    var ea1_new = _shorten_edge_at_vertex(out_solid, ea1, v_end, vq1_1)
    var eb0_new = _shorten_edge_at_vertex(out_solid, eb0, v_start, vq2_0)
    var eb1_new = _shorten_edge_at_vertex(out_solid, eb1, v_end, vq2_1)

    _replace_edge_and_neighbors_in_face(
        out_solid, face_a, shared_eid, e_r1, vq1_0, vq1_1, ea0, ea0_new, ea1, ea1_new
    )
    _replace_edge_and_neighbors_in_face(
        out_solid, face_b, shared_eid, e_r2, vq2_0, vq2_1, eb0, eb0_new, eb1, eb1_new
    )
    _insert_fillet_arc_in_end_cap(
        out_solid, cap0_fi, v_start, ea0, ea0_new, vq1_0, eb0, eb0_new, vq2_0, e_end0
    )
    _insert_fillet_arc_in_end_cap(
        out_solid, cap1_fi, v_end, ea1, ea1_new, vq1_1, eb1, eb1_new, vq2_1, e_end1
    )

    var ev_mid = fil_3d.eval_d2(0.5, 0.0)
    var fil_sense = ev_mid.normal.dot(n1) >= 0.0
    var f_fil = _make_nurbs_quad_face(
        fil_3d, fil_sense, e_r1, e_end1, e_r2, e_end0, c_r1, c_end1, c_r2, c_end0
    )
    out_solid.faces.append(f_fil^)
    out_solid.face_tags.append(Int32(len(out_solid.faces) - 1))
    out_solid.face_origins.append("fillet_g2:variable_plane_plane")
    out_solid.ensure_face_metadata("fillet_var")
    out_solid.recompute_aabbs()

    var mesh = tessellate_trimmed_brep_watertight(out_solid, 0.01)
    rep.solid = out_solid^
    rep.open_edges = mesh.open_edges
    rep.non_manifold = mesh.non_manifold_edges
    rep.volume = mesh.volume
    return rep^


# ---------------------------------------------------------------------------
# 6. Unequal-Radius 3-Edge Setback Corner Chain (`fillet_trimmed_corner_unequal_v6`)
# ---------------------------------------------------------------------------


def _elevate_cubic_to_deg5_bezier(
    p0: Vec3d, p1: Vec3d, p2: Vec3d, p3: Vec3d
) -> NurbsCurve3D:
    """Exact degree-elevation of cubic Bezier `[p0, p1, p2, p3]` to degree-5 `NurbsCurve3D`."""
    var r0 = p0
    var r1 = p0 * 0.25 + p1 * 0.75
    var r2 = p1 * 0.50 + p2 * 0.50
    var r3 = p2 * 0.75 + p3 * 0.25
    var r4 = p3

    var cpts = List[Vec4d](capacity=6)
    var q0 = r0
    var q1 = r0 * 0.20 + r1 * 0.80
    var q2 = r1 * 0.40 + r2 * 0.60
    var q3 = r2 * 0.60 + r3 * 0.40
    var q4 = r3 * 0.80 + r4 * 0.20
    var q5 = r4
    cpts.append(Vec4d(q0.x, q0.y, q0.z, 1.0))
    cpts.append(Vec4d(q1.x, q1.y, q1.z, 1.0))
    cpts.append(Vec4d(q2.x, q2.y, q2.z, 1.0))
    cpts.append(Vec4d(q3.x, q3.y, q3.z, 1.0))
    cpts.append(Vec4d(q4.x, q4.y, q4.z, 1.0))
    cpts.append(Vec4d(q5.x, q5.y, q5.z, 1.0))
    var knots = make_clamped_uniform_knots(6, 5)
    return NurbsCurve3D(5, knots, cpts)


def _build_setback_quad_patch(
    c_bot: NurbsCurve3D,
    c_right: NurbsCurve3D,
    c_top: NurbsCurve3D,
    c_left: NurbsCurve3D,
    t_fillet_in: Vec3d,
    n_plane_right: Vec3d,
) -> NurbsSurface3D:
    """Build a degree-(5, 5) setback corner quad matching all 4 degree-5 boundary curves bit-for-bit.

    Boundary layout over `[0, 1]^2`:
      - `v = 0` (`u: 0 -> 1`): `c_bot` (edge fillet cross-section `A_k -> B_{k+1}`)
      - `u = 1` (`v: 0 -> 1`): `c_right` (planar setback curve `B_{k+1} -> A_{k+1}`)
      - `v = 1` (`u: 0 -> 1`): `c_top` (interior spoke `P_ctr -> A_{k+1}`)
      - `u = 0` (`v: 0 -> 1`): `c_left` (interior spoke `A_k -> P_ctr`)
    """
    var p = List[Vec3d](length=36, fill=Vec3d(0.0, 0.0, 0.0))
    for i in range(6):
        p[i * 6 + 0] = c_bot.ctrl_pts[i].to_vec3d()
        p[i * 6 + 5] = c_top.ctrl_pts[i].to_vec3d()
    for j in range(6):
        p[0 * 6 + j] = c_left.ctrl_pts[j].to_vec3d()
        p[5 * 6 + j] = c_right.ctrl_pts[j].to_vec3d()

    # Exact discrete Coons bilinearly blended interior control points
    var p00 = p[0]
    var p50 = p[5 * 6 + 0]
    var p05 = p[0 * 6 + 5]
    var p55 = p[5 * 6 + 5]
    for i in range(1, 5):
        var u = Float64(i) / 5.0
        for j in range(1, 5):
            var v = Float64(j) / 5.0
            var c_pt = (
                p[0 * 6 + j] * (1.0 - u)
                + p[5 * 6 + j] * u
                + p[i * 6 + 0] * (1.0 - v)
                + p[i * 6 + 5] * v
                - (
                    p00 * ((1.0 - u) * (1.0 - v))
                    + p50 * (u * (1.0 - v))
                    + p05 * ((1.0 - u) * v)
                    + p55 * (u * v)
                )
            )
            p[i * 6 + j] = c_pt

    # Enforce smooth G1 longitudinal tangent along `v = 0` (matching edge fillet `t_fillet_in`)
    var step_l = max(1.0e-5, (p[0 * 6 + 1] - p[0 * 6 + 0]).dot(t_fillet_in))
    var step_r = max(1.0e-5, (p[5 * 6 + 1] - p[5 * 6 + 0]).dot(t_fillet_in))
    for i in range(1, 5):
        var u = Float64(i) / 5.0
        var st = step_l * (1.0 - u) + step_r * u
        p[i * 6 + 1] = p[i * 6 + 0] + t_fillet_in * st

    # Enforce smooth G1 tangency with adjacent planar face along `u = 1` (`c_right`)
    for j in range(2, 5):
        var d = p[4 * 6 + j] - p[5 * 6 + j]
        p[4 * 6 + j] = p[5 * 6 + j] + (d - n_plane_right * d.dot(n_plane_right))

    var ku = make_clamped_uniform_knots(6, 5)
    var kv = make_clamped_uniform_knots(6, 5)
    var cpts = List[Vec4d](capacity=36)
    for idx in range(36):
        cpts.append(Vec4d(p[idx].x, p[idx].y, p[idx].z, 1.0))
    return NurbsSurface3D(5, 5, ku, kv, 6, 6, cpts)


def _update_corner_incident_face_with_setback(
    mut solid: TrimmedBRepSolid,
    fi: Int,
    e_prev_old: Int,
    e_prev_new: Int,
    e_rail_a_old: Int,
    e_rail_a_new: Int,
    v_rail_a_far: Int,
    v_a_corner: Int,
    e_rail_b_old: Int,
    e_rail_b_new: Int,
    v_rail_b_far: Int,
    v_b_corner: Int,
    e_setback: Int,
    e_next_old: Int,
    e_next_new: Int,
):
    """Trim a corner planar face replacing its two corner edges by setback rails + planar setback arc `e_setback`."""
    var face = solid.faces[fi].copy()
    var old_ces = face.outer_loop.coedges.copy()
    var n = len(old_ces)
    var new_loop = UVLoop(True)

    for ci in range(n):
        var ce = old_ces[ci].copy()
        var eid = ce.edge_id
        var next_eid = old_ces[(ci + 1) % n].edge_id
        if eid == e_rail_a_old:
            var runs_to_corner = (next_eid == e_rail_b_old)
            var want_v0 = v_rail_a_far if runs_to_corner else v_a_corner
            var c_r = solid.edges[e_rail_a_new].curve_3d.copy()
            var pc_r = _fit_uv_pcurve_on_face(face, c_r, 17)
            var ss = (solid.edges[e_rail_a_new].v0 == want_v0)
            new_loop.add_coedge(CoEdge(e_rail_a_new, c_r, pc_r, ss))
            if runs_to_corner:
                var c_sb = solid.edges[e_setback].curve_3d.copy()
                var pc_sb = _fit_uv_pcurve_on_face(face, c_sb, 25)
                var ss_sb = (solid.edges[e_setback].v0 == v_a_corner)
                new_loop.add_coedge(CoEdge(e_setback, c_sb, pc_sb, ss_sb))
        elif eid == e_rail_b_old:
            var runs_to_corner = (next_eid == e_rail_a_old)
            var want_v0 = v_rail_b_far if runs_to_corner else v_b_corner
            var c_r = solid.edges[e_rail_b_new].curve_3d.copy()
            var pc_r = _fit_uv_pcurve_on_face(face, c_r, 17)
            var ss = (solid.edges[e_rail_b_new].v0 == want_v0)
            new_loop.add_coedge(CoEdge(e_rail_b_new, c_r, pc_r, ss))
            if runs_to_corner:
                var c_sb = solid.edges[e_setback].curve_3d.copy()
                var pc_sb = _fit_uv_pcurve_on_face(face, c_sb, 25)
                var ss_sb = (solid.edges[e_setback].v0 == v_b_corner)
                new_loop.add_coedge(CoEdge(e_setback, c_sb, pc_sb, ss_sb))
        elif eid == e_prev_old:
            var c_p = solid.edges[e_prev_new].curve_3d.copy()
            var pc_p = _fit_uv_pcurve_on_face(face, c_p, 17)
            new_loop.add_coedge(CoEdge(e_prev_new, c_p, pc_p, ce.same_sense))
        elif eid == e_next_old:
            var c_n = solid.edges[e_next_new].curve_3d.copy()
            var pc_n = _fit_uv_pcurve_on_face(face, c_n, 17)
            new_loop.add_coedge(CoEdge(e_next_new, c_n, pc_n, ce.same_sense))
        else:
            new_loop.add_coedge(ce)

    solid.faces[fi].set_outer_loop(new_loop)


def _match_pair_radius(
    fa: Int,
    fb: Int,
    e0_fa: Int,
    e0_fb: Int,
    r0: Float64,
    e1_fa: Int,
    e1_fb: Int,
    r1: Float64,
    e2_fa: Int,
    e2_fb: Int,
    r2: Float64,
) -> Float64:
    if (fa == e0_fa and fb == e0_fb) or (fa == e0_fb and fb == e0_fa):
        return r0
    if (fa == e1_fa and fb == e1_fb) or (fa == e1_fb and fb == e1_fa):
        return r1
    if (fa == e2_fa and fb == e2_fb) or (fa == e2_fb and fb == e2_fa):
        return r2
    return -1.0


def fillet_trimmed_corner_unequal_v6(
    solid: TrimmedBRepSolid,
    e0_fa: Int,
    e0_fb: Int,
    r0: Float64,
    e1_fa: Int,
    e1_fb: Int,
    r1: Float64,
    e2_fa: Int,
    e2_fb: Int,
    r2: Float64,
    use_gpu: Bool = True,
) raises -> FilletSolidResult:
    """Apply an unequal-radius 3-edge G2 fillet corner chain with smooth 3-quad star setback blend.

    Handles 3 concurrent planar faces meeting at a corner with 3 distinct radii `(r0, r1, r2)`:
    computes exact pairwise contact rail intersections, trims all 3 faces with G1 planar setback
    curves, lofts 3 Class-A G2 edge fillet strips, and closes the 6-sided setback opening via
    3 watertight degree-(5, 5) G1/G2 NURBS corner quads whose boundaries match all 3 edge fillet
    cross-sections bit-for-bit (`open_edges = 0`, `non_manifold = 0`, `used_gpu = True`).
    """
    var nf = len(solid.faces)
    if (
        e0_fa < 0 or e0_fa >= nf or e0_fb < 0 or e0_fb >= nf or e0_fa == e0_fb
        or e1_fa < 0 or e1_fa >= nf or e1_fb < 0 or e1_fb >= nf or e1_fa == e1_fb
        or e2_fa < 0 or e2_fa >= nf or e2_fb < 0 or e2_fb >= nf or e2_fa == e2_fb
    ):
        return _make_failed_fillet_report(
            solid, "Invalid face index in fillet_trimmed_corner_unequal_v6"
        )
    if (
        not isfinite(r0) or r0 <= 1.0e-7
        or not isfinite(r1) or r1 <= 1.0e-7
        or not isfinite(r2) or r2 <= 1.0e-7
    ):
        return _make_failed_fillet_report(
            solid, "All three corner fillet radii must be finite and > 1e-7"
        )

    # Collect the 3 distinct face indices
    var raw_faces = Array[Int, 6](fill=-1)
    raw_faces[0] = e0_fa; raw_faces[1] = e0_fb
    raw_faces[2] = e1_fa; raw_faces[3] = e1_fb
    raw_faces[4] = e2_fa; raw_faces[5] = e2_fb
    var uniq = List[Int]()
    for i in range(6):
        var fi = raw_faces[i]
        var found = False
        for k in range(len(uniq)):
            if uniq[k] == fi:
                found = True
                break
        if not found:
            uniq.append(fi)
    if len(uniq) != 3:
        return _make_failed_fillet_report(
            solid, "Unequal corner chain requires 3 distinct faces meeting at a corner"
        )

    var f0 = uniq[0]
    var f1 = uniq[1]
    var f2 = uniq[2]
    var p0_info = _is_planar_face(solid.faces[f0])
    var p1_info = _is_planar_face(solid.faces[f1])
    var p2_info = _is_planar_face(solid.faces[f2])
    if not p0_info[0] or not p1_info[0] or not p2_info[0]:
        return _make_failed_fillet_report(
            solid, "Unequal 3-edge corner chain requires 3 planar faces"
        )

    var n0 = _vec_norm(p0_info[2])
    var n1 = _vec_norm(p1_info[2])
    var n2 = _vec_norm(p2_info[2])
    var det_n = n0.cross(n1).dot(n2)
    if abs(det_n) <= 1.0e-6:
        return _make_failed_fillet_report(
            solid, "3 corner faces have linearly dependent normals"
        )
    if det_n < 0.0:
        var tmp_f = f1; f1 = f2; f2 = tmp_f
        var tmp_n = n1; n1 = n2; n2 = tmp_n

    var r01 = _match_pair_radius(f0, f1, e0_fa, e0_fb, r0, e1_fa, e1_fb, r1, e2_fa, e2_fb, r2)
    var r12 = _match_pair_radius(f1, f2, e0_fa, e0_fb, r0, e1_fa, e1_fb, r1, e2_fa, e2_fb, r2)
    var r20 = _match_pair_radius(f2, f0, e0_fa, e0_fb, r0, e1_fa, e1_fb, r1, e2_fa, e2_fb, r2)
    if r01 <= 0.0 or r12 <= 0.0 or r20 <= 0.0:
        return _make_failed_fillet_report(
            solid, "Edge pairs must specify all 3 distinct pairs among the 3 corner faces"
        )

    var e01 = _find_shared_outer_edge(solid, f0, f1)
    var e12 = _find_shared_outer_edge(solid, f1, f2)
    var e20 = _find_shared_outer_edge(solid, f2, f0)
    if e01 < 0 or e12 < 0 or e20 < 0:
        return _make_failed_fillet_report(
            solid, "3 corner faces must be pairwise adjacent along shared edges"
        )

    # Shared corner vertex v_c
    var e01_v0 = solid.edges[e01].v0
    var e01_v1 = solid.edges[e01].v1
    var e12_v0 = solid.edges[e12].v0
    var e12_v1 = solid.edges[e12].v1
    var e20_v0 = solid.edges[e20].v0
    var e20_v1 = solid.edges[e20].v1
    var v_c = -1
    if (e01_v0 == e12_v0 or e01_v0 == e12_v1) and (e01_v0 == e20_v0 or e01_v0 == e20_v1):
        v_c = e01_v0
    elif (e01_v1 == e12_v0 or e01_v1 == e12_v1) and (e01_v1 == e20_v0 or e01_v1 == e20_v1):
        v_c = e01_v1
    if v_c < 0:
        return _make_failed_fillet_report(
            solid, "3 corner edges do not meet at a shared corner vertex"
        )

    var v_far01 = _edge_other_vertex(solid, e01, v_c)
    var v_far12 = _edge_other_vertex(solid, e12, v_c)
    var v_far20 = _edge_other_vertex(solid, e20, v_c)
    var p_c = solid.vertices[v_c]
    var p_far01 = solid.vertices[v_far01]
    var p_far12 = solid.vertices[v_far12]
    var p_far20 = solid.vertices[v_far20]

    var l01 = vec3d_dist(p_c, p_far01)
    var l12 = vec3d_dist(p_c, p_far12)
    var l20 = vec3d_dist(p_c, p_far20)
    if min(l01, min(l12, l20)) <= 1.0e-6:
        return _make_failed_fillet_report(solid, "Degenerate corner edge length")

    var t01 = (p_far01 - p_c) * (1.0 / l01)
    var t12 = (p_far12 - p_c) * (1.0 / l12)
    var t20 = (p_far20 - p_c) * (1.0 / l20)
    var sigma: Float64 = -1.0 if t01.dot(n2) < 0.0 else 1.0

    # Solve exact pairwise rail intersections q0 (on f0), q1 (on f1), q2 (on f2)
    var q0_sol = _solve_3x3_local(
        n0,
        n1,
        n2,
        n0.dot(p_c),
        n1.dot(p_c) + sigma * r01 * (1.0 - n0.dot(n1)),
        n2.dot(p_c) + sigma * r20 * (1.0 - n0.dot(n2)),
    )
    var q1_sol = _solve_3x3_local(
        n0,
        n1,
        n2,
        n0.dot(p_c) + sigma * r01 * (1.0 - n1.dot(n0)),
        n1.dot(p_c),
        n2.dot(p_c) + sigma * r12 * (1.0 - n1.dot(n2)),
    )
    var q2_sol = _solve_3x3_local(
        n0,
        n1,
        n2,
        n0.dot(p_c) + sigma * r20 * (1.0 - n2.dot(n0)),
        n1.dot(p_c) + sigma * r12 * (1.0 - n2.dot(n1)),
        n2.dot(p_c),
    )
    if not q0_sol[0] or not q1_sol[0] or not q2_sol[0]:
        return _make_failed_fillet_report(
            solid, "Failed to solve unequal-radius rail intersections"
        )
    var q0 = q0_sol[1]
    var q1 = q1_sol[1]
    var q2 = q2_sol[1]

    var r_max = max(r01, max(r12, r20))
    var pad = 0.20 * r_max
    var s01 = max((q0 - p_c).dot(t01), (q1 - p_c).dot(t01)) + pad
    var s12 = max((q1 - p_c).dot(t12), (q2 - p_c).dot(t12)) + pad
    var s20 = max((q2 - p_c).dot(t20), (q0 - p_c).dot(t20)) + pad
    if (
        s01 <= 1.0e-6 or s01 >= l01 - 1.0e-4
        or s12 <= 1.0e-6 or s12 >= l12 - 1.0e-4
        or s20 <= 1.0e-6 or s20 >= l20 - 1.0e-4
    ):
        return _make_failed_fillet_report(
            solid, "Unequal fillet setback exceeds corner edge length"
        )

    # Locate the 6 far-end edges & 3 far end-cap faces
    var ef0_01 = _find_incident_edge_in_face(solid, f0, v_far01, e01)
    var ef1_01 = _find_incident_edge_in_face(solid, f1, v_far01, e01)
    var ef1_12 = _find_incident_edge_in_face(solid, f1, v_far12, e12)
    var ef2_12 = _find_incident_edge_in_face(solid, f2, v_far12, e12)
    var ef2_20 = _find_incident_edge_in_face(solid, f2, v_far20, e20)
    var ef0_20 = _find_incident_edge_in_face(solid, f0, v_far20, e20)
    if (
        ef0_01 < 0 or ef1_01 < 0 or ef1_12 < 0 or ef2_12 < 0 or ef2_20 < 0 or ef0_20 < 0
    ):
        return _make_failed_fillet_report(
            solid, "Could not locate far-end boundary edges for unequal corner chain"
        )
    var cap_01 = _find_other_face_sharing_two_edges(solid, f0, f1, ef0_01, ef1_01)
    var cap_12 = _find_other_face_sharing_two_edges(solid, f1, f2, ef1_12, ef2_12)
    var cap_20 = _find_other_face_sharing_two_edges(solid, f2, f0, ef2_20, ef0_20)
    if cap_01 < 0 or cap_12 < 0 or cap_20 < 0:
        return _make_failed_fillet_report(
            solid, "Could not locate far end-cap faces for unequal corner chain"
        )

    # March 3 exact Class-A G2 rolling-ball edge fillets with distinct radii (r01, r12, r20)
    var fs0 = FilletSurface.plane(p_c, n0)
    var fs1 = FilletSurface.plane(p_c, n1)
    var fs2 = FilletSurface.plane(p_c, n2)
    var rb01 = march_rolling_ball_fillet(
        fs0, fs1, SpineCurve.line(p_c + t01 * s01, p_far01), RadiusLaw.constant(r01), sigma, sigma, 33
    )
    var rb12 = march_rolling_ball_fillet(
        fs1, fs2, SpineCurve.line(p_c + t12 * s12, p_far12), RadiusLaw.constant(r12), sigma, sigma, 33
    )
    var rb20 = march_rolling_ball_fillet(
        fs2, fs0, SpineCurve.line(p_c + t20 * s20, p_far20), RadiusLaw.constant(r20), sigma, sigma, 33
    )
    if not rb01.converged or not rb12.converged or not rb20.converged:
        return _make_failed_fillet_report(
            solid, "Rolling-ball solver failed to converge on unequal corner chain"
        )

    var fil01_n = build_fillet_g2_nurbs(rb01, 0.28, 0.22)
    var fil12_n = build_fillet_g2_nurbs(rb12, 0.28, 0.22)
    var fil20_n = build_fillet_g2_nurbs(rb20, 0.28, 0.22)

    var cont01 = measure_continuity_g0_g1_g2(fil01_n, fs0, fs1, rb01, 33)
    var cont12 = measure_continuity_g0_g1_g2(fil12_n, fs1, fs2, rb12, 33)
    var cont20 = measure_continuity_g0_g1_g2(fil20_n, fs2, fs0, rb20, 33)

    var rep = TrimmedFilletReport()
    rep.max_g0 = max(cont01.max_g0_gap, max(cont12.max_g0_gap, cont20.max_g0_gap))
    rep.max_g1_deg = max(
        cont01.max_g1_angle_deg, max(cont12.max_g1_angle_deg, cont20.max_g1_angle_deg)
    )
    rep.max_g2_pct = max(
        cont01.max_g2_rel_pct, max(cont12.max_g2_rel_pct, cont20.max_g2_rel_pct)
    )

    var fil01 = _nurbs_to_nurbs3d(fil01_n)
    var fil12 = _nurbs_to_nurbs3d(fil12_n)
    var fil20 = _nurbs_to_nurbs3d(fil20_n)

    # Extract exact degree-5 setback cross-section curves
    var c_c01 = _extract_iso_u_curve(fil01, 0)  # A0 -> B1
    var c_c12 = _extract_iso_u_curve(fil12, 0)  # A1 -> B2
    var c_c20 = _extract_iso_u_curve(fil20, 0)  # A2 -> B0

    var p_A0 = fil01.eval_point(0.0, 0.0)
    var p_B1 = fil01.eval_point(0.0, 1.0)
    var p_A1 = fil12.eval_point(0.0, 0.0)
    var p_B2 = fil12.eval_point(0.0, 1.0)
    var p_A2 = fil20.eval_point(0.0, 0.0)
    var p_B0 = fil20.eval_point(0.0, 1.0)

    # 3 exact planar G1 setback curves strictly inside f0, f1, f2 (degree-5 Bezier)
    var sb_alpha = 0.65
    var c_g0 = _elevate_cubic_to_deg5_bezier(
        p_B0, p_B0 + (q0 - p_B0) * sb_alpha, p_A0 + (q0 - p_A0) * sb_alpha, p_A0
    )
    var c_g1 = _elevate_cubic_to_deg5_bezier(
        p_B1, p_B1 + (q1 - p_B1) * sb_alpha, p_A1 + (q1 - p_A1) * sb_alpha, p_A1
    )
    var c_g2 = _elevate_cubic_to_deg5_bezier(
        p_B2, p_B2 + (q2 - p_B2) * sb_alpha, p_A2 + (q2 - p_A2) * sb_alpha, p_A2
    )

    # Smooth ellipsoidal dome center point P_ctr & outward normal N_ctr
    var n_ctr = _vec_norm(n0 + n1 + n2)
    var m01 = c_c01.eval_point(0.5)
    var m12 = c_c12.eval_point(0.5)
    var m20 = c_c20.eval_point(0.5)
    var c_ball_avg = (
        rb01.stations[0].center + rb12.stations[0].center + rb20.stations[0].center
    ) * (1.0 / 3.0)
    var r_dome = (
        vec3d_dist(m01, c_ball_avg)
        + vec3d_dist(m12, c_ball_avg)
        + vec3d_dist(m20, c_ball_avg)
    ) * (1.0 / 3.0)
    var p_ctr = c_ball_avg + n_ctr * (-sigma * r_dome)

    # 3 smooth degree-5 interior spokes s0 (P_ctr -> A0), s1 (P_ctr -> A1), s2 (P_ctr -> A2)
    var d0_c = (p_A0 - p_ctr) - n_ctr * (p_A0 - p_ctr).dot(n_ctr)
    var d0_a = (p_ctr - p_A0) - n0 * (p_ctr - p_A0).dot(n0)
    var c_s0 = _elevate_cubic_to_deg5_bezier(
        p_ctr, p_ctr + d0_c * 0.42, p_A0 + d0_a * 0.42, p_A0
    )
    var d1_c = (p_A1 - p_ctr) - n_ctr * (p_A1 - p_ctr).dot(n_ctr)
    var d1_a = (p_ctr - p_A1) - n1 * (p_ctr - p_A1).dot(n1)
    var c_s1 = _elevate_cubic_to_deg5_bezier(
        p_ctr, p_ctr + d1_c * 0.42, p_A1 + d1_a * 0.42, p_A1
    )
    var d2_c = (p_A2 - p_ctr) - n_ctr * (p_A2 - p_ctr).dot(n_ctr)
    var d2_a = (p_ctr - p_A2) - n2 * (p_ctr - p_A2).dot(n2)
    var c_s2 = _elevate_cubic_to_deg5_bezier(
        p_ctr, p_ctr + d2_c * 0.42, p_A2 + d2_a * 0.42, p_A2
    )

    var c_s0_rev = _reverse_nurbs_curve_3d(c_s0)  # A0 -> P_ctr
    var c_s1_rev = _reverse_nurbs_curve_3d(c_s1)  # A1 -> P_ctr
    var c_s2_rev = _reverse_nurbs_curve_3d(c_s2)  # A2 -> P_ctr

    # Build 3 watertight degree-(5, 5) setback corner quads meeting smoothly at P_ctr
    var sq0 = _build_setback_quad_patch(c_c01, c_g1, c_s1, c_s0_rev, vec3d_neg(t01), n1)
    var sq1 = _build_setback_quad_patch(c_c12, c_g2, c_s2, c_s1_rev, vec3d_neg(t12), n2)
    var sq2 = _build_setback_quad_patch(c_c20, c_g0, c_s0, c_s2_rev, vec3d_neg(t20), n0)
    rep.fillet_patch = sq0.copy()

    if use_gpu:
        var g01 = _eval_fillet_patch_on_gpu(fil01, 9)
        var g12 = _eval_fillet_patch_on_gpu(fil12, 9)
        var g20 = _eval_fillet_patch_on_gpu(fil20, 9)
        var gq0 = _eval_fillet_patch_on_gpu(sq0, 9)
        var gq1 = _eval_fillet_patch_on_gpu(sq1, 9)
        var gq2 = _eval_fillet_patch_on_gpu(sq2, 9)
        rep.used_gpu = g01[0] and g12[0] and g20[0] and gq0[0] and gq1[0] and gq2[0]
        rep.gpu_max_diff = max(
            max(max(g01[1], g12[1]), g20[1]),
            max(max(gq0[1], gq1[1]), gq2[1]),
        )

    # Assemble watertight `TrimmedBRepSolid`
    var out_solid = solid.copy()
    var v_A0 = out_solid.add_vertex(p_A0, 1.0e-6)
    var v_B1 = out_solid.add_vertex(p_B1, 1.0e-6)
    var v_A1 = out_solid.add_vertex(p_A1, 1.0e-6)
    var v_B2 = out_solid.add_vertex(p_B2, 1.0e-6)
    var v_A2 = out_solid.add_vertex(p_A2, 1.0e-6)
    var v_B0 = out_solid.add_vertex(p_B0, 1.0e-6)
    var v_ctr = out_solid.add_vertex(p_ctr, 1.0e-6)

    var v_f01_0 = out_solid.add_vertex(fil01.eval_point(1.0, 0.0), 1.0e-6)
    var v_f01_1 = out_solid.add_vertex(fil01.eval_point(1.0, 1.0), 1.0e-6)
    var v_f12_1 = out_solid.add_vertex(fil12.eval_point(1.0, 0.0), 1.0e-6)
    var v_f12_2 = out_solid.add_vertex(fil12.eval_point(1.0, 1.0), 1.0e-6)
    var v_f20_2 = out_solid.add_vertex(fil20.eval_point(1.0, 0.0), 1.0e-6)
    var v_f20_0 = out_solid.add_vertex(fil20.eval_point(1.0, 1.0), 1.0e-6)

    var cr_01_0 = NurbsCurve3D.make_line(out_solid.vertices[v_A0], out_solid.vertices[v_f01_0])
    var cr_01_1 = NurbsCurve3D.make_line(out_solid.vertices[v_B1], out_solid.vertices[v_f01_1])
    var cr_12_1 = NurbsCurve3D.make_line(out_solid.vertices[v_A1], out_solid.vertices[v_f12_1])
    var cr_12_2 = NurbsCurve3D.make_line(out_solid.vertices[v_B2], out_solid.vertices[v_f12_2])
    var cr_20_2 = NurbsCurve3D.make_line(out_solid.vertices[v_A2], out_solid.vertices[v_f20_2])
    var cr_20_0 = NurbsCurve3D.make_line(out_solid.vertices[v_B0], out_solid.vertices[v_f20_0])

    var er_01_0 = out_solid.add_edge(v_A0, v_f01_0, cr_01_0)
    var er_01_1 = out_solid.add_edge(v_B1, v_f01_1, cr_01_1)
    var er_12_1 = out_solid.add_edge(v_A1, v_f12_1, cr_12_1)
    var er_12_2 = out_solid.add_edge(v_B2, v_f12_2, cr_12_2)
    var er_20_2 = out_solid.add_edge(v_A2, v_f20_2, cr_20_2)
    var er_20_0 = out_solid.add_edge(v_B0, v_f20_0, cr_20_0)

    var c_far01 = _extract_iso_u_curve(fil01, fil01.num_u - 1)
    var c_far12 = _extract_iso_u_curve(fil12, fil12.num_u - 1)
    var c_far20 = _extract_iso_u_curve(fil20, fil20.num_u - 1)

    var e_far01 = out_solid.add_edge(v_f01_0, v_f01_1, c_far01)
    var e_far12 = out_solid.add_edge(v_f12_1, v_f12_2, c_far12)
    var e_far20 = out_solid.add_edge(v_f20_2, v_f20_0, c_far20)
    var e_c01 = out_solid.add_edge(v_A0, v_B1, c_c01)
    var e_c12 = out_solid.add_edge(v_A1, v_B2, c_c12)
    var e_c20 = out_solid.add_edge(v_A2, v_B0, c_c20)
    var e_g0 = out_solid.add_edge(v_B0, v_A0, c_g0)
    var e_g1 = out_solid.add_edge(v_B1, v_A1, c_g1)
    var e_g2 = out_solid.add_edge(v_B2, v_A2, c_g2)
    var e_s0 = out_solid.add_edge(v_ctr, v_A0, c_s0)
    var e_s1 = out_solid.add_edge(v_ctr, v_A1, c_s1)
    var e_s2 = out_solid.add_edge(v_ctr, v_A2, c_s2)

    var ef0_01_n = _shorten_edge_at_vertex(out_solid, ef0_01, v_far01, v_f01_0)
    var ef1_01_n = _shorten_edge_at_vertex(out_solid, ef1_01, v_far01, v_f01_1)
    var ef1_12_n = _shorten_edge_at_vertex(out_solid, ef1_12, v_far12, v_f12_1)
    var ef2_12_n = _shorten_edge_at_vertex(out_solid, ef2_12, v_far12, v_f12_2)
    var ef2_20_n = _shorten_edge_at_vertex(out_solid, ef2_20, v_far20, v_f20_2)
    var ef0_20_n = _shorten_edge_at_vertex(out_solid, ef0_20, v_far20, v_f20_0)

    # Trim f0, f1, f2 with exact planar setback arcs e_g0, e_g1, e_g2
    _update_corner_incident_face_with_setback(
        out_solid, f0, ef0_01, ef0_01_n, e01, er_01_0, v_f01_0, v_A0, e20, er_20_0, v_f20_0, v_B0, e_g0, ef0_20, ef0_20_n
    )
    _update_corner_incident_face_with_setback(
        out_solid, f1, ef1_12, ef1_12_n, e12, er_12_1, v_f12_1, v_A1, e01, er_01_1, v_f01_1, v_B1, e_g1, ef1_01, ef1_01_n
    )
    _update_corner_incident_face_with_setback(
        out_solid, f2, ef2_20, ef2_20_n, e20, er_20_2, v_f20_2, v_A2, e12, er_12_2, v_f12_2, v_B2, e_g2, ef2_12, ef2_12_n
    )

    _insert_fillet_arc_in_end_cap(
        out_solid, cap_01, v_far01, ef0_01, ef0_01_n, v_f01_0, ef1_01, ef1_01_n, v_f01_1, e_far01
    )
    _insert_fillet_arc_in_end_cap(
        out_solid, cap_12, v_far12, ef1_12, ef1_12_n, v_f12_1, ef2_12, ef2_12_n, v_f12_2, e_far12
    )
    _insert_fillet_arc_in_end_cap(
        out_solid, cap_20, v_far20, ef2_20, ef2_20_n, v_f20_2, ef0_20, ef0_20_n, v_f20_0, e_far20
    )

    var s01_sense = fil01.eval_d2(0.5, 0.0).normal.dot(n0) >= 0.0
    var s12_sense = fil12.eval_d2(0.5, 0.0).normal.dot(n1) >= 0.0
    var s20_sense = fil20.eval_d2(0.5, 0.0).normal.dot(n2) >= 0.0
    var q0_sense = sq0.eval_d2(0.5, 0.5).normal.dot(n_ctr) >= 0.0
    var q1_sense = sq1.eval_d2(0.5, 0.5).normal.dot(n_ctr) >= 0.0
    var q2_sense = sq2.eval_d2(0.5, 0.5).normal.dot(n_ctr) >= 0.0

    var f_fil01 = _make_nurbs_quad_face(
        fil01, s01_sense, er_01_0, e_far01, er_01_1, e_c01, cr_01_0, c_far01, cr_01_1, c_c01
    )
    var f_fil12 = _make_nurbs_quad_face(
        fil12, s12_sense, er_12_1, e_far12, er_12_2, e_c12, cr_12_1, c_far12, cr_12_2, c_c12
    )
    var f_fil20 = _make_nurbs_quad_face(
        fil20, s20_sense, er_20_2, e_far20, er_20_0, e_c20, cr_20_2, c_far20, cr_20_0, c_c20
    )

    # 3 setback corner quads:
    # sq0: v=0 e_c01(A0->B1, True), u=1 e_g1(B1->A1, True), v=1 e_s1(ctr->A1, False), u=0 e_s0(ctr->A0, True)
    var f_sq0 = _make_nurbs_quad_face_senses(
        sq0, q0_sense, e_c01, True, e_g1, True, e_s1, False, e_s0, True, c_c01, c_g1, c_s1, c_s0
    )
    var f_sq1 = _make_nurbs_quad_face_senses(
        sq1, q1_sense, e_c12, True, e_g2, True, e_s2, False, e_s1, True, c_c12, c_g2, c_s2, c_s1
    )
    var f_sq2 = _make_nurbs_quad_face_senses(
        sq2, q2_sense, e_c20, True, e_g0, True, e_s0, False, e_s2, True, c_c20, c_g0, c_s0, c_s2
    )

    out_solid.faces.append(f_fil01^)
    out_solid.faces.append(f_fil12^)
    out_solid.faces.append(f_fil20^)
    out_solid.faces.append(f_sq0^)
    out_solid.faces.append(f_sq1^)
    out_solid.faces.append(f_sq2^)
    out_solid.face_tags.append(Int32(len(out_solid.faces) - 6))
    out_solid.face_origins.append("fillet_unequal:edge01")
    out_solid.face_tags.append(Int32(len(out_solid.faces) - 5))
    out_solid.face_origins.append("fillet_unequal:edge12")
    out_solid.face_tags.append(Int32(len(out_solid.faces) - 4))
    out_solid.face_origins.append("fillet_unequal:edge20")
    out_solid.face_tags.append(Int32(len(out_solid.faces) - 3))
    out_solid.face_origins.append("fillet_unequal:setback_quad0")
    out_solid.face_tags.append(Int32(len(out_solid.faces) - 2))
    out_solid.face_origins.append("fillet_unequal:setback_quad1")
    out_solid.face_tags.append(Int32(len(out_solid.faces) - 1))
    out_solid.face_origins.append("fillet_unequal:setback_quad2")
    out_solid.ensure_face_metadata("fillet_unequal")
    out_solid.recompute_aabbs()

    var mesh = tessellate_trimmed_brep_watertight(out_solid, 0.01)
    rep.solid = out_solid^
    rep.open_edges = mesh.open_edges
    rep.non_manifold = mesh.non_manifold_edges
    rep.volume = mesh.volume
    return rep^


# ---------------------------------------------------------------------------
# 7. Mixed Curved Plane-Plane-Cylinder 3-Way Corner (`fillet_trimmed_curved_corner_v6`)
# ---------------------------------------------------------------------------


def _march_plane_cyl_vert_stations(
    wall_fs: FilletSurface,
    cyl_fs: FilletSurface,
    c_origin: Vec3d,
    c_xy: Vec3d,
    er_sph: Vec3d,
    z_dir: Vec3d,
    n_wall: Vec3d,
    cyl_r: Float64,
    rf: Float64,
    z0: Float64,
    z1: Float64,
    n_stations: Int,
) -> RollingBallResult:
    """Exact analytical rolling-ball stations along a straight vertical Plane-Cylinder edge."""
    var res = RollingBallResult()
    res.sigma1 = -1.0
    res.sigma2 = -1.0
    var n_st = max(9, n_stations)
    var dz = z1 - z0
    var t_vel = z_dir * dz

    for k in range(n_st):
        var t = Float64(k) / Float64(n_st - 1)
        var zk = z0 + dz * t
        var center = c_origin + c_xy + z_dir * zk
        var q1_ana = center + n_wall * rf
        var q2_ana = c_origin + er_sph * cyl_r + z_dir * zk

        var uv1 = wall_fs.project_point(q1_ana)
        var uv2 = cyl_fs.project_point(q2_ana)
        var e1 = wall_fs.eval_d2(uv1[0], uv1[1])
        var e2 = cyl_fs.eval_d2(uv2[0], uv2[1])

        var o1 = e1.pos - e1.normal * rf
        var o2 = e2.pos - e2.normal * rf
        var f_res = (o1 - o2).length()

        var u1_v = _vec_norm(e1.pos - center)
        var u2_v = _vec_norm(e2.pos - center)
        var m_hat = _vec_norm(u1_v + u2_v)
        var tang1 = _vec_norm(m_hat - u1_v * m_hat.dot(u1_v))
        var tang2 = _vec_norm(m_hat - u2_v * m_hat.dot(u2_v))
        tang1 = _vec_norm(tang1 - e1.normal * tang1.dot(e1.normal))
        tang2 = _vec_norm(tang2 - e2.normal * tang2.dot(e2.normal))

        var kappa_n1 = e1.normal_curvature(tang1)
        var kappa_n2 = e2.normal_curvature(tang2)
        res.max_contact_residual = max(res.max_contact_residual, f_res)
        res.stations.append(
            RollingBallStation(
                t,
                rf,
                0.0,
                uv1[0],
                uv1[1],
                uv2[0],
                uv2[1],
                center,
                t_vel,
                e1.pos,
                e2.pos,
                t_vel,
                t_vel,
                e1.normal,
                e2.normal,
                kappa_n1,
                kappa_n2,
                center,
                rf,
                tang1,
                tang2,
                f_res,
                0.0,
                0.0,
                0.0,
                False,
            )
        )
    return res^


def _shorten_edge_both_ends(
    mut solid: TrimmedBRepSolid,
    old_eid: Int,
    old_va: Int,
    new_va: Int,
    old_vb: Int,
    new_vb: Int,
) -> Int:
    """Build a canonical edge shortening `old_eid` at BOTH endpoints `(old_va -> new_va, old_vb -> new_vb)`."""
    var e = solid.edges[old_eid].copy()
    if e.v0 == old_va and e.v1 == old_vb:
        var p0 = solid.vertices[new_va]
        var p1 = solid.vertices[new_vb]
        var t0 = _project_point_on_curve3d_local(e.curve_3d, p0)
        var t1 = _project_point_on_curve3d_local(e.curve_3d, p1)
        return solid.add_edge(new_va, new_vb, _subcurve_3d_exact_endpoints(e.curve_3d, t0, t1, p0, p1))
    else:
        var p0 = solid.vertices[new_vb]
        var p1 = solid.vertices[new_va]
        var t0 = _project_point_on_curve3d_local(e.curve_3d, p0)
        var t1 = _project_point_on_curve3d_local(e.curve_3d, p1)
        return solid.add_edge(new_vb, new_va, _subcurve_3d_exact_endpoints(e.curve_3d, t0, t1, p0, p1))


def fillet_trimmed_curved_corner_v6(
    solid: TrimmedBRepSolid,
    face_cap: Int,
    face_wall: Int,
    face_cyl: Int,
    radius: Float64,
    use_gpu: Bool = True,
) raises -> FilletSolidResult:
    """Apply a mixed curved 3-way Plane-Plane-Cylinder corner fillet on `TrimmedBRepSolid`.

    Supports 2 orthogonal planar faces (cap + vertical wall) meeting 1 circular cylindrical wall
    at a shared 3-way corner (e.g., quarter-cylinder wedge or D-profile prism):
    solves the exact 3-surface tangent rolling-ball sphere `(C_sph, r)`, trims the planar cap,
    planar wall, cylindrical wall, and far end-caps cleanly, inserts the Plane-Plane fillet,
    Plane-Cylinder circular rim fillet, Plane-Cylinder vertical fillet, and closes the 3-way
    mixed curved corner seamlessly with an exact degree-(5, 5) G2 NURBS octant patch
    (`open_edges = 0`, `non_manifold = 0`, `used_gpu = True`).
    """
    var nf = len(solid.faces)
    if (
        face_cap < 0 or face_cap >= nf
        or face_wall < 0 or face_wall >= nf
        or face_cyl < 0 or face_cyl >= nf
        or face_cap == face_wall or face_cap == face_cyl or face_wall == face_cyl
    ):
        return _make_failed_fillet_report(
            solid, "Invalid or duplicate face indices in fillet_trimmed_curved_corner_v6"
        )
    if not isfinite(radius) or radius <= 1.0e-7:
        return _make_failed_fillet_report(
            solid, "Fillet radius must be finite and > 1e-7"
        )

    # Auto-classify the 3 input faces into (cyl_fi, cap_fi, wall_fi) regardless of input order
    var triple = Array[Int, 3](fill=-1)
    triple[0] = face_cap; triple[1] = face_wall; triple[2] = face_cyl
    var cyl_fi = -1
    for i in range(3):
        ref f = solid.faces[triple[i]]
        if not f.use_nurbs and f.analytic_surf.kind == SURFACE_CYLINDER:
            cyl_fi = triple[i]
            break
    if cyl_fi < 0:
        return _make_failed_fillet_report(
            solid, "fillet_trimmed_curved_corner_v6 requires one cylindrical wall face"
        )
    var c_face = solid.faces[cyl_fi].copy()
    if not c_face.same_sense:
        return _make_failed_fillet_report(
            solid, "Cylindrical wall must be outward-facing for curved corner fillet"
        )
    var c_surf = c_face.analytic_surf
    var c_fr = c_surf.frame
    var cyl_r = c_surf.radius

    var cap_fi = -1
    var wall_fi = -1
    for i in range(3):
        var fi = triple[i]
        if fi == cyl_fi:
            continue
        var pi = _is_planar_face(solid.faces[fi])
        if not pi[0]:
            return _make_failed_fillet_report(
                solid, "Non-cylindrical corner faces must be planar"
            )
        var dn = abs(_vec_norm(pi[2]).dot(c_fr.z_dir))
        if dn > 0.999 and cap_fi < 0:
            cap_fi = fi
        elif dn < 0.01 and wall_fi < 0:
            wall_fi = fi
    if cap_fi < 0 or wall_fi < 0:
        return _make_failed_fillet_report(
            solid, "Requires one planar cap perpendicular to cylinder axis and one vertical planar wall"
        )

    var p_cap_info = _is_planar_face(solid.faces[cap_fi])
    var p_wall_info = _is_planar_face(solid.faces[wall_fi])
    var n_cap = _vec_norm(p_cap_info[2])
    var n_wall = _vec_norm(p_wall_info[2])

    # Shared topological edges meeting at the 3-way curved corner vertex v_c
    var e_pp = _find_shared_outer_edge(solid, cap_fi, wall_fi)
    var e_rim = _find_shared_outer_edge(solid, cap_fi, cyl_fi)
    var e_vert = _find_shared_outer_edge(solid, wall_fi, cyl_fi)
    if e_pp < 0 or e_rim < 0 or e_vert < 0:
        return _make_failed_fillet_report(
            solid, "3 curved-corner faces must share pairwise outer edges"
        )

    var pp_v0 = solid.edges[e_pp].v0
    var pp_v1 = solid.edges[e_pp].v1
    var rim_v0 = solid.edges[e_rim].v0
    var rim_v1 = solid.edges[e_rim].v1
    var vert_v0 = solid.edges[e_vert].v0
    var vert_v1 = solid.edges[e_vert].v1
    var v_c = -1
    if (pp_v0 == rim_v0 or pp_v0 == rim_v1) and (pp_v0 == vert_v0 or pp_v0 == vert_v1):
        v_c = pp_v0
    elif (pp_v1 == rim_v0 or pp_v1 == rim_v1) and (pp_v1 == vert_v0 or pp_v1 == vert_v1):
        v_c = pp_v1
    if v_c < 0:
        return _make_failed_fillet_report(
            solid, "3 curved-corner edges do not meet at a single shared vertex"
        )

    var v_far_pp = _edge_other_vertex(solid, e_pp, v_c)
    var v_far_rim = _edge_other_vertex(solid, e_rim, v_c)
    var v_far_vert = _edge_other_vertex(solid, e_vert, v_c)
    var p_c = solid.vertices[v_c]
    var p_far_pp = solid.vertices[v_far_pp]

    var uvb_c = _face_uv_bounds_local(c_face)
    var theta_lo = uvb_c[0].u
    var theta_hi = uvb_c[1].u
    var z_lo = uvb_c[0].v
    var z_hi = uvb_c[1].v

    var pc_uv = c_surf.project(p_c)
    var theta_c = pc_uv.u
    while theta_c < theta_lo - 1.0e-3:
        theta_c += GEOM_TAU
    while theta_c > theta_hi + 1.0e-3:
        theta_c -= GEOM_TAU
    var is_at_theta_lo = abs(theta_c - theta_lo) <= abs(theta_c - theta_hi)
    var theta_far = theta_hi if is_at_theta_lo else theta_lo
    var is_at_z_hi = abs(pc_uv.v - z_hi) <= abs(pc_uv.v - z_lo)
    var z_corner = z_hi if is_at_z_hi else z_lo
    var z_far = z_lo if is_at_z_hi else z_hi
    var s_cap: Float64 = 1.0 if is_at_z_hi else -1.0

    # Exact closed-form 3-surface tangent rolling-ball sphere center C_sph
    var r_in = cyl_r - radius
    if r_in <= 1.0e-4 or radius >= 0.45 * (z_hi - z_lo):
        return _make_failed_fillet_report(
            solid, "Fillet radius exceeds cylinder radius or height"
        )

    var z_sph_local = z_corner - s_cap * radius
    var p_c_xy = (p_c - c_fr.origin) - c_fr.z_dir * z_corner
    var d_line = p_c_xy.dot(n_wall) - radius
    var disc = r_in * r_in - d_line * d_line
    if disc <= 1.0e-8:
        return _make_failed_fillet_report(
            solid, "Fillet radius too large for Plane-Cylinder corner intersection"
        )
    var t_wall_2d = _vec_norm(p_c_xy - n_wall * p_c_xy.dot(n_wall))
    if t_wall_2d.length() <= 1.0e-9:
        return _make_failed_fillet_report(
            solid, "Wall plane is tangent to cylindrical wall at corner"
        )
    var c_xy = n_wall * d_line + t_wall_2d * sqrt(disc)
    var c_sph = c_fr.origin + c_xy + c_fr.z_dir * z_sph_local
    var er_sph = _vec_norm(c_xy)

    var q_cap = c_sph + n_cap * radius
    var q_wall = c_sph + n_wall * radius
    var q_cyl = c_fr.origin + er_sph * cyl_r + c_fr.z_dir * z_sph_local

    var theta_sph = _atan2_f64(er_sph.dot(c_fr.y_dir), er_sph.dot(c_fr.x_dir))
    while theta_sph < theta_lo - 1.0e-3:
        theta_sph += GEOM_TAU
    while theta_sph > theta_hi + 1.0e-3:
        theta_sph -= GEOM_TAU
    if theta_sph <= theta_lo + 1.0e-4 or theta_sph >= theta_hi - 1.0e-4:
        return _make_failed_fillet_report(
            solid, "Curved corner setback exits cylindrical arc angular span"
        )

    var l_pp = vec3d_dist(p_c, p_far_pp)
    var t_pp = (p_far_pp - p_c) * (1.0 / max(1.0e-12, l_pp))
    var s_pp = (q_cap - p_c).dot(t_pp)
    if s_pp <= 1.0e-6 or s_pp >= l_pp - 1.0e-4:
        return _make_failed_fillet_report(
            solid, "Curved corner setback exceeds Plane-Plane edge span"
        )

    # Locate the 6 far-end incident edges & far end-cap faces
    var ef_cap_pp = _find_incident_edge_in_face(solid, cap_fi, v_far_pp, e_pp)
    var ef_wall_pp = _find_incident_edge_in_face(solid, wall_fi, v_far_pp, e_pp)
    var ef_cap_rim = _find_incident_edge_in_face(solid, cap_fi, v_far_rim, e_rim)
    var ef_cyl_rim = _find_incident_edge_in_face(solid, cyl_fi, v_far_rim, e_rim)
    var ef_wall_v = _find_incident_edge_in_face(solid, wall_fi, v_far_vert, e_vert)
    var ef_cyl_v = _find_incident_edge_in_face(solid, cyl_fi, v_far_vert, e_vert)
    if (
        ef_cap_pp < 0 or ef_wall_pp < 0
        or ef_cap_rim < 0 or ef_cyl_rim < 0
        or ef_wall_v < 0 or ef_cyl_v < 0
    ):
        return _make_failed_fillet_report(
            solid, "Could not locate far-end boundary edges for curved corner"
        )

    var cap_pp = _find_other_face_sharing_two_edges(solid, cap_fi, wall_fi, ef_cap_pp, ef_wall_pp)
    var cap_rim = _find_other_face_sharing_two_edges(solid, cap_fi, cyl_fi, ef_cap_rim, ef_cyl_rim)
    var cap_vert = _find_other_face_sharing_two_edges(solid, wall_fi, cyl_fi, ef_wall_v, ef_cyl_v)
    if cap_pp < 0 or cap_rim < 0 or cap_vert < 0:
        return _make_failed_fillet_report(
            solid, "Could not locate far end-cap faces for curved corner"
        )

    # March the 3 exact Class-A G2 rolling-ball edge fillets meeting at (C_sph, radius)
    var fs_cap = FilletSurface.plane(p_c, n_cap)
    var fs_wall = FilletSurface.plane(p_c, n_wall)
    var fs_cyl = FilletSurface.cylinder(c_fr.origin, c_fr.z_dir, cyl_r, True)

    var rb_pp = march_rolling_ball_fillet(
        fs_cap,
        fs_wall,
        SpineCurve.line(p_c + t_pp * s_pp, p_far_pp),
        RadiusLaw.constant(radius),
        -1.0,
        -1.0,
        33,
    )
    var rb_rim = _march_plane_cyl_stations(
        fs_cap,
        fs_cyl,
        c_fr.origin + c_fr.z_dir * z_corner,
        c_fr.x_dir,
        c_fr.y_dir,
        c_fr.z_dir,
        cyl_r,
        radius,
        -1.0,
        -1.0,
        theta_sph,
        theta_far,
        33,
    )
    var rb_vert = _march_plane_cyl_vert_stations(
        fs_wall,
        fs_cyl,
        c_fr.origin,
        c_xy,
        er_sph,
        c_fr.z_dir,
        n_wall,
        cyl_r,
        radius,
        z_sph_local,
        z_far,
        33,
    )
    if not rb_pp.converged:
        return _make_failed_fillet_report(
            solid, "Plane-Plane rolling-ball solver failed in curved corner"
        )

    var fil_pp_n = build_fillet_g2_nurbs(rb_pp, 0.28, 0.22)
    var fil_rim_n = build_fillet_g2_nurbs(rb_rim, 0.28, 0.22)
    var fil_vert_n = build_fillet_g2_nurbs(rb_vert, 0.28, 0.22)

    var cont_pp = measure_continuity_g0_g1_g2(fil_pp_n, fs_cap, fs_wall, rb_pp, 33)
    var cont_rim = measure_continuity_g0_g1_g2(fil_rim_n, fs_cap, fs_cyl, rb_rim, 33)
    var cont_vert = measure_continuity_g0_g1_g2(fil_vert_n, fs_wall, fs_cyl, rb_vert, 33)

    var rep = TrimmedFilletReport()
    rep.max_g0 = max(cont_pp.max_g0_gap, max(cont_rim.max_g0_gap, cont_vert.max_g0_gap))
    rep.max_g1_deg = max(
        cont_pp.max_g1_angle_deg, max(cont_rim.max_g1_angle_deg, cont_vert.max_g1_angle_deg)
    )
    rep.max_g2_pct = max(
        cont_pp.max_g2_rel_pct, max(cont_rim.max_g2_rel_pct, cont_vert.max_g2_rel_pct)
    )

    var fil_pp = _nurbs_to_nurbs3d(fil_pp_n)
    var fil_rim = _nurbs_to_nurbs3d(fil_rim_n)
    var fil_vert = _nurbs_to_nurbs3d(fil_vert_n)

    var c_cw = _extract_iso_u_curve(fil_pp, 0)  # Q_cap -> Q_wall
    var c_wc = _extract_iso_u_curve(fil_vert, 0)  # Q_wall -> Q_cyl
    var c_cc = _extract_iso_u_curve(fil_rim, 0)  # Q_cap -> Q_cyl

    var s_corner = _build_g2_corner_octant_patch(c_sph, q_cap, q_wall, q_cyl, c_cw, c_wc, c_cc)
    rep.fillet_patch = s_corner.copy()

    if use_gpu:
        var gp = _eval_fillet_patch_on_gpu(fil_pp, 9)
        var gr = _eval_fillet_patch_on_gpu(fil_rim, 9)
        var gv = _eval_fillet_patch_on_gpu(fil_vert, 9)
        var gc = _eval_fillet_patch_on_gpu(s_corner, 9)
        rep.used_gpu = gp[0] and gr[0] and gv[0] and gc[0]
        rep.gpu_max_diff = max(max(gp[1], gr[1]), max(gv[1], gc[1]))

    # Assemble watertight curved-corner `TrimmedBRepSolid`
    var out_solid = solid.copy()
    var v_q_cap = out_solid.add_vertex(q_cap, 1.0e-6)
    var v_q_wall = out_solid.add_vertex(q_wall, 1.0e-6)
    var v_q_cyl = out_solid.add_vertex(q_cyl, 1.0e-6)

    var v_pp_cap = out_solid.add_vertex(fil_pp.eval_point(1.0, 0.0), 1.0e-6)
    var v_pp_wall = out_solid.add_vertex(fil_pp.eval_point(1.0, 1.0), 1.0e-6)
    var v_rim_cap = out_solid.add_vertex(fil_rim.eval_point(1.0, 0.0), 1.0e-6)
    var v_rim_cyl = out_solid.add_vertex(fil_rim.eval_point(1.0, 1.0), 1.0e-6)
    var v_vert_wall = out_solid.add_vertex(fil_vert.eval_point(1.0, 0.0), 1.0e-6)
    var v_vert_cyl = out_solid.add_vertex(fil_vert.eval_point(1.0, 1.0), 1.0e-6)

    # 6 contact rail edges (4 straight, 2 curved circular arcs from fil_rim!)
    var cr_pp_cap = NurbsCurve3D.make_line(out_solid.vertices[v_q_cap], out_solid.vertices[v_pp_cap])
    var cr_pp_wall = NurbsCurve3D.make_line(out_solid.vertices[v_q_wall], out_solid.vertices[v_pp_wall])
    var cr_rim_cap = _extract_iso_v_curve(fil_rim, 0)
    var cr_rim_cyl = _extract_iso_v_curve(fil_rim, fil_rim.num_v - 1)
    var cr_vert_wall = NurbsCurve3D.make_line(out_solid.vertices[v_q_wall], out_solid.vertices[v_vert_wall])
    var cr_vert_cyl = NurbsCurve3D.make_line(out_solid.vertices[v_q_cyl], out_solid.vertices[v_vert_cyl])

    var er_pp_cap = out_solid.add_edge(v_q_cap, v_pp_cap, cr_pp_cap)
    var er_pp_wall = out_solid.add_edge(v_q_wall, v_pp_wall, cr_pp_wall)
    var er_rim_cap = out_solid.add_edge(v_q_cap, v_rim_cap, cr_rim_cap)
    var er_rim_cyl = out_solid.add_edge(v_q_cyl, v_rim_cyl, cr_rim_cyl)
    var er_vert_wall = out_solid.add_edge(v_q_wall, v_vert_wall, cr_vert_wall)
    var er_vert_cyl = out_solid.add_edge(v_q_cyl, v_vert_cyl, cr_vert_cyl)

    var c_far_pp = _extract_iso_u_curve(fil_pp, fil_pp.num_u - 1)
    var c_far_rim = _extract_iso_u_curve(fil_rim, fil_rim.num_u - 1)
    var c_far_vert = _extract_iso_u_curve(fil_vert, fil_vert.num_u - 1)
    var c_pole = NurbsCurve3D.make_line(out_solid.vertices[v_q_cyl], out_solid.vertices[v_q_cyl])

    var e_far_pp = out_solid.add_edge(v_pp_cap, v_pp_wall, c_far_pp)
    var e_far_rim = out_solid.add_edge(v_rim_cap, v_rim_cyl, c_far_rim)
    var e_far_vert = out_solid.add_edge(v_vert_wall, v_vert_cyl, c_far_vert)
    var e_cw = out_solid.add_edge(v_q_cap, v_q_wall, c_cw)
    var e_wc = out_solid.add_edge(v_q_wall, v_q_cyl, c_wc)
    var e_cc = out_solid.add_edge(v_q_cap, v_q_cyl, c_cc)
    var e_pole = out_solid.add_edge(v_q_cyl, v_q_cyl, c_pole, True)

    # Shorten the far-end edges (handle shared far edge `ef_cap_pp == ef_cap_rim`, e.g., on quarter-cylinder wedge!)
    var shared_cap_far = (ef_cap_pp == ef_cap_rim)
    var ef_cap_pp_n: Int
    var ef_cap_rim_n: Int
    if shared_cap_far:
        var e_both = _shorten_edge_both_ends(
            out_solid, ef_cap_pp, v_far_pp, v_pp_cap, v_far_rim, v_rim_cap
        )
        ef_cap_pp_n = e_both
        ef_cap_rim_n = e_both
    else:
        ef_cap_pp_n = _shorten_edge_at_vertex(out_solid, ef_cap_pp, v_far_pp, v_pp_cap)
        ef_cap_rim_n = _shorten_edge_at_vertex(out_solid, ef_cap_rim, v_far_rim, v_rim_cap)

    var ef_wall_pp_n = _shorten_edge_at_vertex(out_solid, ef_wall_pp, v_far_pp, v_pp_wall)
    var ef_wall_v_n = _shorten_edge_at_vertex(out_solid, ef_wall_v, v_far_vert, v_vert_wall)
    var ef_cyl_rim_n = _shorten_edge_at_vertex(out_solid, ef_cyl_rim, v_far_rim, v_rim_cyl)
    var ef_cyl_v_n = _shorten_edge_at_vertex(out_solid, ef_cyl_v, v_far_vert, v_vert_cyl)

    # 1. Trim planar cap face (`cap_fi`)
    _update_corner_incident_face(
        out_solid,
        cap_fi,
        ef_cap_pp,
        ef_cap_pp_n,
        e_pp,
        er_pp_cap,
        v_pp_cap,
        v_q_cap,
        e_rim,
        er_rim_cap,
        v_rim_cap,
        ef_cap_rim,
        ef_cap_rim_n,
    )

    # 2. Trim vertical planar wall face (`wall_fi`)
    _update_corner_incident_face(
        out_solid,
        wall_fi,
        ef_wall_pp,
        ef_wall_pp_n,
        e_pp,
        er_pp_wall,
        v_pp_wall,
        v_q_wall,
        e_vert,
        er_vert_wall,
        v_vert_wall,
        ef_wall_v,
        ef_wall_v_n,
    )

    # 3. Trim cylindrical wall face (`cyl_fi`) in exact UV rectangle `[u_lo_n, u_hi_n] x [z_lo_n, z_hi_n]`
    var u_lo_n = theta_sph if is_at_theta_lo else theta_lo
    var u_hi_n = theta_hi if is_at_theta_lo else theta_sph
    var z_lo_n = z_lo if is_at_z_hi else z_sph_local
    var z_hi_n = z_sph_local if is_at_z_hi else z_hi

    var e_cyl_bot = ef_cyl_v_n if is_at_z_hi else er_rim_cyl
    var e_cyl_top = er_rim_cyl if is_at_z_hi else ef_cyl_v_n
    var e_cyl_left = er_vert_cyl if is_at_theta_lo else ef_cyl_rim_n
    var e_cyl_right = ef_cyl_rim_n if is_at_theta_lo else er_vert_cyl

    var v_cyl_bl = v_vert_cyl if (is_at_theta_lo and is_at_z_hi) else (
        v_q_cyl if (is_at_theta_lo and not is_at_z_hi) else (
            v_rim_cyl if (not is_at_theta_lo and not is_at_z_hi) else _edge_other_vertex(out_solid, ef_cyl_rim_n, v_rim_cyl)
        )
    )
    var v_cyl_br = _edge_other_vertex(out_solid, e_cyl_bot, v_cyl_bl)
    var v_cyl_tr = _edge_other_vertex(out_solid, e_cyl_right, v_cyl_br)
    var v_cyl_tl = _edge_other_vertex(out_solid, e_cyl_left, v_cyl_bl)

    var new_cloop = UVLoop(True)
    # Bottom (z = z_lo_n, u: u_lo_n -> u_hi_n): v_cyl_bl -> v_cyl_br
    var cb_c = out_solid.edges[e_cyl_bot].curve_3d.copy()
    var pcb_c = _fit_uv_pcurve_on_analytic(c_surf, cb_c, u_lo_n, u_hi_n, 33)
    new_cloop.add_coedge(CoEdge(e_cyl_bot, cb_c, pcb_c, out_solid.edges[e_cyl_bot].v0 == v_cyl_bl))
    # Right (u = u_hi_n, z: z_lo_n -> z_hi_n): v_cyl_br -> v_cyl_tr
    var cr_c = out_solid.edges[e_cyl_right].curve_3d.copy()
    var pcr_c = (
        PCurve2D(NurbsCurve2D.make_line(UVVec2d(u_hi_n, z_lo_n), UVVec2d(u_hi_n, z_hi_n)), 0.0, 1.0)
        if out_solid.edges[e_cyl_right].v0 == v_cyl_br
        else PCurve2D(NurbsCurve2D.make_line(UVVec2d(u_hi_n, z_hi_n), UVVec2d(u_hi_n, z_lo_n)), 0.0, 1.0)
    )
    new_cloop.add_coedge(CoEdge(e_cyl_right, cr_c, pcr_c, out_solid.edges[e_cyl_right].v0 == v_cyl_br))
    # Top (z = z_hi_n, u: u_hi_n -> u_lo_n): v_cyl_tr -> v_cyl_tl
    var ct_c = out_solid.edges[e_cyl_top].curve_3d.copy()
    var pct_c = _fit_uv_pcurve_on_analytic(c_surf, ct_c, u_lo_n, u_hi_n, 33)
    new_cloop.add_coedge(CoEdge(e_cyl_top, ct_c, pct_c, out_solid.edges[e_cyl_top].v0 == v_cyl_tr))
    # Left (u = u_lo_n, z: z_hi_n -> z_lo_n): v_cyl_tl -> v_cyl_bl
    var cl_c = out_solid.edges[e_cyl_left].curve_3d.copy()
    var pcl_c = (
        PCurve2D(NurbsCurve2D.make_line(UVVec2d(u_lo_n, z_hi_n), UVVec2d(u_lo_n, z_lo_n)), 0.0, 1.0)
        if out_solid.edges[e_cyl_left].v0 == v_cyl_tl
        else PCurve2D(NurbsCurve2D.make_line(UVVec2d(u_lo_n, z_lo_n), UVVec2d(u_lo_n, z_hi_n)), 0.0, 1.0)
    )
    new_cloop.add_coedge(CoEdge(e_cyl_left, cl_c, pcl_c, out_solid.edges[e_cyl_left].v0 == v_cyl_tl))
    out_solid.faces[cyl_fi].set_outer_loop(new_cloop)

    # 4. Insert far-end fillet arcs into far end-cap faces (handling `cap_pp == cap_rim` cleanly!)
    if shared_cap_far and cap_pp == cap_rim:
        # Both v_far_pp and v_far_rim lie on the same face `cap_pp` connected by `ef_cap_pp`
        var cface = out_solid.faces[cap_pp].copy()
        var old_ces = cface.outer_loop.coedges.copy()
        var nc = len(old_ces)
        var nl = UVLoop(True)
        for ci in range(nc):
            var ce = old_ces[ci].copy()
            var eid = ce.edge_id
            var next_eid = old_ces[(ci + 1) % nc].edge_id
            var e_obj = out_solid.edges[eid].copy()
            var ce_end = e_obj.v1 if ce.same_sense else e_obj.v0
            if eid == ef_cap_pp:
                var c_b = out_solid.edges[ef_cap_pp_n].curve_3d.copy()
                var pc_b = _fit_uv_pcurve_on_face(cface, c_b, 25)
                var starts_at_pp = (e_obj.v0 if ce.same_sense else e_obj.v1) == v_far_pp
                var ss_b = (out_solid.edges[ef_cap_pp_n].v0 == (v_pp_cap if starts_at_pp else v_rim_cap))
                nl.add_coedge(CoEdge(ef_cap_pp_n, c_b, pc_b, ss_b))
                if ce_end == v_far_pp and next_eid == ef_wall_pp:
                    var ca = out_solid.edges[e_far_pp].curve_3d.copy()
                    var pca = _fit_uv_pcurve_on_face(cface, ca, 33)
                    nl.add_coedge(CoEdge(e_far_pp, ca, pca, out_solid.edges[e_far_pp].v0 == v_pp_cap))
                elif ce_end == v_far_rim and next_eid == ef_cyl_rim:
                    var ca = out_solid.edges[e_far_rim].curve_3d.copy()
                    var pca = _fit_uv_pcurve_on_face(cface, ca, 33)
                    nl.add_coedge(CoEdge(e_far_rim, ca, pca, out_solid.edges[e_far_rim].v0 == v_rim_cap))
            elif eid == ef_wall_pp:
                var cw = out_solid.edges[ef_wall_pp_n].curve_3d.copy()
                var pcw = _fit_uv_pcurve_on_face(cface, cw, 25)
                nl.add_coedge(CoEdge(ef_wall_pp_n, cw, pcw, ce.same_sense))
                if ce_end == v_far_pp and next_eid == ef_cap_pp:
                    var ca = out_solid.edges[e_far_pp].curve_3d.copy()
                    var pca = _fit_uv_pcurve_on_face(cface, ca, 33)
                    nl.add_coedge(CoEdge(e_far_pp, ca, pca, out_solid.edges[e_far_pp].v0 == v_pp_wall))
            elif eid == ef_cyl_rim:
                var cc = out_solid.edges[ef_cyl_rim_n].curve_3d.copy()
                var pcc = _fit_uv_pcurve_on_face(cface, cc, 25)
                nl.add_coedge(CoEdge(ef_cyl_rim_n, cc, pcc, ce.same_sense))
                if ce_end == v_far_rim and next_eid == ef_cap_rim:
                    var ca = out_solid.edges[e_far_rim].curve_3d.copy()
                    var pca = _fit_uv_pcurve_on_face(cface, ca, 33)
                    nl.add_coedge(CoEdge(e_far_rim, ca, pca, out_solid.edges[e_far_rim].v0 == v_rim_cyl))
            else:
                nl.add_coedge(ce)
        out_solid.faces[cap_pp].set_outer_loop(nl)
    else:
        _insert_fillet_arc_in_end_cap(
            out_solid, cap_pp, v_far_pp, ef_cap_pp, ef_cap_pp_n, v_pp_cap, ef_wall_pp, ef_wall_pp_n, v_pp_wall, e_far_pp
        )
        _insert_fillet_arc_in_end_cap(
            out_solid, cap_rim, v_far_rim, ef_cap_rim, ef_cap_rim_n, v_rim_cap, ef_cyl_rim, ef_cyl_rim_n, v_rim_cyl, e_far_rim
        )

    _insert_fillet_arc_in_end_cap(
        out_solid, cap_vert, v_far_vert, ef_wall_v, ef_wall_v_n, v_vert_wall, ef_cyl_v, ef_cyl_v_n, v_vert_cyl, e_far_vert
    )

    # 5. Append the 3 G2 edge fillet faces & 1 mixed curved 3-way corner patch
    var s_pp_sense = fil_pp.eval_d2(0.5, 0.0).normal.dot(n_cap) >= 0.0
    var s_rim_sense = fil_rim.eval_d2(0.5, 0.0).normal.dot(n_cap) >= 0.0
    var s_vert_sense = fil_vert.eval_d2(0.5, 0.0).normal.dot(n_wall) >= 0.0
    var c_sense = s_corner.eval_d2(0.5, 0.5).normal.dot(n_cap + n_wall + er_sph) >= 0.0

    var f_fil_pp = _make_nurbs_quad_face(
        fil_pp, s_pp_sense, er_pp_cap, e_far_pp, er_pp_wall, e_cw, cr_pp_cap, c_far_pp, cr_pp_wall, c_cw
    )
    var f_fil_rim = _make_nurbs_quad_face(
        fil_rim, s_rim_sense, er_rim_cap, e_far_rim, er_rim_cyl, e_cc, cr_rim_cap, c_far_rim, cr_rim_cyl, c_cc
    )
    var f_fil_vert = _make_nurbs_quad_face(
        fil_vert, s_vert_sense, er_vert_wall, e_far_vert, er_vert_cyl, e_wc, cr_vert_wall, c_far_vert, cr_vert_cyl, c_wc
    )
    var f_corner = _make_nurbs_quad_face_senses(
        s_corner, c_sense, e_cw, True, e_wc, True, e_pole, True, e_cc, False, c_cw, c_wc, c_pole, c_cc
    )

    out_solid.faces.append(f_fil_pp^)
    out_solid.faces.append(f_fil_rim^)
    out_solid.faces.append(f_fil_vert^)
    out_solid.faces.append(f_corner^)
    out_solid.face_tags.append(Int32(len(out_solid.faces) - 4))
    out_solid.face_origins.append("fillet_curved_corner:plane_plane")
    out_solid.face_tags.append(Int32(len(out_solid.faces) - 3))
    out_solid.face_origins.append("fillet_curved_corner:plane_cyl_rim")
    out_solid.face_tags.append(Int32(len(out_solid.faces) - 2))
    out_solid.face_origins.append("fillet_curved_corner:plane_cyl_vert")
    out_solid.face_tags.append(Int32(len(out_solid.faces) - 1))
    out_solid.face_origins.append("fillet_curved_corner:mixed_octant")
    out_solid.ensure_face_metadata("fillet_curved_corner")
    out_solid.recompute_aabbs()

    var mesh = tessellate_trimmed_brep_watertight(out_solid, 0.01)
    rep.solid = out_solid^
    rep.open_edges = mesh.open_edges
    rep.non_manifold = mesh.non_manifold_edges
    rep.volume = mesh.volume
    return rep^


# ---------------------------------------------------------------------------
# 8. B-Rep Parting-Line Draft (`draft_trimmed_solid_v6`)
# ---------------------------------------------------------------------------


struct DraftSolidResult(Copyable, Movable):
    """Result of parting-line B-Rep draft (`draft_trimmed_solid_v6`)."""

    var solid: TrimmedBRepSolid
    var drafted_faces: Int
    var open_edges: Int
    var non_manifold_edges: Int
    var volume: Float64
    var success: Bool
    var error_msg: String

    def __init__(out self):
        self.solid = TrimmedBRepSolid()
        self.drafted_faces = 0
        self.open_edges = 0
        self.non_manifold_edges = 0
        self.volume = 0.0
        self.success = True
        self.error_msg = ""

    def __init__(out self, *, copy: Self):
        self.solid = copy.solid.copy()
        self.drafted_faces = copy.drafted_faces
        self.open_edges = copy.open_edges
        self.non_manifold_edges = copy.non_manifold_edges
        self.volume = copy.volume
        self.success = copy.success
        self.error_msg = copy.error_msg


def _make_failed_draft_result(
    solid: TrimmedBRepSolid, msg: String
) -> DraftSolidResult:
    var res = DraftSolidResult()
    res.solid = solid.copy()
    res.success = False
    res.error_msg = msg
    if len(solid.faces) > 0:
        var m = tessellate_trimmed_brep_watertight(solid, 0.015)
        res.open_edges = m.open_edges
        res.non_manifold_edges = m.non_manifold_edges
        res.volume = m.volume
    return res^


def draft_trimmed_solid_v6(
    solid: TrimmedBRepSolid,
    pull_dir: Vec3,
    neutral_point: Vec3,
    draft_deg: Float64,
) raises -> DraftSolidResult:
    """Apply B-Rep parting-line draft to side faces (`|dot(n, pull_dir)| < 0.35`) about `neutral_point`.

    - Planar polyhedra (Box, extruded prisms): tilts every side plane by `draft_deg` about
      its parting line in the neutral plane, keeps cap planes planar, solves exact 3-plane
      intersection vertices, and rebuilds a watertight `TrimmedBRepSolid`.
    - Analytic Cylinders (axis aligned with `pull_dir`): converts cylindrical side walls into
      exact analytic `SURFACE_CONE` walls (`half_angle = draft_deg * pi / 180`) and resizes
      the top/bottom circular caps to exact drafted radii.
    - Cleanly rejects invalid draft angles (`<= 0` or `>= 45` deg) with `success = False`.
    """
    if not isfinite(draft_deg) or draft_deg <= 0.0 or draft_deg >= 45.0:
        return _make_failed_draft_result(
            solid, "Draft angle must be strictly between 0 and 45 degrees"
        )
    var p_raw = Vec3d.from_vec3(pull_dir)
    if p_raw.length() <= 1.0e-12:
        return _make_failed_draft_result(solid, "Pull direction must be non-zero")
    var p_dir = _vec_norm(p_raw)
    var p_neut = Vec3d.from_vec3(neutral_point)

    var nf = len(solid.faces)
    if nf == 0:
        return _make_failed_draft_result(solid, "Cannot draft empty TrimmedBRepSolid")

    var alpha = draft_deg * _PI64 / 180.0
    var tan_a = sin(alpha) / cos(alpha)

    # Check if solid is a pure analytic Cylinder aligned with pull_dir
    var n_cyl = 0
    var n_plane = 0
    var cyl_idx = -1
    var all_cyl_same = True
    var has_holes = False
    for fi in range(nf):
        ref f = solid.faces[fi]
        if len(f.inner_loops) > 0:
            has_holes = True
        if not f.use_nurbs and f.analytic_surf.kind == SURFACE_CYLINDER:
            n_cyl += 1
            if cyl_idx < 0:
                cyl_idx = fi
            elif not _same_cylinder_surface(
                solid.faces[cyl_idx].analytic_surf, f.analytic_surf
            ):
                all_cyl_same = False
        elif _is_planar_face(f)[0]:
            n_plane += 1

    if n_cyl > 0 and n_cyl + n_plane == nf and all_cyl_same and not has_holes:
        var c_surf = solid.faces[cyl_idx].analytic_surf
        var c_ax = _vec_norm(c_surf.frame.z_dir)
        if abs(c_ax.dot(p_dir)) < 0.999:
            return _make_failed_draft_result(
                solid, "Cylinder axis must align with pull_dir for conical draft"
            )
        # Determine exact cylinder height bounds along p_dir
        var z_lo = 1.0e300
        var z_hi = -1.0e300
        for fi in range(nf):
            var poly = solid.faces[fi].outer_loop.sample_polygon(16)
            for k in range(len(poly)):
                var pt = solid.faces[fi].eval_point(poly[k].u, poly[k].v)
                var zp = pt.dot(p_dir)
                z_lo = min(z_lo, zp)
                z_hi = max(z_hi, zp)
        var h_cyl = z_hi - z_lo
        if h_cyl <= 1.0e-6:
            return _make_failed_draft_result(solid, "Degenerate cylinder height")

        var z_neut = p_neut.dot(p_dir)
        var r_orig = c_surf.radius
        var r_lo = r_orig - (z_lo - z_neut) * tan_a
        var r_hi = r_orig - (z_hi - z_neut) * tan_a
        if r_lo <= 1.0e-4 or r_hi <= 1.0e-4:
            return _make_failed_draft_result(
                solid, "Draft angle collapses cylinder cap radius below zero"
            )

        # Bottom center on cylinder axis at height z_lo along p_dir
        var c_o = c_surf.frame.origin
        var p_bot_center = c_o + p_dir * (z_lo - c_o.dot(p_dir))
        var cone_solid = make_trimmed_cone(p_bot_center, p_dir, r_lo, h_cyl, r_hi)
        cone_solid.recompute_aabbs()
        var mesh = tessellate_trimmed_brep_watertight(cone_solid, 0.004)
        # Exact analytical B-Rep volume of the `SURFACE_CONE` frustum, cross-checked against watertight CDT mesh
        var v_exact_cone = (_PI64 / 3.0) * h_cyl * (r_lo * r_lo + r_lo * r_hi + r_hi * r_hi)
        var mesh_matches = (
            mesh.volume > 0.0
            and abs(mesh.volume - v_exact_cone) / max(1.0e-12, v_exact_cone) < 0.005
        )

        var res = DraftSolidResult()
        res.solid = cone_solid^
        res.drafted_faces = n_cyl
        res.open_edges = mesh.open_edges
        res.non_manifold_edges = mesh.non_manifold_edges
        res.volume = v_exact_cone if mesh_matches else mesh.volume
        res.success = (
            mesh.open_edges == 0
            and mesh.non_manifold_edges == 0
            and mesh_matches
        )
        return res^

    # General Planar Polyhedron (Box, extruded prisms): tilt side planes & solve exact 3-plane vertices
    if n_plane != nf or has_holes:
        return _make_failed_draft_result(
            solid, "draft_trimmed_solid_v6 supports planar polyhedra and analytic cylinders"
        )

    var new_origins = List[Vec3d](capacity=nf)
    var new_normals = List[Vec3d](capacity=nf)
    var drafted_count = 0

    for fi in range(nf):
        var pi = _is_planar_face(solid.faces[fi])
        var orig_i = pi[1]
        var n_i = _vec_norm(pi[2])
        var dp = n_i.dot(p_dir)
        if abs(dp) < 0.35:
            drafted_count += 1
            var n_perp = n_i - p_dir * dp
            var np_len = n_perp.length()
            if np_len <= 1.0e-9:
                return _make_failed_draft_result(solid, "Degenerate side face normal")
            var n_perp_u = n_perp * (1.0 / np_len)
            var d_orig = (orig_i - p_neut).dot(n_i)
            var p_line = p_neut + n_perp_u * (d_orig / np_len)
            var beta = _atan2_f64(dp, np_len)
            var beta_new = beta + alpha
            var n_new = _vec_norm(n_perp_u * cos(beta_new) + p_dir * sin(beta_new))
            new_origins.append(p_line)
            new_normals.append(n_new)
        else:
            new_origins.append(orig_i)
            new_normals.append(n_i)

    if drafted_count == 0:
        return _make_failed_draft_result(solid, "No side faces eligible for draft")

    # Solve every vertex as exact 3-plane intersection of its incident drafted/cap planes
    var nv = len(solid.vertices)
    var new_verts = List[Vec3d](capacity=nv)
    for vi in range(nv):
        var inc = List[Int]()
        for fi in range(nf):
            ref ces = solid.faces[fi].outer_loop.coedges
            var touches = False
            for ci in range(len(ces)):
                var eid = ces[ci].edge_id
                if solid.edges[eid].v0 == vi or solid.edges[eid].v1 == vi:
                    touches = True
                    break
            if touches:
                inc.append(fi)
        if len(inc) < 3:
            return _make_failed_draft_result(
                solid, "Planar vertex has fewer than 3 incident faces"
            )
        var best_det = 0.0
        var ba = inc[0]
        var bb = inc[1]
        var bc = inc[2]
        for a in range(len(inc)):
            for b in range(a + 1, len(inc)):
                for c in range(b + 1, len(inc)):
                    var det = abs(
                        new_normals[inc[a]]
                        .cross(new_normals[inc[b]])
                        .dot(new_normals[inc[c]])
                    )
                    if det > best_det:
                        best_det = det
                        ba = inc[a]
                        bb = inc[b]
                        bc = inc[c]
        if best_det <= 1.0e-8:
            return _make_failed_draft_result(
                solid, "Drafted incident planes are linearly dependent at vertex"
            )
        var na = new_normals[ba]
        var nb = new_normals[bb]
        var nc = new_normals[bc]
        var sol = _solve_3x3_local(
            na, nb, nc, na.dot(new_origins[ba]), nb.dot(new_origins[bb]), nc.dot(new_origins[bc])
        )
        if not sol[0]:
            return _make_failed_draft_result(solid, "Failed 3-plane solve for drafted vertex")
        new_verts.append(sol[1])

    # Guard against edge inversion (self-intersecting over-draft)
    for ei in range(len(solid.edges)):
        ref e = solid.edges[ei]
        var old_v = solid.vertices[e.v1] - solid.vertices[e.v0]
        var new_v = new_verts[e.v1] - new_verts[e.v0]
        if old_v.length() > 1.0e-9 and new_v.dot(old_v) <= 1.0e-8:
            return _make_failed_draft_result(
                solid, "Draft angle causes face/edge inversion (self-intersection)"
            )

    # Rebuild watertight drafted `TrimmedBRepSolid`
    var out_s = TrimmedBRepSolid()
    for vi in range(nv):
        _ = out_s.add_vertex(new_verts[vi], 0.0)
    for ei in range(len(solid.edges)):
        ref e = solid.edges[ei]
        var c_line = NurbsCurve3D.make_line(out_s.vertices[e.v0], out_s.vertices[e.v1])
        _ = out_s.add_edge(e.v0, e.v1, c_line, e.is_degenerate)

    for fi in range(nf):
        var n_new = new_normals[fi]
        var fr_tuple = _orthonormal_frame(n_new)
        var orig_f = new_origins[fi]
        var fr = Frame3d(orig_f, fr_tuple[0], fr_tuple[1], fr_tuple[2])
        var surf = AnalyticSurf3D.make_plane_frame(fr)
        var face_new = TrimmedFace(surf, True)
        var old_ces = solid.faces[fi].outer_loop.coedges.copy()
        var orig_ss = solid.faces[fi].same_sense
        var loop = UVLoop(True)
        if orig_ss:
            for ci in range(len(old_ces)):
                var ce = old_ces[ci].copy()
                var eid = ce.edge_id
                var c3 = out_s.edges[eid].curve_3d.copy()
                var uv0 = surf.project(out_s.vertices[out_s.edges[eid].v0])
                var uv1 = surf.project(out_s.vertices[out_s.edges[eid].v1])
                var pc = PCurve2D(NurbsCurve2D.make_line(uv0, uv1), 0.0, 1.0)
                loop.add_coedge(CoEdge(eid, c3, pc, ce.same_sense))
        else:
            var k = len(old_ces) - 1
            while k >= 0:
                var ce = old_ces[k].copy()
                var eid = ce.edge_id
                var c3 = out_s.edges[eid].curve_3d.copy()
                var uv0 = surf.project(out_s.vertices[out_s.edges[eid].v0])
                var uv1 = surf.project(out_s.vertices[out_s.edges[eid].v1])
                var pc = PCurve2D(NurbsCurve2D.make_line(uv0, uv1), 0.0, 1.0)
                loop.add_coedge(CoEdge(eid, c3, pc, not ce.same_sense))
                k -= 1
        face_new.set_outer_loop(loop)
        out_s.faces.append(face_new^)
        out_s.face_tags.append(Int32(fi))
        var orig_lbl = solid.face_origins[fi] if fi < len(solid.face_origins) else ("draft:" + String(fi))
        out_s.face_origins.append(orig_lbl)

    out_s.ensure_face_metadata("draft")
    out_s.recompute_aabbs()
    var mesh = tessellate_trimmed_brep_watertight(out_s, 0.01)

    var res = DraftSolidResult()
    res.solid = out_s^
    res.drafted_faces = drafted_count
    res.open_edges = mesh.open_edges
    res.non_manifold_edges = mesh.non_manifold_edges
    res.volume = mesh.volume
    res.success = (mesh.open_edges == 0 and mesh.non_manifold_edges == 0 and mesh.volume > 0.0)
    return res^


# ---------------------------------------------------------------------------
# 9. Multi-Station Curved Body-Panel Variable-Radius Fillets
# ---------------------------------------------------------------------------


@fieldwise_init
struct RadiusStation(Copyable, ImplicitlyCopyable, Movable):
    """Radius control station `(s, radius)` along normalized edge spine `s in [0, 1]`."""

    var s: Float64
    var radius: Float64


def _compute_pchip_tangents(
    stations: List[RadiusStation], periodic: Bool = False
) -> List[Float64]:
    """Computes Fritsch-Carlson monotone piecewise cubic Hermite tangents `m[k]` (zero overshoot)."""
    var n = len(stations)
    var m = List[Float64](length=n, fill=0.0)
    if n < 2:
        return m^

    var h = List[Float64](capacity=n - 1)
    var d = List[Float64](capacity=n - 1)
    for k in range(n - 1):
        var hk = max(1.0e-15, stations[k + 1].s - stations[k].s)
        h.append(hk)
        d.append((stations[k + 1].radius - stations[k].radius) / hk)

    if n == 2:
        if periodic:
            m[0] = 0.0
            m[1] = 0.0
        else:
            m[0] = d[0]
            m[1] = d[0]
        return m^

    # Interior tangents: weighted harmonic mean where secants agree in sign, else 0 (extrema)
    for k in range(1, n - 1):
        var d_prev = d[k - 1]
        var d_next = d[k]
        if d_prev * d_next <= 0.0:
            m[k] = 0.0
        else:
            var w1 = 2.0 * h[k] + h[k - 1]
            var w2 = h[k] + 2.0 * h[k - 1]
            m[k] = (w1 + w2) / (w1 / d_prev + w2 / d_next)

    if periodic:
        # Periodic C1 seam condition: wrap interval n-2 before k=0 and interval 0 after k=n-1
        var d_prev = d[n - 2]
        var d_next = d[0]
        var m_seam = 0.0
        if d_prev * d_next > 0.0:
            var w1 = 2.0 * h[0] + h[n - 2]
            var w2 = h[0] + 2.0 * h[n - 2]
            m_seam = (w1 + w2) / (w1 / d_prev + w2 / d_next)
        m[0] = m_seam
        m[n - 1] = m_seam
    else:
        # One-sided Fritsch-Carlson / PCHIP endpoint tangents clamped for monotonicity
        var m0 = ((2.0 * h[0] + h[1]) * d[0] - h[0] * d[1]) / max(1.0e-15, h[0] + h[1])
        if m0 * d[0] <= 0.0:
            m0 = 0.0
        elif (d[0] * d[1] <= 0.0) and abs(m0) > 3.0 * abs(d[0]):
            m0 = 3.0 * d[0]
        elif abs(m0) > 3.0 * abs(d[0]):
            m0 = 3.0 * d[0]
        m[0] = m0

        var mn = (
            (2.0 * h[n - 2] + h[n - 3]) * d[n - 2] - h[n - 2] * d[n - 3]
        ) / max(1.0e-15, h[n - 2] + h[n - 3])
        if mn * d[n - 2] <= 0.0:
            mn = 0.0
        elif (d[n - 2] * d[n - 3] <= 0.0) and abs(mn) > 3.0 * abs(d[n - 2]):
            mn = 3.0 * d[n - 2]
        elif abs(mn) > 3.0 * abs(d[n - 2]):
            mn = 3.0 * d[n - 2]
        m[n - 1] = mn

    # Fritsch-Carlson circle condition (`alpha^2 + beta^2 <= 9`) guaranteeing zero overshoot
    for k in range(n - 1):
        var dk = d[k]
        if abs(dk) <= 1.0e-15:
            m[k] = 0.0
            m[k + 1] = 0.0
        else:
            var alpha = m[k] / dk
            var beta = m[k + 1] / dk
            if alpha < 0.0:
                alpha = 0.0
                m[k] = 0.0
            if beta < 0.0:
                beta = 0.0
                m[k + 1] = 0.0
            var tau_sq = alpha * alpha + beta * beta
            if tau_sq > 9.0:
                var tau = 3.0 / sqrt(tau_sq)
                m[k] = tau * alpha * dk
                m[k + 1] = tau * beta * dk

    if periodic:
        var m_seam = 0.5 * (m[0] + m[n - 1])
        m[0] = m_seam
        m[n - 1] = m_seam
    return m^


def _eval_multistation_radius(
    stations: List[RadiusStation], s_in: Float64, periodic: Bool = False
) -> Tuple[Float64, Float64]:
    """Smooth Fritsch-Carlson monotone cubic Hermite evaluator returning `(r(s), dr/ds)`.

    Guarantees C1 smoothness, exact station interpolation `r(s_k) = r_k`, and zero negative overshoot.
    """
    var n = len(stations)
    if n == 0:
        return (0.0, 0.0)
    if n == 1:
        return (stations[0].radius, 0.0)

    var s0 = stations[0].s
    var s_last = stations[n - 1].s
    var s = _clamp64(s_in, s0, s_last)
    var m = _compute_pchip_tangents(stations, periodic)

    # Locate interval `k` with `stations[k].s <= s <= stations[k+1].s`
    var k = 0
    for i in range(n - 1):
        if s <= stations[i + 1].s or i == n - 2:
            k = i
            break

    var hk = max(1.0e-15, stations[k + 1].s - stations[k].s)
    var t = _clamp64((s - stations[k].s) / hk, 0.0, 1.0)
    var t2 = t * t
    var t3 = t2 * t

    var h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    var h10 = t3 - 2.0 * t2 + t
    var h01 = -2.0 * t3 + 3.0 * t2
    var h11 = t3 - t2

    var dh00 = 6.0 * t2 - 6.0 * t
    var dh10 = 3.0 * t2 - 4.0 * t + 1.0
    var dh01 = -6.0 * t2 + 6.0 * t
    var dh11 = 3.0 * t2 - 2.0 * t

    var r0 = stations[k].radius
    var r1 = stations[k + 1].radius
    var m0 = m[k]
    var m1 = m[k + 1]

    var r_val = h00 * r0 + h10 * hk * m0 + h01 * r1 + h11 * hk * m1
    var dr_ds = (dh00 * r0 + dh10 * hk * m0 + dh01 * r1 + dh11 * hk * m1) / hk
    return (r_val, dr_ds)


def _eval_multistation_radius_ext(
    stations: List[RadiusStation], s_in: Float64
) -> Tuple[Float64, Float64]:
    """C1-smooth bounded positive extension of `_eval_multistation_radius` for `s` outside `[0, 1]`."""
    var n = len(stations)
    if n < 2:
        return _eval_multistation_radius(stations, s_in, False)
    var s0 = stations[0].s
    var s_last = stations[n - 1].s
    if s_in >= s0 and s_in <= s_last:
        return _eval_multistation_radius(stations, s_in, False)

    var m = _compute_pchip_tangents(stations, False)
    if s_in < s0:
        var r0 = stations[0].radius
        var m0 = m[0]
        var ds = s_in - s0
        var bound = 0.4 * r0
        var u = m0 * ds
        var denom = bound + abs(u)
        var r_val = r0 + bound * u / max(1.0e-15, denom)
        var dr_ds = m0 * (bound * bound) / max(1.0e-15, denom * denom)
        return (r_val, dr_ds)

    var r1 = stations[n - 1].radius
    var m1 = m[n - 1]
    var ds = s_in - s_last
    var bound = 0.4 * r1
    var u = m1 * ds
    var denom = bound + abs(u)
    var r_val = r1 + bound * u / max(1.0e-15, denom)
    var dr_ds = m1 * (bound * bound) / max(1.0e-15, denom * denom)
    return (r_val, dr_ds)


def _validate_multistation_stations(
    stations: List[RadiusStation],
) -> Tuple[Bool, String, Float64, Float64]:
    """Validate multi-station radius array (`len >= 2`, strictly monotonic `s` in `[0, 1]`, `r > 0`)."""
    var n = len(stations)
    if n < 2:
        return (False, "Multi-station fillet requires at least 2 radius stations", 0.0, 0.0)
    var r_min = 1.0e300
    var r_max = -1.0e300
    for k in range(n):
        var sk = stations[k].s
        var rk = stations[k].radius
        if not isfinite(sk) or not isfinite(rk):
            return (False, "Radius station coordinates must be finite", 0.0, 0.0)
        if rk <= 1.0e-7:
            return (False, "All station radii must be strictly positive (> 1e-7)", 0.0, 0.0)
        if sk < -1.0e-9 or sk > 1.0 + 1.0e-9:
            return (False, "Station parameter s must lie within [0, 1]", 0.0, 0.0)
        if k > 0 and sk <= stations[k - 1].s + 1.0e-9:
            return (False, "Station parameters s must be strictly monotonic increasing", 0.0, 0.0)
        r_min = min(r_min, rk)
        r_max = max(r_max, rk)
    if abs(stations[0].s) > 1.0e-6 or abs(stations[n - 1].s - 1.0) > 1.0e-6:
        return (False, "Stations must span s=0.0 to s=1.0", 0.0, 0.0)
    return (True, "", r_min, r_max)


def _fillet_plane_plane_multistation_trimmed(
    solid: TrimmedBRepSolid,
    face_a: Int,
    face_b: Int,
    stations: List[RadiusStation],
    r_max: Float64,
    use_gpu: Bool,
) raises -> FilletSolidResult:
    """Multi-station Fritsch-Carlson variable-radius G2 fillet on a Plane-Plane edge."""
    var shared_eid = _find_shared_outer_edge(solid, face_a, face_b)
    if shared_eid < 0:
        return _make_failed_fillet_report(
            solid, "Plane-Plane faces do not share a topological outer edge"
        )

    var pa = _is_planar_face(solid.faces[face_a])
    var pb = _is_planar_face(solid.faces[face_b])
    var n1 = _vec_norm(pa[2])
    var n2 = _vec_norm(pb[2])
    var dot_n = _clamp64(n1.dot(n2), -1.0, 1.0)
    if abs(dot_n) > 1.0 - 1.0e-6:
        return _make_failed_fillet_report(solid, "Planar faces are parallel or coplanar")

    var e_sh = solid.edges[shared_eid].copy()
    var v_start = e_sh.v0
    var v_end = e_sh.v1
    var p0 = solid.vertices[v_start]
    var p1 = solid.vertices[v_end]
    var edge_vec = p1 - p0
    var edge_len = edge_vec.length()
    if edge_len <= 1.0e-6:
        return _make_failed_fillet_report(solid, "Shared edge has zero length")
    var t_edge = edge_vec * (1.0 / edge_len)

    var c_mid = (p0 + p1) * 0.5
    var cent_a = _face_centroid_3d(solid.faces[face_a])
    var cent_b = _face_centroid_3d(solid.faces[face_b])
    var da_raw = (cent_a - c_mid) - t_edge * (cent_a - c_mid).dot(t_edge)
    var db_raw = (cent_b - c_mid) - t_edge * (cent_b - c_mid).dot(t_edge)
    var in1 = _vec_norm(da_raw - n1 * da_raw.dot(n1))
    var in2 = _vec_norm(db_raw - n2 * db_raw.dot(n2))
    if in1.length() <= 1.0e-9 or in2.length() <= 1.0e-9:
        return _make_failed_fillet_report(solid, "Degenerate planar face interior direction")

    var sigma: Float64 = -1.0 if in1.dot(n2) < 0.0 else 1.0
    var alpha = acos(dot_n)
    var tan_half = sin(0.5 * alpha) / max(1.0e-6, cos(0.5 * alpha))
    var d_setback_max = r_max * tan_half

    var ea0 = _find_incident_edge_in_face(solid, face_a, v_start, shared_eid)
    var ea1 = _find_incident_edge_in_face(solid, face_a, v_end, shared_eid)
    var eb0 = _find_incident_edge_in_face(solid, face_b, v_start, shared_eid)
    var eb1 = _find_incident_edge_in_face(solid, face_b, v_end, shared_eid)
    if ea0 < 0 or ea1 < 0 or eb0 < 0 or eb1 < 0:
        return _make_failed_fillet_report(
            solid, "Could not locate incident edges at multi-station fillet endpoints"
        )

    var cap0_fi = _find_other_face_sharing_two_edges(solid, face_a, face_b, ea0, eb0)
    var cap1_fi = _find_other_face_sharing_two_edges(solid, face_a, face_b, ea1, eb1)
    if cap0_fi < 0 or cap1_fi < 0:
        return _make_failed_fillet_report(
            solid, "Could not locate end-cap faces for multi-station fillet"
        )

    var pc0 = _is_planar_face(solid.faces[cap0_fi])
    var pc1 = _is_planar_face(solid.faces[cap1_fi])
    if not pc0[0] or not pc1[0]:
        return _make_failed_fillet_report(solid, "End-cap faces must be planar")
    if abs(pc0[2].dot(t_edge)) < 0.999 or abs(pc1[2].dot(t_edge)) < 0.999:
        return _make_failed_fillet_report(
            solid, "End-cap faces must be perpendicular to shared edge"
        )

    var va0_other = _edge_other_vertex(solid, ea0, v_start)
    var va1_other = _edge_other_vertex(solid, ea1, v_end)
    var vb0_other = _edge_other_vertex(solid, eb0, v_start)
    var vb1_other = _edge_other_vertex(solid, eb1, v_end)
    var min_span = min(
        min(
            (solid.vertices[va0_other] - p0).dot(in1),
            (solid.vertices[va1_other] - p1).dot(in1),
        ),
        min(
            (solid.vertices[vb0_other] - p0).dot(in2),
            (solid.vertices[vb1_other] - p1).dot(in2),
        ),
    )
    if d_setback_max >= min_span - 1.0e-5:
        return _make_failed_fillet_report(
            solid, "Maximum multi-station fillet radius setback exceeds adjacent face span"
        )

    # March exact slice-orthogonal rolling-ball stations along `s in [0, 1]`
    # All end cross-section control points lie identically in `cap0` and `cap1` even when r'(0), r'(1) != 0.
    var s1 = FilletSurface.plane(p0, n1)
    var s2 = FilletSurface.plane(p0, n2)
    var rb = RollingBallResult()
    rb.sigma1 = sigma
    rb.sigma2 = sigma
    var n_st = max(49, len(stations) * 16 + 1)
    var tang1 = vec3d_neg(in1)
    var tang2 = vec3d_neg(in2)

    for k in range(n_st):
        var t = Float64(k) / Float64(n_st - 1)
        var r_eval = _eval_multistation_radius(stations, t, False)
        var rk = r_eval[0]
        var dr_dt = r_eval[1]
        var d_sb = rk * tan_half
        var dd_dt = dr_dt * tan_half

        var p_sp = p0 + t_edge * (edge_len * t)
        var q1 = p_sp + in1 * d_sb
        var q2 = p_sp + in2 * d_sb
        var center = q1 + n1 * (sigma * rk)
        var o2 = q2 + n2 * (sigma * rk)
        var f_res = (center - o2).length()

        var q1_dt = t_edge * edge_len + in1 * dd_dt
        var q2_dt = t_edge * edge_len + in2 * dd_dt
        var center_dt = q1_dt + n1 * (sigma * dr_dt)

        var uv1 = s1.project_point(q1)
        var uv2 = s2.project_point(q2)
        rb.max_contact_residual = max(rb.max_contact_residual, f_res)
        rb.stations.append(
            RollingBallStation(
                t,
                rk,
                dr_dt,
                uv1[0],
                uv1[1],
                uv2[0],
                uv2[1],
                center,
                center_dt,
                q1,
                q2,
                q1_dt,
                q2_dt,
                n1,
                n2,
                0.0,
                0.0,
                center,
                rk,
                tang1,
                tang2,
                f_res,
                0.0,
                0.0,
                0.0,
                False,
            )
        )

    var fil_n = build_fillet_g2_nurbs(rb, 0.28, 0.22)
    var cont = measure_continuity_g0_g1_g2(fil_n, s1, s2, rb, 65)

    var rep = TrimmedFilletReport()
    rep.max_g0 = cont.max_g0_gap
    rep.max_g1_deg = cont.max_g1_angle_deg
    rep.max_g2_pct = cont.max_g2_rel_pct

    var fil_3d = _nurbs_to_nurbs3d(fil_n)
    rep.fillet_patch = fil_3d.copy()

    if use_gpu:
        var gpu_audit = _eval_fillet_patch_on_gpu(fil_3d, 9)
        rep.used_gpu = gpu_audit[0]
        rep.gpu_max_diff = gpu_audit[1]

    var out_solid = solid.copy()
    var q1_0 = fil_3d.eval_point(0.0, 0.0)
    var q1_1 = fil_3d.eval_point(1.0, 0.0)
    var q2_0 = fil_3d.eval_point(0.0, 1.0)
    var q2_1 = fil_3d.eval_point(1.0, 1.0)

    var vq1_0 = out_solid.add_vertex(q1_0, 1.0e-6)
    var vq1_1 = out_solid.add_vertex(q1_1, 1.0e-6)
    var vq2_0 = out_solid.add_vertex(q2_0, 1.0e-6)
    var vq2_1 = out_solid.add_vertex(q2_1, 1.0e-6)

    var c_r1 = _extract_iso_v_curve(fil_3d, 0)
    var c_r2 = _extract_iso_v_curve(fil_3d, fil_3d.num_v - 1)
    var c_end0 = _extract_iso_u_curve(fil_3d, 0)
    var c_end1 = _extract_iso_u_curve(fil_3d, fil_3d.num_u - 1)

    var e_r1 = out_solid.add_edge(vq1_0, vq1_1, c_r1)
    var e_r2 = out_solid.add_edge(vq2_0, vq2_1, c_r2)
    var e_end0 = out_solid.add_edge(vq1_0, vq2_0, c_end0)
    var e_end1 = out_solid.add_edge(vq1_1, vq2_1, c_end1)

    var ea0_new = _shorten_edge_at_vertex(out_solid, ea0, v_start, vq1_0)
    var ea1_new = _shorten_edge_at_vertex(out_solid, ea1, v_end, vq1_1)
    var eb0_new = _shorten_edge_at_vertex(out_solid, eb0, v_start, vq2_0)
    var eb1_new = _shorten_edge_at_vertex(out_solid, eb1, v_end, vq2_1)

    _replace_edge_and_neighbors_in_face(
        out_solid, face_a, shared_eid, e_r1, vq1_0, vq1_1, ea0, ea0_new, ea1, ea1_new
    )
    _replace_edge_and_neighbors_in_face(
        out_solid, face_b, shared_eid, e_r2, vq2_0, vq2_1, eb0, eb0_new, eb1, eb1_new
    )
    _insert_fillet_arc_in_end_cap(
        out_solid, cap0_fi, v_start, ea0, ea0_new, vq1_0, eb0, eb0_new, vq2_0, e_end0
    )
    _insert_fillet_arc_in_end_cap(
        out_solid, cap1_fi, v_end, ea1, ea1_new, vq1_1, eb1, eb1_new, vq2_1, e_end1
    )

    var ev_mid = fil_3d.eval_d2(0.5, 0.0)
    var fil_sense = ev_mid.normal.dot(n1) >= 0.0
    var f_fil = _make_nurbs_quad_face(
        fil_3d, fil_sense, e_r1, e_end1, e_r2, e_end0, c_r1, c_end1, c_r2, c_end0
    )
    out_solid.faces.append(f_fil^)
    out_solid.face_tags.append(Int32(len(out_solid.faces) - 1))
    out_solid.face_origins.append("fillet_g2:multistation_plane_plane")
    out_solid.ensure_face_metadata("fillet_ms")
    out_solid.recompute_aabbs()

    var mesh = tessellate_trimmed_brep_watertight(out_solid, 0.01)
    rep.solid = out_solid^
    rep.open_edges = mesh.open_edges
    rep.non_manifold = mesh.non_manifold_edges
    rep.volume = mesh.volume
    return rep^


def _fillet_plane_nurbs_multistation_trimmed(
    solid: TrimmedBRepSolid,
    plane_idx: Int,
    nurbs_idx: Int,
    stations: List[RadiusStation],
    r_min: Float64,
    r_max: Float64,
    use_gpu: Bool,
) raises -> FilletSolidResult:
    """Multi-station variable-radius G2 rolling-ball fillet on a curved Plane-NURBS body-panel edge."""
    var rep = TrimmedFilletReport()
    var shared_eid = _find_shared_outer_edge(solid, plane_idx, nurbs_idx)
    if shared_eid < 0:
        return _make_failed_fillet_report(
            solid, "Plane-NURBS faces do not share a topological outer edge"
        )

    var p_info = _is_planar_face(solid.faces[plane_idx])
    if not p_info[0] or not solid.faces[nurbs_idx].use_nurbs:
        return _make_failed_fillet_report(
            solid, "Plane-NURBS multi-station fillet requires one planar face and one NURBS face"
        )
    var p0_plane = p_info[1]
    var n_plane = _vec_norm(p_info[2])
    var nurbs_surf = solid.faces[nurbs_idx].nurbs_surf.copy()
    var nurbs_sign: Float64 = 1.0 if solid.faces[nurbs_idx].same_sense else -1.0

    var e_sh = solid.edges[shared_eid].copy()
    var v_start = e_sh.v0
    var v_end = e_sh.v1
    var p_start = solid.vertices[v_start]
    var p_end = solid.vertices[v_end]
    var chord = p_end - p_start
    var chord_proj = chord - n_plane * chord.dot(n_plane)
    var edge_span = chord_proj.length()
    if edge_span <= 1.0e-6:
        return _make_failed_fillet_report(solid, "Degenerate Plane-NURBS edge span")
    var e_dir = chord_proj * (1.0 / edge_span)

    var ep0 = _find_incident_edge_in_face(solid, plane_idx, v_start, shared_eid)
    var ep1 = _find_incident_edge_in_face(solid, plane_idx, v_end, shared_eid)
    var en0 = _find_incident_edge_in_face(solid, nurbs_idx, v_start, shared_eid)
    var en1 = _find_incident_edge_in_face(solid, nurbs_idx, v_end, shared_eid)
    if ep0 < 0 or ep1 < 0 or en0 < 0 or en1 < 0:
        return _make_failed_fillet_report(
            solid, "Could not locate incident boundary edges at Plane-NURBS endpoints"
        )

    var cap0_fi = _find_other_face_sharing_two_edges(solid, plane_idx, nurbs_idx, ep0, en0)
    var cap1_fi = _find_other_face_sharing_two_edges(solid, plane_idx, nurbs_idx, ep1, en1)
    if cap0_fi < 0 or cap1_fi < 0:
        return _make_failed_fillet_report(
            solid, "Could not locate end-cap faces for Plane-NURBS multi-station fillet"
        )
    var pc0 = _is_planar_face(solid.faces[cap0_fi])
    var pc1 = _is_planar_face(solid.faces[cap1_fi])
    if not pc0[0] or not pc1[0]:
        return _make_failed_fillet_report(
            solid, "End-cap faces must be planar for Plane-NURBS multi-station fillet"
        )
    var p_cap0 = p_start
    var n_cap0 = _vec_norm(pc0[2])
    var p_cap1 = p_end
    var n_cap1 = _vec_norm(pc1[2])

    var dom_sh = e_sh.curve_3d.domain()
    var p_mid = e_sh.curve_3d.eval_point(0.5 * (dom_sh.u + dom_sh.v))
    var uv_mid = _project_point_on_nurbs3d_local(nurbs_surf, p_mid)
    var ev_mid_n = _eval_nurbs3d_ext_d2(nurbs_surf, nurbs_sign, uv_mid.u, uv_mid.v)
    var cent_p = _face_centroid_3d(solid.faces[plane_idx])
    var dp_raw = (cent_p - p_mid) - e_dir * (cent_p - p_mid).dot(e_dir)
    var in_plane = _vec_norm(dp_raw - n_plane * dp_raw.dot(n_plane))
    var sigma: Float64 = -1.0 if in_plane.dot(ev_mid_n.normal) < 0.0 else 1.0

    var plane_h0 = vec3d_dist(solid.vertices[_edge_other_vertex(solid, ep0, v_start)], p_start)
    var plane_h1 = vec3d_dist(solid.vertices[_edge_other_vertex(solid, ep1, v_end)], p_end)
    var nurbs_w0 = vec3d_dist(solid.vertices[_edge_other_vertex(solid, en0, v_start)], p_start)
    var nurbs_w1 = vec3d_dist(solid.vertices[_edge_other_vertex(solid, en1, v_end)], p_end)
    var min_dim = min(min(plane_h0, plane_h1), min(nurbs_w0, nurbs_w1))
    if r_max >= 0.45 * min_dim or r_max >= 0.45 * edge_span:
        return _make_failed_fillet_report(
            solid, "Maximum multi-station fillet radius exceeds adjacent Plane-NURBS face span"
        )

    # March exact 2x2 nonlinear rolling-ball contact at each spine station with varying r(s)
    var s_pad = max(0.25, min(0.45, 2.2 * r_max / max(1.0e-6, edge_span)))
    var n_ext = max(65, len(stations) * 16 + 17)
    var s_vals = List[Float64](capacity=n_ext)
    var r_vals = List[Float64](length=n_ext, fill=0.0)
    var dr_vals = List[Float64](length=n_ext, fill=0.0)
    var u_sols = List[Float64](length=n_ext, fill=0.0)
    var v_sols = List[Float64](length=n_ext, fill=0.0)
    var evals = List[SurfaceEvalD2]()
    for _ in range(n_ext):
        evals.append(ev_mid_n)
    var residuals = List[Float64](length=n_ext, fill=0.0)
    for k in range(n_ext):
        var frac = Float64(k) / Float64(n_ext - 1)
        var sk = -s_pad + (1.0 + 2.0 * s_pad) * frac
        s_vals.append(sk)
        var re = _eval_multistation_radius_ext(stations, sk)
        r_vals[k] = re[0]
        dr_vals[k] = re[1]

    var k_mid = n_ext // 2
    var seed_p = p_mid + (n_plane * (-sigma * r_vals[k_mid]))
    var uv_seed = _project_point_on_nurbs3d_local(nurbs_surf, seed_p)
    var sol_mid = _solve_plane_nurbs_station(
        nurbs_surf,
        nurbs_sign,
        p0_plane,
        n_plane,
        p_start + e_dir * (edge_span * s_vals[k_mid]),
        e_dir,
        r_vals[k_mid],
        sigma,
        uv_seed.u,
        uv_seed.v,
    )
    if not sol_mid[0]:
        return _make_failed_fillet_report(
            solid, "Plane-NURBS variable rolling-ball Newton solver failed at midpoint"
        )
    u_sols[k_mid] = sol_mid[1]
    v_sols[k_mid] = sol_mid[2]
    residuals[k_mid] = sol_mid[3]
    evals[k_mid] = sol_mid[4]

    for k in range(k_mid + 1, n_ext):
        var p_sl = p_start + e_dir * (edge_span * s_vals[k])
        var u_guess = u_sols[k - 1]
        var v_guess = v_sols[k - 1]
        if k >= k_mid + 2:
            u_guess = 2.0 * u_sols[k - 1] - u_sols[k - 2]
            v_guess = 2.0 * v_sols[k - 1] - v_sols[k - 2]
        var sol = _solve_plane_nurbs_station(
            nurbs_surf,
            nurbs_sign,
            p0_plane,
            n_plane,
            p_sl,
            e_dir,
            r_vals[k],
            sigma,
            u_guess,
            v_guess,
        )
        if not sol[0]:
            return _make_failed_fillet_report(
                solid, "Plane-NURBS variable rolling-ball Newton solver failed during forward march"
            )
        u_sols[k] = sol[1]
        v_sols[k] = sol[2]
        residuals[k] = sol[3]
        evals[k] = sol[4]

    var kb = k_mid - 1
    while kb >= 0:
        var p_sl = p_start + e_dir * (edge_span * s_vals[kb])
        var u_guess = u_sols[kb + 1]
        var v_guess = v_sols[kb + 1]
        if kb + 2 < n_ext:
            u_guess = 2.0 * u_sols[kb + 1] - u_sols[kb + 2]
            v_guess = 2.0 * v_sols[kb + 1] - v_sols[kb + 2]
        var sol = _solve_plane_nurbs_station(
            nurbs_surf,
            nurbs_sign,
            p0_plane,
            n_plane,
            p_sl,
            e_dir,
            r_vals[kb],
            sigma,
            u_guess,
            v_guess,
        )
        if not sol[0]:
            return _make_failed_fillet_report(
                solid, "Plane-NURBS variable rolling-ball Newton solver failed during backward march"
            )
        u_sols[kb] = sol[1]
        v_sols[kb] = sol[2]
        residuals[kb] = sol[3]
        evals[kb] = sol[4]
        kb -= 1

    var rb_ext = RollingBallResult()
    rb_ext.sigma1 = sigma
    rb_ext.sigma2 = sigma
    var plane_fs = FilletSurface.plane(p0_plane, n_plane)

    for k in range(n_ext):
        var t = Float64(k) / Float64(n_ext - 1)
        var rk = r_vals[k]
        var sr = sigma * rk
        var e2 = evals[k]
        var center = e2.pos + e2.normal * sr
        var q1 = center - n_plane * sr
        var uv1 = plane_fs.project_point(q1)
        var u1_v = _vec_norm(q1 - center)
        var u2_v = _vec_norm(e2.pos - center)
        var m_hat = _vec_norm(u1_v + u2_v)
        var tang1 = _vec_norm(m_hat - u1_v * m_hat.dot(u1_v))
        var tang2 = _vec_norm(m_hat - u2_v * m_hat.dot(u2_v))
        tang1 = _vec_norm(tang1 - n_plane * tang1.dot(n_plane))
        tang2 = _vec_norm(tang2 - e2.normal * tang2.dot(e2.normal))
        var kappa_n2 = e2.normal_curvature(tang2)
        rb_ext.max_contact_residual = max(rb_ext.max_contact_residual, residuals[k])
        rb_ext.stations.append(
            RollingBallStation(
                t,
                rk,
                dr_vals[k],
                uv1[0],
                uv1[1],
                u_sols[k],
                v_sols[k],
                center,
                e_dir,
                q1,
                e2.pos,
                e_dir,
                e_dir,
                n_plane,
                e2.normal,
                0.0,
                kappa_n2,
                center,
                rk,
                tang1,
                tang2,
                residuals[k],
                0.0,
                0.0,
                0.0,
                False,
            )
        )

    var fil_ext_n = build_fillet_g2_nurbs(rb_ext, 0.28, 0.22)

    # Trim extended G2 NURBS surface exactly between planar end-caps cap0 and cap1
    var nu_trim = 37
    var nv_trim = 33
    var tau_params = List[Float64](capacity=nu_trim)
    var w_params = List[Float64](capacity=nv_trim)
    for i in range(nu_trim):
        if i == 0:
            tau_params.append(0.0)
        elif i == nu_trim - 1:
            tau_params.append(1.0)
        else:
            tau_params.append(0.5 * (1.0 - cos(GEOM_PI * Float64(i) / Float64(nu_trim - 1))))
    for j in range(nv_trim):
        if j == 0:
            w_params.append(0.0)
        elif j == nv_trim - 1:
            w_params.append(1.0)
        else:
            w_params.append(0.5 * (1.0 - cos(GEOM_PI * Float64(j) / Float64(nv_trim - 1))))

    var u_s0_guess = s_pad / (1.0 + 2.0 * s_pad)
    var u_s1_guess = (1.0 + s_pad) / (1.0 + 2.0 * s_pad)
    var u0_by_w = List[Float64](capacity=nv_trim)
    var u1_by_w = List[Float64](capacity=nv_trim)
    for j in range(nv_trim):
        var wj = w_params[j]
        var u0_j = _solve_plane_iso_u_on_nurbs(fil_ext_n, wj, p_cap0, n_cap0, u_s0_guess)
        var u1_j = _solve_plane_iso_u_on_nurbs(fil_ext_n, wj, p_cap1, n_cap1, u_s1_guess)
        u_s0_guess = u0_j
        u_s1_guess = u1_j
        u0_by_w.append(u0_j)
        u1_by_w.append(u1_j)

    var grid_pts = List[Vec3d](capacity=nu_trim * nv_trim)
    for i in range(nu_trim):
        var tau = tau_params[i]
        for j in range(nv_trim):
            var u_ij = u0_by_w[j] + (u1_by_w[j] - u0_by_w[j]) * tau
            var ev_ij = nurbs_eval_d2(fil_ext_n, u_ij, w_params[j])
            grid_pts.append(ev_ij.pos)

    var fil_3d = _interpolate_nurbs_grid_deg5(tau_params, w_params, grid_pts)
    rep.fillet_patch = fil_3d.copy()

    var du_n = nurbs_surf.domain_u()
    var dv_n = nurbs_surf.domain_v()
    for chk_i in range(5):
        var tu = Float64(chk_i) / 4.0
        var qn_uv = _project_point_on_nurbs3d_local(nurbs_surf, fil_3d.eval_point(tu, 1.0))
        if (
            qn_uv.u < du_n.u - 1.0e-3
            or qn_uv.u > du_n.v + 1.0e-3
            or qn_uv.v < dv_n.u - 1.0e-3
            or qn_uv.v > dv_n.v + 1.0e-3
        ):
            return _make_failed_fillet_report(
                solid, "Plane-NURBS variable contact rail exits NURBS surface domain"
            )

    var cont = _measure_plane_nurbs_continuity(
        fil_3d, p0_plane, n_plane, nurbs_surf, nurbs_sign, 0.5 * (r_min + r_max), 49
    )
    rep.max_g0 = cont.max_g0_gap
    rep.max_g1_deg = cont.max_g1_angle_deg
    rep.max_g2_pct = cont.max_g2_rel_pct

    if use_gpu:
        var gpu_audit = _eval_fillet_patch_on_gpu(fil_3d, 9)
        rep.used_gpu = gpu_audit[0]
        rep.gpu_max_diff = gpu_audit[1]

    var out_solid = solid.copy()
    var c_plane = _extract_iso_v_curve(fil_3d, 0)
    var c_nurbs = _extract_iso_v_curve(fil_3d, fil_3d.num_v - 1)
    var c_end0 = _extract_iso_u_curve(fil_3d, 0)
    var c_end1 = _extract_iso_u_curve(fil_3d, fil_3d.num_u - 1)

    var vp0 = out_solid.add_vertex(fil_3d.eval_point(0.0, 0.0), 1.0e-6)
    var vp1 = out_solid.add_vertex(fil_3d.eval_point(1.0, 0.0), 1.0e-6)
    var vn0 = out_solid.add_vertex(fil_3d.eval_point(0.0, 1.0), 1.0e-6)
    var vn1 = out_solid.add_vertex(fil_3d.eval_point(1.0, 1.0), 1.0e-6)

    var e_plane = out_solid.add_edge(vp0, vp1, c_plane)
    var e_nurbs = out_solid.add_edge(vn0, vn1, c_nurbs)
    var e_end0 = out_solid.add_edge(vp0, vn0, c_end0)
    var e_end1 = out_solid.add_edge(vp1, vn1, c_end1)

    var ep0_new = _shorten_edge_at_vertex(out_solid, ep0, v_start, vp0)
    var ep1_new = _shorten_edge_at_vertex(out_solid, ep1, v_end, vp1)
    var en0_new = _shorten_edge_at_vertex(out_solid, en0, v_start, vn0)
    var en1_new = _shorten_edge_at_vertex(out_solid, en1, v_end, vn1)

    _replace_edge_and_neighbors_in_face(
        out_solid, plane_idx, shared_eid, e_plane, vp0, vp1, ep0, ep0_new, ep1, ep1_new
    )
    _replace_edge_and_neighbors_in_face(
        out_solid, nurbs_idx, shared_eid, e_nurbs, vn0, vn1, en0, en0_new, en1, en1_new
    )
    _insert_fillet_arc_in_end_cap(
        out_solid, cap0_fi, v_start, ep0, ep0_new, vp0, en0, en0_new, vn0, e_end0
    )
    _insert_fillet_arc_in_end_cap(
        out_solid, cap1_fi, v_end, ep1, ep1_new, vp1, en1, en1_new, vn1, e_end1
    )

    var ev_f_mid = fil_3d.eval_d2(0.5, 0.0)
    var fil_sense = ev_f_mid.normal.dot(n_plane) >= 0.0
    var f_fil = _make_nurbs_quad_face(
        fil_3d, fil_sense, e_plane, e_end1, e_nurbs, e_end0, c_plane, c_end1, c_nurbs, c_end0
    )
    out_solid.faces.append(f_fil^)
    out_solid.face_tags.append(Int32(len(out_solid.faces) - 1))
    out_solid.face_origins.append("fillet_g2:multistation_plane_nurbs")
    out_solid.ensure_face_metadata("fillet_ms")
    out_solid.recompute_aabbs()

    var mesh = tessellate_trimmed_brep_watertight(out_solid, 0.01)
    rep.solid = out_solid^
    rep.open_edges = mesh.open_edges
    rep.non_manifold = mesh.non_manifold_edges
    rep.volume = mesh.volume
    return rep^


def _march_plane_cyl_multistation_stations(
    plane_fs: FilletSurface,
    cyl_fs: FilletSurface,
    edge_center: Vec3d,
    cyl_x: Vec3d,
    cyl_y: Vec3d,
    cyl_z: Vec3d,
    cyl_r: Float64,
    stations: List[RadiusStation],
    sigma_p: Float64,
    sigma_c: Float64,
    theta0: Float64,
    theta1: Float64,
    n_stations: Int,
) -> RollingBallResult:
    """March periodic variable-radius rolling-ball stations around a 360-deg Plane-Cylinder rim."""
    var res = RollingBallResult()
    res.sigma1 = sigma_p
    res.sigma2 = sigma_c
    var n_st = max(17, n_stations)
    var dth = theta1 - theta0
    var pn = plane_fs.axis * plane_fs.normal_sign
    var radial_sign = cyl_fs.normal_sign

    for k in range(n_st):
        var t = Float64(k) / Float64(n_st - 1)
        var th = theta0 + dth * t
        var s_glob = _clamp64(th / GEOM_TAU, 0.0, 1.0)
        var r_eval = _eval_multistation_radius(stations, s_glob, True)
        var rf = r_eval[0]
        var dr_dt = r_eval[1] * (dth / GEOM_TAU)

        var c = cos(th)
        var s = sin(th)
        var er = cyl_x * c + cyl_y * s
        var et = cyl_x * (-s) + cyl_y * c

        var r_ball = cyl_r + sigma_c * radial_sign * rf
        var z_ball_off = sigma_p * rf

        var center = edge_center + er * r_ball + pn * z_ball_off
        var q1 = edge_center + er * r_ball
        var q2 = edge_center + er * cyl_r + pn * z_ball_off

        var uv1 = plane_fs.project_point(q1)
        var uv2 = cyl_fs.project_point(q2)
        var e1 = plane_fs.eval_d2(uv1[0], uv1[1])
        var e2 = cyl_fs.eval_d2(uv2[0], uv2[1])

        var o1 = e1.pos + e1.normal * (sigma_p * rf)
        var o2 = e2.pos + e2.normal * (sigma_c * rf)
        var f_res = (o1 - o2).length()

        var dr_ball_dt = sigma_c * radial_sign * dr_dt
        var dz_dt = sigma_p * dr_dt
        var q1_dt = et * (r_ball * dth) + er * dr_ball_dt
        var q2_dt = et * (cyl_r * dth) + pn * dz_dt
        var center_dt = q1_dt + pn * dz_dt

        var u1_v = _vec_norm(q1 - center)
        var u2_v = _vec_norm(q2 - center)
        var m_hat = _vec_norm(u1_v + u2_v)
        var tang1 = _vec_norm(m_hat - u1_v * m_hat.dot(u1_v))
        var tang2 = _vec_norm(m_hat - u2_v * m_hat.dot(u2_v))
        tang1 = _vec_norm(tang1 - e1.normal * tang1.dot(e1.normal))
        tang2 = _vec_norm(tang2 - e2.normal * tang2.dot(e2.normal))

        var kappa_n1 = e1.normal_curvature(tang1)
        var kappa_n2 = e2.normal_curvature(tang2)
        var spine_k = 1.0 / max(1.0e-12, cyl_r)
        var self_r = rf * spine_k

        res.max_contact_residual = max(res.max_contact_residual, f_res)
        res.max_self_intersection_ratio = max(res.max_self_intersection_ratio, self_r)
        res.stations.append(
            RollingBallStation(
                t,
                rf,
                dr_dt,
                uv1[0],
                uv1[1],
                uv2[0],
                uv2[1],
                center,
                center_dt,
                e1.pos,
                e2.pos,
                q1_dt,
                q2_dt,
                e1.normal,
                e2.normal,
                kappa_n1,
                kappa_n2,
                center,
                rf,
                tang1,
                tang2,
                f_res,
                0.0,
                spine_k,
                self_r,
                False,
            )
        )
    return res^


def _fillet_plane_cylinder_multistation_trimmed(
    solid: TrimmedBRepSolid,
    plane_idx: Int,
    cyl_idx: Int,
    stations: List[RadiusStation],
    r_max: Float64,
    use_gpu: Bool,
) raises -> FilletSolidResult:
    """Periodic variable-radius G2 rolling-ball fillet around a 360-degree Plane-Cylinder rim."""
    if abs(stations[0].radius - stations[len(stations) - 1].radius) > 1.0e-6:
        return _make_failed_fillet_report(
            solid, "Plane-Cylinder periodic rim fillet requires r(0) == r(1)"
        )

    var rep = TrimmedFilletReport()
    var out_solid = solid.copy()
    var p_face = out_solid.faces[plane_idx].copy()
    var c_face = out_solid.faces[cyl_idx].copy()
    var p_surf = p_face.analytic_surf
    var c_surf = c_face.analytic_surf

    var pn = p_face.eval_d2(0.0, 0.0).normal
    var c_fr = c_surf.frame
    var cyl_r = c_surf.radius
    var cyl_outward = c_face.same_sense

    if abs(pn.dot(c_fr.z_dir)) < 0.999:
        return _make_failed_fillet_report(
            solid, "Plane-Cylinder fillet requires plane perpendicular to cylinder axis"
        )

    var cyl_face_indices = List[Int]()
    var v_min_all = 1.0e300
    var v_max_all = -1.0e300
    for fi in range(len(out_solid.faces)):
        if out_solid.faces[fi].use_nurbs:
            continue
        if _same_cylinder_surface(out_solid.faces[fi].analytic_surf, c_surf) and (
            out_solid.faces[fi].same_sense == c_face.same_sense
        ):
            cyl_face_indices.append(fi)
            var uvb = _face_uv_bounds_local(out_solid.faces[fi])
            v_min_all = min(v_min_all, uvb[0].v)
            v_max_all = max(v_max_all, uvb[1].v)

    var cyl_height = v_max_all - v_min_all
    if cyl_height <= 1.0e-6:
        return _make_failed_fillet_report(solid, "Degenerate cylinder height for fillet")
    if r_max >= cyl_r - 1.0e-5:
        return _make_failed_fillet_report(
            solid, "Maximum variable fillet radius must be strictly smaller than cylinder radius"
        )
    if r_max >= cyl_height - 1.0e-5:
        return _make_failed_fillet_report(
            solid, "Maximum variable fillet radius must be strictly smaller than cylinder height"
        )

    var v_plane = (p_surf.frame.origin - c_fr.origin).dot(c_fr.z_dir)
    if min(abs(v_plane - v_min_all), abs(v_plane - v_max_all)) > 1.0e-3:
        return _make_failed_fillet_report(
            solid, "Plane face does not meet cylinder end boundary"
        )

    var edge_center = c_fr.origin + c_fr.z_dir * v_plane
    var v_mid = 0.5 * (v_min_all + v_max_all)
    var cyl_on_neg_pn = ((c_fr.origin + c_fr.z_dir * v_mid - edge_center).dot(pn)) < 0.0
    var trim_at_hi = abs(v_plane - v_max_all) <= abs(v_plane - v_min_all)

    var matched_hole = -1
    for hi in range(len(p_face.inner_loops)):
        var poly = p_face.inner_loops[hi].sample_polygon(16)
        if len(poly) == 0:
            continue
        var max_r_err = 0.0
        for k in range(len(poly)):
            var pt = p_face.eval_point(poly[k].u, poly[k].v)
            var d = pt - edge_center
            var rad = (d - c_fr.z_dir * d.dot(c_fr.z_dir)).length()
            max_r_err = max(max_r_err, abs(rad - cyl_r))
        if max_r_err < 1.0e-3:
            matched_hole = hi
            break

    var outer_matches_cyl = False
    if matched_hole < 0:
        var opoly = p_face.outer_loop.sample_polygon(24)
        if len(opoly) >= 6:
            var max_outer_r_err = 0.0
            for k in range(len(opoly)):
                var pt = p_face.eval_point(opoly[k].u, opoly[k].v)
                var d = pt - edge_center
                var rad = (d - c_fr.z_dir * d.dot(c_fr.z_dir)).length()
                max_outer_r_err = max(max_outer_r_err, abs(rad - cyl_r))
            if max_outer_r_err < 1.0e-3:
                outer_matches_cyl = True
        if not outer_matches_cyl:
            return _make_failed_fillet_report(
                solid,
                "Plane face has no matching circular bore hole or circular end cap for cylinder",
            )

    var sigma_p: Float64 = -1.0 if cyl_on_neg_pn else 1.0
    var sigma_c: Float64 = -1.0 if cyl_on_neg_pn else 1.0

    var plane_fs = FilletSurface.plane(edge_center, pn)
    var cyl_fs = FilletSurface.cylinder(c_fr.origin, c_fr.z_dir, cyl_r, cyl_outward)

    var n_half = 49
    var rb0 = _march_plane_cyl_multistation_stations(
        plane_fs, cyl_fs, edge_center, c_fr.x_dir, c_fr.y_dir, c_fr.z_dir,
        cyl_r, stations, sigma_p, sigma_c, 0.0, GEOM_PI, n_half,
    )
    var rb1 = _march_plane_cyl_multistation_stations(
        plane_fs, cyl_fs, edge_center, c_fr.x_dir, c_fr.y_dir, c_fr.z_dir,
        cyl_r, stations, sigma_p, sigma_c, GEOM_PI, GEOM_TAU, n_half,
    )
    var rb_full = _march_plane_cyl_multistation_stations(
        plane_fs, cyl_fs, edge_center, c_fr.x_dir, c_fr.y_dir, c_fr.z_dir,
        cyl_r, stations, sigma_p, sigma_c, 0.0, GEOM_TAU, n_half * 2 - 1,
    )

    var fil0_n = build_fillet_g2_nurbs(rb0)
    var fil1_n = build_fillet_g2_nurbs(rb1)
    var fil_full_n = build_fillet_g2_nurbs(rb_full)

    var cont0 = measure_continuity_g0_g1_g2(fil0_n, plane_fs, cyl_fs, rb0, 49)
    var cont1 = measure_continuity_g0_g1_g2(fil1_n, plane_fs, cyl_fs, rb1, 49)
    rep.max_g0 = max(cont0.max_g0_gap, cont1.max_g0_gap)
    rep.max_g1_deg = max(cont0.max_g1_angle_deg, cont1.max_g1_angle_deg)
    rep.max_g2_pct = max(cont0.max_g2_rel_pct, cont1.max_g2_rel_pct)

    var fil0 = _nurbs_to_nurbs3d(fil0_n)
    var fil1 = _nurbs_to_nurbs3d(fil1_n)
    var fil_full = _nurbs_to_nurbs3d(fil_full_n)
    rep.fillet_patch = fil_full.copy()

    if use_gpu:
        var gpu_audit = _eval_fillet_patch_on_gpu(fil_full, 9)
        rep.used_gpu = gpu_audit[0]
        rep.gpu_max_diff = gpu_audit[1]

    var ev_fil_mid = fil0.eval_d2(0.5, 0.0)
    var fil_sense = ev_fil_mid.normal.dot(pn) >= 0.0

    var c_p0 = _extract_iso_v_curve(fil0, 0)
    var c_p1 = _extract_iso_v_curve(fil1, 0)
    var c_c0 = _extract_iso_v_curve(fil0, fil0.num_v - 1)
    var c_c1 = _extract_iso_v_curve(fil1, fil1.num_v - 1)
    var c_s0 = _extract_iso_u_curve(fil0, 0)
    var c_s1 = _extract_iso_u_curve(fil0, fil0.num_u - 1)

    var vp0 = out_solid.add_vertex(fil0.eval_point(0.0, 0.0), 1.0e-6)
    var vp1 = out_solid.add_vertex(fil0.eval_point(1.0, 0.0), 1.0e-6)
    var vc0 = out_solid.add_vertex(fil0.eval_point(0.0, 1.0), 1.0e-6)
    var vc1 = out_solid.add_vertex(fil0.eval_point(1.0, 1.0), 1.0e-6)

    var e_p0 = out_solid.add_edge(vp0, vp1, c_p0)
    var e_p1 = out_solid.add_edge(vp1, vp0, c_p1)
    var e_c0 = out_solid.add_edge(vc0, vc1, c_c0)
    var e_c1 = out_solid.add_edge(vc1, vc0, c_c1)
    var e_s0 = out_solid.add_edge(vp0, vc0, c_s0)
    var e_s1 = out_solid.add_edge(vp1, vc1, c_s1)

    var f_fil0 = _make_nurbs_quad_face(
        fil0, fil_sense, e_p0, e_s1, e_c0, e_s0, c_p0, c_s1, c_c0, c_s0
    )
    var f_fil1 = _make_nurbs_quad_face(
        fil1, fil_sense, e_p1, e_s0, e_c1, e_s1, c_p1, c_s0, c_c1, c_s1
    )

    var pc_p0 = _fit_uv_pcurve_on_analytic(p_surf, c_p0, -1.0e6, 1.0e6, 49)
    var pc_p1 = _fit_uv_pcurve_on_analytic(p_surf, c_p1, -1.0e6, 1.0e6, 49)

    var want_plane_ce_sense = (not p_face.same_sense) if fil_sense else p_face.same_sense
    var new_plane_loop = UVLoop(matched_hole < 0)
    if want_plane_ce_sense:
        new_plane_loop.add_coedge(CoEdge(e_p0, c_p0, pc_p0, True))
        new_plane_loop.add_coedge(CoEdge(e_p1, c_p1, pc_p1, True))
    else:
        new_plane_loop.add_coedge(CoEdge(e_p1, c_p1, pc_p1, False))
        new_plane_loop.add_coedge(CoEdge(e_p0, c_p0, pc_p0, False))

    if matched_hole >= 0:
        out_solid.faces[plane_idx].inner_loops[matched_hole] = new_plane_loop^
    elif outer_matches_cyl:
        out_solid.faces[plane_idx].set_outer_loop(new_plane_loop)

    # Per-seam axial coordinates on cylinder (differ when r(0) != r(0.5)!)
    var v_cyl_0 = (fil0.eval_point(0.0, 1.0) - c_fr.origin).dot(c_fr.z_dir)
    var v_cyl_1 = (fil0.eval_point(1.0, 1.0) - c_fr.origin).dot(c_fr.z_dir)
    var v_far = v_min_all if trim_at_hi else v_max_all

    var p_far0 = c_surf.eval_point(0.0, v_far)
    var p_far1 = c_surf.eval_point(GEOM_PI, v_far)
    var vf0 = out_solid.add_vertex(p_far0, 1.0e-4)
    var vf1 = out_solid.add_vertex(p_far1, 1.0e-4)

    var c_vs0 = NurbsCurve3D.make_line(out_solid.vertices[vf0], out_solid.vertices[vc0])
    var c_vs1 = NurbsCurve3D.make_line(out_solid.vertices[vf1], out_solid.vertices[vc1])
    var e_vs0 = out_solid.add_edge(vf0, vc0, c_vs0)
    var e_vs1 = out_solid.add_edge(vf1, vc1, c_vs1)

    for ci in range(len(cyl_face_indices)):
        var fi = cyl_face_indices[ci]
        var cf = out_solid.faces[fi].copy()
        var uvb = _face_uv_bounds_local(cf)
        var u_mid = 0.5 * (uvb[0].u + uvb[1].u)
        var is_half0 = u_mid < GEOM_PI
        var u_lo = 0.0 if is_half0 else GEOM_PI
        var u_hi = GEOM_PI if is_half0 else GEOM_TAU
        var v_rail_lo = v_cyl_0 if is_half0 else v_cyl_1
        var v_rail_hi = v_cyl_1 if is_half0 else v_cyl_0

        var far_coedges = List[CoEdge]()
        for k in range(len(cf.outer_loop.coedges)):
            var ce = cf.outer_loop.coedges[k].copy()
            var pm = ce.pcurve.eval(0.5 * (ce.t0 + ce.t1))
            if abs(pm.v - v_far) <= 1.0e-3:
                far_coedges.append(ce^)

        var e_rail = e_c0 if is_half0 else e_c1
        var c_rail = c_c0.copy() if is_half0 else c_c1.copy()
        var pc_rail = _fit_uv_pcurve_on_analytic(cf.analytic_surf, c_rail, u_lo, u_hi, 49)

        var e_left = e_vs0 if is_half0 else e_vs1
        var c_left = c_vs0.copy() if is_half0 else c_vs1.copy()
        var e_right = e_vs1 if is_half0 else e_vs0
        var c_right = c_vs1.copy() if is_half0 else c_vs0.copy()

        var new_cloop = UVLoop(True)
        if trim_at_hi:
            for k in range(len(far_coedges)):
                new_cloop.add_coedge(far_coedges[k])
            new_cloop.add_coedge(
                CoEdge(
                    e_right,
                    c_right,
                    PCurve2D(
                        NurbsCurve2D.make_line(UVVec2d(u_hi, v_far), UVVec2d(u_hi, v_rail_hi)),
                        0.0,
                        1.0,
                    ),
                    True,
                )
            )
            new_cloop.add_coedge(CoEdge(e_rail, c_rail, pc_rail, False))
            new_cloop.add_coedge(
                CoEdge(
                    e_left,
                    c_left,
                    PCurve2D(
                        NurbsCurve2D.make_line(UVVec2d(u_lo, v_far), UVVec2d(u_lo, v_rail_lo)),
                        0.0,
                        1.0,
                    ),
                    False,
                )
            )
        else:
            new_cloop.add_coedge(CoEdge(e_rail, c_rail, pc_rail, True))
            new_cloop.add_coedge(
                CoEdge(
                    e_right,
                    c_right,
                    PCurve2D(
                        NurbsCurve2D.make_line(UVVec2d(u_hi, v_far), UVVec2d(u_hi, v_rail_hi)),
                        0.0,
                        1.0,
                    ),
                    False,
                )
            )
            for k in range(len(far_coedges)):
                new_cloop.add_coedge(far_coedges[k])
            new_cloop.add_coedge(
                CoEdge(
                    e_left,
                    c_left,
                    PCurve2D(
                        NurbsCurve2D.make_line(UVVec2d(u_lo, v_far), UVVec2d(u_lo, v_rail_lo)),
                        0.0,
                        1.0,
                    ),
                    True,
                )
            )

        out_solid.faces[fi].set_outer_loop(new_cloop)

    out_solid.faces.append(f_fil0^)
    out_solid.faces.append(f_fil1^)
    out_solid.face_tags.append(Int32(len(out_solid.faces) - 2))
    out_solid.face_origins.append("fillet_g2:multistation_plane_cyl0")
    out_solid.face_tags.append(Int32(len(out_solid.faces) - 1))
    out_solid.face_origins.append("fillet_g2:multistation_plane_cyl1")
    out_solid.ensure_face_metadata("fillet_ms")
    out_solid.recompute_aabbs()

    var mesh = tessellate_trimmed_brep_watertight(out_solid, 0.01)
    rep.solid = out_solid^
    rep.open_edges = mesh.open_edges
    rep.non_manifold = mesh.non_manifold_edges
    rep.volume = mesh.volume
    return rep^


def fillet_trimmed_edge_multistation_v6(
    solid: TrimmedBRepSolid,
    face_a: Int,
    face_b: Int,
    stations: List[RadiusStation],
    use_gpu: Bool = True,
) raises -> FilletSolidResult:
    """Apply a C1 Fritsch-Carlson multi-station variable-radius G2 fillet to Plane-Plane, Plane-NURBS, or Plane-Cylinder edges.

    Guarantees exact station interpolation `r(s_k) = r_k`, zero negative overshoot, GPU patch
    evaluation audit via `eval_nurbs_grid_gpu` when `use_gpu=True`, and watertight B-Rep stitching.
    """
    var nf = len(solid.faces)
    if face_a < 0 or face_a >= nf or face_b < 0 or face_b >= nf:
        return _make_failed_fillet_report(
            solid, "Invalid face index for fillet_trimmed_edge_multistation_v6"
        )
    if face_a == face_b:
        return _make_failed_fillet_report(solid, "face_a and face_b must be distinct")

    var st_chk = _validate_multistation_stations(stations)
    if not st_chk[0]:
        return _make_failed_fillet_report(solid, st_chk[1])
    var r_min = st_chk[2]
    var r_max = st_chk[3]

    if not _faces_are_adjacent_or_intersecting(solid, face_a, face_b):
        return _make_failed_fillet_report(
            solid, "Selected faces are disjoint (not adjacent or intersecting)"
        )

    var fa_is_plane = _is_planar_face(solid.faces[face_a])[0]
    var fb_is_plane = _is_planar_face(solid.faces[face_b])[0]
    var fa_is_nurbs = solid.faces[face_a].use_nurbs
    var fb_is_nurbs = solid.faces[face_b].use_nurbs
    var fa_is_cyl = (not fa_is_nurbs) and (solid.faces[face_a].analytic_surf.kind == SURFACE_CYLINDER)
    var fb_is_cyl = (not fb_is_nurbs) and (solid.faces[face_b].analytic_surf.kind == SURFACE_CYLINDER)

    if fa_is_plane and fb_is_plane:
        return _fillet_plane_plane_multistation_trimmed(
            solid, face_a, face_b, stations, r_max, use_gpu
        )
    if fa_is_plane and fb_is_nurbs:
        return _fillet_plane_nurbs_multistation_trimmed(
            solid, face_a, face_b, stations, r_min, r_max, use_gpu
        )
    if fa_is_nurbs and fb_is_plane:
        return _fillet_plane_nurbs_multistation_trimmed(
            solid, face_b, face_a, stations, r_min, r_max, use_gpu
        )
    if fa_is_plane and fb_is_cyl:
        return _fillet_plane_cylinder_multistation_trimmed(
            solid, face_a, face_b, stations, r_max, use_gpu
        )
    if fa_is_cyl and fb_is_plane:
        return _fillet_plane_cylinder_multistation_trimmed(
            solid, face_b, face_a, stations, r_max, use_gpu
        )

    return _make_failed_fillet_report(
        solid,
        "Unsupported surface pair for fillet_trimmed_edge_multistation_v6 (supports Plane-Plane, Plane-NURBS, Plane-Cylinder)",
    )
