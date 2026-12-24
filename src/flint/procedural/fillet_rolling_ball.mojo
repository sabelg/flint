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

from flint.procedural.brep import (
    SURFACE_CYLINDER,
    SURFACE_PLANE,
    NurbsSurface,
    Vec3d,
)
from flint.procedural.brep_boolean_v6 import (
    TrimmedBRepSolid,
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
    var normal_sign: Float64
    var ctrl: Array[Vec3d, 16]

    def __init__(out self):
        self.kind = FILLET_SURF_PLANE
        self.origin = Vec3d(0.0, 0.0, 0.0)
        self.u_axis = Vec3d(1.0, 0.0, 0.0)
        self.v_axis = Vec3d(0.0, 0.0, 1.0)
        self.axis = Vec3d(0.0, -1.0, 0.0)
        self.radius = 0.0
        self.normal_sign = 1.0
        self.ctrl = Array[Vec3d, 16](fill=Vec3d(0.0, 0.0, 0.0))

    def __init__(out self, *, copy: Self):
        self.kind = copy.kind
        self.origin = copy.origin
        self.u_axis = copy.u_axis
        self.v_axis = copy.v_axis
        self.axis = copy.axis
        self.radius = copy.radius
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
    var is_periodic_u = (surf.kind == SURFACE_CYLINDER)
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


def fillet_trimmed_edge_v6(
    solid: TrimmedBRepSolid,
    face_idx_a: Int,
    face_idx_b: Int,
    radius: Float64,
    num_stations: Int = 49,
    gpu_grid_k: Int = 9,
) raises -> TrimmedFilletReport:
    """Apply a Class-A G2 rolling-ball fillet directly to a curved edge on `TrimmedBRepSolid`.

    Supports:
      - Plane-Cylinder curved edges (bore rims through flanges/boxes, cylinder cap rims, boss bases)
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
        if ka == SURFACE_PLANE and kb == SURFACE_CYLINDER:
            return _fillet_plane_cylinder_trimmed(
                solid, face_idx_a, face_idx_b, radius, num_stations, gpu_grid_k
            )
        if ka == SURFACE_CYLINDER and kb == SURFACE_PLANE:
            return _fillet_plane_cylinder_trimmed(
                solid, face_idx_b, face_idx_a, radius, num_stations, gpu_grid_k
            )
        if ka == SURFACE_CYLINDER and kb == SURFACE_CYLINDER:
            return _fillet_tpipe_cylinder_cylinder(
                solid, face_idx_a, face_idx_b, radius, num_stations, gpu_grid_k
            )

    return _make_failed_fillet_report(
        solid, "Unsupported surface pair for fillet_trimmed_edge_v6"
    )
