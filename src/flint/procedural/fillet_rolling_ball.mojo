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
from std.math import abs, acos, cos, isfinite, max, min, sin, sqrt

from flint.procedural.brep import NurbsSurface, Vec3d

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
