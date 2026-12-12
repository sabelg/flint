"""Bollo (2018) Quintic Inertialization & Holden Exact SO(3) Springs (`flint.anim.inertialize`).

100% Pure Mojo 1.2 motion transition & secondary-motion primitives:
  - `InertializeScalar`, `InertializeVec3`, `InertializeQuat`: Bollo (2018) zero-overshoot
    quintic polynomial inertialization (`x(t1)=0, x'(t1)=0, x''(t1)=0`), eliminating
    cross-fade double pose evaluation and guaranteeing monotonic decay with zero overshoot.
  - `spring_damper_exact_f32`, `spring_damper_exact_vec3`, `spring_damper_exact_quat`:
    Holden exact closed-form critically damped springs on R, R^3, and SO(3) quaternions
    satisfying the exact timestep-independent semigroup property.
"""
from std.math import abs, max, min, sqrt

from flint.core.detmath import det_acos, det_cos, det_exp, det_sin
from flint.core.math import Quat, Vec3

comptime _LN2: Float32 = 0.69314718056


@always_inline
def _halflife_to_damping(halflife: Float32) -> Float32:
    return (Float32(4.0) * _LN2) / max(Float32(1e-5), halflife)


# ---------------------------------------------------------------------------
# 1. Holden Exact Closed-Form Critically Damped Springs (R, R^3, SO(3))
# ---------------------------------------------------------------------------

def spring_damper_exact_f32(
    x: Float32, v: Float32, x_goal: Float32, halflife: Float32, dt: Float32
) -> Tuple[Float32, Float32]:
    """Exact closed-form critically damped spring step on R (exact semigroup property)."""
    if dt <= Float32(0.0):
        return (x, v)
    if halflife <= Float32(1e-5):
        return (x_goal, Float32(0.0))
    var y = _halflife_to_damping(halflife) * Float32(0.5)
    var j0 = x - x_goal
    var j1 = v + j0 * y
    var eydt = det_exp(-y * dt)
    var x_new = eydt * (j0 + j1 * dt) + x_goal
    var v_new = eydt * (v - j1 * y * dt)
    return (x_new, v_new)


def spring_damper_exact_vec3(
    x: Vec3, v: Vec3, x_goal: Vec3, halflife: Float32, dt: Float32
) -> Tuple[Vec3, Vec3]:
    """Exact closed-form critically damped spring step on R^3."""
    var rx = spring_damper_exact_f32(x.x, v.x, x_goal.x, halflife, dt)
    var ry = spring_damper_exact_f32(x.y, v.y, x_goal.y, halflife, dt)
    var rz = spring_damper_exact_f32(x.z, v.z, x_goal.z, halflife, dt)
    return (Vec3(rx[0], ry[0], rz[0]), Vec3(rx[1], ry[1], rz[1]))


def quat_to_scaled_angle_axis(q_in: Quat) -> Vec3:
    """Logarithm map SO(3) -> so(3): returns `theta * axis` with `theta in [0, pi]`."""
    var q = q_in.normalized()
    if q.w < Float32(0.0):
        q = Quat(-q.x, -q.y, -q.z, -q.w)
    var sin_half = sqrt(q.x * q.x + q.y * q.y + q.z * q.z)
    if sin_half < Float32(1e-6):
        return Vec3(q.x * Float32(2.0), q.y * Float32(2.0), q.z * Float32(2.0))
    var half_ang = det_acos(max(Float32(-1.0), min(Float32(1.0), q.w)))
    var scale = (Float32(2.0) * half_ang) / sin_half
    return Vec3(q.x * scale, q.y * scale, q.z * scale)


def quat_from_scaled_angle_axis(v: Vec3) -> Quat:
    """Exponential map so(3) -> SO(3): converts `theta * axis` into unit `Quat`."""
    var half_ang = v.length() * Float32(0.5)
    if half_ang < Float32(1e-6):
        return Quat(v.x * Float32(0.5), v.y * Float32(0.5), v.z * Float32(0.5), Float32(1.0)).normalized()
    var s = det_sin(half_ang) / (Float32(2.0) * half_ang)
    return Quat(v.x * s, v.y * s, v.z * s, det_cos(half_ang)).normalized()


def spring_damper_exact_quat(
    q: Quat, ang_vel: Vec3, q_goal: Quat, halflife: Float32, dt: Float32
) -> Tuple[Quat, Vec3]:
    """Exact closed-form critically damped spring step on SO(3) quaternions."""
    if dt <= Float32(0.0):
        return (q.normalized(), ang_vel)
    if halflife <= Float32(1e-5):
        return (q_goal.normalized(), Vec3())
    var y = _halflife_to_damping(halflife) * Float32(0.5)
    var qn = q.normalized()
    var gn = q_goal.normalized()
    # Relative rotation offset in goal frame: q_rel = q * q_goal^-1
    var g_inv = Quat(-gn.x, -gn.y, -gn.z, gn.w)
    var q_rel = (qn * g_inv).normalized()
    var j0 = quat_to_scaled_angle_axis(q_rel)
    var j1 = ang_vel + j0 * y
    var eydt = det_exp(-y * dt)
    var new_rot_vec = (j0 + j1 * dt) * eydt
    var new_ang_vel = (ang_vel - j1 * (y * dt)) * eydt
    var q_new = (quat_from_scaled_angle_axis(new_rot_vec) * gn).normalized()
    return (q_new, new_ang_vel)


# ---------------------------------------------------------------------------
# 2. Bollo (2018) Zero-Overshoot Quintic Inertialization
# ---------------------------------------------------------------------------

struct InertializeScalar(Copyable, ImplicitlyCopyable, Movable):
    """Zero-overshoot quintic inertializer decaying initial offset `(x0, v0)` smoothly to 0."""
    var x0: Float32
    var v0: Float32
    var a0: Float32
    var A: Float32
    var B: Float32
    var C: Float32
    var t1: Float32
    var elapsed: Float32
    var sign: Float32

    def __init__(out self):
        self.x0 = Float32(0.0)
        self.v0 = Float32(0.0)
        self.a0 = Float32(0.0)
        self.A = Float32(0.0)
        self.B = Float32(0.0)
        self.C = Float32(0.0)
        self.t1 = Float32(0.0)
        self.elapsed = Float32(0.0)
        self.sign = Float32(1.0)

    def start(mut self, offset: Float32, vel: Float32, duration: Float32):
        """Initializes Bollo quintic decay coefficients guaranteeing zero overshoot."""
        self.elapsed = Float32(0.0)
        if abs(offset) < Float32(1e-7) or duration <= Float32(1e-5):
            self.x0 = Float32(0.0)
            self.t1 = Float32(0.0)
            return
        # Work in positive canonical sign so x0 > 0, then multiply by `sign` on eval
        self.sign = Float32(1.0) if offset >= Float32(0.0) else Float32(-1.0)
        var x0 = abs(offset)
        var v0 = vel * self.sign
        # Zero-overshoot velocity clamp (Bollo GDC 2018): if moving away from 0, clamp v0 to 0
        if v0 > Float32(0.0):
            v0 = Float32(0.0)
        var t1 = duration
        if v0 < Float32(-1e-6):
            t1 = min(t1, -Float32(5.0) * x0 / v0)
        t1 = max(Float32(1e-4), t1)
        var a0 = (-Float32(8.0) * v0 * t1 - Float32(20.0) * x0) / (t1 * t1)
        if a0 < Float32(0.0):
            a0 = Float32(0.0)
        var t1_2 = t1 * t1
        var t1_3 = t1_2 * t1
        var t1_4 = t1_3 * t1
        var t1_5 = t1_4 * t1
        self.x0 = x0
        self.v0 = v0
        self.a0 = a0
        self.t1 = t1
        self.A = -(a0 * t1_2 + Float32(6.0) * v0 * t1 + Float32(12.0) * x0) / (Float32(2.0) * t1_5)
        self.B = (Float32(3.0) * a0 * t1_2 + Float32(16.0) * v0 * t1 + Float32(30.0) * x0) / (Float32(2.0) * t1_4)
        self.C = -(Float32(3.0) * a0 * t1_2 + Float32(12.0) * v0 * t1 + Float32(20.0) * x0) / (Float32(2.0) * t1_3)

    def evaluate_at(self, t: Float32) -> Float32:
        if self.t1 <= Float32(0.0) or t >= self.t1:
            return Float32(0.0)
        var tc = max(Float32(0.0), t)
        var t2 = tc * tc
        var t3 = t2 * tc
        var t4 = t3 * tc
        var t5 = t4 * tc
        var val = (
            self.A * t5
            + self.B * t4
            + self.C * t3
            + Float32(0.5) * self.a0 * t2
            + self.v0 * tc
            + self.x0
        )
        return max(Float32(0.0), val) * self.sign

    def derivative_at(self, t: Float32) -> Float32:
        if self.t1 <= Float32(0.0) or t >= self.t1:
            return Float32(0.0)
        var tc = max(Float32(0.0), t)
        var t2 = tc * tc
        var t3 = t2 * tc
        var t4 = t3 * tc
        var dval = (
            Float32(5.0) * self.A * t4
            + Float32(4.0) * self.B * t3
            + Float32(3.0) * self.C * t2
            + self.a0 * tc
            + self.v0
        )
        return dval * self.sign

    def is_finished(self) -> Bool:
        return self.t1 <= Float32(0.0) or self.elapsed >= self.t1

    def step(mut self, dt: Float32) -> Float32:
        self.elapsed += max(Float32(0.0), dt)
        return self.evaluate_at(self.elapsed)


struct InertializeVec3(Copyable, ImplicitlyCopyable, Movable):
    """Zero-overshoot Bollo quintic inertializer for 3D vectors (projected along offset axis)."""
    var axis: Vec3
    var scalar: InertializeScalar

    def __init__(out self):
        self.axis = Vec3(1.0, 0.0, 0.0)
        self.scalar = InertializeScalar()

    def start(mut self, offset: Vec3, vel: Vec3, duration: Float32):
        var mag = offset.length()
        if mag < Float32(1e-6):
            self.axis = Vec3(1.0, 0.0, 0.0)
            self.scalar.start(Float32(0.0), Float32(0.0), duration)
            return
        self.axis = offset * (Float32(1.0) / mag)
        var v_proj = vel.dot(self.axis)
        self.scalar.start(mag, v_proj, duration)

    def evaluate_at(self, t: Float32) -> Vec3:
        return self.axis * self.scalar.evaluate_at(t)

    def derivative_at(self, t: Float32) -> Vec3:
        return self.axis * self.scalar.derivative_at(t)

    def is_finished(self) -> Bool:
        return self.scalar.is_finished()

    def step(mut self, dt: Float32) -> Vec3:
        return self.axis * self.scalar.step(dt)


struct InertializeQuat(Copyable, ImplicitlyCopyable, Movable):
    """Zero-overshoot Bollo quintic inertializer for SO(3) quaternion transitions."""
    var axis: Vec3
    var scalar: InertializeScalar

    def __init__(out self):
        self.axis = Vec3(0.0, 1.0, 0.0)
        self.scalar = InertializeScalar()

    def start(mut self, q_src: Quat, q_dst: Quat, ang_vel_src: Vec3, duration: Float32):
        var d = q_dst.normalized()
        var d_inv = Quat(-d.x, -d.y, -d.z, d.w)
        var q_off = (q_src.normalized() * d_inv).normalized()
        var aa = quat_to_scaled_angle_axis(q_off)
        var ang = aa.length()
        if ang < Float32(1e-6):
            self.axis = Vec3(0.0, 1.0, 0.0)
            self.scalar.start(Float32(0.0), Float32(0.0), duration)
            return
        self.axis = aa * (Float32(1.0) / ang)
        var v_ang = ang_vel_src.dot(self.axis)
        self.scalar.start(ang, v_ang, duration)

    def start_angle_axis(mut self, axis: Vec3, ang: Float32, ang_vel: Float32, duration: Float32):
        var a_len = axis.length()
        if ang < Float32(1e-6) or a_len < Float32(1e-6):
            self.axis = Vec3(0.0, 1.0, 0.0)
            self.scalar.start(Float32(0.0), Float32(0.0), duration)
            return
        self.axis = axis * (Float32(1.0) / a_len)
        self.scalar.start(ang, ang_vel, duration)

    def is_finished(self) -> Bool:
        return self.scalar.is_finished()

    def step_angle(mut self, dt: Float32) -> Float32:
        return self.scalar.step(dt)

    def apply(self, q_target: Quat, t: Float32) -> Quat:
        var ang = self.scalar.evaluate_at(t)
        if abs(ang) < Float32(1e-6):
            return q_target.normalized()
        return (quat_from_scaled_angle_axis(self.axis * ang) * q_target.normalized()).normalized()


@always_inline
def halflife_to_bollo_duration(halflife: Float32) -> Float32:
    """Converts a transition blend halflife (seconds) into a Bollo quintic finite duration."""
    if halflife <= Float32(1e-5):
        return Float32(0.0)
    return max(Float32(0.016), halflife * Float32(3.5))
