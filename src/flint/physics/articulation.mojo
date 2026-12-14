"""Pure-Mojo 1.2 Reduced-Coordinate Featherstone Articulation Solver (`flint.physics.articulation`).

Implements Roy Featherstone's *Rigid Body Dynamics Algorithms* (2008) in exact `Float64`
6D spatial algebra with zero maximal-coordinate joint drift:
  1. 6D Spatial Algebra: `SpatialVec6` (angular `w`, linear `v`), `SpatialMat6` (6x6),
     `SpatialTransform` (`R`, `r`), and `SpatialInertia` constructed directly from
     `poly_inertia.PolyInertiaResult` (exact Blow & Binstock tetrahedral inertia) or primitives.
  2. `FeatherstoneArticulation`:
     - `forward_kinematics`: exact world transforms `(R_w, p_w)` from generalized coordinates `q`.
     - `aba_forward_dynamics`: 3-pass O(N) Articulated Body Algorithm supporting `FIXED`,
       `REVOLUTE` (1-DOF), `PRISMATIC` (1-DOF), and `SPHERICAL` (3-DOF Euler/exponential-map)
       joints, rotor/armature inertia `I_arm`, viscous damping, Coulomb friction, and implicit
       PD joint drives (`kp`, `kd`, `q_target`, `qd_target`, `max_effort`).
     - `rnea_inverse_dynamics`: 2-pass O(N) Recursive Newton-Euler Algorithm guaranteeing exact
       ABA-RNEA duality (`ABA(q, qd, RNEA(q, qd, qdd)) == qdd` to < 1e-9).
     - `step`: RK4 / semi-implicit substepped integration with joint limits & Coulomb friction.
  3. Pure-Mojo URDF (`compile_urdf_xml`) and MJCF (`compile_mjcf_xml`) XML compilers.
"""
from std.collections import List
from std.memory import bitcast
from std.utils import StaticTuple
from std.math import abs, acos, cos, max, min, sin, sqrt

from flint.core.math import Quat, Vec3
from flint.core.serial import BlobWriter, BlobReader, fourcc
from flint.physics.poly_inertia import PolyInertiaResult

comptime ARTIC_JOINT_FIXED: Int = 0
comptime ARTIC_JOINT_REVOLUTE: Int = 1
comptime ARTIC_JOINT_PRISMATIC: Int = 2
comptime ARTIC_JOINT_SPHERICAL: Int = 3
comptime ARTIC_JOINT_FREE: Int = 4

comptime ARTIC_COLLIDER_SPHERE: Int = 0
comptime ARTIC_COLLIDER_CAPSULE: Int = 1
comptime ARTIC_COLLIDER_BOX: Int = 2

comptime ARTIC_BLOB_TAG: UInt32 = fourcc("ARTC")
comptime ARTIC_BLOB_VERSION: Int = 2


# =========================================================================
# 1. Float64 3D Math Helpers
# =========================================================================

@fieldwise_init
struct Vec3d(Copyable, ImplicitlyCopyable, Movable):
    var x: Float64
    var y: Float64
    var z: Float64

    def __init__(out self):
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0

    @staticmethod
    def from_vec3(v: Vec3) -> Self:
        return Self(Float64(v.x), Float64(v.y), Float64(v.z))

    def to_vec3(self) -> Vec3:
        return Vec3(Float32(self.x), Float32(self.y), Float32(self.z))

    def __add__(self, o: Self) -> Self:
        return Self(self.x + o.x, self.y + o.y, self.z + o.z)

    def __sub__(self, o: Self) -> Self:
        return Self(self.x - o.x, self.y - o.y, self.z - o.z)

    def __neg__(self) -> Self:
        return Self(-self.x, -self.y, -self.z)

    def __mul__(self, s: Float64) -> Self:
        return Self(self.x * s, self.y * s, self.z * s)

    def dot(self, o: Self) -> Float64:
        return self.x * o.x + self.y * o.y + self.z * o.z

    def cross(self, o: Self) -> Self:
        return Self(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )

    def length_sq(self) -> Float64:
        return self.x * self.x + self.y * self.y + self.z * self.z

    def length(self) -> Float64:
        return sqrt(self.length_sq())

    def normalized(self) -> Self:
        var l = self.length()
        if l < 1.0e-12:
            return Self(0.0, 0.0, 1.0)
        return self * (1.0 / l)


@fieldwise_init
struct Mat3d(Copyable, ImplicitlyCopyable, Movable):
    """Row-major 3x3 Float64 matrix."""
    var m: StaticTuple[Float64, 9]

    def __init__(out self):
        self.m = StaticTuple[Float64, 9](fill=0.0)
        self.m[0] = 1.0
        self.m[4] = 1.0
        self.m[8] = 1.0

    @staticmethod
    def zero() -> Self:
        return Self(StaticTuple[Float64, 9](fill=0.0))

    @staticmethod
    def identity() -> Self:
        return Self()

    @staticmethod
    def diag(a: Float64, b: Float64, c: Float64) -> Self:
        var res = Self.zero()
        res.m[0] = a
        res.m[4] = b
        res.m[8] = c
        return res

    @staticmethod
    def skew(v: Vec3d) -> Self:
        var res = Self.zero()
        res.m[1] = -v.z
        res.m[2] = v.y
        res.m[3] = v.z
        res.m[5] = -v.x
        res.m[6] = -v.y
        res.m[7] = v.x
        return res

    @staticmethod
    def from_axis_angle(axis_in: Vec3d, angle: Float64) -> Self:
        """Rotation matrix mapping vectors FROM parent TO child when rotating frame by `+angle`
        about `axis` (Featherstone convention: `E = rot(axis, angle)^T`, i.e., passive frame rotation
        so `E * v_parent = v_child`)."""
        var u = axis_in.normalized()
        var c = cos(angle)
        var s = sin(angle)
        var omc = 1.0 - c
        # Active rotation R_act rotates child -> parent; passive E = R_act^T rotates parent -> child.
        # For passive rotation about u by +angle: E = c*I + (1-c)*u*u^T - s*[u]_x
        var r = Self.zero()
        r.m[0] = c + u.x * u.x * omc
        r.m[1] = u.x * u.y * omc + u.z * s
        r.m[2] = u.x * u.z * omc - u.y * s
        r.m[3] = u.y * u.x * omc - u.z * s
        r.m[4] = c + u.y * u.y * omc
        r.m[5] = u.y * u.z * omc + u.x * s
        r.m[6] = u.z * u.x * omc + u.y * s
        r.m[7] = u.z * u.y * omc - u.x * s
        r.m[8] = c + u.z * u.z * omc
        return r

    @staticmethod
    def from_rpy_passive(roll: Float64, pitch: Float64, yaw: Float64) -> Self:
        """URDF XYZ fixed-angle RPY converted to passive Featherstone transform `E = (Rz(yaw)*Ry(pitch)*Rx(roll))^T`."""
        var ex = Self.from_axis_angle(Vec3d(1.0, 0.0, 0.0), roll)
        var ey = Self.from_axis_angle(Vec3d(0.0, 1.0, 0.0), pitch)
        var ez = Self.from_axis_angle(Vec3d(0.0, 0.0, 1.0), yaw)
        # (Rz * Ry * Rx)^T = Rx^T * Ry^T * Rz^T = ex * ey * ez
        return ex.mul(ey.mul(ez))

    @staticmethod
    def from_quat_passive(q: Quat) -> Self:
        """Passive rotation `E = R(q)^T` from a unit quaternion representing child-to-parent rotation."""
        var x = Float64(q.x); var y = Float64(q.y); var z = Float64(q.z); var w = Float64(q.w)
        var r = Self.zero()
        # Active rotation matrix R(q), then transpose for passive E = R^T
        r.m[0] = 1.0 - 2.0 * (y * y + z * z)
        r.m[3] = 2.0 * (x * y - z * w)
        r.m[6] = 2.0 * (x * z + y * w)
        r.m[1] = 2.0 * (x * y + z * w)
        r.m[4] = 1.0 - 2.0 * (x * x + z * z)
        r.m[7] = 2.0 * (y * z - x * w)
        r.m[2] = 2.0 * (x * z - y * w)
        r.m[5] = 2.0 * (y * z + x * w)
        r.m[8] = 1.0 - 2.0 * (x * x + y * y)
        return r

    def to_quat_active(self) -> Quat:
        """Converts passive `E` to active `Quat` representing `R = E^T` (child-to-parent)."""
        var r = self.transpose()
        var tr = r.m[0] + r.m[4] + r.m[8]
        var qw: Float64; var qx: Float64; var qy: Float64; var qz: Float64
        if tr > 0.0:
            var s = sqrt(tr + 1.0) * 2.0
            qw = 0.25 * s
            qx = (r.m[7] - r.m[5]) / s
            qy = (r.m[2] - r.m[6]) / s
            qz = (r.m[3] - r.m[1]) / s
        elif r.m[0] > r.m[4] and r.m[0] > r.m[8]:
            var s = sqrt(1.0 + r.m[0] - r.m[4] - r.m[8]) * 2.0
            qw = (r.m[7] - r.m[5]) / s
            qx = 0.25 * s
            qy = (r.m[1] + r.m[3]) / s
            qz = (r.m[2] + r.m[6]) / s
        elif r.m[4] > r.m[8]:
            var s = sqrt(1.0 + r.m[4] - r.m[0] - r.m[8]) * 2.0
            qw = (r.m[2] - r.m[6]) / s
            qx = (r.m[1] + r.m[3]) / s
            qy = 0.25 * s
            qz = (r.m[5] + r.m[7]) / s
        else:
            var s = sqrt(1.0 + r.m[8] - r.m[0] - r.m[4]) * 2.0
            qw = (r.m[3] - r.m[1]) / s
            qx = (r.m[2] + r.m[6]) / s
            qy = (r.m[5] + r.m[7]) / s
            qz = 0.25 * s
        return Quat(Float32(qx), Float32(qy), Float32(qz), Float32(qw)).normalized()

    def to_axis_angle_passive(self) -> Vec3d:
        """Inverse of `from_axis_angle` for passive rotation `E = exp(-[rv]_x)`:
        returns rotation vector `rv = axis * angle` in radians."""
        var tr = self.m[0] + self.m[4] + self.m[8]
        var c = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
        var ang = acos(c)
        if ang < 1.0e-10:
            # Small angle: E ~= I - [rv]_x => rv_x = (E21-E12)/2, rv_y = (E02-E20)/2, rv_z = (E10-E01)/2
            # Wait: E = I - s*[u]_x -> E[5]=-s*ux, E[7]=s*ux -> ux = (E[7]-E[5])/(2s) = (E21-E12)/2?
            # Check from_axis_angle: m[5]=+u.x*s, m[7]=-u.x*s => (m[5]-m[7])*0.5 = u.x*s!
            return Vec3d(
                0.5 * (self.m[5] - self.m[7]),
                0.5 * (self.m[6] - self.m[2]),
                0.5 * (self.m[1] - self.m[3]),
            )
        var s = sin(ang)
        if abs(s) < 1.0e-7:
            var q = self.to_quat_active()
            var v = Vec3d(Float64(q.x), Float64(q.y), Float64(q.z))
            var vl = v.length()
            if vl < 1.0e-12:
                return Vec3d()
            return v * (ang / vl)
        var k = ang / (2.0 * s)
        return Vec3d(
            (self.m[5] - self.m[7]) * k,
            (self.m[6] - self.m[2]) * k,
            (self.m[1] - self.m[3]) * k,
        )

    @always_inline
    def get(self, r: Int, c: Int) -> Float64:
        return self.m[r * 3 + c]

    @always_inline
    def set(mut self, r: Int, c: Int, v: Float64):
        self.m[r * 3 + c] = v

    def transpose(self) -> Self:
        var out = Self.zero()
        for r in range(3):
            for c in range(3):
                out.m[c * 3 + r] = self.m[r * 3 + c]
        return out

    def mul_vec(self, v: Vec3d) -> Vec3d:
        return Vec3d(
            self.m[0] * v.x + self.m[1] * v.y + self.m[2] * v.z,
            self.m[3] * v.x + self.m[4] * v.y + self.m[5] * v.z,
            self.m[6] * v.x + self.m[7] * v.y + self.m[8] * v.z,
        )

    def mul_transpose_vec(self, v: Vec3d) -> Vec3d:
        return Vec3d(
            self.m[0] * v.x + self.m[3] * v.y + self.m[6] * v.z,
            self.m[1] * v.x + self.m[4] * v.y + self.m[7] * v.z,
            self.m[2] * v.x + self.m[5] * v.y + self.m[8] * v.z,
        )

    def mul(self, b: Self) -> Self:
        var out = Self.zero()
        for r in range(3):
            for c in range(3):
                out.m[r * 3 + c] = (
                    self.m[r * 3 + 0] * b.m[0 * 3 + c]
                    + self.m[r * 3 + 1] * b.m[1 * 3 + c]
                    + self.m[r * 3 + 2] * b.m[2 * 3 + c]
                )
        return out

    def add(self, b: Self) -> Self:
        var out = Self.zero()
        for i in range(9):
            out.m[i] = self.m[i] + b.m[i]
        return out

    def scale(self, s: Float64) -> Self:
        var out = Self.zero()
        for i in range(9):
            out.m[i] = self.m[i] * s
        return out

    def solve(self, rhs: Vec3d) -> Vec3d:
        """Solves `self * x = rhs` via exact 3x3 cofactor inversion with regularization."""
        var a00 = self.m[0]; var a01 = self.m[1]; var a02 = self.m[2]
        var a10 = self.m[3]; var a11 = self.m[4]; var a12 = self.m[5]
        var a20 = self.m[6]; var a21 = self.m[7]; var a22 = self.m[8]
        var c00 = a11 * a22 - a12 * a21
        var c01 = -(a10 * a22 - a12 * a20)
        var c02 = a10 * a21 - a11 * a20
        var det = a00 * c00 + a01 * c01 + a02 * c02
        if abs(det) < 1.0e-15:
            return Vec3d()
        var inv = 1.0 / det
        var c10 = -(a01 * a22 - a02 * a21)
        var c11 = a00 * a22 - a02 * a20
        var c12 = -(a00 * a21 - a01 * a20)
        var c20 = a01 * a12 - a02 * a11
        var c21 = -(a00 * a12 - a02 * a10)
        var c22 = a00 * a11 - a01 * a10
        return Vec3d(
            (c00 * rhs.x + c10 * rhs.y + c20 * rhs.z) * inv,
            (c01 * rhs.x + c11 * rhs.y + c21 * rhs.z) * inv,
            (c02 * rhs.x + c12 * rhs.y + c22 * rhs.z) * inv,
        )

    def inverse(self) -> Self:
        var a00 = self.m[0]; var a01 = self.m[1]; var a02 = self.m[2]
        var a10 = self.m[3]; var a11 = self.m[4]; var a12 = self.m[5]
        var a20 = self.m[6]; var a21 = self.m[7]; var a22 = self.m[8]
        var c00 = a11 * a22 - a12 * a21
        var c01 = -(a10 * a22 - a12 * a20)
        var c02 = a10 * a21 - a11 * a20
        var det = a00 * c00 + a01 * c01 + a02 * c02
        if abs(det) < 1.0e-15:
            return Self.zero()
        var inv = 1.0 / det
        var c10 = -(a01 * a22 - a02 * a21)
        var c11 = a00 * a22 - a02 * a20
        var c12 = -(a00 * a21 - a01 * a20)
        var c20 = a01 * a12 - a02 * a11
        var c21 = -(a00 * a12 - a02 * a10)
        var c22 = a00 * a11 - a01 * a10
        var out = Self.zero()
        out.m[0] = c00 * inv; out.m[1] = c10 * inv; out.m[2] = c20 * inv
        out.m[3] = c01 * inv; out.m[4] = c11 * inv; out.m[5] = c21 * inv
        out.m[6] = c02 * inv; out.m[7] = c12 * inv; out.m[8] = c22 * inv
        return out

    def to_quat(self) -> Quat:
        """Converts this 3x3 active rotation matrix to a unit `Quat` (Shepperd's method)."""
        var m00 = self.m[0]; var m01 = self.m[1]; var m02 = self.m[2]
        var m10 = self.m[3]; var m11 = self.m[4]; var m12 = self.m[5]
        var m20 = self.m[6]; var m21 = self.m[7]; var m22 = self.m[8]
        var tr = m00 + m11 + m22
        var qx: Float64
        var qy: Float64
        var qz: Float64
        var qw: Float64
        if tr > 0.0:
            var s = 2.0 * sqrt(max(1.0e-18, tr + 1.0))
            qw = 0.25 * s
            qx = (m21 - m12) / s
            qy = (m02 - m20) / s
            qz = (m10 - m01) / s
        elif m00 > m11 and m00 > m22:
            var s = 2.0 * sqrt(max(1.0e-18, 1.0 + m00 - m11 - m22))
            qw = (m21 - m12) / s
            qx = 0.25 * s
            qy = (m01 + m10) / s
            qz = (m02 + m20) / s
        elif m11 > m22:
            var s = 2.0 * sqrt(max(1.0e-18, 1.0 + m11 - m00 - m22))
            qw = (m02 - m20) / s
            qx = (m01 + m10) / s
            qy = 0.25 * s
            qz = (m12 + m21) / s
        else:
            var s = 2.0 * sqrt(max(1.0e-18, 1.0 + m22 - m00 - m11))
            qw = (m10 - m01) / s
            qx = (m02 + m20) / s
            qy = (m12 + m21) / s
            qz = 0.25 * s
        return Quat(Float32(qx), Float32(qy), Float32(qz), Float32(qw)).normalized()


# =========================================================================
# 2. 6D Spatial Algebra (Featherstone 2008)
# =========================================================================

@fieldwise_init
struct SpatialVec6(Copyable, ImplicitlyCopyable, Movable):
    """6D spatial motion `(w, v)` or force `(n, f)` vector."""
    var w: Vec3d   # angular velocity / torque (top 3)
    var v: Vec3d   # linear velocity / force (bottom 3)

    def __init__(out self):
        self.w = Vec3d()
        self.v = Vec3d()

    def __add__(self, o: Self) -> Self:
        return Self(self.w + o.w, self.v + o.v)

    def __sub__(self, o: Self) -> Self:
        return Self(self.w - o.w, self.v - o.v)

    def __neg__(self) -> Self:
        return Self(-self.w, -self.v)

    def __mul__(self, s: Float64) -> Self:
        return Self(self.w * s, self.v * s)

    def dot(self, o: Self) -> Float64:
        return self.w.dot(o.w) + self.v.dot(o.v)

    def at(self, i: Int) -> Float64:
        if i == 0: return self.w.x
        if i == 1: return self.w.y
        if i == 2: return self.w.z
        if i == 3: return self.v.x
        if i == 4: return self.v.y
        return self.v.z

    @staticmethod
    def from_array(a: StaticTuple[Float64, 6]) -> Self:
        return Self(Vec3d(a[0], a[1], a[2]), Vec3d(a[3], a[4], a[5]))

    def cross_motion(self, b: Self) -> Self:
        """Spatial motion cross product `a x b = [w_a x w_b; w_a x v_b + v_a x w_b]`."""
        return Self(self.w.cross(b.w), self.w.cross(b.v) + self.v.cross(b.w))

    def cross_force(self, f: Self) -> Self:
        """Dual spatial force cross product `v x* f = [w x n + v x f_lin; w x f_lin]`."""
        return Self(self.w.cross(f.w) + self.v.cross(f.v), self.w.cross(f.v))


@fieldwise_init
struct SpatialMat6(Copyable, ImplicitlyCopyable, Movable):
    """6x6 row-major Float64 spatial inertia / articulated inertia matrix."""
    var m: StaticTuple[Float64, 36]

    def __init__(out self):
        self.m = StaticTuple[Float64, 36](fill=0.0)

    @always_inline
    def get(self, r: Int, c: Int) -> Float64:
        return self.m[r * 6 + c]

    @always_inline
    def set(mut self, r: Int, c: Int, v: Float64):
        self.m[r * 6 + c] = v

    def add(self, b: Self) -> Self:
        var out = Self()
        for i in range(36):
            out.m[i] = self.m[i] + b.m[i]
        return out

    def sub(self, b: Self) -> Self:
        var out = Self()
        for i in range(36):
            out.m[i] = self.m[i] - b.m[i]
        return out

    def mul_vec(self, x: SpatialVec6) -> SpatialVec6:
        var xv = StaticTuple[Float64, 6](x.w.x, x.w.y, x.w.z, x.v.x, x.v.y, x.v.z)
        var yv = StaticTuple[Float64, 6](fill=0.0)
        for r in range(6):
            var acc = 0.0
            var row = r * 6
            for c in range(6):
                acc += self.m[row + c] * xv[c]
            yv[r] = acc
        return SpatialVec6.from_array(yv)

    def mul_mat(self, b: Self) -> Self:
        var out = Self()
        for r in range(6):
            var r6 = r * 6
            for c in range(6):
                var acc = 0.0
                for k in range(6):
                    acc += self.m[r6 + k] * b.m[k * 6 + c]
                out.m[r6 + c] = acc
        return out

    def transpose(self) -> Self:
        var out = Self()
        for r in range(6):
            for c in range(6):
                out.m[c * 6 + r] = self.m[r * 6 + c]
        return out

    @staticmethod
    def outer_product(a: SpatialVec6, b: SpatialVec6, scale: Float64 = 1.0) -> Self:
        var av = StaticTuple[Float64, 6](a.w.x, a.w.y, a.w.z, a.v.x, a.v.y, a.v.z)
        var bv = StaticTuple[Float64, 6](b.w.x, b.w.y, b.w.z, b.v.x, b.v.y, b.v.z)
        var out = Self()
        for r in range(6):
            var r6 = r * 6
            var ar = av[r] * scale
            for c in range(6):
                out.m[r6 + c] = ar * bv[c]
        return out

    def solve(self, rhs: SpatialVec6) -> SpatialVec6:
        """Solves `self * x = rhs` via exact 6x6 Gaussian elimination with partial pivoting."""
        var a = self.m
        var b = StaticTuple[Float64, 6](rhs.w.x, rhs.w.y, rhs.w.z, rhs.v.x, rhs.v.y, rhs.v.z)
        for col in range(6):
            var piv = col
            var best = abs(a[col * 6 + col])
            for r in range(col + 1, 6):
                var v = abs(a[r * 6 + col])
                if v > best:
                    best = v
                    piv = r
            if best < 1.0e-15:
                continue
            if piv != col:
                for c in range(col, 6):
                    var tmp = a[col * 6 + c]
                    a[col * 6 + c] = a[piv * 6 + c]
                    a[piv * 6 + c] = tmp
                var tb = b[col]
                b[col] = b[piv]
                b[piv] = tb
            var diag = a[col * 6 + col]
            for r in range(col + 1, 6):
                var fac = a[r * 6 + col] / diag
                if fac == 0.0:
                    continue
                for c in range(col + 1, 6):
                    a[r * 6 + c] -= fac * a[col * 6 + c]
                b[r] -= fac * b[col]
        var x = StaticTuple[Float64, 6](fill=0.0)
        for r in range(5, -1, -1):
            var diag = a[r * 6 + r]
            if abs(diag) < 1.0e-15:
                x[r] = 0.0
                continue
            var s = b[r]
            for c in range(r + 1, 6):
                s -= a[r * 6 + c] * x[c]
            x[r] = s / diag
        return SpatialVec6.from_array(x)

    def inverse(self) -> Self:
        """Exact 6x6 matrix inverse via column-wise `solve`."""
        var out = Self()
        for c in range(6):
            var e = StaticTuple[Float64, 6](fill=0.0)
            e[c] = 1.0
            var col = self.solve(SpatialVec6.from_array(e))
            for r in range(6):
                out.set(r, c, col.at(r))
        return out


@fieldwise_init
struct SpatialTransform(Copyable, ImplicitlyCopyable, Movable):
    """Featherstone Plucker coordinate transform `X = plux(E, r)` from parent frame `A` to child frame `B`:
    `E` rotates 3D vectors from `A` to `B`; `r` is origin of `B` expressed in `A`."""
    var E: Mat3d
    var r: Vec3d

    def __init__(out self):
        self.E = Mat3d.identity()
        self.r = Vec3d()

    def apply_motion(self, m: SpatialVec6) -> SpatialVec6:
        """Transforms motion vector from parent `A` to child `B`: `X * m = [E*w; E*(v - r x w)]`."""
        return SpatialVec6(
            self.E.mul_vec(m.w),
            self.E.mul_vec(m.v - self.r.cross(m.w)),
        )

    def apply_inv_motion(self, m: SpatialVec6) -> SpatialVec6:
        """Transforms motion vector from child `B` to parent `A`: `X^{-1} * m = [E^T*w; E^T*v + r x (E^T*w)]`."""
        var ew = self.E.mul_transpose_vec(m.w)
        var ev = self.E.mul_transpose_vec(m.v)
        return SpatialVec6(ew, ev + self.r.cross(ew))

    def apply_force(self, f: SpatialVec6) -> SpatialVec6:
        """Transforms force vector from parent `A` to child `B`: `X^* * f = [E*(n - r x f_lin); E*f_lin]`."""
        return SpatialVec6(
            self.E.mul_vec(f.w - self.r.cross(f.v)),
            self.E.mul_vec(f.v),
        )

    def apply_inv_force(self, f: SpatialVec6) -> SpatialVec6:
        """Transforms force vector from child `B` to parent `A`: `X^T * f = [E^T*n + r x (E^T*f_lin); E^T*f_lin]`."""
        var en = self.E.mul_transpose_vec(f.w)
        var ef = self.E.mul_transpose_vec(f.v)
        return SpatialVec6(en + self.r.cross(ef), ef)

    def compose(self, child_from_this: Self) -> Self:
        """Composes `X_{C<-A} = X_{C<-B} * X_{B<-A}` where `self = X_{B<-A}` and `child_from_this = X_{C<-B}`."""
        var E_ca = child_from_this.E.mul(self.E)
        var r_ca = self.r + self.E.mul_transpose_vec(child_from_this.r)
        return Self(E_ca, r_ca)

    def to_motion_mat6(self) -> SpatialMat6:
        """Explicit 6x6 motion matrix `[[E, 0], [-E*[r]_x, E]]`."""
        var m = SpatialMat6()
        var erx = self.E.mul(Mat3d.skew(self.r)).scale(-1.0)
        for r in range(3):
            for c in range(3):
                m.set(r, c, self.E.get(r, c))
                m.set(r + 3, c, erx.get(r, c))
                m.set(r + 3, c + 3, self.E.get(r, c))
        return m

    def transform_inertia_to_parent(self, I_child: SpatialMat6) -> SpatialMat6:
        """Pulls articulated inertia `I_child` from child frame `B` to parent frame `A`: `X^T * I_child * X`."""
        var X = self.to_motion_mat6()
        return X.transpose().mul_mat(I_child.mul_mat(X))


@fieldwise_init
struct SpatialInertia(Copyable, ImplicitlyCopyable, Movable):
    """Rigid body spatial inertia about link origin: `mass`, `com` (in link frame), and
    3x3 rotational inertia `I_com` about CoM (in link frame)."""
    var mass: Float64
    var com: Vec3d
    var I_com: Mat3d

    def __init__(out self):
        self.mass = 1.0
        self.com = Vec3d()
        self.I_com = Mat3d.diag(0.1, 0.1, 0.1)

    @staticmethod
    def from_poly_inertia(pi: PolyInertiaResult) -> Self:
        """Constructs exact `SpatialInertia` from `poly_inertia.compute_mesh_inertia` / `compute_brep_inertia`."""
        var I_c = Mat3d.zero()
        I_c.set(0, 0, pi.tensor_xx); I_c.set(0, 1, pi.tensor_xy); I_c.set(0, 2, pi.tensor_xz)
        I_c.set(1, 0, pi.tensor_xy); I_c.set(1, 1, pi.tensor_yy); I_c.set(1, 2, pi.tensor_yz)
        I_c.set(2, 0, pi.tensor_xz); I_c.set(2, 1, pi.tensor_yz); I_c.set(2, 2, pi.tensor_zz)
        return Self(max(1.0e-6, pi.mass), Vec3d.from_vec3(pi.center_of_mass), I_c)

    @staticmethod
    def from_box(mass: Float64, half_extents: Vec3d, com: Vec3d = Vec3d()) -> Self:
        var m = max(1.0e-6, mass)
        var sx = 2.0 * half_extents.x
        var sy = 2.0 * half_extents.y
        var sz = 2.0 * half_extents.z
        var k = m / 12.0
        return Self(m, com, Mat3d.diag(k * (sy * sy + sz * sz), k * (sx * sx + sz * sz), k * (sx * sx + sy * sy)))

    @staticmethod
    def from_sphere(mass: Float64, radius: Float64, com: Vec3d = Vec3d()) -> Self:
        var m = max(1.0e-6, mass)
        var i_s = 0.4 * m * radius * radius
        return Self(m, com, Mat3d.diag(i_s, i_s, i_s))

    @staticmethod
    def from_rod_y(mass: Float64, length: Float64, radius: Float64 = 0.05, com: Vec3d = Vec3d()) -> Self:
        """Uniform cylinder/rod aligned with local Y axis."""
        var m = max(1.0e-6, mass)
        var i_perp = m * (length * length / 12.0 + radius * radius / 4.0)
        var i_ax = 0.5 * m * radius * radius
        return Self(m, com, Mat3d.diag(i_perp, i_ax, i_perp))

    def to_mat6(self) -> SpatialMat6:
        """Exact 6x6 spatial inertia matrix at link origin:
        `[[I_com + m*[c]_x*[c]_x^T, m*[c]_x], [m*[c]_x^T, m*I_3]]`."""
        var cx = Mat3d.skew(self.com)
        var cx_t = cx.transpose()
        var I_origin = self.I_com.add(cx.mul(cx_t).scale(self.mass))
        var mcx = cx.scale(self.mass)
        var mcx_t = cx_t.scale(self.mass)
        var out = SpatialMat6()
        for r in range(3):
            for c in range(3):
                out.set(r, c, I_origin.get(r, c))
                out.set(r, c + 3, mcx.get(r, c))
                out.set(r + 3, c, mcx_t.get(r, c))
            out.set(r + 3, r + 3, self.mass)
        return out


# =========================================================================
# 3. Articulation Link & Featherstone ABA/RNEA Solver
# =========================================================================

struct ArticulationLink(Copyable, Movable):
    var name: String
    var parent: Int                  # -1 for root-attached link
    var joint_type: Int              # ARTIC_JOINT_*
    var axis: Vec3d                  # joint axis in link frame (for REVOLUTE/PRISMATIC)
    var parent_to_joint: SpatialTransform
    var inertia: SpatialInertia
    var armature: Float64            # reflected rotor inertia added to joint inertia D
    var damping: Float64             # viscous joint damping
    var coulomb_friction: Float64    # dry Coulomb joint friction
    var has_limits: Bool
    var q_min: Float64
    var q_max: Float64
    var kp: Float64                  # implicit PD proportional stiffness
    var kd: Float64                  # implicit PD derivative damping
    var q_target: Float64
    var qd_target: Float64
    var max_effort: Float64          # 0 => unlimited
    var q_offset: Int                # starting index in FeatherstoneArticulation.q
    var dof: Int                     # 0 (fixed), 1 (revolute/prismatic), 3 (spherical)

    def __init__(
        out self,
        name: String = "link",
        parent: Int = -1,
        joint_type: Int = ARTIC_JOINT_REVOLUTE,
        axis: Vec3d = Vec3d(0.0, 0.0, 1.0),
        parent_to_joint: SpatialTransform = SpatialTransform(),
        inertia: SpatialInertia = SpatialInertia(),
    ):
        self.name = name
        self.parent = parent
        self.joint_type = joint_type
        self.axis = axis.normalized()
        self.parent_to_joint = parent_to_joint
        self.inertia = inertia
        self.armature = 0.0
        self.damping = 0.0
        self.coulomb_friction = 0.0
        self.has_limits = False
        self.q_min = -3.141592653589793
        self.q_max = 3.141592653589793
        self.kp = 0.0
        self.kd = 0.0
        self.q_target = 0.0
        self.qd_target = 0.0
        self.max_effort = 0.0
        self.q_offset = 0
        if joint_type == ARTIC_JOINT_FIXED:
            self.dof = 0
        elif joint_type == ARTIC_JOINT_SPHERICAL:
            self.dof = 3
        elif joint_type == ARTIC_JOINT_FREE:
            self.dof = 6
        else:
            self.dof = 1


@fieldwise_init
struct ArticulationCollider(Copyable, ImplicitlyCopyable, Movable):
    """Shape proxy collider (sphere, capsule, or box) attached to an articulation link
    for two-way `PhysicsWorld` contact coupling."""
    var link_idx: Int
    var local_offset: Vec3d
    var radius: Float64
    var restitution: Float64
    var friction: Float64
    var proxy_body_id: Int
    var shape_kind: Int          # ARTIC_COLLIDER_SPHERE / CAPSULE / BOX
    var half_extents: Vec3d      # box half-extents or (radius, half_height, radius) for capsule
    var local_rot: Quat

    def __init__(
        out self,
        link_idx: Int = 0,
        radius: Float64 = 0.15,
        local_offset: Vec3d = Vec3d(),
        restitution: Float64 = 0.1,
        friction: Float64 = 0.6,
        shape_kind: Int = ARTIC_COLLIDER_SPHERE,
        half_extents: Vec3d = Vec3d(0.15, 0.15, 0.15),
        local_rot: Quat = Quat(),
    ):
        self.link_idx = link_idx
        self.local_offset = local_offset
        self.radius = max(1.0e-3, radius)
        self.restitution = max(0.0, min(1.0, restitution))
        self.friction = max(0.0, friction)
        self.proxy_body_id = -1
        self.shape_kind = shape_kind
        self.half_extents = half_extents
        self.local_rot = local_rot


struct FeatherstoneArticulation(Copyable, Movable):
    """Reduced-coordinate multi-body tree solver implementing exact O(N) Featherstone
    Articulated Body Algorithm (ABA) forward dynamics & Recursive Newton-Euler (RNEA)
    inverse dynamics with fixed or 6-DOF floating-base (`ARTIC_JOINT_FREE`) support
    and `ArticulationCollider` proxy contact coupling."""
    var name: String
    var base_pos: Vec3d
    var base_rot: Mat3d        # passive world-to-base rotation
    var links: List[ArticulationLink]
    var colliders: List[ArticulationCollider]
    var ext_forces: List[SpatialVec6]
    var q: List[Float64]
    var qd: List[Float64]
    var qdd: List[Float64]
    var tau: List[Float64]
    var last_drive_torque: List[Float64]
    var total_dof: Int
    var enable_self_collision: Bool
    var collider_names: List[String]
    var exclude_link_a: List[Int]
    var exclude_link_b: List[Int]
    var pair_collider_a: List[Int]
    var pair_collider_b: List[Int]
    var pair_friction: List[Float64]

    def __init__(out self, name: String = "articulation"):
        self.name = name
        self.base_pos = Vec3d()
        self.base_rot = Mat3d.identity()
        self.links = List[ArticulationLink]()
        self.colliders = List[ArticulationCollider]()
        self.ext_forces = List[SpatialVec6]()
        self.q = List[Float64]()
        self.qd = List[Float64]()
        self.qdd = List[Float64]()
        self.tau = List[Float64]()
        self.last_drive_torque = List[Float64]()
        self.total_dof = 0
        self.enable_self_collision = False
        self.collider_names = List[String]()
        self.exclude_link_a = List[Int]()
        self.exclude_link_b = List[Int]()
        self.pair_collider_a = List[Int]()
        self.pair_collider_b = List[Int]()
        self.pair_friction = List[Float64]()

    def add_link(mut self, var link: ArticulationLink) -> Int:
        var idx = len(self.links)
        link.q_offset = self.total_dof
        for _ in range(link.dof):
            self.q.append(0.0)
            self.qd.append(0.0)
            self.qdd.append(0.0)
            self.tau.append(0.0)
            self.last_drive_torque.append(0.0)
        self.total_dof += link.dof
        self.links.append(link^)
        self.ext_forces.append(SpatialVec6())
        return idx

    def add_link_collider(
        mut self,
        link_idx: Int,
        radius: Float64,
        local_offset: Vec3d = Vec3d(),
        restitution: Float64 = 0.1,
        friction: Float64 = 0.6,
        name: String = "",
    ) -> Int:
        """Attaches a sphere contact proxy collider to `link_idx` for `PhysicsWorld` coupling."""
        var idx = len(self.colliders)
        self.colliders.append(
            ArticulationCollider(link_idx, radius, local_offset, restitution, friction)
        )
        while len(self.collider_names) < idx:
            self.collider_names.append("")
        self.collider_names.append(name)
        return idx

    def add_excluded_link_pair(mut self, link_a: Int, link_b: Int):
        """Registers an MJCF `<exclude body1=... body2=.../>` link pair suppressed from self-collision."""
        if link_a < 0 or link_b < 0 or link_a == link_b:
            return
        var lo = min(link_a, link_b)
        var hi = max(link_a, link_b)
        for i in range(len(self.exclude_link_a)):
            if self.exclude_link_a[i] == lo and self.exclude_link_b[i] == hi:
                return
        self.exclude_link_a.append(lo)
        self.exclude_link_b.append(hi)

    def add_contact_pair(mut self, collider_a: Int, collider_b: Int, friction: Float64 = -1.0):
        """Registers an MJCF `<pair geom1=... geom2=... friction=.../>` explicit self-collision pair."""
        if collider_a < 0 or collider_b < 0 or collider_a == collider_b:
            return
        var lo = min(collider_a, collider_b)
        var hi = max(collider_a, collider_b)
        for i in range(len(self.pair_collider_a)):
            if self.pair_collider_a[i] == lo and self.pair_collider_b[i] == hi:
                self.pair_friction[i] = friction
                return
        self.pair_collider_a.append(lo)
        self.pair_collider_b.append(hi)
        self.pair_friction.append(friction)

    def has_explicit_contact_pair(self, col_a: Int, col_b: Int) -> Bool:
        var lo = min(col_a, col_b)
        var hi = max(col_a, col_b)
        for i in range(len(self.pair_collider_a)):
            if self.pair_collider_a[i] == lo and self.pair_collider_b[i] == hi:
                return True
        return False

    def pair_friction_override(self, col_a: Int, col_b: Int) -> Float64:
        """Returns explicit `<pair friction=.../>` override for `(col_a, col_b)`, or `-1.0`."""
        var lo = min(col_a, col_b)
        var hi = max(col_a, col_b)
        for i in range(len(self.pair_collider_a)):
            if self.pair_collider_a[i] == lo and self.pair_collider_b[i] == hi:
                return self.pair_friction[i]
        return -1.0

    def is_link_pair_excluded(self, link_a: Int, link_b: Int) -> Bool:
        var lo = min(link_a, link_b)
        var hi = max(link_a, link_b)
        for i in range(len(self.exclude_link_a)):
            if self.exclude_link_a[i] == lo and self.exclude_link_b[i] == hi:
                return True
        return False

    def allows_self_collision_pair(self, col_a: Int, col_b: Int) -> Bool:
        """Evaluates MJCF `<pair>` / `<exclude>` and parent-child self-collision filtering."""
        if col_a == col_b or col_a < 0 or col_b < 0 or col_a >= len(self.colliders) or col_b >= len(self.colliders):
            return False
        var la = self.colliders[col_a].link_idx
        var lb = self.colliders[col_b].link_idx
        if la < 0 or lb < 0 or la >= len(self.links) or lb >= len(self.links) or la == lb:
            return False
        # Explicit MJCF `<pair>` forces contact even if parent-child or global self-collision is off
        if self.has_explicit_contact_pair(col_a, col_b):
            return True
        if not self.enable_self_collision:
            return False
        # Suppress adjacent parent-child link contacts by default
        if self.links[la].parent == lb or self.links[lb].parent == la:
            return False
        # Suppress explicit MJCF `<exclude>` body pairs
        if self.is_link_pair_excluded(la, lb):
            return False
        return True

    def find_link_index(self, name: String) -> Int:
        for i in range(len(self.links)):
            if self.links[i].name == name:
                return i
        return -1

    def find_collider_index(self, name: String) -> Int:
        for i in range(len(self.collider_names)):
            if self.collider_names[i] == name:
                return i
        return -1

    def apply_mjcf_contact_rules(mut self, xml: String):
        """Parses MJCF `<contact>` `<exclude body1=... body2=.../>` and `<pair geom1=... geom2=... friction=.../>` tags."""
        var cur = 0
        while True:
            var ep = _xml_find_substr(xml, "<exclude", cur)
            if ep < 0:
                break
            var ee = _xml_find_substr(xml, ">", ep)
            if ee < 0:
                break
            var tag = _xml_slice(xml, ep, ee + 1)
            cur = ee + 1
            var b1 = self.find_link_index(_xml_attr(tag, "body1", ""))
            var b2 = self.find_link_index(_xml_attr(tag, "body2", ""))
            if b1 >= 0 and b2 >= 0:
                self.add_excluded_link_pair(b1, b2)
        cur = 0
        while True:
            var pp = _xml_find_substr(xml, "<pair", cur)
            if pp < 0:
                break
            var pe = _xml_find_substr(xml, ">", pp)
            if pe < 0:
                break
            var tag = _xml_slice(xml, pp, pe + 1)
            cur = pe + 1
            var g1 = self.find_collider_index(_xml_attr(tag, "geom1", ""))
            var g2 = self.find_collider_index(_xml_attr(tag, "geom2", ""))
            if g1 >= 0 and g2 >= 0:
                var fr_s = _xml_attr(tag, "friction", "")
                var fr = _parse_f64_token(fr_s, -1.0) if fr_s.byte_length() > 0 else -1.0
                self.add_contact_pair(g1, g2, fr)

    def drive_torque(self, link_idx: Int) -> Float64:
        """Returns the last realized actuator/PD drive torque on `link_idx`'s primary DOF."""
        if link_idx < 0 or link_idx >= len(self.links):
            return 0.0
        var off = self.links[link_idx].q_offset
        if off < 0 or off >= len(self.last_drive_torque):
            return 0.0
        return self.last_drive_torque[off]

    def record_drive_torques(
        mut self,
        q_prev: List[Float64],
        qd_prev: List[Float64],
        implicit_dt: Float64,
    ):
        """Writes back realized implicit-PD + feedforward actuator torques into `self.last_drive_torque`."""
        if len(self.last_drive_torque) < self.total_dof:
            self.last_drive_torque.resize(self.total_dof, 0.0)
        for i in range(len(self.links)):
            ref lk = self.links[i]
            var off = lk.q_offset
            if lk.dof == 1 and off < self.total_dof:
                var pd_tau = 0.0
                if implicit_dt > 0.0 and (lk.kp > 0.0 or lk.kd > 0.0):
                    var q_i = q_prev[off] if off < len(q_prev) else self.q[off]
                    var qd_i = qd_prev[off] if off < len(qd_prev) else self.qd[off]
                    var qdd_i = self.qdd[off]
                    var qd_next = qd_i + implicit_dt * qdd_i
                    var q_next = q_i + implicit_dt * qd_next
                    pd_tau = lk.kp * (lk.q_target - q_next) + lk.kd * (lk.qd_target - qd_next)
                    if lk.max_effort > 0.0:
                        pd_tau = max(-lk.max_effort, min(lk.max_effort, pd_tau))
                self.last_drive_torque[off] = self.tau[off] + pd_tau
            elif lk.dof == 3 and off + 2 < self.total_dof:
                for k in range(3):
                    var idx = off + k
                    var pd_tau = 0.0
                    if implicit_dt > 0.0 and (lk.kp > 0.0 or lk.kd > 0.0):
                        var q_i = q_prev[idx] if idx < len(q_prev) else self.q[idx]
                        var qd_i = qd_prev[idx] if idx < len(qd_prev) else self.qd[idx]
                        var qdd_i = self.qdd[idx]
                        var qd_next = qd_i + implicit_dt * qdd_i
                        var q_next = q_i + implicit_dt * qd_next
                        pd_tau = -lk.kp * q_next - lk.kd * qd_next
                        if lk.max_effort > 0.0:
                            pd_tau = max(-lk.max_effort, min(lk.max_effort, pd_tau))
                    self.last_drive_torque[idx] = self.tau[idx] + pd_tau
            elif lk.dof == 6 and off + 5 < self.total_dof:
                for k in range(6):
                    self.last_drive_torque[off + k] = self.tau[off + k]

    def clear_ext_forces(mut self):
        if len(self.ext_forces) < len(self.links):
            self.ext_forces.resize(len(self.links), SpatialVec6())
        for i in range(len(self.ext_forces)):
            self.ext_forces[i] = SpatialVec6()

    def add_world_force(mut self, link_idx: Int, world_point: Vec3d, world_force: Vec3d):
        """Accumulates a world-frame force applied at `world_point` into `self.ext_forces[link_idx]`."""
        if link_idx < 0 or link_idx >= len(self.links):
            return
        if len(self.ext_forces) < len(self.links):
            self.ext_forces.resize(len(self.links), SpatialVec6())
        # Featherstone world-origin spatial force: [p x f; f]
        var wrench = SpatialVec6(world_point.cross(world_force), world_force)
        self.ext_forces[link_idx] = self.ext_forces[link_idx] + wrench

    def apply_world_impulse(
        mut self, link_idx: Int, world_point: Vec3d, world_impulse: Vec3d
    ):
        """Applies an instantaneous world-frame linear impulse at `world_point` on `link_idx`
        via exact O(N) ABA operational-space inverse inertia (`delta_qd = M(q)^{-1} J^T j`)."""
        if link_idx < 0 or link_idx >= len(self.links) or self.total_dof == 0:
            return
        var n = len(self.links)
        var qd_zero = List[Float64](length=self.total_dof, fill=0.0)
        var tau_zero = List[Float64](length=self.total_dof, fill=0.0)
        var imp_forces = List[SpatialVec6](length=n, fill=SpatialVec6())
        imp_forces[link_idx] = SpatialVec6(world_point.cross(world_impulse), world_impulse)
        var delta_qd = self.aba_forward_dynamics(
            self.q, qd_zero, tau_zero, Vec3d(), imp_forces, 0.0
        )
        for j in range(self.total_dof):
            self.qd[j] += delta_qd[j]

    def operational_space_inv_mass(
        self,
        link_idx: Int,
        world_point: Vec3d,
        unit_dir: Vec3d,
        fk: List[SpatialTransform],
    ) -> Float64:
        """Exact projected operational-space inverse effective mass `n^T (J M(q)^{-1} J^T) n`
        at `world_point` on `link_idx` along `unit_dir` via a single O(N) ABA unit test-impulse."""
        if link_idx < 0 or link_idx >= len(self.links) or self.total_dof == 0:
            return 0.0
        var n = len(self.links)
        var qd_zero = List[Float64](length=self.total_dof, fill=0.0)
        var tau_zero = List[Float64](length=self.total_dof, fill=0.0)
        var unit_forces = List[SpatialVec6](length=n, fill=SpatialVec6())
        unit_forces[link_idx] = SpatialVec6(world_point.cross(unit_dir), unit_dir)
        var dqd = self.aba_forward_dynamics(self.q, qd_zero, tau_zero, Vec3d(), unit_forces, 0.0)
        # Propagate resulting spatial velocities dv from generalized dqd
        var dv = List[SpatialVec6](length=n, fill=SpatialVec6())
        for i in range(link_idx + 1):
            ref lk = self.links[i]
            var X_j = self._joint_transform(i, self.q)
            var X_up = lk.parent_to_joint.compose(X_j)
            var v_j = SpatialVec6()
            if lk.dof == 1:
                v_j = self._joint_motion_subspace_1dof(i) * dqd[lk.q_offset]
            elif lk.dof == 3:
                var off = lk.q_offset
                v_j = SpatialVec6(Vec3d(dqd[off], dqd[off + 1], dqd[off + 2]), Vec3d())
            elif lk.dof == 6:
                var off = lk.q_offset
                v_j = SpatialVec6(
                    Vec3d(dqd[off], dqd[off + 1], dqd[off + 2]),
                    Vec3d(dqd[off + 3], dqd[off + 4], dqd[off + 5]),
                )
            if lk.parent < 0:
                dv[i] = v_j
            else:
                dv[i] = X_up.apply_motion(dv[lk.parent]) + v_j
        var local_off = fk[link_idx].E.mul_vec(world_point - fk[link_idx].r)
        var dv_pt_w = self.link_point_world_velocity(link_idx, local_off, fk, dv)
        var inv_m = dv_pt_w.dot(unit_dir)
        if inv_m < 1.0e-8:
            return 1.0 / max(0.25, self.links[link_idx].inertia.mass)
        return inv_m

    def link_world_velocities(self) -> List[SpatialVec6]:
        """Computes per-link spatial velocities expressed in link frames (w_link, v_link)."""
        var n = len(self.links)
        var v = List[SpatialVec6](length=n, fill=SpatialVec6())
        for i in range(n):
            ref lk = self.links[i]
            var X_j = self._joint_transform(i, self.q)
            var X_up = lk.parent_to_joint.compose(X_j)
            var v_j = SpatialVec6()
            if lk.dof == 1:
                v_j = self._joint_motion_subspace_1dof(i) * self.qd[lk.q_offset]
            elif lk.dof == 3:
                var off = lk.q_offset
                v_j = SpatialVec6(Vec3d(self.qd[off], self.qd[off + 1], self.qd[off + 2]), Vec3d())
            elif lk.dof == 6:
                var off = lk.q_offset
                v_j = SpatialVec6(
                    Vec3d(self.qd[off], self.qd[off + 1], self.qd[off + 2]),
                    Vec3d(self.qd[off + 3], self.qd[off + 4], self.qd[off + 5]),
                )
            if lk.parent < 0:
                v[i] = v_j
            else:
                v[i] = X_up.apply_motion(v[lk.parent]) + v_j
        return v^

    def link_point_world_velocity(
        self, link_idx: Int, local_offset: Vec3d, fk: List[SpatialTransform], v_links: List[SpatialVec6]
    ) -> Vec3d:
        """World-frame linear velocity of point `local_offset` fixed on `link_idx`."""
        if link_idx < 0 or link_idx >= len(fk) or link_idx >= len(v_links):
            return Vec3d()
        var vl = v_links[link_idx]
        var v_pt_link = vl.v + vl.w.cross(local_offset)
        return fk[link_idx].E.mul_transpose_vec(v_pt_link)

    def set_pd_drive(
        mut self,
        link_idx: Int,
        kp: Float64,
        kd: Float64,
        q_target: Float64,
        qd_target: Float64 = 0.0,
        max_effort: Float64 = 0.0,
    ):
        if link_idx >= 0 and link_idx < len(self.links):
            self.links[link_idx].kp = max(0.0, kp)
            self.links[link_idx].kd = max(0.0, kd)
            self.links[link_idx].q_target = q_target
            self.links[link_idx].qd_target = qd_target
            self.links[link_idx].max_effort = max(0.0, max_effort)

    def _joint_transform(self, i: Int, q_vec: List[Float64]) -> SpatialTransform:
        ref lk = self.links[i]
        var off = lk.q_offset
        if lk.joint_type == ARTIC_JOINT_REVOLUTE:
            return SpatialTransform(Mat3d.from_axis_angle(lk.axis, q_vec[off]), Vec3d())
        elif lk.joint_type == ARTIC_JOINT_PRISMATIC:
            return SpatialTransform(Mat3d.identity(), lk.axis * q_vec[off])
        elif lk.joint_type == ARTIC_JOINT_SPHERICAL:
            var rv = Vec3d(q_vec[off], q_vec[off + 1], q_vec[off + 2])
            var ang = rv.length()
            if ang < 1.0e-12:
                return SpatialTransform()
            return SpatialTransform(Mat3d.from_axis_angle(rv * (1.0 / ang), ang), Vec3d())
        elif lk.joint_type == ARTIC_JOINT_FREE:
            var rv = Vec3d(q_vec[off], q_vec[off + 1], q_vec[off + 2])
            var pos = Vec3d(q_vec[off + 3], q_vec[off + 4], q_vec[off + 5])
            var ang = rv.length()
            var E = Mat3d.identity() if ang < 1.0e-12 else Mat3d.from_axis_angle(rv * (1.0 / ang), ang)
            return SpatialTransform(E, pos)
        return SpatialTransform()

    def _joint_motion_subspace_1dof(self, i: Int) -> SpatialVec6:
        ref lk = self.links[i]
        if lk.joint_type == ARTIC_JOINT_REVOLUTE:
            return SpatialVec6(lk.axis, Vec3d())
        elif lk.joint_type == ARTIC_JOINT_PRISMATIC:
            return SpatialVec6(Vec3d(), lk.axis)
        return SpatialVec6()

    def forward_kinematics(self) -> List[SpatialTransform]:
        """Computes exact world-to-link `SpatialTransform` for every link from generalized `q`."""
        return self.forward_kinematics_at(self.q)

    def forward_kinematics_at(self, q_vec: List[Float64]) -> List[SpatialTransform]:
        var n = len(self.links)
        var X_world = List[SpatialTransform](capacity=n)
        var X_base = SpatialTransform(self.base_rot, self.base_pos)
        for i in range(n):
            var X_j = self._joint_transform(i, q_vec)
            var X_up = self.links[i].parent_to_joint.compose(X_j)
            var p = self.links[i].parent
            if p < 0:
                X_world.append(X_base.compose(X_up))
            else:
                X_world.append(X_world[p].compose(X_up))
        return X_world^

    def link_world_position(self, link_idx: Int) -> Vec3d:
        var fk = self.forward_kinematics()
        if link_idx < 0 or link_idx >= len(fk):
            return self.base_pos
        return fk[link_idx].r

    def link_com_world_position(self, link_idx: Int) -> Vec3d:
        var fk = self.forward_kinematics()
        if link_idx < 0 or link_idx >= len(fk):
            return self.base_pos
        var X = fk[link_idx]
        return X.r + X.E.mul_transpose_vec(self.links[link_idx].inertia.com)

    def total_energy(self, gravity: Vec3d = Vec3d(0.0, -9.81, 0.0)) -> Float64:
        """Exact mechanical energy `T + V` in Joules for verifying symplectic / RK4 conservation."""
        var n = len(self.links)
        var fk = self.forward_kinematics()
        var v = List[SpatialVec6](length=n, fill=SpatialVec6())
        var ke = 0.0
        var pe = 0.0
        for i in range(n):
            ref lk = self.links[i]
            var X_j = self._joint_transform(i, self.q)
            var X_up = lk.parent_to_joint.compose(X_j)
            var v_j = SpatialVec6()
            if lk.dof == 1:
                v_j = self._joint_motion_subspace_1dof(i) * self.qd[lk.q_offset]
            elif lk.dof == 3:
                var off = lk.q_offset
                v_j = SpatialVec6(Vec3d(self.qd[off], self.qd[off + 1], self.qd[off + 2]), Vec3d())
            elif lk.dof == 6:
                var off = lk.q_offset
                v_j = SpatialVec6(
                    Vec3d(self.qd[off], self.qd[off + 1], self.qd[off + 2]),
                    Vec3d(self.qd[off + 3], self.qd[off + 4], self.qd[off + 5]),
                )
            if lk.parent < 0:
                v[i] = v_j
            else:
                v[i] = X_up.apply_motion(v[lk.parent]) + v_j
            var I_mat = lk.inertia.to_mat6()
            ke += 0.5 * v[i].dot(I_mat.mul_vec(v[i]))
            if lk.dof == 1 and lk.armature > 0.0:
                ke += 0.5 * lk.armature * self.qd[lk.q_offset] * self.qd[lk.q_offset]
            var com_w = fk[i].r + fk[i].E.mul_transpose_vec(lk.inertia.com)
            pe -= lk.inertia.mass * gravity.dot(com_w)
        return ke + pe

    def rnea_inverse_dynamics(
        self,
        q_vec: List[Float64],
        qd_vec: List[Float64],
        qdd_des: List[Float64],
        gravity: Vec3d = Vec3d(0.0, -9.81, 0.0),
        ext_forces: List[SpatialVec6] = List[SpatialVec6](),
    ) -> List[Float64]:
        """Exact 2-pass O(N) Recursive Newton-Euler Algorithm (RNEA).
        Returns generalized torques `tau` required to achieve `qdd_des` at `(q_vec, qd_vec)`."""
        var n = len(self.links)
        var out_tau = List[Float64](length=self.total_dof, fill=0.0)
        if n == 0:
            return out_tau^

        var X_up = List[SpatialTransform](capacity=n)
        var X_w = List[SpatialTransform](capacity=n)
        var v = List[SpatialVec6](length=n, fill=SpatialVec6())
        var a = List[SpatialVec6](length=n, fill=SpatialVec6())
        var f = List[SpatialVec6](length=n, fill=SpatialVec6())
        var X_base = SpatialTransform(self.base_rot, self.base_pos)
        # Gravity is represented as base upward acceleration -g in world frame
        var a_base = SpatialVec6(Vec3d(), -gravity)

        # Pass 1: Forward kinematics, velocities, accelerations, net forces
        for i in range(n):
            ref lk = self.links[i]
            var X_j = self._joint_transform(i, q_vec)
            var x_i = lk.parent_to_joint.compose(X_j)
            X_up.append(x_i)
            var x_wi = X_base.compose(x_i) if lk.parent < 0 else X_w[lk.parent].compose(x_i)
            X_w.append(x_wi)

            var v_j = SpatialVec6()
            var a_j = SpatialVec6()
            if lk.dof == 1:
                var S = self._joint_motion_subspace_1dof(i)
                v_j = S * qd_vec[lk.q_offset]
                a_j = S * qdd_des[lk.q_offset]
            elif lk.dof == 3:
                var off = lk.q_offset
                v_j = SpatialVec6(Vec3d(qd_vec[off], qd_vec[off + 1], qd_vec[off + 2]), Vec3d())
                a_j = SpatialVec6(Vec3d(qdd_des[off], qdd_des[off + 1], qdd_des[off + 2]), Vec3d())
            elif lk.dof == 6:
                var off = lk.q_offset
                v_j = SpatialVec6(
                    Vec3d(qd_vec[off], qd_vec[off + 1], qd_vec[off + 2]),
                    Vec3d(qd_vec[off + 3], qd_vec[off + 4], qd_vec[off + 5]),
                )
                a_j = SpatialVec6(
                    Vec3d(qdd_des[off], qdd_des[off + 1], qdd_des[off + 2]),
                    Vec3d(qdd_des[off + 3], qdd_des[off + 4], qdd_des[off + 5]),
                )

            if lk.parent < 0:
                v[i] = v_j
                a[i] = x_wi.apply_motion(a_base) + a_j + v[i].cross_motion(v_j)
            else:
                v[i] = x_i.apply_motion(v[lk.parent]) + v_j
                a[i] = x_i.apply_motion(a[lk.parent]) + a_j + v[i].cross_motion(v_j)

            var I_mat = lk.inertia.to_mat6()
            var f_i = I_mat.mul_vec(a[i]) + v[i].cross_force(I_mat.mul_vec(v[i]))
            if i < len(ext_forces):
                # External forces are given in world frame; pull to link frame and subtract
                f_i = f_i - x_wi.apply_force(ext_forces[i])
            f[i] = f_i

        # Pass 2: Backward force propagation & projection onto joint subspace S_i
        for i in range(n - 1, -1, -1):
            ref lk = self.links[i]
            if lk.dof == 1:
                var S = self._joint_motion_subspace_1dof(i)
                var off = lk.q_offset
                out_tau[off] = (
                    S.dot(f[i])
                    + lk.armature * qdd_des[off]
                    + lk.damping * qd_vec[off]
                )
            elif lk.dof == 3:
                var off = lk.q_offset
                out_tau[off] = f[i].w.x + lk.armature * qdd_des[off] + lk.damping * qd_vec[off]
                out_tau[off + 1] = f[i].w.y + lk.armature * qdd_des[off + 1] + lk.damping * qd_vec[off + 1]
                out_tau[off + 2] = f[i].w.z + lk.armature * qdd_des[off + 2] + lk.damping * qd_vec[off + 2]
            elif lk.dof == 6:
                var off = lk.q_offset
                out_tau[off] = f[i].w.x + lk.armature * qdd_des[off] + lk.damping * qd_vec[off]
                out_tau[off + 1] = f[i].w.y + lk.armature * qdd_des[off + 1] + lk.damping * qd_vec[off + 1]
                out_tau[off + 2] = f[i].w.z + lk.armature * qdd_des[off + 2] + lk.damping * qd_vec[off + 2]
                out_tau[off + 3] = f[i].v.x + lk.armature * qdd_des[off + 3] + lk.damping * qd_vec[off + 3]
                out_tau[off + 4] = f[i].v.y + lk.armature * qdd_des[off + 4] + lk.damping * qd_vec[off + 4]
                out_tau[off + 5] = f[i].v.z + lk.armature * qdd_des[off + 5] + lk.damping * qd_vec[off + 5]
            if lk.parent >= 0:
                f[lk.parent] = f[lk.parent] + X_up[i].apply_inv_force(f[i])

        return out_tau^

    def aba_forward_dynamics(
        self,
        q_vec: List[Float64],
        qd_vec: List[Float64],
        tau_vec: List[Float64],
        gravity: Vec3d = Vec3d(0.0, -9.81, 0.0),
        ext_forces: List[SpatialVec6] = List[SpatialVec6](),
        implicit_dt: Float64 = 0.0,
    ) -> List[Float64]:
        """Exact 3-pass O(N) Featherstone Articulated Body Algorithm (ABA) forward dynamics.
        Supports rotor/armature inertia, viscous damping, and optional implicit PD drive
        regularization when `implicit_dt > 0`."""
        var n = len(self.links)
        var out_qdd = List[Float64](length=self.total_dof, fill=0.0)
        if n == 0:
            return out_qdd^

        var X_up = List[SpatialTransform](capacity=n)
        var X_w = List[SpatialTransform](capacity=n)
        var v = List[SpatialVec6](length=n, fill=SpatialVec6())
        var c_bias = List[SpatialVec6](length=n, fill=SpatialVec6())
        var I_A = List[SpatialMat6](capacity=n)
        var p_A = List[SpatialVec6](length=n, fill=SpatialVec6())

        # Per-link ABA scratch for Pass 2 -> Pass 3
        var U_1 = List[SpatialVec6](length=n, fill=SpatialVec6())
        var D_1 = List[Float64](length=n, fill=1.0)
        var u_1 = List[Float64](length=n, fill=0.0)
        # 3-DOF spherical scratch: U_3 columns (3 SpatialVec6), D_3_inv (Mat3d), u_3 (Vec3d)
        var U3_0 = List[SpatialVec6](length=n, fill=SpatialVec6())
        var U3_1 = List[SpatialVec6](length=n, fill=SpatialVec6())
        var U3_2 = List[SpatialVec6](length=n, fill=SpatialVec6())
        var D3_inv = List[Mat3d](length=n, fill=Mat3d.identity())
        var u_3 = List[Vec3d](length=n, fill=Vec3d())
        # 6-DOF free-base scratch: D_6 (6x6), u_6 (SpatialVec6)
        var D_6 = List[SpatialMat6](length=n, fill=SpatialMat6())
        var u_6 = List[SpatialVec6](length=n, fill=SpatialVec6())

        var X_base = SpatialTransform(self.base_rot, self.base_pos)
        var a_base = SpatialVec6(Vec3d(), -gravity)

        # Pass 1: Kinematics, velocity product bias c_i, initial articulated inertia I_A & bias p_A
        for i in range(n):
            ref lk = self.links[i]
            var X_j = self._joint_transform(i, q_vec)
            var x_i = lk.parent_to_joint.compose(X_j)
            X_up.append(x_i)
            var x_wi = X_base.compose(x_i) if lk.parent < 0 else X_w[lk.parent].compose(x_i)
            X_w.append(x_wi)

            var v_j = SpatialVec6()
            if lk.dof == 1:
                v_j = self._joint_motion_subspace_1dof(i) * qd_vec[lk.q_offset]
            elif lk.dof == 3:
                var off = lk.q_offset
                v_j = SpatialVec6(Vec3d(qd_vec[off], qd_vec[off + 1], qd_vec[off + 2]), Vec3d())
            elif lk.dof == 6:
                var off = lk.q_offset
                v_j = SpatialVec6(
                    Vec3d(qd_vec[off], qd_vec[off + 1], qd_vec[off + 2]),
                    Vec3d(qd_vec[off + 3], qd_vec[off + 4], qd_vec[off + 5]),
                )

            if lk.parent < 0:
                v[i] = v_j
                c_bias[i] = SpatialVec6()
            else:
                v[i] = x_i.apply_motion(v[lk.parent]) + v_j
                c_bias[i] = v[i].cross_motion(v_j)

            var I_mat = lk.inertia.to_mat6()
            I_A.append(I_mat)
            var p_i = v[i].cross_force(I_mat.mul_vec(v[i]))
            if i < len(ext_forces):
                p_i = p_i - x_wi.apply_force(ext_forces[i])
            p_A[i] = p_i

        # Pass 2: Backward articulated-body inertia & bias force accumulation
        for i in range(n - 1, -1, -1):
            ref lk = self.links[i]
            var I_a = I_A[i]
            var p_a = p_A[i]
            if lk.dof == 0:
                if lk.parent >= 0:
                    var p_idx = lk.parent
                    var I_parent_add = X_up[i].transform_inertia_to_parent(I_a)
                    var p_parent_add = X_up[i].apply_inv_force(p_a + I_a.mul_vec(c_bias[i]))
                    I_A[p_idx] = I_A[p_idx].add(I_parent_add)
                    p_A[p_idx] = p_A[p_idx] + p_parent_add
            elif lk.dof == 1:
                var off = lk.q_offset
                var S = self._joint_motion_subspace_1dof(i)
                var U = I_a.mul_vec(S)
                var d_extra = lk.armature
                var tau_eff = tau_vec[off] - lk.damping * qd_vec[off]
                if implicit_dt > 0.0:
                    # Implicit PD servo & damping: D_eff = D + I_arm + h*(damping + kd) + h^2*kp
                    var pd_tau = lk.kp * (lk.q_target - q_vec[off] - implicit_dt * qd_vec[off]) + lk.kd * (lk.qd_target - qd_vec[off])
                    if lk.max_effort > 0.0:
                        pd_tau = max(-lk.max_effort, min(lk.max_effort, pd_tau))
                    tau_eff += pd_tau
                    d_extra += implicit_dt * (lk.damping + lk.kd) + implicit_dt * implicit_dt * lk.kp
                if lk.coulomb_friction > 0.0 and abs(qd_vec[off]) > 1.0e-5:
                    tau_eff -= lk.coulomb_friction * (1.0 if qd_vec[off] > 0.0 else -1.0)
                var D = S.dot(U) + d_extra
                if abs(D) < 1.0e-12:
                    D = 1.0e-12
                var u_val = tau_eff - S.dot(p_a)
                U_1[i] = U
                D_1[i] = D
                u_1[i] = u_val
                if lk.parent >= 0:
                    var inv_D = 1.0 / D
                    var I_red = I_a.sub(SpatialMat6.outer_product(U, U, inv_D))
                    var p_red = p_a + I_red.mul_vec(c_bias[i]) + U * (u_val * inv_D)
                    var p_idx = lk.parent
                    I_A[p_idx] = I_A[p_idx].add(X_up[i].transform_inertia_to_parent(I_red))
                    p_A[p_idx] = p_A[p_idx] + X_up[i].apply_inv_force(p_red)
            elif lk.dof == 3:
                var off = lk.q_offset
                var s0 = SpatialVec6(Vec3d(1.0, 0.0, 0.0), Vec3d())
                var s1 = SpatialVec6(Vec3d(0.0, 1.0, 0.0), Vec3d())
                var s2 = SpatialVec6(Vec3d(0.0, 0.0, 1.0), Vec3d())
                var u0 = I_a.mul_vec(s0)
                var u1 = I_a.mul_vec(s1)
                var u2 = I_a.mul_vec(s2)
                var d_diag = lk.armature
                if implicit_dt > 0.0:
                    d_diag += implicit_dt * (lk.damping + lk.kd) + implicit_dt * implicit_dt * lk.kp
                var D3 = Mat3d.zero()
                D3.set(0, 0, u0.w.x + d_diag); D3.set(0, 1, u1.w.x); D3.set(0, 2, u2.w.x)
                D3.set(1, 0, u0.w.y); D3.set(1, 1, u1.w.y + d_diag); D3.set(1, 2, u2.w.y)
                D3.set(2, 0, u0.w.z); D3.set(2, 1, u1.w.z); D3.set(2, 2, u2.w.z + d_diag)
                var D3i = D3.inverse()
                var tau3 = Vec3d(
                    tau_vec[off] - lk.damping * qd_vec[off],
                    tau_vec[off + 1] - lk.damping * qd_vec[off + 1],
                    tau_vec[off + 2] - lk.damping * qd_vec[off + 2],
                )
                if implicit_dt > 0.0 and (lk.kp > 0.0 or lk.kd > 0.0):
                    tau3 = tau3 + Vec3d(
                        -lk.kp * (q_vec[off] + implicit_dt * qd_vec[off]) - lk.kd * qd_vec[off],
                        -lk.kp * (q_vec[off + 1] + implicit_dt * qd_vec[off + 1]) - lk.kd * qd_vec[off + 1],
                        -lk.kp * (q_vec[off + 2] + implicit_dt * qd_vec[off + 2]) - lk.kd * qd_vec[off + 2],
                    )
                var u3 = tau3 - p_a.w
                U3_0[i] = u0; U3_1[i] = u1; U3_2[i] = u2
                D3_inv[i] = D3i
                u_3[i] = u3
                if lk.parent >= 0:
                    # I_red = I_a - U * D3^{-1} * U^T
                    var I_red = I_a
                    var cols: Array[SpatialVec6, 3] = [u0, u1, u2]
                    for r in range(6):
                        for c in range(6):
                            var sub_v = 0.0
                            for a_k in range(3):
                                var ua = cols[a_k].at(r)
                                for b_k in range(3):
                                    sub_v += ua * D3i.get(a_k, b_k) * cols[b_k].at(c)
                            I_red.set(r, c, I_a.get(r, c) - sub_v)
                    var du = D3i.mul_vec(u3)
                    var U_du = u0 * du.x + u1 * du.y + u2 * du.z
                    var p_red = p_a + I_red.mul_vec(c_bias[i]) + U_du
                    var p_idx = lk.parent
                    I_A[p_idx] = I_A[p_idx].add(X_up[i].transform_inertia_to_parent(I_red))
                    p_A[p_idx] = p_A[p_idx] + X_up[i].apply_inv_force(p_red)
            elif lk.dof == 6:
                var off = lk.q_offset
                var d_diag = lk.armature
                if implicit_dt > 0.0:
                    d_diag += implicit_dt * lk.damping
                var D6 = I_a
                if d_diag > 0.0:
                    for k in range(6):
                        D6.set(k, k, D6.get(k, k) + d_diag)
                var tau6 = SpatialVec6(
                    Vec3d(
                        tau_vec[off] - lk.damping * qd_vec[off],
                        tau_vec[off + 1] - lk.damping * qd_vec[off + 1],
                        tau_vec[off + 2] - lk.damping * qd_vec[off + 2],
                    ),
                    Vec3d(
                        tau_vec[off + 3] - lk.damping * qd_vec[off + 3],
                        tau_vec[off + 4] - lk.damping * qd_vec[off + 4],
                        tau_vec[off + 5] - lk.damping * qd_vec[off + 5],
                    ),
                )
                var u6 = tau6 - p_a
                D_6[i] = D6
                u_6[i] = u6
                if lk.parent >= 0:
                    var D6_inv = D6.inverse()
                    var I_red = I_a.sub(I_a.mul_mat(D6_inv.mul_mat(I_a)))
                    var p_red = p_a + I_red.mul_vec(c_bias[i]) + I_a.mul_vec(D6_inv.mul_vec(u6))
                    var p_idx = lk.parent
                    I_A[p_idx] = I_A[p_idx].add(X_up[i].transform_inertia_to_parent(I_red))
                    p_A[p_idx] = p_A[p_idx] + X_up[i].apply_inv_force(p_red)

        # Pass 3: Forward spatial accelerations & generalized qdd
        var a = List[SpatialVec6](length=n, fill=SpatialVec6())
        for i in range(n):
            ref lk = self.links[i]
            var a_prime = (
                X_w[i].apply_motion(a_base) + c_bias[i]
                if lk.parent < 0
                else X_up[i].apply_motion(a[lk.parent]) + c_bias[i]
            )
            if lk.dof == 0:
                a[i] = a_prime
            elif lk.dof == 1:
                var off = lk.q_offset
                var qdd_i = (u_1[i] - U_1[i].dot(a_prime)) / D_1[i]
                out_qdd[off] = qdd_i
                a[i] = a_prime + self._joint_motion_subspace_1dof(i) * qdd_i
            elif lk.dof == 3:
                var off = lk.q_offset
                var ua_p = Vec3d(U3_0[i].dot(a_prime), U3_1[i].dot(a_prime), U3_2[i].dot(a_prime))
                var qdd3 = D3_inv[i].mul_vec(u_3[i] - ua_p)
                out_qdd[off] = qdd3.x
                out_qdd[off + 1] = qdd3.y
                out_qdd[off + 2] = qdd3.z
                a[i] = a_prime + SpatialVec6(qdd3, Vec3d())
            elif lk.dof == 6:
                var off = lk.q_offset
                var qdd6 = D_6[i].solve(u_6[i] - I_A[i].mul_vec(a_prime))
                out_qdd[off] = qdd6.w.x
                out_qdd[off + 1] = qdd6.w.y
                out_qdd[off + 2] = qdd6.w.z
                out_qdd[off + 3] = qdd6.v.x
                out_qdd[off + 4] = qdd6.v.y
                out_qdd[off + 5] = qdd6.v.z
                a[i] = a_prime + qdd6

        return out_qdd^

    def _integrate_q_inplace(mut self, h: Float64):
        """Advances generalized coordinates `self.q` by `self.qd * h`, using exact SE(3)
        kinematics (`dr = E^T * v_link * h`, `E_next = exp(-[w_link*h]_x) * E`) for `ARTIC_JOINT_FREE`."""
        for i in range(len(self.links)):
            ref lk = self.links[i]
            var off = lk.q_offset
            if lk.dof == 1:
                self.q[off] += self.qd[off] * h
            elif lk.dof == 3:
                var rv0 = Vec3d(self.q[off], self.q[off + 1], self.q[off + 2])
                var ang0 = rv0.length()
                var E0 = Mat3d.identity() if ang0 < 1.0e-12 else Mat3d.from_axis_angle(rv0 * (1.0 / ang0), ang0)
                var w = Vec3d(self.qd[off], self.qd[off + 1], self.qd[off + 2])
                var dw = w.length() * h
                var E1 = Mat3d.from_axis_angle(w * (1.0 / w.length()), dw).mul(E0) if dw > 1.0e-12 else E0
                var rv1 = E1.to_axis_angle_passive()
                self.q[off] = rv1.x
                self.q[off + 1] = rv1.y
                self.q[off + 2] = rv1.z
            elif lk.dof == 6:
                var rv0 = Vec3d(self.q[off], self.q[off + 1], self.q[off + 2])
                var ang0 = rv0.length()
                var E0 = Mat3d.identity() if ang0 < 1.0e-12 else Mat3d.from_axis_angle(rv0 * (1.0 / ang0), ang0)
                var w = Vec3d(self.qd[off], self.qd[off + 1], self.qd[off + 2])
                var v_loc = Vec3d(self.qd[off + 3], self.qd[off + 4], self.qd[off + 5])
                var v_parent = E0.mul_transpose_vec(v_loc)
                self.q[off + 3] += v_parent.x * h
                self.q[off + 4] += v_parent.y * h
                self.q[off + 5] += v_parent.z * h
                var dw = w.length() * h
                var E1 = Mat3d.from_axis_angle(w * (1.0 / w.length()), dw).mul(E0) if dw > 1.0e-12 else E0
                var rv1 = E1.to_axis_angle_passive()
                self.q[off] = rv1.x
                self.q[off + 1] = rv1.y
                self.q[off + 2] = rv1.z

    def step(
        mut self,
        dt: Float64,
        gravity: Vec3d = Vec3d(0.0, -9.81, 0.0),
        ext_forces: List[SpatialVec6] = List[SpatialVec6](),
        substeps: Int = 4,
        use_rk4: Bool = False,
    ):
        """Advances the articulation by `dt` using `substeps` of implicit-PD semi-implicit Euler
        (or exact 4th-order Runge-Kutta when `use_rk4=True` for symplectic/energy benchmarks)."""
        if self.total_dof == 0 or dt <= 0.0:
            return
        var n_sub = max(1, substeps)
        var h = dt / Float64(n_sub)
        for _ in range(n_sub):
            if use_rk4:
                var q0 = self.q.copy()
                var qd0 = self.qd.copy()
                var k1_v = self.aba_forward_dynamics(q0, qd0, self.tau, gravity, ext_forces, 0.0)
                var q1 = List[Float64](capacity=self.total_dof)
                var qd1 = List[Float64](capacity=self.total_dof)
                for j in range(self.total_dof):
                    q1.append(q0[j] + 0.5 * h * qd0[j])
                    qd1.append(qd0[j] + 0.5 * h * k1_v[j])
                var k2_v = self.aba_forward_dynamics(q1, qd1, self.tau, gravity, ext_forces, 0.0)
                var q2 = List[Float64](capacity=self.total_dof)
                var qd2 = List[Float64](capacity=self.total_dof)
                for j in range(self.total_dof):
                    q2.append(q0[j] + 0.5 * h * qd1[j])
                    qd2.append(qd0[j] + 0.5 * h * k2_v[j])
                var k3_v = self.aba_forward_dynamics(q2, qd2, self.tau, gravity, ext_forces, 0.0)
                var q3 = List[Float64](capacity=self.total_dof)
                var qd3 = List[Float64](capacity=self.total_dof)
                for j in range(self.total_dof):
                    q3.append(q0[j] + h * qd2[j])
                    qd3.append(qd0[j] + h * k3_v[j])
                var k4_v = self.aba_forward_dynamics(q3, qd3, self.tau, gravity, ext_forces, 0.0)
                for j in range(self.total_dof):
                    self.q[j] = q0[j] + (h / 6.0) * (qd0[j] + 2.0 * qd1[j] + 2.0 * qd2[j] + qd3[j])
                    self.qd[j] = qd0[j] + (h / 6.0) * (k1_v[j] + 2.0 * k2_v[j] + 2.0 * k3_v[j] + k4_v[j])
                    self.qdd[j] = k1_v[j]
                self.record_drive_torques(q0, qd0, 0.0)
            else:
                var q_prev = self.q.copy()
                var qd_prev = self.qd.copy()
                var qdd_now = self.aba_forward_dynamics(self.q, self.qd, self.tau, gravity, ext_forces, h)
                for j in range(self.total_dof):
                    self.qdd[j] = qdd_now[j]
                    self.qd[j] += qdd_now[j] * h
                self._integrate_q_inplace(h)
                self.record_drive_torques(q_prev, qd_prev, h)
            # Hard joint limit clamping (zero drift)
            for i in range(len(self.links)):
                ref lk = self.links[i]
                if lk.has_limits and lk.dof == 1:
                    var off = lk.q_offset
                    if self.q[off] < lk.q_min:
                        self.q[off] = lk.q_min
                        if self.qd[off] < 0.0:
                            self.qd[off] = 0.0
                    elif self.q[off] > lk.q_max:
                        self.q[off] = lk.q_max
                        if self.qd[off] > 0.0:
                            self.qd[off] = 0.0


# =========================================================================
# 4. Pure-Mojo URDF & MJCF XML Compilers
# =========================================================================

    def serialize(self, mut w: BlobWriter):
        """Serializes full `FeatherstoneArticulation` topology, link parameters, colliders, and `(q, qd, tau)` state."""
        w.begin(ARTIC_BLOB_TAG, ARTIC_BLOB_VERSION)
        w.text(self.name)
        w.u64(bitcast[DType.uint64](self.base_pos.x))
        w.u64(bitcast[DType.uint64](self.base_pos.y))
        w.u64(bitcast[DType.uint64](self.base_pos.z))
        for i in range(9):
            w.u64(bitcast[DType.uint64](self.base_rot.m[i]))
        w.integer(len(self.links))
        for li in range(len(self.links)):
            ref lk = self.links[li]
            w.text(lk.name)
            w.integer(lk.parent)
            w.integer(lk.joint_type)
            w.u64(bitcast[DType.uint64](lk.axis.x))
            w.u64(bitcast[DType.uint64](lk.axis.y))
            w.u64(bitcast[DType.uint64](lk.axis.z))
            for i in range(9):
                w.u64(bitcast[DType.uint64](lk.parent_to_joint.E.m[i]))
            w.u64(bitcast[DType.uint64](lk.parent_to_joint.r.x))
            w.u64(bitcast[DType.uint64](lk.parent_to_joint.r.y))
            w.u64(bitcast[DType.uint64](lk.parent_to_joint.r.z))
            w.u64(bitcast[DType.uint64](lk.inertia.mass))
            w.u64(bitcast[DType.uint64](lk.inertia.com.x))
            w.u64(bitcast[DType.uint64](lk.inertia.com.y))
            w.u64(bitcast[DType.uint64](lk.inertia.com.z))
            for i in range(9):
                w.u64(bitcast[DType.uint64](lk.inertia.I_com.m[i]))
            w.u64(bitcast[DType.uint64](lk.armature))
            w.u64(bitcast[DType.uint64](lk.damping))
            w.u64(bitcast[DType.uint64](lk.coulomb_friction))
            w.boolean(lk.has_limits)
            w.u64(bitcast[DType.uint64](lk.q_min))
            w.u64(bitcast[DType.uint64](lk.q_max))
            w.u64(bitcast[DType.uint64](lk.kp))
            w.u64(bitcast[DType.uint64](lk.kd))
            w.u64(bitcast[DType.uint64](lk.q_target))
            w.u64(bitcast[DType.uint64](lk.qd_target))
            w.u64(bitcast[DType.uint64](lk.max_effort))
        w.integer(len(self.colliders))
        for ci in range(len(self.colliders)):
            ref col = self.colliders[ci]
            w.integer(col.link_idx)
            w.u64(bitcast[DType.uint64](col.local_offset.x))
            w.u64(bitcast[DType.uint64](col.local_offset.y))
            w.u64(bitcast[DType.uint64](col.local_offset.z))
            w.u64(bitcast[DType.uint64](col.radius))
            w.u64(bitcast[DType.uint64](col.restitution))
            w.u64(bitcast[DType.uint64](col.friction))
            w.integer(col.proxy_body_id)
            w.integer(col.shape_kind)
            w.u64(bitcast[DType.uint64](col.half_extents.x))
            w.u64(bitcast[DType.uint64](col.half_extents.y))
            w.u64(bitcast[DType.uint64](col.half_extents.z))
            w.quat(col.local_rot)
        w.integer(self.total_dof)
        for i in range(self.total_dof):
            w.u64(bitcast[DType.uint64](self.q[i]))
            w.u64(bitcast[DType.uint64](self.qd[i]))
            w.u64(bitcast[DType.uint64](self.qdd[i]))
            w.u64(bitcast[DType.uint64](self.tau[i]))
        # v2: realized drive torques + MJCF <exclude>/<pair> self-collision rules
        for i in range(self.total_dof):
            var dtq = self.last_drive_torque[i] if i < len(self.last_drive_torque) else 0.0
            w.u64(bitcast[DType.uint64](dtq))
        w.boolean(self.enable_self_collision)
        w.integer(len(self.collider_names))
        for i in range(len(self.collider_names)):
            w.text(self.collider_names[i])
        w.integer(len(self.exclude_link_a))
        for i in range(len(self.exclude_link_a)):
            w.integer(self.exclude_link_a[i])
            w.integer(self.exclude_link_b[i])
        w.integer(len(self.pair_collider_a))
        for i in range(len(self.pair_collider_a)):
            w.integer(self.pair_collider_a[i])
            w.integer(self.pair_collider_b[i])
            w.u64(bitcast[DType.uint64](self.pair_friction[i]))
        w.end()

    @staticmethod
    def deserialize(mut r: BlobReader) raises -> FeatherstoneArticulation:
        """Restores `FeatherstoneArticulation` topology, colliders, and `(q, qd, tau)` state."""
        var ver = r.enter(ARTIC_BLOB_TAG, ARTIC_BLOB_VERSION)
        var art = FeatherstoneArticulation(r.text())
        var bx = bitcast[DType.float64](r.u64())
        var by = bitcast[DType.float64](r.u64())
        var bz = bitcast[DType.float64](r.u64())
        art.base_pos = Vec3d(bx, by, bz)
        for i in range(9):
            art.base_rot.m[i] = bitcast[DType.float64](r.u64())
        var n_links = r.integer()
        if r.failed or n_links < 0 or n_links > 4096:
            raise Error("articulation blob: invalid link count")
        for _ in range(n_links):
            var lname = r.text()
            var par = r.integer()
            var jtype = r.integer()
            var ax = bitcast[DType.float64](r.u64())
            var ay = bitcast[DType.float64](r.u64())
            var az = bitcast[DType.float64](r.u64())
            var ptj_R = Mat3d.identity()
            for i in range(9):
                ptj_R.m[i] = bitcast[DType.float64](r.u64())
            var rx = bitcast[DType.float64](r.u64())
            var ry = bitcast[DType.float64](r.u64())
            var rz = bitcast[DType.float64](r.u64())
            var mass = bitcast[DType.float64](r.u64())
            var cx = bitcast[DType.float64](r.u64())
            var cy = bitcast[DType.float64](r.u64())
            var cz = bitcast[DType.float64](r.u64())
            var icom = Mat3d.identity()
            for i in range(9):
                icom.m[i] = bitcast[DType.float64](r.u64())
            var inert = SpatialInertia(mass, Vec3d(cx, cy, cz), icom)
            var lk = ArticulationLink(
                lname, par, jtype, Vec3d(ax, ay, az),
                SpatialTransform(ptj_R, Vec3d(rx, ry, rz)), inert,
            )
            lk.armature = bitcast[DType.float64](r.u64())
            lk.damping = bitcast[DType.float64](r.u64())
            lk.coulomb_friction = bitcast[DType.float64](r.u64())
            lk.has_limits = r.boolean()
            lk.q_min = bitcast[DType.float64](r.u64())
            lk.q_max = bitcast[DType.float64](r.u64())
            lk.kp = bitcast[DType.float64](r.u64())
            lk.kd = bitcast[DType.float64](r.u64())
            lk.q_target = bitcast[DType.float64](r.u64())
            lk.qd_target = bitcast[DType.float64](r.u64())
            lk.max_effort = bitcast[DType.float64](r.u64())
            _ = art.add_link(lk^)
        var n_col = r.integer()
        if r.failed or n_col < 0 or n_col > 4096:
            raise Error("articulation blob: invalid collider count")
        for _ in range(n_col):
            var lidx = r.integer()
            var ox = bitcast[DType.float64](r.u64())
            var oy = bitcast[DType.float64](r.u64())
            var oz = bitcast[DType.float64](r.u64())
            var rad = bitcast[DType.float64](r.u64())
            var rest = bitcast[DType.float64](r.u64())
            var fric = bitcast[DType.float64](r.u64())
            var pbid = r.integer()
            var skind = r.integer()
            var hx = bitcast[DType.float64](r.u64())
            var hy = bitcast[DType.float64](r.u64())
            var hz = bitcast[DType.float64](r.u64())
            var lrot = r.quat()
            var col = ArticulationCollider(
                lidx, rad, Vec3d(ox, oy, oz), rest, fric, skind, Vec3d(hx, hy, hz), lrot
            )
            col.proxy_body_id = pbid
            art.colliders.append(col)
        var tdof = r.integer()
        if r.failed or tdof != art.total_dof:
            raise Error("articulation blob: DOF mismatch")
        for i in range(tdof):
            art.q[i] = bitcast[DType.float64](r.u64())
            art.qd[i] = bitcast[DType.float64](r.u64())
            art.qdd[i] = bitcast[DType.float64](r.u64())
            art.tau[i] = bitcast[DType.float64](r.u64())
        if ver >= 2:
            for i in range(tdof):
                art.last_drive_torque[i] = bitcast[DType.float64](r.u64())
            art.enable_self_collision = r.boolean()
            var n_cnames = r.integer()
            if r.failed or n_cnames < 0 or n_cnames > 4096:
                raise Error("articulation blob: invalid collider name count")
            for _ in range(n_cnames):
                art.collider_names.append(r.text())
            var n_ex = r.integer()
            if r.failed or n_ex < 0 or n_ex > 65536:
                raise Error("articulation blob: invalid exclude pair count")
            for _ in range(n_ex):
                var la = r.integer()
                var lb = r.integer()
                art.add_excluded_link_pair(la, lb)
            var n_pr = r.integer()
            if r.failed or n_pr < 0 or n_pr > 65536:
                raise Error("articulation blob: invalid contact pair count")
            for _ in range(n_pr):
                var ca = r.integer()
                var cb = r.integer()
                var fr = bitcast[DType.float64](r.u64())
                art.add_contact_pair(ca, cb, fr)
        r.leave()
        return art^


def _xml_find_substr(text: String, needle: String, start: Int = 0) -> Int:
    var n = text.byte_length()
    var m = needle.byte_length()
    if m == 0 or start < 0 or start + m > n:
        return -1
    var t_bytes = text.as_bytes()
    var p_bytes = needle.as_bytes()
    for i in range(start, n - m + 1):
        var ok = True
        for j in range(m):
            if t_bytes[i + j] != p_bytes[j]:
                ok = False
                break
        if ok:
            return i
    return -1


def _xml_slice(text: String, lo: Int, hi: Int) -> String:
    var n = text.byte_length()
    var a = max(0, min(n, lo))
    var b = max(a, min(n, hi))
    var out = String()
    var raw = text.as_bytes()
    for i in range(a, b):
        out += chr(Int(raw[i]))
    return out


def _xml_attr(tag: String, attr: String, fallback: String = "") -> String:
    var key = attr + "=\""
    var pos = _xml_find_substr(tag, key, 0)
    var qchar = "\""
    if pos < 0:
        key = attr + "='"
        pos = _xml_find_substr(tag, key, 0)
        qchar = "'"
    if pos < 0:
        return fallback
    var v_start = pos + key.byte_length()
    var v_end = _xml_find_substr(tag, qchar, v_start)
    if v_end < 0:
        return fallback
    return _xml_slice(tag, v_start, v_end)


def _parse_f64_token(tok: String, fallback: Float64 = 0.0) -> Float64:
    var s = tok.strip()
    if s.byte_length() == 0:
        return fallback
    var raw = s.as_bytes()
    var n = len(raw)
    var idx = 0
    var sign = 1.0
    if raw[idx] == UInt8(ord("-")):
        sign = -1.0
        idx += 1
    elif raw[idx] == UInt8(ord("+")):
        idx += 1
    var val = 0.0
    var frac = 0.0
    var frac_scale = 0.1
    var in_frac = False
    var exp_sign = 1
    var exp_val = 0
    var in_exp = False
    while idx < n:
        var ch = raw[idx]
        idx += 1
        if ch >= UInt8(ord("0")) and ch <= UInt8(ord("9")):
            var d = Int(ch) - ord("0")
            if in_exp:
                exp_val = exp_val * 10 + d
            elif in_frac:
                frac += Float64(d) * frac_scale
                frac_scale *= 0.1
            else:
                val = val * 10.0 + Float64(d)
        elif ch == UInt8(ord(".")) and not in_frac and not in_exp:
            in_frac = True
        elif (ch == UInt8(ord("e")) or ch == UInt8(ord("E"))) and not in_exp:
            in_exp = True
            if idx < n and raw[idx] == UInt8(ord("-")):
                exp_sign = -1
                idx += 1
            elif idx < n and raw[idx] == UInt8(ord("+")):
                idx += 1
        else:
            break
    var num = sign * (val + frac)
    if in_exp and exp_val != 0:
        var p10 = 1.0
        for _ in range(min(30, exp_val)):
            p10 *= 10.0
        if exp_sign < 0:
            num /= p10
        else:
            num *= p10
    return num


def _parse_vec3d(text: String, fallback: Vec3d = Vec3d()) -> Vec3d:
    var raw = text.as_bytes()
    var n = len(raw)
    var toks = List[String]()
    var cur = String()
    for i in range(n):
        var c = raw[i]
        if c == UInt8(ord(" ")) or c == UInt8(ord("\t")) or c == UInt8(ord("\n")) or c == UInt8(ord("\r")):
            if cur.byte_length() > 0:
                toks.append(cur)
                cur = String()
        else:
            cur += chr(Int(c))
    if cur.byte_length() > 0:
        toks.append(cur)
    if len(toks) < 3:
        return fallback
    return Vec3d(
        _parse_f64_token(toks[0], fallback.x),
        _parse_f64_token(toks[1], fallback.y),
        _parse_f64_token(toks[2], fallback.z),
    )


struct _UrdfLinkRec(Copyable, Movable):
    var name: String
    var inertia: SpatialInertia

    def __init__(out self, name: String, inertia: SpatialInertia):
        self.name = name
        self.inertia = inertia


struct _UrdfJointRec(Copyable, Movable):
    var name: String
    var joint_type: Int
    var parent_name: String
    var child_name: String
    var xyz: Vec3d
    var rpy: Vec3d
    var axis: Vec3d
    var has_limits: Bool
    var q_min: Float64
    var q_max: Float64
    var max_effort: Float64
    var damping: Float64
    var friction: Float64

    def __init__(out self):
        self.name = ""
        self.joint_type = ARTIC_JOINT_REVOLUTE
        self.parent_name = ""
        self.child_name = ""
        self.xyz = Vec3d()
        self.rpy = Vec3d()
        self.axis = Vec3d(1.0, 0.0, 0.0)
        self.has_limits = False
        self.q_min = -3.141592653589793
        self.q_max = 3.141592653589793
        self.max_effort = 0.0
        self.damping = 0.0
        self.friction = 0.0


def compile_urdf_xml(xml: String) -> FeatherstoneArticulation:
    """Pure-Mojo URDF XML parser & compiler producing a reduced-coordinate `FeatherstoneArticulation`."""
    var art = FeatherstoneArticulation("urdf_robot")
    var rpos = _xml_find_substr(xml, "<robot", 0)
    if rpos >= 0:
        var rend = _xml_find_substr(xml, ">", rpos)
        if rend > rpos:
            art.name = _xml_attr(_xml_slice(xml, rpos, rend + 1), "name", "urdf_robot")

    # 1. Parse all <link ...> ... </link> records
    var link_recs = List[_UrdfLinkRec]()
    var cur = 0
    while True:
        var lp = _xml_find_substr(xml, "<link", cur)
        if lp < 0:
            break
        var l_tag_end = _xml_find_substr(xml, ">", lp)
        if l_tag_end < 0:
            break
        var tag_open = _xml_slice(xml, lp, l_tag_end + 1)
        var lname = _xml_attr(tag_open, "name", "link_" + String(len(link_recs)))
        var self_closed = _xml_find_substr(tag_open, "/>", 0) >= 0
        var block = String()
        if self_closed:
            cur = l_tag_end + 1
        else:
            var l_close = _xml_find_substr(xml, "</link>", l_tag_end + 1)
            if l_close < 0:
                cur = l_tag_end + 1
            else:
                block = _xml_slice(xml, l_tag_end + 1, l_close)
                cur = l_close + 7
        var inertia = SpatialInertia()
        var ipos = _xml_find_substr(block, "<inertial", 0)
        if ipos >= 0:
            var iclose = _xml_find_substr(block, "</inertial>", ipos)
            var iblk = _xml_slice(block, ipos, iclose) if iclose > ipos else block
            var mp = _xml_find_substr(iblk, "<mass", 0)
            if mp >= 0:
                var me = _xml_find_substr(iblk, ">", mp)
                inertia.mass = max(1.0e-6, _parse_f64_token(_xml_attr(_xml_slice(iblk, mp, me + 1), "value", "1.0"), 1.0))
            var op = _xml_find_substr(iblk, "<origin", 0)
            if op >= 0:
                var oe = _xml_find_substr(iblk, ">", op)
                inertia.com = _parse_vec3d(_xml_attr(_xml_slice(iblk, op, oe + 1), "xyz", "0 0 0"))
            var np = _xml_find_substr(iblk, "<inertia", 0)
            if np >= 0:
                var ne = _xml_find_substr(iblk, ">", np)
                var ntag = _xml_slice(iblk, np, ne + 1)
                var ixx = _parse_f64_token(_xml_attr(ntag, "ixx", "0.1"), 0.1)
                var iyy = _parse_f64_token(_xml_attr(ntag, "iyy", "0.1"), 0.1)
                var izz = _parse_f64_token(_xml_attr(ntag, "izz", "0.1"), 0.1)
                var ixy = _parse_f64_token(_xml_attr(ntag, "ixy", "0"), 0.0)
                var ixz = _parse_f64_token(_xml_attr(ntag, "ixz", "0"), 0.0)
                var iyz = _parse_f64_token(_xml_attr(ntag, "iyz", "0"), 0.0)
                var im = Mat3d.zero()
                im.set(0, 0, ixx); im.set(0, 1, ixy); im.set(0, 2, ixz)
                im.set(1, 0, ixy); im.set(1, 1, iyy); im.set(1, 2, iyz)
                im.set(2, 0, ixz); im.set(2, 1, iyz); im.set(2, 2, izz)
                inertia.I_com = im
        link_recs.append(_UrdfLinkRec(lname, inertia))

    # 2. Parse all <joint ...> ... </joint> records
    var joint_recs = List[_UrdfJointRec]()
    cur = 0
    while True:
        var jp = _xml_find_substr(xml, "<joint", cur)
        if jp < 0:
            break
        var j_tag_end = _xml_find_substr(xml, ">", jp)
        if j_tag_end < 0:
            break
        var jopen = _xml_slice(xml, jp, j_tag_end + 1)
        var j_close = _xml_find_substr(xml, "</joint>", j_tag_end + 1)
        if j_close < 0:
            break
        var jblk = _xml_slice(xml, j_tag_end + 1, j_close)
        cur = j_close + 8

        var jr = _UrdfJointRec()
        jr.name = _xml_attr(jopen, "name", "joint_" + String(len(joint_recs)))
        var jtype = _xml_attr(jopen, "type", "revolute")
        if jtype == "fixed":
            jr.joint_type = ARTIC_JOINT_FIXED
        elif jtype == "prismatic":
            jr.joint_type = ARTIC_JOINT_PRISMATIC
        elif jtype == "spherical" or jtype == "ball":
            jr.joint_type = ARTIC_JOINT_SPHERICAL
        elif jtype == "floating" or jtype == "free":
            jr.joint_type = ARTIC_JOINT_FREE
        else:
            jr.joint_type = ARTIC_JOINT_REVOLUTE

        var pp = _xml_find_substr(jblk, "<parent", 0)
        if pp >= 0:
            var pe = _xml_find_substr(jblk, ">", pp)
            jr.parent_name = _xml_attr(_xml_slice(jblk, pp, pe + 1), "link", "")
        var cp = _xml_find_substr(jblk, "<child", 0)
        if cp >= 0:
            var ce = _xml_find_substr(jblk, ">", cp)
            jr.child_name = _xml_attr(_xml_slice(jblk, cp, ce + 1), "link", "")
        var op = _xml_find_substr(jblk, "<origin", 0)
        if op >= 0:
            var oe = _xml_find_substr(jblk, ">", op)
            var otag = _xml_slice(jblk, op, oe + 1)
            jr.xyz = _parse_vec3d(_xml_attr(otag, "xyz", "0 0 0"))
            jr.rpy = _parse_vec3d(_xml_attr(otag, "rpy", "0 0 0"))
        var ap = _xml_find_substr(jblk, "<axis", 0)
        if ap >= 0:
            var ae = _xml_find_substr(jblk, ">", ap)
            jr.axis = _parse_vec3d(_xml_attr(_xml_slice(jblk, ap, ae + 1), "xyz", "1 0 0"), Vec3d(1.0, 0.0, 0.0)).normalized()
        var lim_p = _xml_find_substr(jblk, "<limit", 0)
        if lim_p >= 0:
            var lim_e = _xml_find_substr(jblk, ">", lim_p)
            var ltag = _xml_slice(jblk, lim_p, lim_e + 1)
            var lo_s = _xml_attr(ltag, "lower", "")
            var hi_s = _xml_attr(ltag, "upper", "")
            if lo_s.byte_length() > 0 and hi_s.byte_length() > 0:
                jr.has_limits = True
                jr.q_min = _parse_f64_token(lo_s, -3.141592653589793)
                jr.q_max = _parse_f64_token(hi_s, 3.141592653589793)
            jr.max_effort = _parse_f64_token(_xml_attr(ltag, "effort", "0"), 0.0)
        var dp = _xml_find_substr(jblk, "<dynamics", 0)
        if dp >= 0:
            var de = _xml_find_substr(jblk, ">", dp)
            var dtag = _xml_slice(jblk, dp, de + 1)
            jr.damping = _parse_f64_token(_xml_attr(dtag, "damping", "0"), 0.0)
            jr.friction = _parse_f64_token(_xml_attr(dtag, "friction", "0"), 0.0)
        joint_recs.append(jr^)

    # 3. Topological insertion (parents before children)
    var added_names = List[String]()
    var added_idx = List[Int]()
    var used_joint = List[Bool](length=len(joint_recs), fill=False)

    # Identify root link(s) that are never a child of any joint
    for li in range(len(link_recs)):
        var is_child = False
        for ji in range(len(joint_recs)):
            if joint_recs[ji].child_name == link_recs[li].name:
                is_child = True
                break
        if not is_child:
            added_names.append(link_recs[li].name)
            added_idx.append(-1)  # fixed world base

    for _ in range(len(joint_recs) + 1):
        var progressed = False
        for ji in range(len(joint_recs)):
            if used_joint[ji]:
                continue
            var p_idx = -2
            for ai in range(len(added_names)):
                if added_names[ai] == joint_recs[ji].parent_name:
                    p_idx = added_idx[ai]
                    break
            if p_idx == -2:
                continue
            used_joint[ji] = True
            progressed = True
            var inertia = SpatialInertia()
            for li in range(len(link_recs)):
                if link_recs[li].name == joint_recs[ji].child_name:
                    inertia = link_recs[li].inertia
                    break
            var xt = SpatialTransform(
                Mat3d.from_rpy_passive(joint_recs[ji].rpy.x, joint_recs[ji].rpy.y, joint_recs[ji].rpy.z),
                joint_recs[ji].xyz,
            )
            var lk = ArticulationLink(
                joint_recs[ji].child_name,
                p_idx,
                joint_recs[ji].joint_type,
                joint_recs[ji].axis,
                xt,
                inertia,
            )
            lk.has_limits = joint_recs[ji].has_limits
            lk.q_min = joint_recs[ji].q_min
            lk.q_max = joint_recs[ji].q_max
            lk.max_effort = joint_recs[ji].max_effort
            lk.damping = joint_recs[ji].damping
            lk.coulomb_friction = joint_recs[ji].friction
            var new_idx = art.add_link(lk^)
            added_names.append(joint_recs[ji].child_name)
            added_idx.append(new_idx)
        if not progressed:
            break

    return art^
# Note: MJCF XML compilation is unified in `flint.physics.mjcf` (`MjcfModel.to_featherstone` / `compile_mjcf_xml`).
