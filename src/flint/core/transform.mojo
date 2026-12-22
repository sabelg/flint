"""Native quaternion and 4x4 transform math for glTF, physics, and rasterization.

`Quat` and `Mat4` are unified nominal aliases to `flint.core.math.Quat` and
`flint.core.math.Mat4` so every subsystem shares a single deterministic type.
"""
from std.math import sqrt
from flint.core.detmath import det_sin, det_cos
from flint.core.math import (
    Vec3,
    Quat as MathQuat,
    Mat4 as MathMat4,
    DVec3 as MathDVec3,
    DQuat as MathDQuat,
    DMat4 as MathDMat4,
)

comptime Quat = MathQuat
comptime Mat4 = MathMat4
comptime DVec3 = MathDVec3
comptime DQuat = MathDQuat
comptime DMat4 = MathDMat4


def dtrs(translation: DVec3, rotation: DQuat, scale: DVec3) -> DMat4:
    """Double-precision TRS matrix (`translation * rotation * scale`)."""
    var result = DMat4()
    var q = rotation.normalized()
    var xx = q.x * q.x
    var yy = q.y * q.y
    var zz = q.z * q.z
    var xy = q.x * q.y
    var xz = q.x * q.z
    var yz = q.y * q.z
    var wx = q.w * q.x
    var wy = q.w * q.y
    var wz = q.w * q.z
    result.set(0, 0, (1.0 - 2.0 * (yy + zz)) * scale.x)
    result.set(0, 1, (2.0 * (xy - wz)) * scale.y)
    result.set(0, 2, (2.0 * (xz + wy)) * scale.z)
    result.set(1, 0, (2.0 * (xy + wz)) * scale.x)
    result.set(1, 1, (1.0 - 2.0 * (xx + zz)) * scale.y)
    result.set(1, 2, (2.0 * (yz - wx)) * scale.z)
    result.set(2, 0, (2.0 * (xz - wy)) * scale.x)
    result.set(2, 1, (2.0 * (yz + wx)) * scale.y)
    result.set(2, 2, (1.0 - 2.0 * (xx + yy)) * scale.z)
    result.set(0, 3, translation.x)
    result.set(1, 3, translation.y)
    result.set(2, 3, translation.z)
    return result^


def trs(translation: Vec3, rotation: Quat, scale: Vec3) -> Mat4:
    var result = Mat4()
    var q = rotation.normalized()
    var xx = q.x * q.x
    var yy = q.y * q.y
    var zz = q.z * q.z
    var xy = q.x * q.y
    var xz = q.x * q.z
    var yz = q.y * q.z
    var wx = q.w * q.x
    var wy = q.w * q.y
    var wz = q.w * q.z
    result.set(0, 0, (1.0 - 2.0 * (yy + zz)) * scale.x)
    result.set(0, 1, (2.0 * (xy - wz)) * scale.y)
    result.set(0, 2, (2.0 * (xz + wy)) * scale.z)
    result.set(1, 0, (2.0 * (xy + wz)) * scale.x)
    result.set(1, 1, (1.0 - 2.0 * (xx + zz)) * scale.y)
    result.set(1, 2, (2.0 * (yz - wx)) * scale.z)
    result.set(2, 0, (2.0 * (xz - wy)) * scale.x)
    result.set(2, 1, (2.0 * (yz + wx)) * scale.y)
    result.set(2, 2, (1.0 - 2.0 * (xx + yy)) * scale.z)
    result.set(0, 3, translation.x)
    result.set(1, 3, translation.y)
    result.set(2, 3, translation.z)
    return result^


def rotation_yaw(angle_degrees: Float32) -> Mat4:
    var angle = angle_degrees * Float32(0.01745329252)
    return trs(Vec3(), Quat(0, det_sin(angle * Float32(0.5)), 0, det_cos(angle * Float32(0.5))), Vec3(1, 1, 1))


def linear_determinant(m: Mat4) -> Float32:
    """Determinant of the upper 3x3 (negative: the transform mirrors)."""
    return (m.at(0, 0) * (m.at(1, 1) * m.at(2, 2) - m.at(1, 2) * m.at(2, 1))
            - m.at(0, 1) * (m.at(1, 0) * m.at(2, 2) - m.at(1, 2) * m.at(2, 0))
            + m.at(0, 2) * (m.at(1, 0) * m.at(2, 1) - m.at(1, 1) * m.at(2, 0)))


def inverse_transpose_vector(m: Mat4, n: Vec3) -> Vec3:
    """`n` through the inverse transpose of the upper 3x3 (cofactor matrix / determinant); for
    normal deltas such as morph-target normals. A singular matrix returns `n`."""
    var c00 = m.at(1, 1) * m.at(2, 2) - m.at(1, 2) * m.at(2, 1)
    var c01 = m.at(1, 2) * m.at(2, 0) - m.at(1, 0) * m.at(2, 2)
    var c02 = m.at(1, 0) * m.at(2, 1) - m.at(1, 1) * m.at(2, 0)
    var c10 = m.at(0, 2) * m.at(2, 1) - m.at(0, 1) * m.at(2, 2)
    var c11 = m.at(0, 0) * m.at(2, 2) - m.at(0, 2) * m.at(2, 0)
    var c12 = m.at(0, 1) * m.at(2, 0) - m.at(0, 0) * m.at(2, 1)
    var c20 = m.at(0, 1) * m.at(1, 2) - m.at(0, 2) * m.at(1, 1)
    var c21 = m.at(0, 2) * m.at(1, 0) - m.at(0, 0) * m.at(1, 2)
    var c22 = m.at(0, 0) * m.at(1, 1) - m.at(0, 1) * m.at(1, 0)
    var d = linear_determinant(m)
    if abs(d) < 1e-30:
        return n
    return Vec3((c00 * n.x + c01 * n.y + c02 * n.z) / d, (c10 * n.x + c11 * n.y + c12 * n.z) / d,
                (c20 * n.x + c21 * n.y + c22 * n.z) / d)


def transform_normal(m: Mat4, n: Vec3) -> Vec3:
    """A normal through `m`: the inverse transpose of the upper 3x3 (computed as the cofactor
    matrix times the determinant's sign), unit length. Correct under non-uniform scale and
    mirroring."""
    var c00 = m.at(1, 1) * m.at(2, 2) - m.at(1, 2) * m.at(2, 1)
    var c01 = m.at(1, 2) * m.at(2, 0) - m.at(1, 0) * m.at(2, 2)
    var c02 = m.at(1, 0) * m.at(2, 1) - m.at(1, 1) * m.at(2, 0)
    var c10 = m.at(0, 2) * m.at(2, 1) - m.at(0, 1) * m.at(2, 2)
    var c11 = m.at(0, 0) * m.at(2, 2) - m.at(0, 2) * m.at(2, 0)
    var c12 = m.at(0, 1) * m.at(2, 0) - m.at(0, 0) * m.at(2, 1)
    var c20 = m.at(0, 1) * m.at(1, 2) - m.at(0, 2) * m.at(1, 1)
    var c21 = m.at(0, 2) * m.at(1, 0) - m.at(0, 0) * m.at(1, 2)
    var c22 = m.at(0, 0) * m.at(1, 1) - m.at(0, 1) * m.at(1, 0)
    var s = Float32(-1) if linear_determinant(m) < 0 else Float32(1)
    var x = (c00 * n.x + c01 * n.y + c02 * n.z) * s
    var y = (c10 * n.x + c11 * n.y + c12 * n.z) * s
    var z = (c20 * n.x + c21 * n.y + c22 * n.z) * s
    var l = sqrt(x * x + y * y + z * z)
    if l <= 1e-20:
        return Vec3(0, 1, 0)
    return Vec3(x / l, y / l, z / l)


def affine_inverse(m: Mat4) -> Mat4:
    """Inverse of an affine transform (upper 3x3 inverted by cofactors, translation undone);
    a singular matrix returns the identity."""
    var d = linear_determinant(m)
    var out = Mat4()
    if abs(d) < 1e-30:
        return out^
    var inv = Float32(1) / d
    out.set(0, 0, (m.at(1, 1) * m.at(2, 2) - m.at(1, 2) * m.at(2, 1)) * inv)
    out.set(0, 1, (m.at(0, 2) * m.at(2, 1) - m.at(0, 1) * m.at(2, 2)) * inv)
    out.set(0, 2, (m.at(0, 1) * m.at(1, 2) - m.at(0, 2) * m.at(1, 1)) * inv)
    out.set(1, 0, (m.at(1, 2) * m.at(2, 0) - m.at(1, 0) * m.at(2, 2)) * inv)
    out.set(1, 1, (m.at(0, 0) * m.at(2, 2) - m.at(0, 2) * m.at(2, 0)) * inv)
    out.set(1, 2, (m.at(0, 2) * m.at(1, 0) - m.at(0, 0) * m.at(1, 2)) * inv)
    out.set(2, 0, (m.at(1, 0) * m.at(2, 1) - m.at(1, 1) * m.at(2, 0)) * inv)
    out.set(2, 1, (m.at(0, 1) * m.at(2, 0) - m.at(0, 0) * m.at(2, 1)) * inv)
    out.set(2, 2, (m.at(0, 0) * m.at(1, 1) - m.at(0, 1) * m.at(1, 0)) * inv)
    for r in range(3):
        out.set(r, 3, -(out.at(r, 0) * m.at(0, 3) + out.at(r, 1) * m.at(1, 3) + out.at(r, 2) * m.at(2, 3)))
    return out^


def dlinear_determinant(m: DMat4) -> Float64:
    """Determinant of the upper 3x3 of a double-precision `DMat4`."""
    return (
        m.at(0, 0) * (m.at(1, 1) * m.at(2, 2) - m.at(1, 2) * m.at(2, 1))
        - m.at(0, 1) * (m.at(1, 0) * m.at(2, 2) - m.at(1, 2) * m.at(2, 0))
        + m.at(0, 2) * (m.at(1, 0) * m.at(2, 1) - m.at(1, 1) * m.at(2, 0))
    )


def dtransform_normal(m: DMat4, n: DVec3) -> DVec3:
    """Transforms a normal through `m` using the inverse transpose of the upper 3x3 in `Float64`,
    returning a unit-length `DVec3`. Correct under non-uniform scale and mirroring."""
    var c00 = m.at(1, 1) * m.at(2, 2) - m.at(1, 2) * m.at(2, 1)
    var c01 = m.at(1, 2) * m.at(2, 0) - m.at(1, 0) * m.at(2, 2)
    var c02 = m.at(1, 0) * m.at(2, 1) - m.at(1, 1) * m.at(2, 0)
    var c10 = m.at(0, 2) * m.at(2, 1) - m.at(0, 1) * m.at(2, 2)
    var c11 = m.at(0, 0) * m.at(2, 2) - m.at(0, 2) * m.at(2, 0)
    var c12 = m.at(0, 1) * m.at(2, 0) - m.at(0, 0) * m.at(2, 1)
    var c20 = m.at(0, 1) * m.at(1, 2) - m.at(0, 2) * m.at(1, 1)
    var c21 = m.at(0, 2) * m.at(1, 0) - m.at(0, 0) * m.at(1, 2)
    var c22 = m.at(0, 0) * m.at(1, 1) - m.at(0, 1) * m.at(1, 0)
    var s = -1.0 if dlinear_determinant(m) < 0.0 else 1.0
    var x = (c00 * n.x + c01 * n.y + c02 * n.z) * s
    var y = (c10 * n.x + c11 * n.y + c12 * n.z) * s
    var z = (c20 * n.x + c21 * n.y + c22 * n.z) * s
    var l = sqrt(x * x + y * y + z * z)
    if l <= 1e-30:
        return DVec3(0.0, 1.0, 0.0)
    return DVec3(x / l, y / l, z / l)


def daffine_inverse(m: DMat4) -> DMat4:
    """Double-precision inverse of an affine `DMat4` (upper 3x3 inverted by cofactors,
    translation undone); a singular matrix returns the identity."""
    var d = dlinear_determinant(m)
    var out = DMat4()
    if abs(d) < 1e-300:
        return out^
    var inv = 1.0 / d
    out.set(0, 0, (m.at(1, 1) * m.at(2, 2) - m.at(1, 2) * m.at(2, 1)) * inv)
    out.set(0, 1, (m.at(0, 2) * m.at(2, 1) - m.at(0, 1) * m.at(2, 2)) * inv)
    out.set(0, 2, (m.at(0, 1) * m.at(1, 2) - m.at(0, 2) * m.at(1, 1)) * inv)
    out.set(1, 0, (m.at(1, 2) * m.at(2, 0) - m.at(1, 0) * m.at(2, 2)) * inv)
    out.set(1, 1, (m.at(0, 0) * m.at(2, 2) - m.at(0, 2) * m.at(2, 0)) * inv)
    out.set(1, 2, (m.at(0, 2) * m.at(1, 0) - m.at(0, 0) * m.at(1, 2)) * inv)
    out.set(2, 0, (m.at(1, 0) * m.at(2, 1) - m.at(1, 1) * m.at(2, 0)) * inv)
    out.set(2, 1, (m.at(0, 1) * m.at(2, 0) - m.at(0, 0) * m.at(2, 1)) * inv)
    out.set(2, 2, (m.at(0, 0) * m.at(1, 1) - m.at(0, 1) * m.at(1, 0)) * inv)
    for r in range(3):
        out.set(
            r,
            3,
            -(out.at(r, 0) * m.at(0, 3) + out.at(r, 1) * m.at(1, 3) + out.at(r, 2) * m.at(2, 3)),
        )
    return out^
