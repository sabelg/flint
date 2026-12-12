"""The glade in metres, shared by the native scene and its browser simulation."""
from flint.core.math import Vec3
from flint.core.detmath import det_cos as cos, det_sin as sin


def ground(x: Float32, z: Float32) -> Float32:
    return (
        0.32 * sin(x * 0.22 + z * 0.08)
        + 0.18 * cos(z * 0.35)
        + 0.11 * sin(x * 0.52 - z * 0.23)
    )


def site_x(i: Int) -> Float32:
    if i == 0:
        return -4.4
    if i == 1:
        return 2.4
    return 8.0


def site_z(i: Int) -> Float32:
    if i == 0:
        return 2.2
    if i == 1:
        return -5.8
    return 1.5


def pond(x: Float32, z: Float32) -> Float32:
    return ((x - 6.0) / 3.5) ** 2 + ((z - 7.0) / 2.1) ** 2


def fox_pivot(part: Int) -> Vec3:
    if part == 0:
        return Vec3()
    if part == 1:
        return Vec3(0, 0.90, -0.73)
    var side = Float32(1 if part % 2 else -1)
    if part < 4:
        return Vec3(side * 0.181, 0.77, 0.38)
    return Vec3(side * 0.181, 0.80, -0.61)
