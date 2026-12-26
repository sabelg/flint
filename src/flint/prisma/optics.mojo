"""Unpolarized dielectric interfaces and Beer-Lambert attenuation."""
from std.math import sqrt, exp
from flint.core.math import Vec3
from flint.prisma.geometry import unit


@fieldwise_init
struct Split(Copyable, ImplicitlyCopyable, Movable):
    var transmitted: Vec3
    var reflection: Float32


def dielectric(d: Vec3, n: Vec3, source: Float32, target: Float32) -> Split:
    if source == target:
        return Split(d, 0)
    var ci = min(Float32(1), max(Float32(0), -d.dot(n)))
    var eta = source / target
    var k = 1 - eta * eta * (1 - ci * ci)
    if k <= 0:
        return Split(Vec3(), 1)
    var ct = sqrt(k)
    var rs = (source * ci - target * ct) / (source * ci + target * ct)
    var rp = (source * ct - target * ci) / (source * ct + target * ci)
    return Split(unit(d * eta + n * (eta * ci - ct)), min(Float32(1), 0.5 * (rs * rs + rp * rp)))


def transmit(absorption: Vec3, distance: Float32) -> Vec3:
    var v = absorption * (-distance)
    return Vec3(exp(v.x), exp(v.y), exp(v.z))
