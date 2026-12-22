"""The mesh, vehicles and chase camera sample the same closed racing line."""
from std.math import sqrt
from flint.core.detmath import det_cos as cos, det_sin as sin
from flint.core.math import Vec3

comptime TAU = Float32(6.28318530718)
comptime WIDTH = Float32(8.5)


def center(t: Float32) -> Vec3:
    return Vec3(108*sin(t)+24*sin(2*t), 16+4*sin(2*t)+2*cos(3*t), 95*cos(t)+17*cos(3*t))


def tangent(t: Float32) -> Vec3:
    return Vec3(108*cos(t)+48*cos(2*t), 8*cos(2*t)-6*sin(3*t), -95*sin(t)-51*sin(3*t))


def bank(t: Float32) -> Float32:
    return .13+.15*cos(2*t)-.1*sin(3*t)


def track(t: Float32, lane: Float32, lift: Float32 = 0) -> Vec3:
    var c = center(t)
    var d = tangent(t)
    var k = lane/sqrt(d.x*d.x+d.z*d.z)
    return Vec3(c.x+d.z*k, c.y+bank(t)*lane+lift, c.z-d.x*k)


def curvature(t: Float32) -> Float32:
    var d = tangent(t)
    var xx = -108*sin(t)-96*sin(2*t)
    var zz = -95*cos(t)-153*cos(3*t)
    var n = d.x*d.x+d.z*d.z
    return (d.z*xx-d.x*zz)/(n*sqrt(n))


def pad_lane(sector: Int) -> Float32:
    return Float32(4.4) if sector%2 == 0 else Float32(-4.4)
