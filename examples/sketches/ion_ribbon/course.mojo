"""An elevated double-apex circuit, in metres. Native geometry and WASM use the same samples."""
from std.math import sqrt
from flint.core.detmath import det_sin as sin, det_cos as cos
from flint.core.math import Vec3

comptime TAU = Float32(6.28318530718)
comptime HALF_WIDTH = Float32(6.6)

def center(t: Float32) -> Vec3:
    return Vec3(100*sin(t)+23*sin(2*t+.6), 23+6*cos(2*t)+5*sin(3*t), 84*cos(t)+21*sin(2*t))

def tangent(t: Float32) -> Vec3:
    return Vec3(100*cos(t)+46*cos(2*t+.6), -12*sin(2*t)+15*cos(3*t), -84*sin(t)+42*cos(2*t))

def bank(t: Float32) -> Float32:
    return .13+.19*sin(3*t)

def lane_point(t: Float32, lane: Float32, lift: Float32=0) -> Vec3:
    var p=center(t)
    var f=tangent(t)
    var mul=lane/sqrt(f.x*f.x+f.z*f.z)
    return p+Vec3(f.z*mul,bank(t)*lane+lift,-f.x*mul)

def gate_lane(gate: Int) -> Float32:
    return Float32(-3.5) if gate%3==0 else Float32(3.5) if gate%3==1 else Float32(0)
