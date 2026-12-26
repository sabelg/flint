"""Dimensions and colors shared by the sculpture and its browser score."""
from std.math import cos, sin

comptime VANES = 25
comptime SHUTTLES = 5
comptime TAU: Float32 = 6.28318530718


def vane_palette(index: Int, warmth: Float32) -> Tuple[Float32, Float32, Float32]:
    var u = Float32(index) / Float32(VANES-1)
    if index % 6 == 0:
        return (0.84 + 0.13*warmth, 0.33 + 0.17*u, 0.082 + 0.08*u)
    var teal = Float32(0.5) + 0.5*cos(TAU*u)
    var r = 0.027 + 0.045*teal
    var g = 0.20 + 0.36*teal
    var b = 0.33 + 0.13*teal
    return (r + warmth*(0.91-r), g + warmth*(0.20-g), b + warmth*(0.055-b))


def thread_point(u: Float32) -> Tuple[Float32, Float32, Float32]:
    return (4.62*(u-0.5), 1.49 + 0.29*sin(TAU*u-0.45), -0.73 + 0.23*cos(TAU*u+0.12))


def shuttle_point(i: Int, phase: Float32) -> Tuple[Float32, Float32, Float32]:
    var u = 0.5 + 0.48*sin(phase*0.53 + TAU*Float32(i)/Float32(SHUTTLES))
    return thread_point(u)
