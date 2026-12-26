"""Moves the points of the starter page. Each point has four numbers: x, y, speed and size."""

from std.math import cos, sin


@export("points_init")
def points_init(points: Pointer[Float32, MutAnyOrigin], count: Int32) abi("C"):
    for i in range(Int(count)):
        var turn = Float32(i) * 2.399963  # golden angle: an even spread
        var radius = (Float32(i) / Float32(count)) ** 0.5
        points[unsafe_offset=i * 4] = radius * cos(turn)
        points[unsafe_offset=i * 4 + 1] = radius * sin(turn)
        points[unsafe_offset=i * 4 + 2] = 0.25 + 0.6 * (1.0 - radius)
        points[unsafe_offset=i * 4 + 3] = 0.004 + 0.006 * Float32(i % 7) / 6.0


@export("points_step")
def points_step(points: Pointer[Float32, MutAnyOrigin], count: Int32, seconds: Float32) abi("C"):
    """Turns every point around the middle, the inner ones faster."""
    for i in range(Int(count)):
        var x = points[unsafe_offset=i * 4]
        var y = points[unsafe_offset=i * 4 + 1]
        var angle = points[unsafe_offset=i * 4 + 2] * seconds
        points[unsafe_offset=i * 4] = x * cos(angle) - y * sin(angle)
        points[unsafe_offset=i * 4 + 1] = x * sin(angle) + y * cos(angle)
