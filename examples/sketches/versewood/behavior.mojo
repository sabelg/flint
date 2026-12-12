"""Walk the grove in any order. Each word releases its own garden and moths."""
from std.math import max, min, sqrt
from flint.core.detmath import (
    det_cos as cos,
    det_sin as sin,
    det_atan2 as atan2,
)
from flint.sketch.browser_lights import set_sun_shadow
from flint.sketch.browser import (
    find_draw,
    set_position,
    set_rotation,
    set_scale,
    state_get as get,
    state_set as put,
    state_get_int as handle,
    state_set_int as bind,
)
from grove import fox_pivot, ground, pond, site_x, site_z

comptime X = 1
comptime Z = 2
comptime INPUT_X = 3
comptime INPUT_Z = 4
comptime WORDS = 5
comptime YAW = 6
comptime WALK = 9
comptime EASE = 10
comptime POLLEN = 40
comptime FOX = 34
comptime SHADOW = 23
comptime FLOWERS = 24
comptime MOTHS = 27
comptime SEEDS = 30


def reset():
    put(X, 0)
    put(Z, 7.2)
    put(YAW, 1.10)
    put(WORDS, 0)
    put(INPUT_X, 0)
    put(INPUT_Z, 0)
    put(WALK, 0)
    for i in range(3):
        put(EASE + i, 0)


def init():
    if get(0) > 0:
        return
    _ = set_sun_shadow(0, 1.2, 0, 17, 0.50)
    bind(FOX + 0, find_draw("Grove fox 0"))
    bind(FOX + 1, find_draw("Grove fox 1"))
    bind(FOX + 2, find_draw("Grove fox 2"))
    bind(FOX + 3, find_draw("Grove fox 3"))
    bind(FOX + 4, find_draw("Grove fox 4"))
    bind(FOX + 5, find_draw("Grove fox 5"))
    bind(SHADOW, find_draw("Fox shadow"))
    bind(POLLEN, find_draw("Pollen 0"))
    bind(POLLEN + 1, find_draw("Pollen 1"))
    bind(POLLEN + 2, find_draw("Pollen 2"))
    bind(FLOWERS, find_draw("Wildflowers 0"))
    bind(FLOWERS + 1, find_draw("Wildflowers 1"))
    bind(FLOWERS + 2, find_draw("Wildflowers 2"))
    bind(MOTHS, find_draw("Moths 0"))
    bind(MOTHS + 1, find_draw("Moths 1"))
    bind(MOTHS + 2, find_draw("Moths 2"))
    bind(SEEDS, find_draw("Word seed 0"))
    bind(SEEDS + 1, find_draw("Word seed 1"))
    bind(SEEDS + 2, find_draw("Word seed 2"))
    reset()
    put(0, 1)


@export("flint_control")
def control(key: Int32, value: Float32) abi("C"):
    init()
    if key == 0:
        reset()
    if key == 1:
        put(INPUT_X, max(Float32(-1), min(Float32(1), value)))
    if key == 2:
        put(INPUT_Z, max(Float32(-1), min(Float32(1), value)))


@export("flint_read")
def read(key: Int32) abi("C") -> Float32:
    if key >= 0 and key <= 12:
        return get(Int(key))
    return 0


def walkable(x: Float32, z: Float32) -> Bool:
    for i in range(3):
        if (x - site_x(i)) ** 2 + (z - site_z(i)) ** 2 < 0.71:
            return False
    return (
        x >= -10.5 and x <= 11.4 and z >= -9 and z <= 10 and pond(x, z) > 1.04
    )


@export("flint_frame")
def frame(dt: Float32, time: Float32) abi("C"):
    init()
    var step = max(Float32(0), min(dt, 0.065))
    var dx = get(INPUT_X)
    var dz = get(INPUT_Z)
    var length = sqrt(dx * dx + dz * dz)
    var x = get(X)
    var z = get(Z)
    var yaw = get(YAW)
    if length > 0.015:
        var k = step * 4.5 / max(Float32(1), length)
        if walkable(x + dx * k, z):
            x += dx * k
        if walkable(x, z + dz * k):
            z += dz * k
        yaw += atan2(sin(atan2(dx, dz) - yaw), cos(atan2(dx, dz) - yaw)) * min(
            Float32(1), step * 13
        )
        put(YAW, yaw)
    put(X, x)
    put(Z, z)
    var words = Int(get(WORDS))
    var h = ground(x, z)
    var gait = get(WALK) + length * step * 13
    put(WALK, gait)
    var bob = abs(sin(gait)) * 0.055 * length
    var degrees = yaw * 57.29578
    var cy = cos(yaw)
    var sy = sin(yaw)
    for i in range(6):
        var pivot = fox_pivot(i)
        var px = x + cy * pivot.x + sy * pivot.z
        var pz = z - sy * pivot.x + cy * pivot.z
        var py = h + pivot.y + bob
        var pitch: Float32 = 0
        var aim = degrees
        if i == 1:
            # The brush hangs from the rump; an idle wave becomes a wider sweep in motion.
            aim += sin(time * 1.64) * 6 + length * sin(gait * 0.5) * 11
            pitch = sin(time * 2.3) * 2 + length * cos(gait) * 4
        elif i >= 2:
            # The two diagonal pairs alternate, swinging about their own hip/shoulder.
            var sign = Float32(1 if i == 2 or i == 5 else -1)
            var stride = sign * sin(gait) * length
            pitch = -stride * 25
            py += max(Float32(0), sign * cos(gait)) * length * 0.065
        set_position(handle(FOX + i), px, py, pz)
        set_rotation(handle(FOX + i), pitch, aim, 0)
    set_position(handle(SHADOW), x, h + 0.055, z)
    set_rotation(handle(SHADOW), 0, degrees, 0)
    for i in range(3):
        var u = site_x(i)
        var v = site_z(i)
        var y = ground(u, v)
        var bit = 1 << i
        if not (words & bit) and (x - u) ** 2 + (z - v) ** 2 < 2.1904:
            words |= bit
            put(WORDS, Float32(words))
        var growth = get(EASE + i)
        if words & bit:
            growth = min(Float32(1), growth + step * 0.52)
        put(EASE + i, growth)
        # The whole patch unfolds from its cairn, then the moths circle above it.
        var flower = handle(FLOWERS + i)
        var moth = handle(MOTHS + i)
        var seed = handle(SEEDS + i)
        var s = max(Float32(0.001), growth * (2 - growth))
        set_scale(flower, s, s, s)
        set_position(flower, u, y - (1 - growth) * 0.42, v)
        set_rotation(moth, 0, 9.5 * time + 60 * Float32(i), 0)
        set_scale(
            moth, s, max(Float32(0.001), s * (0.83 + 0.17 * cos(time * 4.6))), s
        )
        set_position(
            moth, u, y - 0.6 + 0.78 * growth + 0.15 * sin(time * 1.6), v
        )
        var rise = 1 - growth
        set_position(
            seed,
            u,
            y + 1.12 + 0.11 * sin(time * 2 + Float32(i)) + growth * 0.95,
            v,
        )
        set_scale(
            seed,
            max(Float32(0.001), rise),
            max(Float32(0.001), rise),
            max(Float32(0.001), rise),
        )
        set_rotation(seed, 0, time * 41, 0)
        var pollen = handle(POLLEN + i)
        var lift = max(Float32(0), sin(growth * 3.1415926))
        var radius = Float32(0.2) + 2.4 * growth
        if growth <= 0 or growth >= 1:
            radius = 0.001
        set_scale(pollen, radius, max(Float32(0.001), lift * 1.55), radius)
        set_position(pollen, u, y + 0.25 + growth * 0.91, v)
        set_rotation(pollen, 0, growth * 67, 0)
