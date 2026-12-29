"""Prisma Studio RGB8 maps, analytic cubic noise and atmospheric plume."""
from std.math import abs, floor, sqrt, cos, exp, sin
from flint.assets.image import srgb_u8_to_linear
from flint.platform.os import read_bytes, file_size
from flint.core.math import Vec3
from flint.prisma.geometry import require, mul, unit

comptime FP = Pointer[Float32, MutAnyOrigin]


def read_int(data: List[UInt8], mut pos: Int) raises -> Int:
    while pos < len(data) and data[pos] <= 32:
        pos += 1
    var x = 0
    while pos < len(data) and data[pos] >= 48 and data[pos] <= 57:
        x = x * 10 + Int(data[pos]) - 48
        pos += 1
        require(x <= 4096, "Texture too large")
    require(x > 0 and pos < len(data) and data[pos] <= 32, "Bad PPM dimensions")
    return x


def load_map(
    path: String, color: Bool, mut maps: List[Float32], mut cache: Dict[String, Int]
) raises -> Int:
    var key = String(color) + path
    if key in cache:
        return cache[key]
    require(
        path.find("\x00").or_else(-1) < 0 and 0 < file_size(path) <= 128 * 1048576,
        "Invalid texture " + path,
    )
    var data = read_bytes(path)
    require(len(data) >= 11 and data[0] == 80 and data[1] == 54 and data[2] <= 32, "Expected P6 texture")
    var pos = 2
    var w = read_int(data, pos)
    var h = read_int(data, pos)
    require(
        read_int(data, pos) == 255 and data[pos] == 10 and len(data) == pos + 1 + 3 * w * h,
        "Invalid RGB8 texture",
    )
    var offset = len(maps)
    require(offset + 2 + 3 * w * h <= 3 * 16777216 + 2048, "Texture budget exceeded")
    cache[key] = offset
    maps.append(Float32(w))
    maps.append(Float32(h))
    for i in range(pos + 1, len(data)):
        maps.append(srgb_u8_to_linear(Int(data[i])) if color else Float32(data[i]) / 255)
    return offset


def texel(b: FP, at: Int, p: Vec3, plane: Int, scale: Float32) -> Vec3:
    var w = Int(b[unsafe_offset=at])
    var h = Int(b[unsafe_offset=at + 1])
    var u = 0.5 + (p.y if plane == 2 else p.x) / scale
    var v = 0.5 - (p.y if plane == 0 else p.z) / scale
    var x = (u - floor(u)) * Float32(w) - 0.5
    var y = (v - floor(v)) * Float32(h) - 0.5
    var fx = x - floor(x)
    var fy = y - floor(y)
    var i = Int(floor(x)) + w
    var j = Int(floor(y)) + h
    var c = Vec3()
    comptime for dy in range(2):
        comptime for dx in range(2):
            var index = at + 2 + 3 * (((j + dy) % h) * w + (i + dx) % w)
            var s = (fx if dx == 1 else 1 - fx) * (fy if dy == 1 else 1 - fy)
            c = c + Vec3(b[unsafe_offset=index], b[unsafe_offset=index + 1], b[unsafe_offset=index + 2]) * s
    return c


def hash32(var x: UInt32) -> UInt32:
    x = (x ^ (x >> 16)) * 0x7FEB352D
    x = (x ^ (x >> 15)) * 0x846CA68B
    return x ^ (x >> 16)


def corner(x: Int, y: Int, z: Int) -> Float32:
    var key = UInt32(x) * 73856093 + UInt32(y) * 19349663 + UInt32(z) * 83492791
    return Float32(hash32(key) >> 8) * (2.0 / 16777216.0) - 1


def mix(a: Float32, b: Float32, t: Float32) -> Float32:
    return a + (b - a) * t


def field(p: Vec3, mut grad: Vec3) -> Float32:
    var x = Int(floor(p.x))
    var y = Int(floor(p.y))
    var z = Int(floor(p.z))
    var d = p - Vec3(Float32(x), Float32(y), Float32(z))
    var t = mul(mul(d, d), Vec3(3, 3, 3) - d * 2)
    var slope = mul(d, Vec3(1, 1, 1) - d) * 6
    var a = corner(x, y, z)
    var b = corner(x + 1, y, z)
    var c = corner(x, y + 1, z)
    var e = corner(x + 1, y + 1, z)
    var f = corner(x, y, z + 1)
    var g = corner(x + 1, y, z + 1)
    var h = corner(x, y + 1, z + 1)
    var l = corner(x + 1, y + 1, z + 1)
    var A = mix(a, b, t.x)
    var B = mix(c, e, t.x)
    var C = mix(f, g, t.x)
    var D = mix(h, l, t.x)
    var base = mix(A, B, t.y)
    var top = mix(C, D, t.y)
    grad = mul(
        slope,
        Vec3(mix(mix(b - a, e - c, t.y), mix(g - f, l - h, t.y), t.z), mix(B - A, D - C, t.z), top - base),
    )
    return mix(base, top, t.z)


def noise(p: Vec3) -> Float32:
    var grad = Vec3()
    return field(p, grad)


def ease(a: Float32, b: Float32, x: Float32) -> Float32:
    var s = max(Float32(0), min(Float32(1), (x - a) / (b - a)))
    return s * s * (3 - 2 * s)


def vapor(b: FP, o: Vec3, d: Vec3, dist: Float32, bg: Vec3) -> Vec3:
    var base = Vec3(b[unsafe_offset=40], b[unsafe_offset=41], b[unsafe_offset=42])
    var height = b[unsafe_offset=43]
    var seconds = b[unsafe_offset=45]
    var delta = (o - base) * (1 / height) - Vec3(0, 0.5, 0)
    var mid = -delta.dot(d)
    var close = delta + d * mid
    var reach = 0.43 - close.dot(close)
    if reach <= 0:
        return bg
    var start = max(Float32(0), mid - sqrt(reach))
    var stop = min(dist / height, mid + sqrt(reach))
    if stop <= start:
        return bg
    var step = (stop - start) / 24
    var depth: Float32 = 0
    for i in range(24):
        var p = delta + d * (start + (Float32(i) + 0.5) * step) + Vec3(0, 0.5, 0)
        var y = p.y
        if y <= 0 or y >= 1:
            continue
        var drift = y - 0.46 * seconds
        p.x -= 0.13 * y * sin(7 * drift + seconds)
        p.z += 0.08 * y * cos(9 * drift)
        var r = 0.16 + 0.08 * y
        var d2 = (p.x * p.x + p.z * p.z) / (r * r)
        if d2 > 4:
            continue
        var q = Vec3(p.x * 10, drift * 3.5, p.z * 10)
        var n = max(Float32(0), min(Float32(1), 0.48 + noise(q) + 0.4 * noise(q * 2.4)))
        depth += ease(0, 0.13, y) * ease(1, 0.18, y) * ease(4, 2, d2) * exp(-d2) * n * n
    return bg + (Vec3(0.84, 0.9, 0.98) - bg) * (1 - exp(-depth * step * b[unsafe_offset=44]))
