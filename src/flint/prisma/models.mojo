"""Procedural subjects from Prisma's Knot, Atelier and Berry POP examples."""
from std.math import abs, sin, cos, sqrt, exp, pow
from flint.core.math import Vec3
from flint.prisma.geometry import PI, Solid, unit, require


def curve(t: Float32) -> Vec3:
    return Vec3(sin(t) + 2 * sin(2 * t), cos(t) - 2 * cos(2 * t), -sin(3 * t))


def trefoil(radius: Float32 = 56, rings: Int = 256, sides: Int = 48) raises -> Solid:
    require(radius > 0 and 12 <= rings <= 512 and 3 <= sides <= 256)
    var m = Solid()
    for i in range(rings):
        var t = 2 * PI * Float32(i) / Float32(rings)
        var center = curve(t) * (radius / 0.56)
        var tangent = unit(curve(t + 0.001) - curve(t - 0.001))
        var u = unit(tangent.cross(Vec3(0, 0, 1)))
        var v = tangent.cross(u)
        for j in range(sides):
            var a = 2 * PI * Float32(j) / Float32(sides)
            var n = u * cos(a) + v * sin(a)
            m.vertex(center + n * radius, n)
    for i in range(rings):
        var row = i * sides
        var nxt = (i + 1) % rings * sides
        for j in range(sides):
            var k = (j + 1) % sides
            m.quad(row + j, row + k, nxt + k, nxt + j)
    m.check(2 * rings * sides)
    return m^


@fieldwise_init
struct Section(Copyable, ImplicitlyCopyable, Movable):
    var y: Float32
    var x: Float32
    var z: Float32
    var corner: Float32
    var radial: Float32
    var vertical: Float32


def shell(
    rows: List[Section], quarter: Int = 24, flutes: Int = 0, relief: Float32 = 0, open_base: Bool = False
) raises -> Solid:
    require(2 <= quarter <= 512 and len(rows) >= 2 and len(rows) * quarter <= 250000 and flutes >= 0)
    var m = Solid()
    var n = quarter * 4
    for row in rows:
        require(row.corner > abs(relief) and row.corner <= min(row.x, row.z), "Invalid shell profile")
        var circle = row.corner == row.x and row.corner == row.z
        for i in range(n):
            var side = i // quarter
            var u = Float32(i % quarter) / Float32(quarter if circle else quarter - 1)
            var a = (Float32(side) + u) * PI * 0.5
            var c = cos(a)
            var s = sin(a)
            var x = (row.x - row.corner) * Float32(-1 if side == 1 or side == 2 else 1)
            var z = (row.z - row.corner) * Float32(-1 if side >= 2 else 1)
            var radius = row.corner + relief * cos(a * Float32(flutes))
            var slope = -relief * Float32(flutes) * sin(a * Float32(flutes)) / radius
            m.vertex(
                Vec3(x + radius * c, row.y, z + radius * s),
                unit(Vec3(row.radial * (c + slope * s), row.vertical, row.radial * (s - slope * c))),
            )
    for j in range(len(rows) - 1):
        m.band(j * n, (j + 1) * n, n)
    for side in range(Int(open_base), 2):
        var start = (len(rows) - 1) * n * side
        var sign = 2 * side - 1
        var center = len(m.points)
        m.vertex(Vec3(0, m.points[start].y, 0), Vec3(0, Float32(sign), 0))
        for j in range(n):
            m.face(center, start + j, start + (j + n - sign) % n)
    return m^


def atelier(kind: String) raises -> Solid:
    var rows = List[Section]()
    if kind == "lens":
        for j in range(1, 128):
            var a = PI * (Float32(j) / 128 - 0.5)
            var r = 129 * cos(a)
            rows.append(Section(148 + 129 * sin(a), r, r, r, cos(a), sin(a)))
        return shell(rows, 48)
    if kind == "meniscus":
        return shell(
            [
                Section(183.5, 95.8, 46.8, 21.8, -0.8, 0.6),
                Section(181.7, 94.9, 45.9, 20.9, -0.25, 1),
                Section(181.5, 93.6, 44.6, 19.6, 0, 1),
            ],
            open_base=True,
        )
    require(kind == "bottle" or kind == "cavity")
    var inner = kind == "cavity"
    var inset: Float32 = 9.2 if inner else 0
    var base: Float32 = 23.5 if inner else 0
    var top: Float32 = 203.5 if inner else 214
    for end in range(2):
        var b: Float32 = 16.5 if end else 8.2
        for i in range(10):
            var a = (Float32(end - 1) + Float32(i) / 9) * PI * 0.5
            var d = inset + b * (1 - cos(a))
            var y = (top - b if end else base + b) + b * sin(a)
            rows.append(Section(y, 105 - d, 56 - d, 31 - d, cos(a), sin(a)))
    return shell(rows)


def fluted(r: Float32, h: Float32, edge: Float32, ribs: Int) raises -> Solid:
    require(edge > 0 and 2 * edge < h and edge < r and ribs <= 256)
    var rows = List[Section]()
    for end in range(2):
        for j in range(6):
            var a = (Float32(end - 1) + Float32(j) / 5) * PI * 0.5
            var radius = r - edge * (1 - cos(a))
            var y = Float32(end) * h + edge * (Float32(1 - 2 * end) + sin(a))
            rows.append(Section(y, radius, radius, radius, cos(a), sin(a)))
    return shell(rows, 2 * ribs if ribs > 0 else 32, ribs, Float32(0.13) if ribs > 0 else Float32(0))


def patch(mut m: Solid, start: Int, cols: Int, rows: Int, loop: Bool = True):
    var stride = cols + Int(not loop)
    for j in range(rows):
        for i in range(cols):
            var a = start + j * stride + i
            var b = start + j * stride + (i + 1) % stride
            m.face(a, a + stride, b)
            m.face(b, a + stride, b + stride)


def normals(mut m: Solid):
    for i in range(0, len(m.indices), 3):
        var a = m.points[m.indices[i]]
        var n = (m.points[m.indices[i + 1]] - a).cross(m.points[m.indices[i + 2]] - a)
        for j in range(3):
            var k = m.indices[i + j]
            m.normals[k] = m.normals[k] + n
    for i in range(len(m.points)):
        var n = m.normals[i]
        m.normals[i] = unit(n) if n.dot(n) > 1e-14 else unit(m.points[i])


@fieldwise_init
struct Pit(Copyable, ImplicitlyCopyable, Movable):
    var p: Vec3
    var right: Vec3
    var n: Vec3
    var up: Vec3
    var size: Float32


def ruby(t: Float32, a: Float32) -> Vec3:
    var c = cos(t)
    var r = 246 * max(Float32(0), sin(t)) * (1 + 0.395 * c)
    return Vec3(r * sin(a), 270 * c - 26 - 21 * exp(-18 * t * t), 0.93 * r * cos(a))


def frame(t: Float32, a: Float32) -> Pit:
    var p = ruby(t, a)
    var right = unit(Vec3(cos(a), 0, -0.93 * sin(a)))
    var up = unit(ruby(t - 0.0001, a) - ruby(t + 0.0001, a))
    var n = unit(right.cross(up))
    return Pit(p, right, n, n.cross(right), min(Float32(1), 1.38 - 0.22 * t))


def strawberry(part: String) -> Solid:
    var m = Solid()
    if part == "crown":
        for j in range(7):
            var start = len(m.points)
            var a = 2 * PI * Float32(j) / 7
            var front = cos(a)
            var length = 201 + 6 * front + 12 * sin(a) * sin(a)
            for y in range(47):
                var v = Float32(y) / 46
                var s = max(Float32(0), sin(PI * v))
                var d = length * v
                var width = (51 + 8 * front) * pow(s, Float32(0.82)) * (1.35 - 0.57 * v)
                for i in range(31):
                    var x = Float32(i) / 15 - 1
                    var w = width * x
                    var level = (
                        225
                        + s * (41 - 7 * front)
                        + (-21 - 9 * front) * v * v
                        - 14 * x * x * s
                        + 4 * exp(-x * x * 60) * s
                    )
                    m.vertex(Vec3(sin(a) * d + front * w, level, front * d - sin(a) * w), Vec3())
            patch(m, start, 30, 46, False)
        var start = len(m.points)
        for y in range(41):
            var v = Float32(y) / 40
            var r = (21 - 7 * v) * sqrt(min(Float32(1), 15 * (1 - v)))
            for i in range(32):
                var a = 2 * PI * Float32(i) / 32
                m.vertex(Vec3(36 * v * v + r * sin(a), 214 + 101 * v, 9 * v + r * cos(a)), Vec3())
        patch(m, start, 32, 40)
        normals(m)
        return m^
    var angles: List[Float32] = [0.54, 0.83, 1.09, 1.34, 1.59, 1.84, 2.1, 2.37, 2.66]
    var counts = [14, 18, 20, 20, 18, 16, 14, 11, 7]
    var pits = List[Pit]()
    for i in range(len(counts)):
        for j in range(counts[i]):
            pits.append(frame(angles[i], 2 * PI * (Float32(j) + Float32(i % 2) * 0.5) / Float32(counts[i])))
    if part == "pips":
        for q in pits:
            var start = len(m.points)
            for y in range(17):
                var t = PI * Float32(y) / 16
                var h = cos(t)
                var r = max(Float32(0), sin(t)) * (1 + 0.23 * h)
                for i in range(20):
                    var a = 2 * PI * Float32(i) / 20
                    var p = (
                        q.p
                        + q.n * (q.size * (-6.35 + 2.75 * h * h + 5.1 * r * cos(a)))
                        + q.up * (q.size * h * 12)
                        + q.right * (q.size * r * 6.25 * sin(a))
                    )
                    m.vertex(p, Vec3())
            patch(m, start, 20, 16)
    else:
        for y in range(289):
            var t = PI * Float32(y) / 288
            var near = List[Pit]()
            for q in pits:
                if abs(q.p.y - ruby(t, 0).y) < 48:
                    near.append(q)
            for i in range(384):
                var f = frame(t, 2 * PI * Float32(i) / 384)
                var depth: Float32 = 0
                for q in near:
                    var delta = f.p - q.p
                    if delta.dot(delta) > 2304:
                        continue
                    var x = delta.dot(q.right) / 20
                    var z = delta.dot(q.up) / 27
                    var h = (x * x + z * z) / (q.size * q.size)
                    depth += q.size * (7.4 * exp(-1.43 * h) - 1.3 * exp(-2.35 * (h - 1.13) * (h - 1.13)))
                m.vertex(f.p - f.n * depth, Vec3())
        patch(m, 0, 384, 288)
    normals(m)
    return m^


def raspberry() -> Solid:
    var centers = List[Vec3]()
    var radii = List[Float32]()
    centers.append(Vec3(30, 191, 0))
    radii.append(63)
    centers.append(Vec3(100, 180, 10))
    radii.append(71)
    centers.append(Vec3(167, 132, 0))
    radii.append(71)
    centers.append(Vec3(202, 60, 0))
    radii.append(67)
    centers.append(Vec3(193, -26, 5))
    radii.append(72)
    centers.append(Vec3(188, -91, -6))
    radii.append(72)
    centers.append(Vec3(157, -138, 0))
    radii.append(68)
    centers.append(Vec3(106, -188, 0))
    radii.append(62)
    centers.append(Vec3(38, -206, 4))
    radii.append(63)
    centers.append(Vec3(-20, -198, 2))
    radii.append(70)
    centers.append(Vec3(-77, -164, 6))
    radii.append(77)
    centers.append(Vec3(-146, -113, 0))
    radii.append(78)
    centers.append(Vec3(-187, -53, 0))
    radii.append(73)
    centers.append(Vec3(-197, 27, 2))
    radii.append(73)
    centers.append(Vec3(-165, 93, 0))
    radii.append(73)
    centers.append(Vec3(-72, 152, 0))
    radii.append(73)
    centers.append(Vec3(-71, 149, 121))
    radii.append(83)
    centers.append(Vec3(32, 194, 113))
    radii.append(76)
    centers.append(Vec3(103, 179, 104))
    radii.append(79)
    centers.append(Vec3(170, 82, 116))
    radii.append(77)
    centers.append(Vec3(192, -34, 103))
    radii.append(78)
    centers.append(Vec3(105, -162, 105))
    radii.append(80)
    centers.append(Vec3(-75, -156, 114))
    radii.append(88)
    centers.append(Vec3(-109, -92, 161))
    radii.append(89)
    centers.append(Vec3(-132, 8, 155))
    radii.append(85)
    centers.append(Vec3(-187, 25, 84))
    radii.append(82)
    centers.append(Vec3(-157, 86, 93))
    radii.append(80)
    centers.append(Vec3(-180, -55, 84))
    radii.append(80)
    centers.append(Vec3(-26, -188, 97))
    radii.append(78)
    centers.append(Vec3(43, -191, 97))
    radii.append(73)
    centers.append(Vec3(85, 118, 167))
    radii.append(84)
    centers.append(Vec3(151, 42, 164))
    radii.append(87)
    centers.append(Vec3(-11, 37, 205))
    radii.append(86)
    centers.append(Vec3(32, -51, 208))
    radii.append(91)
    centers.append(Vec3(70, -126, 164))
    radii.append(91)
    centers.append(Vec3(-71, 149, -121))
    radii.append(83)
    centers.append(Vec3(32, 194, -113))
    radii.append(76)
    centers.append(Vec3(103, 179, -104))
    radii.append(79)
    centers.append(Vec3(170, 82, -116))
    radii.append(77)
    centers.append(Vec3(192, -34, -103))
    radii.append(78)
    centers.append(Vec3(105, -162, -105))
    radii.append(80)
    centers.append(Vec3(-75, -156, -114))
    radii.append(88)
    centers.append(Vec3(-109, -92, -161))
    radii.append(89)
    centers.append(Vec3(-132, 8, -155))
    radii.append(85)
    centers.append(Vec3(-187, 25, -84))
    radii.append(82)
    centers.append(Vec3(-157, 86, -93))
    radii.append(80)
    centers.append(Vec3(-180, -55, -84))
    radii.append(80)
    centers.append(Vec3(-26, -188, -97))
    radii.append(78)
    centers.append(Vec3(43, -191, -97))
    radii.append(73)
    centers.append(Vec3(85, 118, -167))
    radii.append(84)
    centers.append(Vec3(151, 42, -164))
    radii.append(87)
    centers.append(Vec3(-11, 37, -205))
    radii.append(86)
    centers.append(Vec3(32, -51, -208))
    radii.append(91)
    centers.append(Vec3(70, -126, -164))
    radii.append(91)
    var m = Solid()
    for i in range(len(centers)):
        var c = centers[i]
        var r = radii[i]
        var near = List[Vec3]()
        var limits = List[Float32]()
        for j in range(len(centers)):
            var v = centers[j] - c
            var d = v.length()
            if d > 0 and d < 2.1 * r:
                near.append(unit(v))
                limits.append((d + r - radii[j]) * 0.5 + 12)
        var start = len(m.points)
        for y in range(53):
            var t = PI * Float32(y) / 52
            var s = max(Float32(0), sin(t))
            for j in range(72):
                var angle = 2 * PI * Float32(j) / 72
                var a = Vec3(-cos(angle) * s, cos(t), sin(angle) * s)
                var radius = r * (
                    1 + 0.019 * sin(a.x * 4 + Float32(i)) * cos(a.y * 4 - Float32(i)) + 0.022 * a.y * a.x
                )
                for k in range(len(near)):
                    var dot = a.dot(near[k])
                    if dot < 0.08:
                        continue
                    var plane = limits[k] / dot
                    var b = max(Float32(0), 41 - abs(radius - plane))
                    radius = min(radius, plane) - b * b / 164
                m.vertex(c + a * radius, Vec3())
        patch(m, start, 72, 52)
    normals(m)
    return m^
