"""Prisma Portrait. Front projection, monotone profiles and image-guided fibers."""
from std.math import abs, asin, atan2, cos, sin, sqrt, exp, isfinite
from flint.core.math import Vec3
from flint.prisma.geometry import Solid, unit, perp, PI, require
from flint.prisma.textures import ease, mix, hash32, load_map
from flint.prisma.models import normals, patch


struct Reference(Movable):
    var w: Int
    var h: Int
    var pixels: List[Vec3]

    def __init__(out self, w: Int, h: Int, var pixels: List[Vec3]) raises:
        require(0 < w <= 65536 and 0 < h <= 65536 and len(pixels) == w * h, "Invalid reference size")
        self.w = w
        self.h = h
        self.pixels = pixels^

    def at(self, x: Int, y: Int) -> Vec3:
        return self.pixels[max(0, min(self.h - 1, y)) * self.w + max(0, min(self.w - 1, x))]

    def sample(self, x: Float32, y: Float32) raises -> Vec3:
        require(isfinite(x + y))
        var a = max(Float32(0), min(Float32(self.w - 1), x))
        var b = max(Float32(0), min(Float32(self.h - 1), y))
        var i = Int(a)
        var j = Int(b)
        var fx = a - Float32(i)
        var fy = b - Float32(j)
        return (self.at(i, j) * (1 - fx) + self.at(i + 1, j) * fx) * (1 - fy) + (
            self.at(i, j + 1) * (1 - fx) + self.at(i + 1, j + 1) * fx
        ) * fy

    def direction(self, x: Float32, y: Float32, guide: Vec3, radius: Int = 4) raises -> Vec3:
        var g = unit(Vec3(guide.x, guide.y, 0))
        require(isfinite(x + y) and g.dot(g) > 0.99 and 1 <= radius <= 32, "Invalid guide")
        var cx = Int(max(Float32(0), min(Float32(self.w - 1), x)))
        var cy = Int(max(Float32(0), min(Float32(self.h - 1), y)))
        var t = Vec3()
        var l = Vec3(0.2126, 0.7152, 0.0722)
        for j in range(-radius, radius + 1):
            for i in range(-radius, radius + 1):
                var a = cx + i
                var b = cy + j
                var dx = l.dot(self.at(a + 1, b) - self.at(a - 1, b))
                var dy = l.dot(self.at(a, b + 1) - self.at(a, b - 1))
                t = t + Vec3(dy * dy - dx * dx, -2 * dx * dy, dx * dx + dy * dy) * (
                    1 / (1 + Float32(i * i + j * j) / Float32(radius * radius))
                )
        if t.z < 1e-10:
            return g
        var angle = 0.5 * atan2(t.y, t.x)
        var axis = Vec3(cos(angle), sin(angle), 0)
        if axis.dot(g) < 0:
            axis = -axis
        return unit(g + (axis - g) * ease(0.12, 0.72, sqrt(t.x * t.x + t.y * t.y) / t.z))

    def project(
        self, origin: Vec3, right: Vec3, down: Vec3, p: Vec3, n: Vec3, fallback: Vec3
    ) raises -> Vec3:
        var facing = down.cross(right)
        require(facing.length() > 0)
        var w = ease(0, 0.16, unit(n).dot(unit(facing)))
        if w == 0:
            return fallback
        var q = p - origin
        return fallback * (1 - w) + self.sample(q.dot(right), q.dot(down)) * w

    def coverage(self, x0: Int, y0: Int, x1: Int, y1: Int) raises -> Float64:
        require(0 <= x0 < x1 <= self.w and 0 <= y0 < y1 <= self.h, "Invalid coverage region")
        var s: Float64 = 0
        for y in range(y0, y1):
            for x in range(x0, x1):
                s += Float64(self.at(x, y).x)
        return s / Float64((x1 - x0) * (y1 - y0))


def chart(path: String) raises -> Reference:
    var data = List[Float32]()
    var cache = Dict[String, Int]()
    _ = load_map(path, True, data, cache)
    var points = List[Vec3](capacity=(len(data) - 2) // 3)
    for i in range(2, len(data), 3):
        points.append(Vec3(data[i], data[i + 1], data[i + 2]))
    return Reference(Int(data[0]), Int(data[1]), points^)


@fieldwise_init
struct Section(Copyable, ImplicitlyCopyable, Movable):
    var y: Float32
    var left: Float32
    var right: Float32
    var z: Float32
    var depth: Float32


@fieldwise_init
struct Root(Copyable, ImplicitlyCopyable, Movable):
    var p: Vec3
    var n: Vec3


def spline(
    before: Float32, a: Float32, b: Float32, after: Float32, t: Float32, u: Float32, v: Float32
) -> Float32:
    var x = mix(a, b, t * t * (3 - 2 * t)) + t * (1 - t) * (
        (1 - t) * (b - before) * u - t * (after - a) * v
    )
    return min(max(a, b), max(min(a, b), x))


def bell(x: Float32) -> Float32:
    return exp(-x * x)


def gauss(x: Float32, y: Float32, u: Float32, v: Float32, w: Float32, h: Float32) -> Float32:
    return bell((x - u) / w) * bell((y - v) / h)


def relief(x: Float32, y: Float32) -> Float32:
    var a = abs(x - 633)
    if y < 300 or a > 265:
        return 0
    var z = (
        30 * gauss(a, y, 138, 484, 84, 38)
        - 31 * gauss(a, y, 127, 554, 80, 54)
        + 25 * gauss(a, y, 125, 557, 46, 26)
        + 34 * gauss(a, y, 184, 647, 86, 78)
        - 12 * gauss(a, y, 198, 762, 61, 69)
    )
    var lid = (a - 126) * (a - 126) / 3969
    z += bell(lid) * (7 * bell((y - 533 - 23 * lid) / 9) + 5 * bell((y - 579 + 17 * lid) / 8))
    z += (
        57 * gauss(a, y, 0, 637, 36, 105)
        + 71 * gauss(a, y, 0, 703, 40, 36)
        + 39 * gauss(a, y, 45, 718, 20, 23)
        - 21 * gauss(a, y, 33, 730, 12, 8)
        + 17 * gauss(a, y, 0, 738, 13, 14)
        - 10 * gauss(a, y, 0, 771, 10, 25)
    )
    z += (
        20 * gauss(a, y, 0, 824, 104, 67)
        + 14 * gauss(a, y, 26, 822, 52, 16)
        + 24 * gauss(a, y, 0, 858, 72, 20)
        - 10 * gauss(a, y, 0, 839, 82, 5)
        - 9 * gauss(a, y, 0, 898, 65, 17)
        + 21 * gauss(a, y, 0, 955, 79, 47)
    )
    return z * ease(265, 235, a)


struct Profile(Movable):
    var rows: List[Section]
    var kind: Int

    def __init__(out self, var rows: List[Section], kind: Int = 0) raises:
        require(len(rows) >= 2)
        for i in range(len(rows)):
            var s = rows[i]
            require(
                isfinite(s.y + s.left + s.right + s.depth + s.z)
                and s.left < s.right
                and s.depth > 0
                and (i == 0 or rows[i - 1].y < s.y),
                "Invalid portrait cross section",
            )
        self.rows = rows^
        self.kind = kind

    def section(self, y: Float32) raises -> Section:
        require(isfinite(y))
        var end = len(self.rows) - 1
        if y <= self.rows[0].y:
            return self.rows[0]
        if y >= self.rows[end].y:
            return self.rows[end]
        var i = 1
        while y > self.rows[i].y:
            i += 1
        var a = self.rows[i - 1]
        var b = self.rows[i]
        var c = self.rows[max(0, i - 2)]
        var d = self.rows[min(end, i + 1)]
        var h = b.y - a.y
        var t = (y - a.y) / h
        var u = h / (b.y - c.y)
        var v = h / (d.y - a.y)
        var left = spline(c.left, a.left, b.left, d.left, t, u, v)
        var right = spline(c.right, a.right, b.right, d.right, t, u, v)
        if left >= right:
            left = mix(a.left, b.left, t)
            right = mix(a.right, b.right, t)
        return Section(
            y,
            left,
            right,
            spline(c.z, a.z, b.z, d.z, t, u, v),
            spline(c.depth, a.depth, b.depth, d.depth, t, u, v),
        )

    def evaluate(self, s: Section, angle: Float32) -> Vec3:
        var x = mix(s.left, s.right, 0.5 + 0.5 * sin(angle))
        var c = cos(angle)
        var delta: Float32 = 0
        if self.kind == 1:
            delta = relief(x, s.y)
        elif self.kind >= 2:
            var u = 1258 - x if self.kind == 3 else x
            delta = 15 * gauss(u, s.y, 312, 612, 11, 84) - 17 * gauss(u, s.y, 335, 615, 13, 52)
        return Vec3(x, -s.y, s.z + s.depth * c + ease(0, 0.55, c) * delta)

    def attach(self, x: Float32, y: Float32) raises -> Root:
        require(isfinite(x))
        var s = self.section(y)
        var a = asin(2 * max(Float32(0), min(Float32(1), (x - s.left) / (s.right - s.left))) - 1)
        var dy = (self.rows[len(self.rows) - 1].y - self.rows[0].y) * 0.001
        var du = self.evaluate(s, a + 0.003) - self.evaluate(s, a - 0.003)
        var dv = self.evaluate(self.section(s.y + dy), a) - self.evaluate(self.section(s.y - dy), a)
        return Root(self.evaluate(s, a), unit(dv.cross(du)))

    def append(self, mut m: Solid, sides: Int, levels: Int) raises:
        require(3 <= sides <= 4096 and 2 <= levels <= 4096 and sides * levels <= 1000000)
        var start = len(m.points)
        for j in range(levels):
            var row = self.section(
                mix(self.rows[0].y, self.rows[len(self.rows) - 1].y, Float32(j) / Float32(levels - 1))
            )
            for i in range(sides):
                var p = self.evaluate(row, 2 * PI * Float32(i) / Float32(sides))
                m.vertex(p, Vec3())
        patch(m, start, sides, levels - 1)


def ribbon(mut m: Solid, path: List[Root], radius: Float32, tip: Float32 = 0.06) raises:
    require(
        2 <= len(path) <= 4096 and isfinite(radius) and radius > 0 and tip > 0 and tip <= 1,
        "Invalid ribbon",
    )
    for i in range(len(path)):
        var r = path[i]
        require(
            isfinite(r.p.dot(r.p) + r.n.dot(r.n)) and (i == 0 or (r.p - path[i - 1].p).length() > 1e-7),
            "Collapsed fiber",
        )
    var prior = Vec3()
    var end = len(path) - 1
    for i in range(len(path)):
        var t = Float32(i) / Float32(end)
        var tangent = unit(path[min(i + 1, end)].p - path[max(0, i - 1)].p)
        if i > 0 and i < end and tangent.dot(tangent) < 0.5:
            tangent = unit(path[i + 1].p - path[i].p)
        var side = tangent.cross(path[i].n)
        if side.length() < 1e-5:
            side = prior - tangent * prior.dot(tangent)
        side = perp(tangent) if side.length() < 1e-5 else unit(side)
        if prior.dot(side) < 0:
            side = -side
        prior = side
        var normal = unit(side.cross(tangent))
        if normal.dot(path[i].n) < 0:
            normal = -normal
        var offset = side * (radius * mix(1, tip, t * t * t))
        var q = len(m.points)
        m.vertex(path[i].p - offset, normal)
        m.vertex(path[i].p + offset, normal)
        if i:
            m.quad(q - 2, q - 1, q + 1, q)


def head_rows() -> List[Section]:
    return [
        Section(19, 592, 666, -50, 15),
        Section(31, 545, 720, -50, 86),
        Section(52, 487, 774, -47, 159),
        Section(86, 427, 820, -40, 207),
        Section(128, 405, 877, -38, 251),
        Section(170, 345, 917, -32, 274),
        Section(224, 291, 957, -26, 301),
        Section(295, 271, 981, -19, 319),
        Section(363, 274, 978, -16, 326),
        Section(427, 302, 954, -9, 315),
        Section(516, 325, 930, -5, 290),
        Section(604, 353, 909, -3, 292),
        Section(664, 371, 892, 3, 298),
        Section(757, 391, 870, 18, 275),
        Section(848, 407, 853, 43, 245),
        Section(902, 437, 825, 82, 209),
        Section(949, 487, 772, 133, 155),
        Section(985, 545, 721, 192, 101),
        Section(1007, 603, 667, 215, 54),
        Section(1010, 628, 644, 220, 18),
    ]


def neck_rows() -> List[Section]:
    return [
        Section(758, 433, 825, -74, 176),
        Section(870, 433, 825, -70, 213),
        Section(1018, 438, 817, -62, 249),
        Section(1080, 418, 842, -56, 246),
        Section(1126, 379, 879, -55, 256),
        Section(1180, 310, 960, -55, 271),
        Section(1222, 219, 1033, -58, 290),
        Section(1255, 139, 1124, -68, 311),
        Section(1300, 70, 1200, -80, 340),
    ]


def ear_rows() -> List[Section]:
    return [
        Section(525, 307, 320, 0, 6),
        Section(541, 296, 341, 0, 23),
        Section(578, 294, 363, 2, 37),
        Section(645, 305, 386, 5, 37),
        Section(697, 319, 395, 10, 43),
        Section(745, 350, 390, 15, 31),
        Section(756, 363, 379, 19, 11),
    ]


def bust() raises -> Solid:
    var m = Solid()
    Profile(head_rows(), 1).append(m, 400, 320)
    Profile(neck_rows()).append(m, 144, 96)
    var rows = ear_rows()
    Profile(rows.copy(), 2).append(m, 72, 88)
    for i in range(len(rows)):
        var l = 1258 - rows[i].right
        rows[i].right = 1258 - rows[i].left
        rows[i].left = l
    Profile(rows^, 3).append(m, 72, 88)
    normals(m)
    for i in range(len(m.points)):
        m.points[i] = m.points[i] - Vec3(627, -627, 0)
    return m^


def border(x: Float32) -> Float32:
    var a = abs(x - 626)
    return (
        246
        + 17 * bell((x - 607) / 43)
        + 0.00128 * a * a
        + 106 * ease(154, 267, a)
        + 208 * ease(249, 271, a)
    )


def flow(p: Vec3) -> Vec3:
    var temple = ease(290, 520, p.y)
    var crest = Vec3(mix(-0.65, 1, ease(270, 496, p.x)), -0.63 + 0.91 * ease(485, 937, p.x), 0)
    var side = Vec3(Float32(0.22 if p.x < 627 else -0.22), -1, 0)
    return unit(crest * (1 - temple) + side * temple)


def between(mut seed: UInt32, a: Float32, b: Float32) -> Float32:
    seed += 0x9E3779B9
    return mix(a, b, Float32(hash32(seed) >> 8) * (1.0 / 16777216.0))


def groom(image: Reference, bundles: Int) raises -> Solid:
    require(1 <= bundles <= 6000, "Invalid fiber count")
    var m = Solid()
    var skull = Profile(head_rows(), 1)
    var seed = UInt32(4321)
    for i in range(bundles):
        var y = between(seed, 25, 630)
        var row = skull.section(y)
        var x = between(seed, row.left, row.right)
        if i % 5 == 0 and y > 314:
            var inset = between(seed, 2, 42)
            x = row.left + inset if between(seed, 0, 1) < 0.5 else row.right - inset
        if y > border(x) + between(seed, -6, 5):
            continue
        var distance = between(seed, 34, 98) * mix(1, 0.55, ease(290, 545, y))
        var guides = List[Vec3]()
        var p = Vec3(x, y, 0)
        var dir = flow(p)
        for _ in range(11):
            var edge = skull.section(p.y)
            if p.y < 23 or p.y > border(p.x) + 7 or p.x < edge.left + 1 or p.x > edge.right - 1:
                break
            guides.append(p)
            var axis = image.direction(p.x, p.y, dir) if image.w > 1 else dir
            dir = unit(dir * 0.4 + (axis * 0.85 + flow(p) * 0.15) * 0.6)
            p = p + dir * (distance / 10)
        var last = len(guides) - 1
        if last < 3:
            continue
        for _ in range(7):
            var delta = between(seed, -4, 4)
            var lift = between(seed, 1, 9)
            var jitter = between(seed, -3, 3)
            var path = List[Root]()
            for j in range(last + 1):
                var t = Float32(j) / Float32(last)
                var d = unit(guides[min(j + 1, last)] - guides[max(0, j - 1)])
                var q = guides[j] + Vec3(-d.y, d.x, 0) * (delta + jitter * t + 1.2 * sin(5 * t + delta))
                var edge = skull.section(q.y)
                if q.x < edge.left or q.x > edge.right or q.y < 21:
                    break
                var root = skull.attach(q.x, q.y)
                root.p = root.p + root.n * (t * 2 + lift * sin(t * PI)) - Vec3(627, -627, 0)
                path.append(root)
            if len(path) == last + 1:
                _ = between(seed, 0.72, 1.28)
                ribbon(m, path, between(seed, 0.29, 0.68))
    require(len(m.indices) > 0, "No chart fibers generated")
    return m^
