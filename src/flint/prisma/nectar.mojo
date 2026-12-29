"""Néctar botanical generator and Lab particle sources. Model units to mm at export."""
from std.math import abs, cos, exp, pow, sin, sqrt, isfinite
from flint.core.math import Vec3
from flint.prisma.geometry import PI, Solid, unit, perp, require
from flint.prisma.textures import hash32, ease
from flint.prisma.portrait import between
from flint.procedural.brep import Vec3d


def random(mut state: UInt32) -> Float32:
    state = state * 1664525 + 1013904223
    return Float32(state) * (1.0 / 4294967296.0)


def rx(p: Vec3, a: Float32) -> Vec3:
    return Vec3(p.x, p.y * cos(a) - p.z * sin(a), p.y * sin(a) + p.z * cos(a))


def rz(p: Vec3, a: Float32) -> Vec3:
    return Vec3(p.x * cos(a) - p.y * sin(a), p.x * sin(a) + p.y * cos(a), p.z)


# Use double precision up to the original float mesh boundary. Small errors
# in the normals change which follicles survive the inward-facing test.
comptime DPI = Float64(3.14159265358979323846)


def unit64(p: Vec3d) -> Vec3d:
    var norm = p.length()
    return p * (1.0 / norm) if norm > 0 else p


def random64(mut state: UInt32) -> Float64:
    state = state * 1664525 + 1013904223
    return Float64(state) * (1.0 / 4294967296.0)


def rx64(p: Vec3d, a: Float64) -> Vec3d:
    return Vec3d(p.x, p.y * cos(a) - p.z * sin(a), p.y * sin(a) + p.z * cos(a))


def rz64(p: Vec3d, a: Float64) -> Vec3d:
    return Vec3d(p.x * cos(a) - p.y * sin(a), p.x * sin(a) + p.y * cos(a), p.z)


def pose(p: Vec3d) -> Vec3d:
    var x = p.x * 0.947 + 0.044 * p.y * p.y + 0.036
    if p.y < 0:
        x -= 0.069 * p.y * p.y
    return rz64(rx64(Vec3d(x, p.y, p.z) * 0.978, 0.148), 0.105) - Vec3d(0, 0.021, 0)


def signed_power(x: Float64, k: Float64) -> Float64:
    var y = pow(abs(x), k)
    return y if x >= 0 else -y


@fieldwise_init
struct Cell(Copyable, ImplicitlyCopyable, Movable):
    var level: Int
    var angle: Float64
    var radius: Float64
    var y: Float64
    var size: Vec3d
    var bank: Float64
    var lean: Float64
    var seed: Float64
    var power: Float64
    var side: Float64
    var length: Float64
    var swing: Float64
    var hook: Float64
    var style: Bool

    def local(self, v: Vec3d) -> Vec3d:
        var p = rx64(rz64(v, self.bank), -self.lean)
        var r = self.radius + p.z
        var s = sin(self.angle)
        var c = cos(self.angle)
        return pose(Vec3d(r * s + p.x * c, self.y + p.y, r * c - p.x * s))

    def pulp(self, u: Float64, t: Float64) -> Vec3d:
        var f = (t - 0.5) * (DPI - 0.044)
        var s = self.seed
        var v = sin(2 * f + s)
        var k = self.power
        var r = pow(cos(f), k)
        var y = self.size.y * signed_power(sin(f), k)
        if t <= 0.002 or t >= 0.998:
            return self.local(
                Vec3d(self.size.x * r * cos(u) + 0.014 * v, y, -self.size.z * r * sin(u) + 0.01 * v)
            )
        var skin = (
            1 + 0.023 * sin(3 * u + s + f) + 0.021 * cos(6 * u - 2 * f + s) + 0.009 * sin(9 * u + 2 * f)
        )
        var q = (
            r * skin * (1 + 0.016 * cos(2 * u + s + 4 * f) + 0.016 * sin(3 * f + s + u) * cos(f) * cos(f))
        )
        var gx = cos(u) + 0.17 * v
        var groove = exp(-45 * gx * gx)
        return self.local(
            Vec3d(
                self.size.x * q * signed_power(cos(u), k) + 0.014 * v,
                y + 0.013 * cos(u + s) * cos(f),
                -self.size.z * q * signed_power(sin(u), k) * (1 - 0.015 * groove) + 0.01 * v,
            )
        )

    def center(self, t: Float64) -> Vec3d:
        var s = self.seed
        var trail: Float64 = 0.061 if self.level < 5 else 0.038
        return Vec3d(
            self.side * t * t
            + 0.017 * sin(s + 3 * t)
            + 0.022 * t * sin(1.77 * s + 3 * t)
            + 0.0024 * sin(s + 7 * t) * t,
            -0.045
            - self.length * t
            + self.hook * sin(t * 4.1)
            + 0.021 * t * sin(s + 4 * t)
            + 0.003 * sin(7 * t + s),
            self.size.z * 0.841 + self.swing * (1 - exp(-10 * t)) + trail * t + 0.011 * sin(4 * t + s),
        )

    def filament(self, u: Float64, t: Float64) -> Vec3d:
        var tangent = unit64(self.center(t + 0.0001) - self.center(t - 0.0001))
        var up = unit64(Vec3d(1, 0, 0).cross(tangent))
        var width = (0.00322 + 0.00087 * sin(self.seed)) * (1 - 0.37 * t) + 0.00278 * exp(
            -970 * (t - 0.954) * (t - 0.954)
        )
        return self.local(self.center(t) + (up * cos(u) + tangent.cross(up) * sin(u)) * width)


def recipe() -> List[Cell]:
    var counts = [18, 16, 15, 14, 12, 11, 8, 6, 1]
    var radii: List[Float64] = [0.523, 0.578, 0.546, 0.517, 0.443, 0.381, 0.316, 0.232, 0]
    var levels: List[Float64] = [0.683, 0.416, 0.205, -0.012, -0.229, -0.43, -0.607, -0.761, -0.812]
    var sizes = [
        Vec3d(0.137, 0.183, 0.219),
        Vec3d(0.164, 0.189, 0.216),
        Vec3d(0.172, 0.167, 0.214),
        Vec3d(0.174, 0.18, 0.195),
        Vec3d(0.186, 0.176, 0.205),
        Vec3d(0.172, 0.161, 0.216),
        Vec3d(0.169, 0.166, 0.177),
        Vec3d(0.178, 0.168, 0.185),
        Vec3d(0.165, 0.129, 0.149),
    ]
    var state = UInt32(1924)
    var cells = List[Cell]()
    for j in range(9):
        var phase = (
            random64(state) * 0.4
            + Float64(j % 2) * 0.51
            + Float64(j % 3) * 0.204
            + 0.29
            + Float64((j + 1) % 4) * 0.061
        )
        for k in range(counts[j]):
            var a = (Float64(k) + phase + 0.34 * (random64(state) - 0.5)) * 2 * DPI / Float64(counts[j])
            var radius = radii[j] + 0.063 * (random64(state) - 0.5) + 0.022 * sin(3 * a + 0.83 * Float64(j))
            var y = levels[j]
            if j == 0:
                y += (
                    0.026 * sin(a - 0.61)
                    + 0.014 * cos(a - 0.83)
                    + 0.028 * sin(3 * a + 0.38)
                    - 0.024 * cos(2 * a - 0.45)
                    - 0.013
                    - 0.015 * cos(a)
                )
            var scatter: Float64 = 0.071 if j > 0 else 0.036
            y += scatter * (random64(state) - 0.5) + 0.021 * sin(3 * a - 0.49 * Float64(j))
            if j < 2:
                y += 0.029 * sin(2 * a - 0.7) * (0.57 - 0.48 * cos(a))
            var size = sizes[j]
            size.x *= 0.955 + 0.174 * random64(state)
            size.y *= 0.93 + 0.17 * random64(state)
            size.z *= 0.93 + 0.16 * random64(state)
            var bank = (random64(state) - 0.5) * Float64(0.51 if j == 0 else 0.905)
            var lean = 0.167 + 0.417 * (random64(state) - 0.5) - Float64(j) * 0.062
            var seed = random64(state) * (2 * DPI)
            var power = Float64(0.772 if j == 0 else 0.848 if j < 3 else 0.839) + 0.18 * random64(state)
            var side = (random64(state) - 0.5) * 0.172
            var length = (
                (0.137 + 0.125 * random64(state))
                * Float64(0.895 if j == 0 else 1.15 if j < 5 else 0.817)
                * (0.794 + 0.292 * cos(3.22 * seed))
            )
            var swing = (0.043 + 0.028 * random64(state)) * Float64(1.0 if j < 5 else 0.85)
            var hook = 0.052 * (random64(state) - 0.5)
            var style = random64(state) < Float64(0.69 if j == 0 else 0.984)
            cells.append(
                Cell(j, a, radius, y, size, bank, lean, seed, power, side, length, swing, hook, style)
            )
    return cells^


def surface(mut m: Solid, base: Int, n: Int, rows: Int):
    for j in range(rows):
        for i in range(n):
            var k = base + j * n + i
            var l = base + j * n + (i + 1) % n
            m.face(k, l, k + n)
            m.face(k + n, l, l + n)
    var end = base + rows * n
    for i in range(1, n - 1):
        m.face(base, base + i + 1, base + i)
        m.face(end, end + i, end + i + 1)


def down(m: Solid) -> Solid:
    var coat = Solid()
    for j in range(0, len(m.indices), 3):
        var a = m.indices[j]
        var b = m.indices[j + 1]
        var c = m.indices[j + 2]
        var seed = hash32(UInt32(a) * 73856093 + UInt32(b) * 19349663 + UInt32(c) * 83492791)
        var area = (m.points[b] - m.points[a]).cross(m.points[c] - m.points[a]).length() * 0.5
        var count = Int(6100 * area + between(seed, 0, 1))
        for _ in range(count):
            var t = sqrt(between(seed, 0, 1))
            var v = t * between(seed, 0, 1)
            var w = t - v
            var p = m.points[a] * (1 - t) + m.points[b] * v + m.points[c] * w
            var n = unit(m.normals[a] * (1 - t) + m.normals[b] * v + m.normals[c] * w)
            if n.dot(p) < -0.09:
                continue
            var r = perp(n)
            var phi = between(seed, 0, 2 * PI)
            var axis = r * cos(phi) + n.cross(r) * sin(phi)
            var side = n.cross(axis)
            var width = between(seed, 0.00029, 0.00058)
            var length = between(seed, 0.0042, 0.016)
            var end = p + (axis + n * between(seed, 0.14, 0.89)) * length
            var k = len(coat.points)
            coat.vertex(p - side * width, n)
            coat.vertex(p + side * width, n)
            coat.vertex(end, n)
            coat.face(k, k + 1, k + 2)
    return coat^


def nectar(kind: String) -> Solid:
    var m = Solid()
    var cells = recipe()
    var styles = kind == "styles"
    for index in range(len(cells)):
        var cell = cells[index]
        if styles and not cell.style:
            continue
        var n = 7 if styles else 34
        var rows = 20 if styles else 19
        var center = cell.local(Vec3d(0, 0, 0.018))
        var planes = List[Vec3d]()
        if not styles:
            for i in range(len(cells)):
                var q = cells[i].local(Vec3d(0, 0, 0.018)) - center
                if i != index and q.dot(q) * 0.496 < 0.26:
                    planes.append(q)
        var base = len(m.points)
        var points = List[Vec3d](capacity=n * (rows + 1))
        for j in range(rows + 1):
            var t = Float64(j) / Float64(rows)
            for i in range(n):
                var u = Float64(i) * 2 * DPI / Float64(n)
                if styles:
                    points.append(cell.filament(u, t))
                    continue
                var original = cell.pulp(u, t)
                var r = original - center
                var inward: Float64 = 0
                if index >= 86:
                    inward = max(
                        Float64(0),
                        min(
                            Float64(1),
                            (unit64(pose(Vec3d(0, -0.435, 0)) - center).dot(unit64(r)) - 0.24) / 0.65,
                        ),
                    )
                var scale = 1 + inward * inward * (3 - 2 * inward) * Float64(
                    1.26 if index == 100 else 0.783
                )
                var width = 0.185 - 0.149 * inward
                for v in planes:
                    var b = v.dot(v) * 0.496
                    var q = v.dot(r)
                    if q < b * 0.88 / scale:
                        continue
                    var limit = b / q
                    var blend = max(Float64(0), width - abs(scale - limit))
                    scale = min(scale, limit) - blend * blend / (4 * width)
                points.append(center + r * scale if scale != 1 else original)
        for j in range(rows + 1):
            var t = Float64(j) / Float64(rows)
            for i in range(n):
                var u = Float64(i) * 2 * DPI / Float64(n)
                var h = Float64(0.00012)
                var k = j * n + i
                var a: Vec3d
                var b: Vec3d
                if styles:
                    a = cell.filament(u + h, t) - cell.filament(u - h, t)
                    b = cell.filament(u, min(Float64(1), t + h)) - cell.filament(u, max(Float64(0), t - h))
                elif j == 0 or j == rows:
                    a = cell.pulp(u + h, t) - cell.pulp(u - h, t)
                    b = cell.pulp(u, min(Float64(1), t + h)) - cell.pulp(u, max(Float64(0), t - h))
                else:
                    a = points[j * n + (i + 1) % n] - points[j * n + (i + n - 1) % n]
                    b = points[k + n] - points[k - n]
                m.vertex(points[k].to_vec3(), unit64(a.cross(b)).to_vec3())
        surface(m, base, n, rows)
    if kind == "down":
        m = down(m)
    for i in range(len(m.points)):
        m.points[i] = m.points[i] * 250
    return m^


def flow(count: Int, time: Float32, photo: Bool = False, seed_only: Bool = False) raises -> List[Vec3]:
    require(1 <= count <= 1000000 and isfinite(time), "Invalid particle source")
    var seed = UInt32(811)
    var out = List[Vec3](capacity=count)
    for _ in range(count):
        var h = random(seed) * 2 - 1
        var a = random(seed) * 2 * PI
        var u = random(seed)
        var v = random(seed)
        var w = random(seed)
        var r = Float32(0.55 if photo else 0.766) * (
            1 - 0.12 * u * u * u * u + 0.17 * (v - 0.5) * w * w * w
        )
        var b = sqrt(1 - h * h) * r
        var x = b * cos(a)
        var y = h * r
        var z = b * sin(a)
        if seed_only:
            out.append(Vec3(x, y, z))
            continue
        var phase = time * Float32(1.55 if photo else 2.6)
        for k in range(4):
            var j = Float32(k)
            var f = Float32(5.6 if photo else 3.55) + 2.24 * j
            var amp = Float32(0.116 if photo else 0.158) / (1 + 0.83 * j)
            x += amp * sin(f * y + phase + j) * cos(f * z - 1.3 * j)
            y += amp * sin(f * z - 1.17 * phase + j + 1.8) * cos(f * x + 1.9 * j)
            z += amp * sin(f * x + phase * 0.84 + j) * cos(f * y + 1.17 * j)
        var s = sin(phase + 0.58 * y)
        var c = cos(phase + 0.58 * y)
        out.append(Vec3(x * c + z * s, y, z * c - x * s))
    return out^
