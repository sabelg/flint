"""Prisma geometry.hpp port. Authoring distances are in mm, Y is up."""
from std.math import abs, cos, sin, sqrt, isfinite
from flint.core.math import Vec2, Vec3, Quat

comptime PI = Float32(3.141592653589793)


def require(ok: Bool, message: String = "Invalid Prisma geometry") raises:
    if not ok:
        raise Error(message)


@always_inline
def unit(v: Vec3) -> Vec3:
    return v * (1 / max(v.length(), Float32(1e-15)))


@always_inline
def perp(v: Vec3) -> Vec3:
    return unit(Vec3(-v.y, v.x, 0) if abs(v.z) < 0.95 else Vec3(0, -v.z, v.y))


@always_inline
def mul(a: Vec3, b: Vec3) -> Vec3:
    return Vec3(a.x * b.x, a.y * b.y, a.z * b.z)


def radial(i: Int, n: Int, offset: Float32 = 0) -> Vec3:
    var a = 2 * PI * Float32(i % n) / Float32(n) + offset
    return Vec3(cos(a), 0, sin(a))


struct Solid(Copyable, Movable):
    var points: List[Vec3]
    var normals: List[Vec3]
    var indices: List[Int]

    def __init__(out self):
        self.points = []
        self.normals = []
        self.indices = []

    def vertex(mut self, p: Vec3, normal: Vec3):
        self.points.append(p)
        self.normals.append(normal)

    def face(mut self, a: Int, b: Int, c: Int):
        if (self.points[b] - self.points[a]).cross(
            self.points[c] - self.points[a]
        ).length_squared() <= 1e-24:
            return
        self.indices.append(a)
        self.indices.append(b)
        self.indices.append(c)

    def quad(mut self, a: Int, b: Int, c: Int, d: Int):
        self.face(a, b, c)
        self.face(a, c, d)

    def side(mut self, a: Vec3, b: Vec3, c: Vec3, d: Vec3, n: Vec3, end: Vec3):
        var k = len(self.points)
        self.vertex(a, n)
        self.vertex(b, n)
        self.vertex(c, end)
        self.vertex(d, end)
        self.quad(k, k + 1, k + 2, k + 3)

    def band(mut self, a: Int, b: Int, n: Int):
        for i in range(n):
            var j = (i + 1) % n
            self.quad(a + i, b + i, b + j, a + j)

    def cap(mut self, start: Int, n: Int, normal: Vec3, top: Bool):
        var a = len(self.points)
        for i in range(n):
            var p = self.points[start + i]
            self.vertex(p, normal)
        for i in range(1, n - 1):
            self.face(a, a + i + Int(top), a + i + Int(not top))

    def check(self, count: Int) raises:
        require(count > 0 and len(self.indices) == count * 3, "Collapsed or missing faces")
        for j in range(len(self.points)):
            require(
                isfinite(self.points[j].length_squared())
                and abs(self.normals[j].length_squared() - 1) < 0.001
            )

    def reflect(mut self, signs: Vec3):
        for i in range(len(self.points)):
            self.points[i] = mul(self.points[i], signs)
            self.normals[i] = mul(self.normals[i], signs)
        for i in range(0, len(self.indices), 3):
            var b = self.indices[i + 1]
            self.indices[i + 1] = self.indices[i + 2]
            self.indices[i + 2] = b

    def transform(mut self, p: Vec3, q: Quat):
        for i in range(len(self.points)):
            self.points[i] = p + q.rotate(self.points[i])
            self.normals[i] = q.rotate(self.normals[i])


def turn(a: Vec2, b: Vec2, c: Vec2) -> Float64:
    return (Float64(b.x) - Float64(a.x)) * (Float64(c.y) - Float64(a.y)) - (Float64(b.y) - Float64(a.y)) * (
        Float64(c.x) - Float64(a.x)
    )


def check_profile(var loop: List[Vec2], closed: Bool) raises:
    var count = len(loop)
    require(count >= 2 + Int(closed) and count <= 512)
    for i in range(count):
        require(loop[i].x > 0 or (loop[i].x == 0 and not closed and (i == 0 or i == count - 1)))
    if not closed:
        if loop[count - 1].x > 0:
            loop.append(Vec2(0, loop[count - 1].y))
        if loop[0].x > 0:
            loop.append(Vec2(0, loop[0].y))
    var n = len(loop)
    var area: Float64 = 0
    for i in range(n):
        var a = loop[i]
        var b = loop[(i + 1) % n]
        var k = loop[(i + 2) % n]
        area += turn(loop[0], a, b)
        require(a.x != b.x or a.y != b.y)
        if turn(a, b, k) == 0:
            require((b.x - a.x) * (k.x - b.x) + (b.y - a.y) * (k.y - b.y) > 0)
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            var c = loop[j]
            var d = loop[(j + 1) % n]
            if (
                max(a.x, b.x) < min(c.x, d.x)
                or max(c.x, d.x) < min(a.x, b.x)
                or max(a.y, b.y) < min(c.y, d.y)
                or max(c.y, d.y) < min(a.y, b.y)
            ):
                continue
            require(
                turn(a, b, c) * turn(a, b, d) > 0 or turn(c, d, a) * turn(c, d, b) > 0,
                "Self-intersecting profile",
            )
    require(area > 0, "Reversed or empty profile")


def lathe(profile: List[Vec2], sides: Int = 48, closed: Bool = False, smooth: Bool = False) raises -> Solid:
    require(sides >= 3 and sides <= 512)
    check_profile(profile.copy(), closed)
    var n = len(profile)
    var m = Solid()
    var count = n if closed else n - 1
    var dirs = List[Vec3]()
    for i in range(count):
        var a = profile[i]
        var b = profile[(i + 1) % n]
        var normal = Vec3(b.y - a.y, a.x - b.x, 0)
        require(normal.length() > 1e-6 and a.x + b.x > 0)
        dirs.append(unit(normal))
    for i in range(count):
        var start = len(m.points)
        for k in range(2):
            var s = profile[(i + k) % n]
            var f = dirs[i]
            if smooth and (closed or (i + k > 0 and i + k < n - 1)):
                f = unit(f + dirs[(i + n + 2 * k - 1) % n])
            for j in range(sides):
                var d = radial(j, sides)
                m.vertex(d * s.x + Vec3(0, s.y, 0), d * f.x + Vec3(0, f.y, 0))
        m.band(start, start + sides, sides)
    var faces = 2 * sides * count
    if not closed:
        for k in range(2):
            if profile[k * (n - 1)].x == 0:
                faces -= sides
            else:
                m.cap(k * (2 * count - 1) * sides, sides, Vec3(0, Float32(2 * k - 1), 0), k == 1)
                faces += sides - 2
    m.check(faces)
    return m^


def cylinder(r: Float32, h: Float32, bevel: Float32 = 0, sides: Int = 48) raises -> Solid:
    require(bevel >= 0 and bevel < min(h * 0.5, r))
    var p = List[Vec2]()
    p.append(Vec2(r - bevel, -h * 0.5))
    if bevel > 0:
        p.append(Vec2(r, bevel - h * 0.5))
        p.append(Vec2(r, h * 0.5 - bevel))
    p.append(Vec2(r - bevel, h * 0.5))
    return lathe(p, sides)


def sphere(r: Float32, sides: Int = 32) raises -> Solid:
    require(sides >= 6 and sides <= 512 and r > 0)
    var p = List[Vec2]()
    p.append(Vec2(0, -r))
    for i in range(1, sides // 2):
        var a = PI * Float32(i) / Float32(sides // 2)
        p.append(Vec2(r * sin(a), -r * cos(a)))
    p.append(Vec2(0, r))
    var m = lathe(p, sides)
    for i in range(len(m.points)):
        m.normals[i] = unit(m.points[i])
    return m^


def torus(r: Float32, tube: Float32, sides: Int = 48, steps: Int = 12) raises -> Solid:
    require(steps >= 3 and steps <= 512 and r > tube and tube > 0)
    var p = List[Vec2]()
    for i in range(steps):
        var d = radial(i, steps)
        p.append(Vec2(r + tube * d.x, tube * d.z))
    return lathe(p, sides, True, True)


def extrude(poly: List[Vec3], height: Float32) raises -> Solid:
    var n = len(poly)
    require(n >= 3 and n <= 512 and height > 0)
    var m = Solid()
    var up = Vec3(0, height * 0.5, 0)
    for i in range(n):
        var a = poly[i]
        var b = poly[(i + 1) % n]
        require(a.y == 0)
        for j in range(n):
            if j != i and j != (i + 1) % n:
                require((b - a).cross(poly[j] - a).y < 0, "Expected a convex CCW outline")
        var normal = unit(up.cross(b - a))
        m.side(a - up, a + up, b + up, b - up, normal, normal)
    for k in range(2):
        var sign = Float32(2 * k - 1)
        for i in range(n):
            m.vertex(poly[i] + up * sign, Vec3(0, sign, 0))
        var a = (4 + k) * n
        for j in range(1, n - 1):
            m.face(a, a + j + k, a + j + 1 - k)
    m.check(4 * n - 4)
    return m^


def box(size: Vec3, corner: Float32 = 0, bevel: Float32 = 0, steps: Int = 6) raises -> Solid:
    var h = size * 0.5
    require(
        corner >= 0 and corner < min(h.x, h.z) and bevel >= 0 and bevel < h.y and steps >= 1 and steps <= 64
    )
    if corner == 0:
        require(bevel == 0)
        return extrude(
            [Vec3(h.x, 0, h.z), Vec3(-h.x, 0, h.z), Vec3(-h.x, 0, -h.z), Vec3(h.x, 0, -h.z)], size.y
        )
    require(bevel < corner)
    var m = Solid()
    var width = 4 * (steps + 1)
    var rings = 4 if bevel > 0 else 2
    for k in range(rings):
        var outer = k == 0 or k == rings - 1
        var sign: Float32 = -1 if k < rings // 2 else 1
        var y = sign * (h.y if outer else h.y - bevel)
        for j in range(4):
            var center = Vec3(
                Float32(1 if j == 0 or j == 3 else -1) * (h.x - corner),
                y,
                Float32(1 if j < 2 else -1) * (h.z - corner),
            )
            for i in range(steps + 1):
                var d = radial(j * steps + i, steps * 4)
                m.vertex(
                    center + d * (corner - bevel if outer else corner),
                    unit(d + Vec3(0, 2 * sign if outer and bevel > 0 else 0, 0)),
                )
        if k:
            m.band((k - 1) * width, k * width, width)
    m.cap(0, width, Vec3(0, -1, 0), False)
    m.cap((rings - 1) * width, width, Vec3(0, 1, 0), True)
    m.check(2 * rings * width - 4)
    return m^


def sweep(path: List[Vec3], radius: Float32, sides: Int = 16) raises -> Solid:
    var n = len(path)
    require(n >= 2 and n <= 512 and sides >= 3 and sides <= 512 and radius > 0)
    var m = Solid()
    var x = Vec3()
    var first = Vec3()
    var last = Vec3()
    for i in range(n):
        var p = path[i]
        var ab = p - path[max(0, i - 1)]
        require(i == 0 or ab.length() > 1e-5)
        var t = unit(unit(ab) + unit(path[min(i + 1, n - 1)] - p))
        require(t.dot(t) > 0.99)
        if i == 0:
            first = t
            x = perp(t)
        else:
            var d = 1 + last.dot(t)
            require(d > 1e-4)
            x = unit(x - (last + t) * (x.dot(t) / d))
        last = t
        var z = x.cross(t)
        for j in range(sides):
            var d = radial(j, sides)
            var normal = x * d.x + z * d.z
            m.vertex(p + normal * radius, normal)
        if i:
            m.band((i - 1) * sides, i * sides, sides)
    m.cap(0, sides, -first, False)
    m.cap((n - 1) * sides, sides, last, True)
    m.check(2 * n * sides - 4)
    return m^


def edge(i: Int, x: Int, z: Int, cols: Int, rows: Int, q: Int, pitch: Float32) -> Vec3:
    var side = i // q % 4
    var t = i % q
    var u = x * q + (q if side == 0 else q - t if side == 1 else 0 if side == 2 else t)
    var v = z * q + (t if side == 0 else q if side == 1 else q - t if side == 2 else 0)
    return Vec3(Float32(u) - Float32(cols * q) * 0.5, 0, Float32(v) - Float32(rows * q) * 0.5) * (
        pitch / Float32(q)
    )


def drilled_plate(
    cols: Int, rows: Int, pitch: Float32, h: Float32, r: Float32, sides: Int = 16
) raises -> Solid:
    require(
        cols >= 1
        and rows >= 1
        and cols <= 256
        and rows <= 256
        and sides >= 4
        and sides <= 512
        and sides % 4 == 0
    )
    require(cols * rows * sides <= 65536 and h > 0 and r > 0 and r < pitch * 0.5)
    var m = Solid()
    var up = Vec3(0, 1, 0)
    var lift = up * (h * 0.5)
    var q = sides // 4
    for z in range(rows):
        for x in range(cols):
            var center = (
                Vec3(Float32(x) + 0.5 - Float32(cols) * 0.5, 0, Float32(z) + 0.5 - Float32(rows) * 0.5)
                * pitch
            )
            for i in range(sides):
                var a = edge(i, x, z, cols, rows, q, pitch)
                var b = edge(i + 1, x, z, cols, rows, q, pitch)
                var na = radial(i, sides, -PI * 0.25)
                var nb = radial(i + 1, sides, -PI * 0.25)
                var c = center + na * r
                var d = center + nb * r
                m.side(a + lift, c + lift, d + lift, b + lift, up, up)
                m.side(c - lift, a - lift, b - lift, d - lift, -up, -up)
                m.side(c + lift, c - lift, d - lift, d + lift, -na, -nb)
                var k = i // q
                if (
                    (k == 0 and x + 1 == cols)
                    or (k == 1 and z + 1 == rows)
                    or (k == 2 and x == 0)
                    or (k == 3 and z == 0)
                ):
                    var normal = unit(up.cross(b - a))
                    m.side(a - lift, a + lift, b + lift, b - lift, normal, normal)
    m.check(6 * cols * rows * sides + 4 * (cols + rows) * q)
    return m^
