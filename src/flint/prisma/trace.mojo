"""Shared CPU/MAX path tracer for Prisma Studio. Scene coordinates in mm."""
from std.math import abs, acos, atan2, cos, exp, floor, sin, sqrt
from flint.core.math import Vec3
from flint.prisma.optics import dielectric, transmit
from flint.prisma.geometry import mul, unit, perp, PI
from flint.prisma.textures import texel, noise, field, ease, vapor
from flint.prisma.accel import HEADER, LIGHT, MATERIAL, NODE, TRI

comptime FP = Pointer[Float32, MutAnyOrigin]
comptime EPS = Float32(0.001)
comptime FAR = Float32(1e15)


@always_inline
def xyz(b: FP, i: Int) -> Vec3:
    return Vec3(b[unsafe_offset=i], b[unsafe_offset=i + 1], b[unsafe_offset=i + 2])


@always_inline
def store3(b: FP, i: Int, v: Vec3):
    b[unsafe_offset=i] = v.x
    b[unsafe_offset=i + 1] = v.y
    b[unsafe_offset=i + 2] = v.z


@always_inline
def rand(mut state: UInt32) -> Float32:
    state = state * 747796405 + 2891336453
    var v = ((state >> ((state >> 28) + 4)) ^ state) * 277803737
    return Float32(((v >> 22) ^ v) >> 8) * (1.0 / 16777216.0)


@always_inline
def sat(x: Float32) -> Float32:
    return max(Float32(0), min(Float32(1), x))


@always_inline
def inv(x: Float32) -> Float32:
    return 1 / x if abs(x) > 1e-20 else Float32(1e20)


@fieldwise_init
struct Hit(Copyable, ImplicitlyCopyable, Movable):
    var dist: Float32
    var tri: Int
    var u: Float32
    var v: Float32
    var n: Vec3

    def accept(mut self, o: Vec3, d: Vec3, t: Float32, n: Vec3, front: Vec3, r: Float32, curve: Float32):
        if t <= EPS or t >= self.dist:
            return
        var p = o + d * t
        if curve > 0:
            if abs(p.z * front.x - p.x * front.z) > r or p.dot(front) > r:
                return
        elif p.x * p.x + p.z * p.z > r * r:
            return
        self.dist = t
        self.tri = -2
        self.n = n


def sweep_hit(b: FP, o: Vec3, d: Vec3, mut hit: Hit):
    var r = b[unsafe_offset=17]
    var front = Vec3(b[unsafe_offset=31], 0, b[unsafe_offset=32])
    var curve = b[unsafe_offset=34]
    var x = -o.dot(front) - b[unsafe_offset=33]
    var dx = -d.dot(front)
    if o.y > 0 and d.y < -1e-6:
        var t = -o.y / d.y
        if curve == 0 or x + t * dx <= 0:
            hit.accept(o, d, t, Vec3(0, 1, 0), front, r, curve)
    if curve == 0:
        return
    if dx > 1e-6:
        var t = (curve - x) / dx
        if o.y + t * d.y >= curve:
            hit.accept(o, d, t, front, front, r, curve)
    var y = o.y - curve
    var a = dx * dx + d.y * d.y
    var c = x * dx + y * d.y
    var det = c * c - a * (x * x + y * y - curve * curve)
    if a > 1e-10 and det >= 0:
        var t = (sqrt(det) - c) / a
        var u = x + dx * t
        var v = y + d.y * t
        if u >= 0 and v <= 0:
            hit.accept(o, d, t, unit(front * u - Vec3(0, v, 0)), front, r, curve)


def trace(b: FP, o: Vec3, d: Vec3, limit: Float32, shadow: Bool) -> Hit:
    var h = Hit(limit, -1, 0, 0, Vec3())
    if b[unsafe_offset=17] > 0:
        sweep_hit(b, o, d, h)
    var count = Int(b[unsafe_offset=13])
    var base = HEADER + NODE * count
    var rd = Vec3(inv(d.x), inv(d.y), inv(d.z))
    var k = 0
    while k < count:
        var i = HEADER + NODE * k
        var a = mul(xyz(b, i) - o, rd)
        var c = mul(xyz(b, i + 3) - o, rd)
        var near = max(max(min(a.x, c.x), min(a.y, c.y)), max(EPS, min(a.z, c.z)))
        var far = min(min(max(a.x, c.x), max(a.y, c.y)), min(h.dist, max(a.z, c.z)))
        if near > far:
            k = Int(b[unsafe_offset=i + 6])
            continue
        k += 1
        var first = Int(b[unsafe_offset=i + 7])
        for j in range(first, first + Int(b[unsafe_offset=i + 8])):
            var t = base + j * TRI
            var e = xyz(b, t + 3)
            var f = xyz(b, t + 6)
            var v = d.cross(f)
            var det = e.dot(v)
            if abs(det) < 1e-10:
                continue
            var s = o - xyz(b, t)
            var u = s.dot(v) / det
            if u < 0 or u > 1:
                continue
            var q = s.cross(e)
            var w = d.dot(q) / det
            if w < 0 or w + u > 1:
                continue
            var dist = f.dot(q) / det
            if dist > EPS and dist < h.dist:
                h = Hit(dist, t, u, w, Vec3())
                if shadow:
                    return h
    if h.tri >= 0:
        h.n = unit(
            xyz(b, h.tri + 9) * (1 - h.u - h.v) + xyz(b, h.tri + 12) * h.u + xyz(b, h.tri + 15) * h.v
        )
    return h


def env_direction(b: FP, mut rng: UInt32) -> Vec3:
    var w = Int(b[unsafe_offset=29])
    var h = Int(b[unsafe_offset=30])
    var start = HEADER + NODE * Int(b[unsafe_offset=13]) + TRI * Int(b[unsafe_offset=28]) + 3 * w * h
    var q = rand(rng)
    var low = 0
    var high = w * h - 1
    while high > low:
        var mid = (high + low) // 2
        if b[unsafe_offset=start + mid] <= q:
            low = mid + 1
        else:
            high = mid
    var y = low // w
    var phi = ((Float32(low % w) + rand(rng)) / Float32(w) - 0.5) * 2 * PI + b[unsafe_offset=20]
    var a = cos(PI * Float32(y) / Float32(h))
    var c = a + (cos(PI * Float32(y + 1) / Float32(h)) - a) * rand(rng)
    var r = sqrt(max(Float32(0), 1 - c * c))
    return Vec3(r * sin(phi), c, r * cos(phi))


@always_inline
def bell(x: Float32) -> Float32:
    return exp(-x * x)


def atelier(mode: Int, origin: Vec3, d: Vec3) -> Vec3:
    """Atelier's emissive sweep, flags, contact pool and diagnostic lens chart.
    Finite softboxes are handled separately by the transport integrator.
    """
    var o = origin * 0.01
    if mode == 4 and d.z < -0.1:
        var p = o + d * ((-3.5 - o.z) / d.z)
        var u = p.x * 2
        var v = p.y * 2
        if min(u - floor(u), v - floor(v)) < 0.082:
            return Vec3(0.008, 0.008, 0.008)
        var k = ease(-0.08, 0.08, p.x)
        return Vec3(0.057, 0.30, 0.43) * (1 - k) + Vec3(1, 0.56, 0.15) * k
    var rear = ease(0.45, 0.69, -d.z)
    var q = o + d * ((-4 - o.z) / min(Float32(-0.12), d.z))
    var glow = (
        bell((q.x + 1.4) / 3.25)
        * bell((q.y - 1.15) / 3.7)
        * (1 - 0.62 * ease(-0.55, 1.25, q.x - 0.61 * q.y))
    )
    var wall = Vec3(0.047, 0.014, 0.009) + Vec3(1.48, 0.91, 0.44) * glow
    var ground = Vec3(0.49, 0.261, 0.142)
    var tint = Vec3(1, 0.32, 0.015)
    var rim = Vec3(0.87, 0.46, 0.195)
    if mode == 3:
        wall = Vec3(0.008, 0.015, 0.034) + Vec3(0.077, 0.166, 0.225) * glow
        ground = Vec3(0.029, 0.048, 0.067)
    elif mode == 2:
        wall = Vec3(0.006, 0.018, 0.039) + Vec3(0.47, 0.88, 1.15) * glow
        ground = Vec3(0.072, 0.162, 0.225)
        tint = Vec3(0.02, 0.39, 0.71)
        rim = Vec3(0.23, 0.59, 1.05)
    var flags = Vec3(0.015, 0.014, 0.016) + Vec3(0.38, 0.32, 0.25) * ease(0.25, 1, d.y)
    var result = flags * (1 - rear) + wall * rear
    if d.y < -0.0001 and o.y >= 0:
        var p = o - d * (o.y / d.y)
        var r2 = p.x * p.x + p.z * p.z
        var shadow = bell(p.x / 1.48) * bell(p.z / 0.96)
        var edge = max(abs(p.x) - 0.89, abs(p.z) - 0.39)
        var contact = (1 - ease(-0.1, 0.3, edge)) * (Float32(0.1) if mode == 3 else Float32(0.84))
        if mode != 3:
            ground = ground + tint * (bell((p.x - 0.13) / 1.1) * bell((p.z - 0.64) / 0.39))
            if r2 < 60:
                ground = ground * (1 + 0.018 * noise(p * 98) + 0.012 * noise(p * 31))
        ground = ground * (
            (1 - 0.63 * shadow) * (1 - contact) * (1 - 0.49 * ease(-0.5, 1.25, p.x + 0.54 * p.z))
        )
        var blend = ease(60, 5, r2)
        result = result * (1 - blend) + ground * blend
    if mode <= 2 and o.dot(o) < 40:
        result = result + rim * (rear * bell((q.x + 0.45) / 1.4) * bell((q.y - 0.15) / 0.84))
    return result


def sky(b: FP, origin: Vec3, d: Vec3, primary: Bool, mut density: Float32) -> Vec3:
    density = 0
    var w = Int(b[unsafe_offset=29])
    var h = Int(b[unsafe_offset=30])
    if w > 0:
        var u = (atan2(d.x, d.z) - b[unsafe_offset=20]) / (2 * PI) + 0.5
        var x = Int((u - floor(u)) * Float32(w)) % w
        var y = min(h - 1, Int(acos(max(Float32(-1), min(Float32(1), d.y))) * Float32(h) / PI))
        var light = xyz(
            b, HEADER + NODE * Int(b[unsafe_offset=13]) + TRI * Int(b[unsafe_offset=28]) + 3 * (y * w + x)
        )
        density = luma(light) * b[unsafe_offset=35]
        return light * b[unsafe_offset=19]
    if b[unsafe_offset=36] > 0:
        return atelier(Int(b[unsafe_offset=36]), origin, d) * b[unsafe_offset=19]
    var bg = xyz(b, 25)
    if b[unsafe_offset=16] != 0 or primary:
        return bg * b[unsafe_offset=19]
    return (
        Vec3(0.009, 0.012, 0.021)
        + Vec3(0.16, 0.18, 0.22) * sat(d.y + 0.22)
        + bg * (0.25 + 1.6 * sat(0.44 - d.z))
    )


@always_inline
def luma(v: Vec3) -> Float32:
    return v.x * 0.2126 + v.y * 0.7152 + v.z * 0.0722


@always_inline
def power(a: Float32, c: Float32) -> Float32:
    return a * a / max(Float32(1e-20), a * a + c * c)


@always_inline
def fresnel(f: Vec3, c: Float32) -> Vec3:
    var m = 1 - sat(c)
    return f + (Vec3(1, 1, 1) - f) * (m * m * m * m * m)


@fieldwise_init
struct Finish(Copyable, ImplicitlyCopyable, Movable):
    var diffuse: Vec3
    var f0: Vec3
    var width: Float32
    var height: Float32
    var spec: Float32
    var n: Vec3
    var tangent: Vec3
    var bitangent: Vec3

    def smith(self, v: Vec3, z: Float32) -> Float32:
        var x = self.tangent.dot(v) * self.width
        var y = self.bitangent.dot(v) * self.height
        return 2 * z / (z + sqrt(x * x + y * y + z * z))

    def evaluate(self, wo: Vec3, wi: Vec3, mut pdf: Float32) -> Vec3:
        pdf = 0
        var ci = self.n.dot(wi)
        var co = self.n.dot(wo)
        if ci <= 0 or co <= 0:
            return Vec3()
        var h = unit(wi + wo)
        var x = h.dot(self.tangent) / self.width
        var y = h.dot(self.bitangent) / self.height
        var z = h.dot(self.n)
        var t = x * x + y * y + z * z
        var D = 1 / (PI * self.width * self.height * t * t)
        var f = fresnel(self.f0, h.dot(wo))
        var g = self.smith(wo, co) * self.smith(wi, ci)
        pdf = (1 - self.spec) * ci / PI + self.spec * D * z / (4 * max(Float32(1e-6), wo.dot(h)))
        return mul(Vec3(1, 1, 1) - f, self.diffuse) * (ci / PI) + f * (g * D / (4 * co))

    def sample(self, wo: Vec3, mut rng: UInt32) -> Vec3:
        var a = rand(rng) * (2 * PI)
        var u = rand(rng)
        var x = self.tangent * cos(a)
        var y = self.bitangent * sin(a)
        if rand(rng) < self.spec:
            var h = unit(self.n + (x * self.width + y * self.height) * sqrt(u / (1 - u)))
            return h * (2 * h.dot(wo)) - wo
        return (x + y) * sqrt(u) + self.n * sqrt(1 - u)


def finish(b: FP, k: Int, p: Vec3, var n: Vec3, tri: Int) -> Finish:
    var col = xyz(b, k)
    var metal = b[unsafe_offset=k + 3]
    var coat = b[unsafe_offset=k + 7]
    var rough = b[unsafe_offset=k + 4]
    var grain = b[unsafe_offset=k + 6]
    var pattern = Int(b[unsafe_offset=k + 9])
    var axis_x = Vec3(1, 0, 0)
    var axis_y = Vec3(0, 1, 0)
    if tri >= 0:
        axis_x = xyz(b, tri + 29)
        axis_y = xyz(b, tri + 32)
    var axis_z = axis_x.cross(axis_y)
    var plane = Int(b[unsafe_offset=k + 11])
    var scale = b[unsafe_offset=k + 10]
    var start = (
        HEADER
        + NODE * Int(b[unsafe_offset=13])
        + TRI * Int(b[unsafe_offset=28])
        + 4 * Int(b[unsafe_offset=29]) * Int(b[unsafe_offset=30])
    )
    comptime for slot in range(3):
        var key = k + 13 + 2 * slot
        if b[unsafe_offset=key] > 0:
            var offset = Int(b[unsafe_offset=key]) - 1 + 65536 * Int(b[unsafe_offset=key + 1])
            var value = texel(b, start + offset, p, plane, scale)
            comptime if slot == 0:
                if pattern == 6:
                    var weight = ease(0, 0.16, n.dot(axis_z))
                    col = col * (1 - weight) + value * weight
                else:
                    col = mul(col, value)
            elif slot == 1:
                rough = value.x
            else:
                var a = axis_y if plane == 2 else axis_x
                var v = axis_y if plane == 0 else axis_z
                var t = unit(a - n * n.dot(a))
                if t.dot(t) > 0.99:
                    var c = n.cross(t)
                    if c.dot(v) < 0:
                        c = -c
                    var q = value * 2 - Vec3(1, 1, 1)
                    n = unit(t * q.x + c * q.y + n * max(Float32(0.01), q.z))
    var bump = Vec3()
    if pattern == 1:
        var warp = noise(mul(p, Vec3(0.085, 0.014, 0.085)))
        var ring = Vec3(p.x + 6, 0, p.z + 2).length() + 0.95 * warp + 0.3 * noise(p * 0.17)
        var stripe = 0.5 + 0.5 * cos(5.7 * ring)
        var pore = field(mul(p, Vec3(6, 0.36, 6)), bump)
        var g = noise(mul(p, Vec3(1.5, 0.037, 1.5)))
        col = col * min(
            Float32(1.8),
            max(
                Float32(0.18),
                1 + 0.52 * g + 0.34 * warp - 0.38 * stripe * stripe - 0.56 * ease(0.25, 0.74, pore),
            ),
        )
        rough += 0.06 * (g + pore)
        bump = mul(bump, Vec3(0.023, 0.002, 0.023))
    elif pattern == 2:
        rough += 0.045 * noise(mul(p, Vec3(0.03, 9, 9))) + 0.024 * noise(p * 0.26)
        _ = field(mul(p, Vec3(0.11, 10, 10)), bump)
        bump = mul(bump, Vec3(0.0001, 0.0022, 0.0022))
    elif pattern == 3:
        rough += 0.02 * field(p * 1.6, bump)
        bump = bump * 0.006
    elif pattern == 4:
        var r = Vec3(p.x, 0, p.z).length()
        var a = 0.85 * exp(-r * 0.08) + 0.22 * noise(p * 0.13)
        var q = Vec3(cos(a) * p.x + sin(a) * p.z, p.y, cos(a) * p.z - sin(a) * p.x)
        var fine = field(p * 7.5, bump)
        var m = 0.50 * noise(q * 0.26) + 0.24 * noise(q * 0.67) + 0.13 * noise(p * 2.3) + 0.11 * fine
        var hue = sat(0.56 + 0.70 * m - 0.42 * ease(22, 26, r) - 0.6 * (1 - ease(1, 4, r)))
        col = mul(col, Vec3(0.24, 0.11, 0.05) + Vec3(1.01, 1.45, 1.25) * hue)
        rough = 0.14 + 0.28 * hue
        var curl = Vec3()
        _ = field(q * 0.88, curl)
        bump = bump * 0.031 + curl * 0.034
    elif pattern == 5:
        col = col * (1 + 0.53 * field(mul(p, Vec3(2.9, 0.38, 2.9)), bump))
        bump = bump * 0.042
    elif pattern == 6:
        col = col * (1 + 0.025 * field(p * 0.45, bump))
        bump = bump * 0.025
    elif pattern == 7:
        col = Vec3(0.012, 0.036, 0.19) + Vec3(0.008, 0.484, 0.43) * ease(-240, 250, p.y)
    elif pattern == 8:
        col = col * (1 + 0.056 * noise(p * 2.85))
    elif pattern == 9:
        col = col * (0.96 + 0.04 * noise(p * 2.95))
    elif grain > 0:
        var q = mul(p, Vec3(0.41, 0.025, 0.41))
        var g = (
            0.45 * noise(q)
            + 0.28 * noise(q * 2.2)
            + 0.18 * sin(Vec3(q.x, 0, q.z).length() * 17 + noise(q) * 6)
        )
        col = col * (1 + grain * g)
    if k == MATERIAL + 32 * 256 and b[unsafe_offset=18] > 0:
        var q = p * 0.0145
        var vein = (
            q.x
            + 0.61 * q.z
            + 0.67 * noise(q)
            + 0.28 * noise(q * 3.6)
            + 0.09 * noise(q * 11)
            + 0.024 * noise(q * 48)
        )
        var line = abs(vein * 0.36 - floor(vein * 0.36) - 0.5)
        col = col * (
            1
            - 0.32 * exp(-line * line / 0.001024)
            - 0.32 * exp(-line * line / 0.000036)
            + 0.09 * noise(q * 2)
            + 0.03 * noise(q * 28)
        )
        _ = field(q * 57, bump)
        bump = bump * 0.004
    n = unit(n + axis_x * bump.x + axis_y * bump.y + axis_z * bump.z)
    col = Vec3(sat(col.x), sat(col.y), sat(col.z))
    rough = sat(rough)
    var f = Vec3(0.04, 0.04, 0.04) * (1 - metal) + col * metal
    f = f + (Vec3(1, 1, 1) - f) * (0.04 * coat)
    var alpha = max(Float32(0.003), rough * rough * (1 - 0.55 * coat))
    var aspect = sqrt(1 - 0.9 * b[unsafe_offset=k + 8])
    var axis = axis_y if abs(n.dot(axis_y)) < 0.999 else axis_x
    var tangent = unit(axis - n * n.dot(axis))
    return Finish(
        col * (1 - metal),
        f,
        alpha * aspect,
        alpha / aspect,
        0.24 + 0.76 * metal,
        n,
        tangent,
        n.cross(tangent),
    )


def radiance(b: FP, var o: Vec3, var d: Vec3, mut rng: UInt32, band: Int) -> Vec3:
    var result = Vec3()
    var weight = Vec3(1, 1, 1)
    var previous: Float32 = 0
    var lights = Int(b[unsafe_offset=15])
    for bounce in range(Int(b[unsafe_offset=14])):
        var h = trace(b, o, d, FAR, False)
        if b[unsafe_offset=38] > 0:
            var selected = h.tri >= 0 and b[unsafe_offset=h.tri + 27] == b[unsafe_offset=39]
            if b[unsafe_offset=38] == 1:
                return Vec3(1, 1, 1) if selected else Vec3()
            if h.tri < 0:
                return Vec3(0.012, 0.016, 0.025)
            var light = unit(
                xyz(b, 6) * (-0.46 + 0.48 * (rand(rng) - 0.5))
                + xyz(b, 9) * (0.65 + 0.5 * (rand(rng) - 0.5))
                - xyz(b, 3)
            )
            var normal = h.n if h.n.dot(d) < 0 else -h.n
            var dot_nl = normal.dot(light)
            var point = o + d * h.dist + normal * 0.48
            var visible = dot_nl > 0 and trace(b, point, light, FAR, True).tri == -1
            var rim = 1 - sat(-normal.dot(d))
            rim *= rim
            if selected:
                var tangent = unit(xyz(b, h.tri + 3))
                var sheen = bell(tangent.dot(unit(light - d)) / 0.17)
                var lit = Float32(1.24) if visible else Float32(0.69)
                var gloss = Float32(0.015) if visible else Float32(0.001)
                return xyz(b, MATERIAL + Int(b[unsafe_offset=39]) * 32) * lit + Vec3(1, 0.68, 0.52) * (
                    gloss * sheen + 0.026 * rim
                )
            return (
                Vec3(0.48, 0.51, 0.56) * (0.23 + (Float32(0.77) if visible else Float32(0.0)) * sat(dot_nl))
                + Vec3(0.09, 0.09, 0.09) * rim
            )
        var emitter = -1
        var density: Float32 = 0
        if bounce > 0:
            for j in range(lights):
                var l = LIGHT + 16 * j
                var normal = xyz(b, l + 3)
                var cosine = -d.dot(normal)
                if cosine <= 1e-6:
                    continue
                var diff = o - xyz(b, l)
                var t = diff.dot(normal) / cosine
                if t <= EPS or t >= h.dist:
                    continue
                var delta = diff + d * t
                var x = xyz(b, l + 6)
                var y = xyz(b, l + 9)
                if abs(delta.dot(x)) * 2 <= x.dot(x) and abs(delta.dot(y)) * 2 <= y.dot(y):
                    emitter = l
                    h.dist = t
                    density = t * t / (cosine * b[unsafe_offset=l + 15] * Float32(lights))
        if emitter >= 0:
            var mis = power(previous, density) if previous > 0 else Float32(1)
            return result + mul(weight, xyz(b, emitter + 12)) * mis
        if h.tri == -1:
            var bg = sky(b, o, d, bounce == 0, density)
            var mis = power(previous, density) if previous > 0 else Float32(1)
            return result + mul(weight, bg) * mis
        var p = o + d * h.dist
        var enter = h.n.dot(d) < 0
        var n = h.n if enter else -h.n
        var k = MATERIAL + 256 * 32
        var local = p
        if h.tri >= 0:
            k = MATERIAL + Int(b[unsafe_offset=h.tri + 27]) * 32
            local = (
                xyz(b, h.tri + 18) * (1 - h.u - h.v) + xyz(b, h.tri + 21) * h.u + xyz(b, h.tri + 24) * h.v
            )
        var ior = b[unsafe_offset=k + 5]
        o = p + n * (EPS * 2)
        if ior > 1:
            if band >= 0:
                ior = b[unsafe_offset=46 + band]
            var split = dielectric(d, n, Float32(1) if enter else ior, ior if enter else Float32(1))
            if not enter:
                weight = mul(weight, transmit((Vec3(1, 1, 1) - xyz(b, k)) * 0.02, h.dist))
            if split.reflection >= 1 or rand(rng) < split.reflection:
                d = d - n * (2 * d.dot(n))
            else:
                o = p - n * (EPS * 2)
                d = split.transmitted
            previous = 0
            continue
        var bsdf = finish(b, k, local, n, h.tri)
        if lights > 0:
            var l = LIGHT + 16 * min(lights - 1, Int(rand(rng) * Float32(lights)))
            var dx = rand(rng) - 0.5
            var dy = rand(rng) - 0.5
            var delta = xyz(b, l) + xyz(b, l + 6) * dx + xyz(b, l + 9) * dy - o
            var dist = delta.length()
            var wi = unit(delta)
            var cosine = -wi.dot(xyz(b, l + 3))
            if cosine > 0 and n.dot(wi) > 0 and dist > EPS:
                var pdf: Float32 = 0
                var value = bsdf.evaluate(-d, wi, pdf)
                var light_pdf = dist * dist / (cosine * b[unsafe_offset=l + 15] * Float32(lights))
                if trace(b, o, wi, dist - EPS, True).tri == -1:
                    var mis = power(light_pdf, pdf) if bounce + 1 < Int(b[unsafe_offset=14]) else Float32(1)
                    result = result + mul(weight, mul(value, xyz(b, l + 12))) * (mis / light_pdf)
        if b[unsafe_offset=35] > 0:
            var wi = env_direction(b, rng)
            if n.dot(wi) > 0:
                var pdf: Float32 = 0
                var value = bsdf.evaluate(-d, wi, pdf)
                var env = sky(b, o, wi, False, density)
                if density > 0 and trace(b, o, wi, FAR, True).tri == -1:
                    var mis = power(density, pdf) if bounce + 1 < Int(b[unsafe_offset=14]) else Float32(1)
                    result = result + mul(weight, mul(value, env)) * (mis / density)
        var next_dir = bsdf.sample(-d, rng)
        var bs = bsdf.evaluate(-d, next_dir, previous)
        if previous <= 1e-10:
            break
        weight = mul(weight, bs) * (1 / previous)
        d = next_dir
        if bounce >= 3:
            var keep = max(Float32(0.08), min(Float32(0.95), max(weight.x, max(weight.y, weight.z))))
            if rand(rng) > keep:
                break
            weight = weight * (1 / keep)
    return result


# Nine scalars per pixel: cumulative RGB, second moment, pinhole normal,
# depth and material. The pinhole guide stays fixed across sample batches.
def pixel(b: FP, dst: FP, i: Int, w: Int, start: Int, stop: Int):
    var right = xyz(b, 6)
    var up = xyz(b, 9)
    var eye = xyz(b, 0)
    var forward = xyz(b, 3)
    var x = Float32(i % w) - Float32(w) * 0.5
    var y = Float32(i // w) - Float32(w) * 0.5
    var scale = 2 * b[unsafe_offset=12] / Float32(w)
    var ortho = b[unsafe_offset=37]
    var j = i * 9
    var total = Vec3()
    var moment: Float32 = 0
    if start > 0:
        total = xyz(dst, j)
        moment = dst[unsafe_offset=j + 3]
    elif b[unsafe_offset=24] > 0:
        var offset = right * ((x + 0.5) * scale) - up * ((y + 0.5) * scale)
        var dir = forward if ortho > 0 else unit(forward + offset)
        var h = trace(b, eye + offset * ortho, dir, FAR, False)
        store3(dst, j + 4, h.n)
        dst[unsafe_offset=j + 7] = h.dist
        dst[unsafe_offset=j + 8] = b[unsafe_offset=h.tri + 28] if h.tri >= 0 else Float32(h.tri)
    else:
        store3(dst, j + 4, Vec3())
        dst[unsafe_offset=j + 7] = 0
        dst[unsafe_offset=j + 8] = 0
    for sample in range(start, stop):
        var rng = UInt32(i) * 2654435761 + UInt32(sample) * 2246822519 + 1
        var rx = rand(rng)
        var ry = rand(rng)
        var offset = right * ((x + rx) * scale) - up * ((y + ry) * scale)
        var d = forward if ortho > 0 else forward + offset
        var origin = eye + offset * ortho
        if b[unsafe_offset=23] > 0:
            var angle = 2 * PI * rand(rng)
            var aperture = b[unsafe_offset=23] * sqrt(rand(rng))
            var shift = (right * cos(angle) + up * sin(angle)) * aperture
            origin = origin + shift
            d = d - shift * (1 / b[unsafe_offset=22])
        d = unit(d)
        var v: Vec3
        if b[unsafe_offset=46] > 0:
            # Use correlated paths across the three wavelength bands.
            var seed = rng
            var red = radiance(b, origin, d, rng, 0)
            rng = seed
            var green = radiance(b, origin, d, rng, 1)
            rng = seed
            var blue = radiance(b, origin, d, rng, 2)
            v = Vec3(red.x, green.y, blue.z)
        else:
            v = radiance(b, origin, d, rng, -1)
        if b[unsafe_offset=44] > 0:
            v = vapor(b, origin, d, trace(b, origin, d, FAR, False).dist, v)
        var cap = b[unsafe_offset=49]
        v = Vec3(min(cap, v.x), min(cap, v.y), min(cap, v.z))
        total = total + v
        var lum = min(cap, luma(v))
        moment += lum * lum
    store3(dst, j, total)
    dst[unsafe_offset=j + 3] = moment
