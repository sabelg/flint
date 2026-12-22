"""Lab 01 scene.mjs surfaces. Convert each study unit to 250 mm."""
from std.math import abs, cos, exp, sin, pow
from flint.core.math import Vec3
from flint.prisma.geometry import unit, PI, Solid
from flint.prisma.nectar import random, rx, rz, surface


@fieldwise_init
struct Patch(Copyable, ImplicitlyCopyable, Movable):
    var coin: Int
    var angle: Float32
    var r: Float32
    var y: Float32
    var w: Float32
    var v: Float32
    var d: Float32
    var seed: Float32
    var side: Float32
    var length: Float32

    def point(self, u: Float32, t: Float32) -> Vec3:
        if self.coin >= 0:
            var s = t * 2 - 1
            var q = abs(s)
            var f = max(Float32(0), (q - 0.65) / 0.35) * PI * 0.5
            var radius = 0.343 + 0.002 * cos(s / 0.65 * PI) if q < 0.65 else 0.341 * cos(f) + 0.0001
            var z = (
                0.045 * min(q / 0.55, Float32(1))
                + 0.014 * min(Float32(1), max(Float32(0), (q - 0.55) / 0.1))
                + 0.024 * sin(f)
            )
            var p = Vec3(radius * cos(u), radius * sin(u), -z if s < 0 else z)
            var offset = Float32(self.coin - 1)
            return rz(rx(p, Float32(1.04 if self.coin == 1 else 0.96)), self.angle) + Vec3(
                offset * 0.021, -offset * 0.689, 0
            )
        var local: Vec3
        if self.length > 0:
            var b = 0.0032 * (1 - 0.55 * t) + 0.005 * pow(t, Float32(20))
            local = Vec3(
                self.side * t * t + b * cos(u),
                0.026 - self.length * t + b * sin(u),
                self.d * 0.86 + 0.094 * (1 - exp(-5 * t)) + 0.038 * t * t,
            )
        else:
            var f = (t - 0.5) * (PI - 0.003)
            var q = pow(cos(f), Float32(0.86)) * (
                1 + 0.031 * sin(3 * u + self.seed) * cos(f) + 0.024 * cos(4 * u + f)
            )
            local = Vec3(
                self.w * q * cos(u) + 0.017 * sin(2 * f + self.seed),
                self.v * sin(f),
                -self.d * q * sin(u) + 0.028 * sin(f + self.seed),
            )
        var a = self.angle
        var p = Vec3(
            (self.r + local.z) * sin(a) + local.x * cos(a),
            self.y + local.y,
            (self.r + local.z) * cos(a) - local.x * sin(a),
        )
        return rz(rx(p, 0.29), -0.089) * 0.934 - Vec3(0, 0.062, 0)

    def append(self, mut mesh: Solid, n: Int, rows: Int):
        var base = len(mesh.points)
        var h: Float32 = 0.00012
        for j in range(rows + 1):
            var t = Float32(j) / Float32(rows)
            for i in range(n):
                var u = Float32(i) * 2 * PI / Float32(n)
                var du = self.point(u + h, t) - self.point(u - h, t)
                var dt = self.point(u, min(Float32(1), t + h)) - self.point(u, max(Float32(0), t - h))
                mesh.vertex(self.point(u, t) * 250, unit(du.cross(dt)))
        surface(mesh, base, n, rows)


def coins() -> Solid:
    var out = Solid()
    var angles: List[Float32] = [-0.85, 0.82, -0.76]
    for i in range(3):
        Patch(i, angles[i], 0, 0, 0, 0, 0, 0, 0, 0).append(out, 128, 48)
    return out^


def ruby(styles: Bool) -> Solid:
    var mesh = Solid()
    var seed = UInt32(1924)
    var radii: List[Float32] = [0.552, 0.633, 0.61, 0.556, 0.492, 0.409, 0.294, 0.146, 0]
    var counts: List[Int] = [13, 15, 14, 13, 12, 10, 7, 4, 1]
    var ys: List[Float32] = [0.767, 0.546, 0.318, 0.08, -0.15, -0.373, -0.581, -0.736, -0.818]
    for j in range(9):
        var level = Float32(j)
        for k in range(counts[j]):
            var angle = (
                (Float32(k) + Float32(j % 2) * 0.45 + random(seed) * 0.13) * 2 * PI / Float32(counts[j])
            )
            var r = radii[j] + 0.029 * (random(seed) - 0.5)
            var y = ys[j] + 0.038 * (random(seed) - 0.5) + 0.026 * sin(3 * angle + 0.7 * level)
            var w = (0.184 + 0.033 * (random(seed) - 0.5)) * (1 - 0.034 * level)
            var v = 0.173 + 0.049 * random(seed) - 0.005 * level
            var d = 0.198 + 0.03 * random(seed) - 0.005 * level
            var cell = Patch(-1, angle, r, y, w, v, d, random(seed) * 6, 0, 0)
            if not styles:
                cell.append(mesh, 24, 16)
            if random(seed) < 0.69:
                cell.side = (random(seed) - 0.5) * 0.18
                cell.length = 0.10 + 0.13 * random(seed)
                if styles:
                    cell.append(mesh, 6, 10)
    return mesh^
