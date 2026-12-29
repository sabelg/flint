"""Lab 01 water.cpp and lab.cpp. Orthographic splats and directional depth maps."""
from std.math import sqrt, isfinite
from flint.core.detsort import stable_order_f32
from flint.core.math import Vec3
from flint.prisma.geometry import require, perp, unit
from flint.prisma.lab import Fluid
from flint.prisma.portrait import between
from flint.prisma.textures import ease

comptime RES = 205
comptime SPAN = Float32(2.24)


struct Sun(Movable):
    var z: Vec3
    var x: Vec3
    var y: Vec3
    var depth: List[Float32]

    def __init__(out self, direction: Vec3):
        self.z = unit(direction)
        self.x = perp(self.z)
        self.y = self.z.cross(self.x)
        self.depth = List[Float32](length=RES * RES, fill=-9)

    def project(self, point: Vec3) -> Int:
        var i = max(1, min(RES - 2, Int((point.dot(self.x) / SPAN + 0.5) * RES)))
        var j = max(1, min(RES - 2, Int((point.dot(self.y) / SPAN + 0.5) * RES)))
        return i + j * RES

    def capture(mut self, point: Vec3):
        var k = self.project(point)
        self.depth[k] = max(self.depth[k], point.dot(self.z))

    def light(self, point: Vec3) -> Float32:
        var k = self.project(point)
        var d = point.dot(self.z)
        var value: Float32 = 0
        for j in range(-1, 2):
            for i in range(-1, 2):
                value += ease(0.14, 0.003, self.depth[k + i + j * RES] - d)
        return value / 9


def mist(points: List[Vec3], width: Int, radius: Float32 = 0.00265) raises -> List[Float32]:
    """Return the linear grayscale film in back-to-front order."""
    require(
        1 <= width <= 4096 and radius > 0 and radius <= 0.1 and 0 < len(points) <= 1000000, "Invalid cloud"
    )
    var key = Sun(Vec3(-0.9, 2.7, -0.3))
    var rim = Sun(Vec3(2, 0.9, 1))
    var z = List[Float32](capacity=len(points))
    for p in points:
        require(isfinite(p.length_squared()) and p.length_squared() < 10000, "Invalid particle")
        key.capture(p)
        rim.capture(p)
        z.append(p.z)
    var order = stable_order_f32(z)
    var out = List[Float32](length=width * width, fill=0.0014)
    var r = radius * Float32(width) / SPAN
    for index in order:
        var p = points[index]
        var x = (0.5 + p.x / SPAN) * Float32(width)
        var y = (0.5 - p.y / SPAN) * Float32(width)
        var k = key.light(p)
        var l = rim.light(p)
        var value = 0.004 + (0.58 * k * k + 0.24 * l * l) * (0.18 + 0.82 * ease(-0.58, 0.47, p.y))
        for j in range(max(0, Int(y - r - 1)), min(width, Int(y + r + 1))):
            for i in range(max(0, Int(x - r - 1)), min(width, Int(x + r + 1))):
                var dx = Float32(i) + 0.5 - x
                var dy = Float32(j) + 0.5 - y
                var d = sqrt(dx * dx + dy * dy)
                var a = max(Float32(0), min(Float32(1), r + 0.5 - d)) * min(Float32(1), 2 * r)
                var index2 = j * width + i
                out[index2] += (value * (1.16 - 0.42 * d / (r + 0.5)) - out[index2]) * a
    return out^


def impact(steps: Int, iterations: Int = 3, cached: Bool = True) raises -> List[Vec3]:
    """Run the two colliding drops at 120 Hz with the original 0.04 lattice."""
    require(0 <= steps <= 96 and 0 <= iterations <= 12, "Invalid water step")
    var points = List[Vec3]()
    var velocities = List[Vec3]()
    var seed = UInt32(8147)
    for direction in [-1, 1]:
        var s = Float32(direction)
        for i in range(-10, 11):
            for j in range(-10, 11):
                for k in range(-10, 11):
                    var q = Vec3(Float32(i), Float32(j), Float32(k)) * 0.04
                    if q.length() > 0.395:
                        continue
                    var jitter = Vec3(
                        between(seed, -0.5, 0.5), between(seed, -0.5, 0.5), between(seed, -0.5, 0.5)
                    )
                    points.append(q + Vec3(0.485 * s, 0.073 * s, 0) + jitter * 0.0025)
                    velocities.append(
                        Vec3(-s * 1.34, 0.08 * s, 0.024 * s) + Vec3(0.32, 0.57, 0.06).cross(q)
                    )
    var fluid = Fluid(0.04, cached)
    for _ in range(steps):
        _ = fluid.step(points, velocities, 1.0 / 120, iterations)
    return points^
