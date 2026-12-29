"""Prisma Lab 01. Position-based fluid constraints and orthographic sphere depth."""
from std.math import sqrt, isfinite
from flint.core.math import Vec3
from flint.prisma.geometry import require


@fieldwise_init
struct Sphere(Copyable, ImplicitlyCopyable, Movable):
    var x: Float64
    var y: Float64
    var z: Float64
    var r2: Float64


def bound(v: Float64, limit: Int) -> Int:
    return Int(max(Float64(0), min(v, Float64(limit))))


def sphere_depth(
    spheres: List[Sphere], mut depth: List[Float64], width: Int, height: Int, shift: Float64 = 0
) raises:
    require(
        1 <= width <= 16384 and 1 <= height <= 16384 and len(depth) == width * height and isfinite(shift),
        "Invalid depth viewport",
    )
    var scale = Float64(height) * 0.5
    for s in spheres:
        require(s.r2 >= 0 and isfinite(s.x + s.y + s.z + s.r2), "Invalid sphere")
        var r = sqrt(s.r2) * scale
        var cx = s.x * scale + Float64(width) * 0.5 - shift
        var cy = s.y * scale + scale
        for j in range(bound(cy - r - 1, height), bound(cy + r + 2, height)):
            var dy = (Float64(j) - scale) / scale - s.y
            for i in range(bound(cx - r - 1, width), bound(cx + r + 2, width)):
                var dx = (Float64(i) - Float64(width) * 0.5 + shift) / scale - s.x
                var d = s.r2 - dx * dx - dy * dy
                if d >= 0:
                    var k = j * width + i
                    depth[k] = max(depth[k], s.z + sqrt(d))


def tank(v: Float32) -> Float32:
    return max(Float32(-1.05), min(Float32(1.05), v))


def clamp_tank(v: Vec3) -> Vec3:
    return Vec3(tank(v.x), tank(v.y), tank(v.z))


@fieldwise_init
struct Neighbor(Copyable, ImplicitlyCopyable, Movable):
    var index: Int
    var weight: Float32
    var gradient: Vec3


@fieldwise_init
struct Stats(Copyable, ImplicitlyCopyable, Movable):
    var before: Float32
    var after: Float32


struct Fluid(Movable):
    var h: Float32
    var rest: Float32
    var side: Int
    var cached: Bool
    var head: List[Int]
    var links: List[Neighbor]
    var counts: List[Int]
    var next: List[Int]
    var predicted: List[Vec3]
    var delta: List[Vec3]
    var multiplier: List[Float32]

    def __init__(out self, spacing: Float32, cache: Bool = False) raises:
        require(spacing >= 0.018 and spacing <= 0.3, "Invalid particle spacing")
        self.cached = cache
        self.h = 1.85 * spacing
        self.side = Int(2.1 / self.h) + 4
        self.head = List[Int](length=self.side * self.side * self.side, fill=-1)
        self.rest = 0
        self.links = []
        self.counts = []
        self.next = []
        self.predicted = []
        self.delta = []
        self.multiplier = []
        for i in range(-1, 2):
            for j in range(-1, 2):
                for k in range(-1, 2):
                    var q = max(
                        Float32(0),
                        1
                        - Float32(i * i + j * j) * (spacing / self.h) * (spacing / self.h)
                        - Float32(k * k) * (spacing / self.h) * (spacing / self.h),
                    )
                    self.rest += q * q * q

    def cell(self, p: Vec3) -> Int:
        return (
            1
            + Int((p.x + 1.05) / self.h)
            + self.side * (1 + Int((p.y + 1.05) / self.h) + self.side * (1 + Int((p.z + 1.05) / self.h)))
        )

    def neighbors(self, i: Int, mut found: List[Neighbor]):
        found.clear()
        var first = self.cell(self.predicted[i])
        for z in range(-1, 2):
            for y in range(-1, 2):
                for x in range(-1, 2):
                    var j = self.head[first + x + self.side * (y + self.side * z)]
                    while j >= 0:
                        var d = (self.predicted[i] - self.predicted[j]) * (1 / self.h)
                        var s = 1 - d.dot(d)
                        if s > 0:
                            found.append(Neighbor(j, s * s * s, d * (-6 * s * s / self.rest)))
                        j = self.next[j]

    def reuse(self, i: Int, mut found: List[Neighbor]):
        if not self.cached or self.counts[i] < 0:
            self.neighbors(i, found)
            return
        found.clear()
        for j in range(self.counts[i]):
            found.append(self.links[40 * i + j])

    def solve(mut self, apply: Bool) -> Float32:
        for i in range(len(self.head)):
            self.head[i] = -1
        for i in range(len(self.predicted)):
            var j = self.cell(self.predicted[i])
            self.next[i] = self.head[j]
            self.head[j] = i
        var peak: Float32 = 0
        var found = List[Neighbor]()
        for i in range(len(self.predicted)):
            self.neighbors(i, found)
            var rho: Float32 = 0
            var norm: Float32 = 0
            var total = Vec3()
            if self.cached:
                self.counts[i] = len(found) if len(found) <= 40 else -1
                for j in range(self.counts[i]):
                    self.links[40 * i + j] = found[j]
            for e in found:
                rho += e.weight
                total = total + e.gradient
                norm += e.gradient.dot(e.gradient)
            var excess = max(Float32(0), rho / self.rest - 1)
            peak = max(excess, peak)
            self.multiplier[i] = -excess / (total.dot(total) + norm + 0.025)
        if apply:
            for i in range(len(self.predicted)):
                self.reuse(i, found)
                var grad = Vec3()
                for e in found:
                    grad = grad + e.gradient * (self.multiplier[i] + self.multiplier[e.index])
                self.delta[i] = grad * (self.h * 0.72)
            for i in range(len(self.predicted)):
                self.predicted[i] = clamp_tank(self.predicted[i] + self.delta[i])
        return peak

    def step(
        mut self, mut p: List[Vec3], mut v: List[Vec3], dt: Float32, iterations: Int, gravity: Vec3 = Vec3()
    ) raises -> Stats:
        var size = len(p)
        require(
            size == len(v)
            and 1 <= size <= 1000000
            and dt >= 0.00001
            and dt <= 0.05
            and 0 <= iterations <= 12,
            "Invalid fluid step",
        )
        require(not self.cached or size <= 100000, "Neighbor cache size exceeded")
        if len(self.predicted) != size:
            self.predicted = List[Vec3](length=size, fill=Vec3())
            self.delta = List[Vec3](length=size, fill=Vec3())
            self.next = List[Int](length=size, fill=0)
            self.multiplier = List[Float32](length=size, fill=0)
            if self.cached:
                self.links = List[Neighbor](length=size * 40, fill=Neighbor(0, 0, Vec3()))
                self.counts = List[Int](length=size, fill=0)
        for i in range(size):
            var q = p[i] + (v[i] + gravity * dt) * dt
            require(isfinite(q.x + q.y + q.z), "Invalid fluid state")
            self.predicted[i] = clamp_tank(q)
        var before = self.solve(iterations > 0)
        for _ in range(1, iterations):
            _ = self.solve(True)
        var after = self.solve(False) if iterations > 0 else before
        for i in range(size):
            v[i] = (self.predicted[i] - p[i]) * (1 / dt)
        if iterations > 0:
            var found = List[Neighbor]()
            for i in range(size):
                var sum = Vec3()
                self.reuse(i, found)
                for e in found:
                    sum = sum + (v[e.index] - v[i]) * e.weight
                self.delta[i] = sum * (0.07 / self.rest)
            for i in range(size):
                v[i] = v[i] + self.delta[i]
        for i in range(size):
            p[i] = self.predicted[i]
        return Stats(before, after)
