"""Where Dawn Lands • a 16 second, 24 fps procedural Flint short.

Run from the Flint root. Pass a frame range [start, end), a width (multiple
of 16), and an existing output directory. Each frame is independently seekable.
"""
from std.sys import argv
from std.math import sin, cos, tan, exp, sqrt, max, min, abs, floor
from flint.core.math import Vec3
from flint.studio.capture_surface import CaptureSurface
from flint.cycles.synth import encode_wav16
from flint.assets.image import decode_png, encode_png, NativeImage
from flint.camera.spline_sequencer import DroneKeyframe, DroneSplinePath, evaluate_drone_spline
from flint.platform.os import read_bytes, write_bytes
from flint.procedural.noise import fbm2d, simplex2d
from flint.procedural.shapes import icosahedron

comptime TAU = Float32(6.2831853)
comptime FPS = 24


def clip(x: Float32) -> Float32:
    return max(Float32(0), min(Float32(1), x))


def ease(a: Float32, b: Float32, t: Float32) -> Float32:
    var v = clip((t - a) / (b - a))
    return v * v * (3 - 2 * v)


def mix(a: Vec3, b: Vec3, t: Float32) -> Vec3:
    return a + (b - a) * t


def rnd(i: Int) -> Float32:
    var x = UInt32(i) * UInt32(747796405) + UInt32(2891336453)
    x = ((x >> ((x >> 28) + 4)) ^ x) * UInt32(277803737)
    return Float32((x >> 22) ^ x) * Float32(2.3283064365e-10)


def turn(v: Vec3, angle: Float32) -> Vec3:
    return Vec3(v.x * cos(angle) - v.y * sin(angle), v.y * cos(angle) + v.x * sin(angle), v.z)


def height(x: Float32, z: Float32) -> Float32:
    return (
        0.18 * sin(x * 0.65 + z * 0.28)
        + 0.14 * sin(z * 0.76)
        + 0.05 * simplex2d(x * 0.45, z * 0.45)
        + ease(6, 24, z) * (1.4 * sin(x * 0.23 + 1) + 1.0)
    )


def traveler() -> Vec3:
    return Vec3(-3, height(-3, -1.5), -1.5)


def lift(t: Float32) -> Float32:
    return ease(4.28, 5.54, t) - ease(9.5, 12.9, t)


def casting(t: Float32) -> Float32:
    return ease(6.36, 7.05, t) - ease(7.4, 9.3, t)


def chest(t: Float32) -> Vec3:
    return traveler() + Vec3(0.05 + 0.15 * casting(t), 1.34 + 0.025 * sin(t * 2) - 0.11 * casting(t), 0)


def heart(t: Float32) -> Vec3:
    return Vec3(3.15 - 0.62 * sin(0.56 * t), 4.0 + 0.81 * ease(2, 7.7, t) + 0.18 * sin(t * 2), 2.34)


def mote(t: Float32) -> Vec3:
    var u = ease(6.9, 10.53, t)
    var hand = chest(t) + Vec3(0.373 + 0.30 * casting(t), 0.008 + 0.17 * casting(t), 0.075)
    var p = mix(hand, heart(t) + Vec3(-0.7, 0, -0.79), u)
    return p + Vec3(0.31, 0.21, -0.54) * sin(u * TAU * 0.5)


def camera(t: Float32) -> DroneSplinePath:
    var path = DroneSplinePath("The meeting")
    if t < 4:
        path.keyframes.append(DroneKeyframe(0, Vec3(-5.05, 1.1, -6.7), Vec3(-0.3, 3.1, 1.4), 0, 52))
        path.keyframes.append(DroneKeyframe(4, Vec3(-4.5, 1.43, -8.75), Vec3(0.2, 3.52, 1), 0, 51))
    elif t < 5.25:
        # Low three-quarter push-in, cut to the side as the hands meet.
        path.keyframes.append(
            DroneKeyframe(4, Vec3(-1.03, 0.78, -2.54), Vec3(-2.84, 1.25, -1.5), 0, 29.4)
        )
        path.keyframes.append(
            DroneKeyframe(5.25, Vec3(-1.25, 0.93, -2.28), Vec3(-2.82, 1.29, -1.5), 0, 33)
        )
    elif t < 7.5:
        path.keyframes.append(
            DroneKeyframe(5.25, Vec3(-2.69, 0.89, -3.54), Vec3(-2.74, 1.14, -1.5), 0, 33)
        )
        path.keyframes.append(
            DroneKeyframe(6.36, Vec3(-2.85, 1.07, -3.64), Vec3(-2.69, 1.13, -1.5), 0, 33)
        )
        path.keyframes.append(
            DroneKeyframe(7.5, Vec3(-3.09, 1.21, -3.63), Vec3(-2.38, 1.22, -1.5), 0, 33)
        )
    elif t < 11.5:
        path.keyframes.append(
            DroneKeyframe(7.5, Vec3(-4.18, 0.72, -4.73), Vec3(0.45, 3.41, 1.5), -2, 55)
        )
        path.keyframes.append(DroneKeyframe(9.5, Vec3(-2.27, 1.3, -4.57), Vec3(2.1, 4.74, 1.7), -1, 53))
        path.keyframes.append(DroneKeyframe(11.5, Vec3(0.18, 2.2, -4.07), Vec3(2.43, 5.27, 2.04), 0, 51))
    else:
        path.keyframes.append(DroneKeyframe(11.5, Vec3(-3.9, 0.98, -11.2), Vec3(0.55, 3.82, 1), 0, 45))
        path.keyframes.append(DroneKeyframe(13.9, Vec3(-2.4, 1.84, -13.1), Vec3(0.64, 3.75, 1), 0, 43))
        path.keyframes.append(DroneKeyframe(16, Vec3(-0.6, 3.1, -17.0), Vec3(0.75, 3.22, 1), 0, 38))
    return path^


def pigment(i: Int) -> Vec3:
    var colors: Array[Vec3, 6] = [
        Vec3(251, 35, 26),
        Vec3(255, 189, 10),
        Vec3(37, 92, 252),
        Vec3(230, 24, 175),
        Vec3(105, 224, 34),
        Vec3(255, 87, 13),
    ]
    return colors[i % 6]


struct Scene(Movable):
    var w: Int
    var h: Int
    var t: Float32
    var eye: Vec3
    var right: Vec3
    var up: Vec3
    var front: Vec3
    var lens: Float32
    var color: List[Vec3]
    var depth: List[Float32]
    var facets: List[Vec3]
    var dawn: Float32

    def __init__(out self, width: Int, time: Float32):
        self.w = width
        self.h = width * 9 // 16
        self.t = time
        var cam = evaluate_drone_spline(camera(time), time)
        self.eye = cam.pos
        self.right = -cam.right
        self.up = cam.up
        self.front = cam.forward
        self.lens = Float32(self.h) * 0.5 / tan(cam.fov_deg * TAU / 720)
        self.depth = List[Float32](length=self.h * width, fill=0)
        self.color = List[Vec3](length=self.h * width, fill=Vec3())
        self.dawn = ease(10.5, 13.45, time)
        var mesh = icosahedron(1, 1)
        self.facets = List[Vec3]()
        for index in mesh.indices:
            var j = index * 3
            self.facets.append(Vec3(mesh.positions[j], mesh.positions[j + 1], mesh.positions[j + 2]))

    def project(self, p: Vec3) -> Vec3:
        var rel = p - self.eye
        var z = rel.dot(self.front)
        if z < 0.08:
            return Vec3(0, 0, -1)
        var scale = self.lens / z
        return Vec3(
            Float32(self.w) * 0.5 + scale * rel.dot(self.right),
            Float32(self.h) * 0.5 - scale * rel.dot(self.up),
            1 / z,
        )

    # Two-sided triangles, with reciprocal depth interpolated in screen space.
    def raster(mut self, a: Vec3, b: Vec3, c: Vec3, ink: Vec3):
        self.shaded(a, b, c, ink, ink, ink)

    def shaded(mut self, a: Vec3, b: Vec3, c: Vec3, ink: Vec3, ib: Vec3, ic: Vec3):
        if min(a.z, min(b.z, c.z)) <= 0:
            return
        var x0 = max(0, Int(min(a.x, min(b.x, c.x))))
        var x1 = min(self.w - 1, Int(max(a.x, max(b.x, c.x))))
        var y0 = max(0, Int(min(a.y, min(b.y, c.y))))
        var y1 = min(self.h - 1, Int(max(a.y, max(b.y, c.y))))
        if x1 < x0 or y1 < y0:
            return
        var ab = b - a
        var ac = c - a
        var det = ab.x * ac.y - ab.y * ac.x
        if abs(det) < 0.0001:
            return
        var inv = 1 / det
        for y in range(y0, y1 + 1):
            var dy = Float32(y) + 0.5 - a.y
            for x in range(x0, x1 + 1):
                var dx = Float32(x) + 0.5 - a.x
                var u = (dx * ac.y - dy * ac.x) * inv
                var v = (dy * ab.x - dx * ab.y) * inv
                if u >= 0 and v >= 0 and u + v <= 1:
                    var d = a.z + ab.z * u + ac.z * v
                    var k = y * self.w + x
                    if d > self.depth[k]:
                        self.depth[k] = d
                        self.color[k] = ink + (ib - ink) * (u * b.z / d) + (ic - ink) * (v * c.z / d)

    def tri(mut self, a: Vec3, b: Vec3, c: Vec3, ink: Vec3):
        self.raster(self.project(a), self.project(b), self.project(c), ink)

    def lit(mut self, a: Vec3, b: Vec3, c: Vec3, ink: Vec3):
        var n = (b - a).cross(c - a).normalized()
        var view = (self.eye - a).normalized()
        if n.dot(view) < 0:
            n = -n
        var sun = max(Float32(0), n.dot(Vec3(-0.73, 0.54, 0.42)))
        var rim = 1 - abs(view.dot(n))
        var ambient = 0.62 + 0.22 * n.y
        var paint = ink * (ambient + sun * 0.63) + Vec3(13, 16, 27) * (1 - sun)
        paint = paint + Vec3(115, 65, 26) * (rim * rim * (0.15 + sun))
        if ink.x > 250 and ink.y > 165:
            paint = ink * (0.9 + 0.22 * sun)
        self.tri(a, b, c, paint)

    def oval(mut self, p: Vec3, size: Vec3, ink: Vec3, tilt: Float32 = 0):
        var v = Array[Vec3, 3](fill=Vec3())
        for i in range(len(self.facets)):
            var a = self.facets[i]
            v[i % 3] = p + turn(Vec3(a.x * size.x, a.y * size.y, a.z * size.z), tilt)
            if i % 3 == 2:
                self.lit(v[0], v[1], v[2], ink)

    def limb(mut self, a: Vec3, b: Vec3, r: Float32, end: Float32, ink: Vec3):
        var axis = (b - a).normalized()
        var ref_axis = Vec3(0, 0, 1) if abs(axis.z) < 0.9 else Vec3(1, 0, 0)
        var u = axis.cross(ref_axis).normalized()
        var v = axis.cross(u)
        var last = u
        for i in range(1, 10):
            var angle = TAU * Float32(i) / 9
            var cur = u * cos(angle) + v * sin(angle)
            self.lit(a + last * r, a + cur * r, b + cur * end, ink)
            self.lit(a + last * r, b + cur * end, b + last * end, ink)
            last = cur

    def glow(mut self, center: Vec3, radius: Float32, ink: Vec3, occlude: Bool = True):
        var p = self.project(center)
        if p.z <= 0:
            return
        var size = radius * self.lens * p.z
        var inv = 1 / (size * size + 0.00001)
        for y in range(max(0, Int(p.y - size)), min(self.h, Int(p.y + size) + 1)):
            for x in range(max(0, Int(p.x - size)), min(self.w, Int(p.x + size) + 1)):
                var k = y * self.w + x
                if occlude and self.depth[k] > p.z * 1.055:
                    continue
                var dx = Float32(x) + 0.5 - p.x
                var dy = Float32(y) + 0.5 - p.y
                var d = clip(1 - (dx * dx + dy * dy) * inv)
                self.color[k] = self.color[k] + ink * (d * d * d * d)

    def skyline(mut self, env: NativeImage):
        # Far cloud bank and nearer hills drift at different rates as the
        # camera tracks the cast. Mirror the strip out of view behind the body.
        var profile = self.t >= 5.25
        var phase = self.t - Float32(5.25 if profile else 4.0)
        for y in range(self.h):
            var v = Float32(y) / Float32(self.h)
            var row = Int(v * 1040 + Float32(24) + 10 * sin(phase * 2))
            if profile:
                row = Int(v * 1050 + Float32(19))
            var pan = phase * (14 + 82 * ease(0.64, 0.90, v))
            for x in range(self.w):
                var u = Float32(x) / Float32(self.w)
                var col = Int(abs(u - 0.422) * 988 + pan * 0.35 + 8)
                var sy = row
                if u < 0.422:
                    sy = min(1079, row + Int(128 * (0.422 - u) + 20 * sin(11 * u)))
                    col = Int(484 - 390 * u + 0.4 * pan)
                if col > 655:
                    col = 1311 - col
                var p = env.pixels[sy * 656 + col]
                var ink = Vec3(Float32((p >> 16) & 255), Float32((p >> 8) & 255), Float32(p & 255))
                ink = mix(ink, Vec3(55, 79, 110), 0.25 * (1 - ease(0.17, 0.61, v)))
                self.color[y * self.w + x] = ink
                self.depth[y * self.w + x] = 0.01 + 0.04 * ease(0.66, 1, v)

    def sky(mut self):
        # Sample the cloud deck in direction space so it stays fixed through cuts.
        var sunlight = Vec3(-0.078, 0.245, 1).normalized()
        var sun = self.project(self.eye + sunlight * 1000)
        var step = 1
        for y in range(0, self.h, step):
            for x in range(0, self.w, step):
                var ray = (
                    self.front * self.lens
                    + self.right * (Float32(x) - Float32(self.w) * 0.5)
                    + self.up * (Float32(self.h) * 0.5 - Float32(y))
                ).normalized()
                var alt = ray.y
                var gold = Vec3(255, 181, 105)
                var horizon = mix(Vec3(248, 196, 134), gold, self.dawn)
                var dusk = mix(Vec3(42, 90, 149), Vec3(32, 99, 138), self.dawn)
                var sky = mix(horizon, dusk, ease(0.06, 0.50, alt))
                var r = (ray - sunlight).length()
                sky = sky + Vec3(110, 75, 23) * exp(-r * 4)
                var u = ray.x * 4 + self.t * 0.012
                var v = alt * 9
                var mass = fbm2d(u, v, 5, 2.13, 0.52, 46) + 0.14 * sin(v * 4)
                var cloud = ease(0.01, 0.13, mass) * ease(0.095, 0.24, alt)
                var cloud_color = mix(Vec3(255, 235, 196), Vec3(157, 169, 191), ease(0.035, 0.45, mass))
                cloud_color = mix(cloud_color, Vec3(255, 222, 166), clip(1 - r * 2.2))
                sky = mix(sky, cloud_color, cloud * 0.86)
                for yy in range(y, min(y + step, self.h)):
                    for xx in range(x, min(x + step, self.w)):
                        var dx = Float32(xx) - sun.x
                        var dy = Float32(yy) - sun.y
                        var d = sqrt(dx * dx + dy * dy) / self.lens
                        self.color[yy * self.w + xx] = mix(
                            sky, Vec3(255, 249, 203), 1 - ease(0.085, 0.086, d)
                        )

    def wilds(mut self):
        # Overlapping granite ridges, with cool aerial perspective in the valley.
        for layer in range(4):
            var z = Float32(115 - layer * 24)
            var last = Vec3()
            for i in range(-1800, 1801):
                var x = Float32(i) * z / 170
                var peak = abs(fbm2d(x * 0.014, Float32(layer + 7), 5, 2.05, 0.58, 12))
                var h = z * (
                    0.109
                    - 0.019 * Float32(layer)
                    + peak * 0.14
                    + 0.047 * sin(x * 0.064 + Float32(layer) * 2.3)
                )
                var top = Vec3(x, h, z)
                if i > -1800:
                    var col = mix(Vec3(175, 151, 127), Vec3(74, 88, 79), Float32(layer) / 3)
                    var foot = Vec3(x - 0.026 * z, -18, z)
                    self.tri(last, top, foot, col + Vec3(4, 3, 3) * clip((last.y - h) * 2))
                    self.tri(last, Vec3(last.x - 0.026 * z, -18, z), foot, col)
                last = top
        for i in range(2600):
            var x = (rnd(i + 483) - 0.5) * 220
            var z = 12 + 22 * rnd(i + 1290)
            var p = Vec3(x, height(x, z) - 0.4, z)
            var h = (0.35 + 2.8 * rnd(i + 876)) * (
                0.66 + 0.29 * sin(x * 0.4) + 0.4 * ease(5, 15, abs(x))
            )
            var ink = mix(Vec3(19, 47, 58), Vec3(92, 87, 106), ease(11, 32, z))
            for j in range(4):
                var base = p + Vec3(0, h * Float32(j) * 0.185, 0)
                var span = Vec3(h * (0.19 - 0.034 * Float32(j)), 0, 0)
                self.tri(base - span, base + span, base + Vec3(0, h * 0.46, 0), ink)
        for j in range(-40, 72):
            var z = Float32(j) * 0.5
            for i in range(-125, 125):
                var x = Float32(i) * 0.5
                var a = Vec3(x, height(x, z), z)
                var b = Vec3(x + 0.5, height(x + 0.5, z), z)
                var c = Vec3(x, height(x, z + 0.5), z + 0.5)
                var d = Vec3(x + 0.5, height(x + 0.5, z + 0.5), z + 0.5)
                var patch = 0.5 + 0.42 * simplex2d(x * 0.16, z * 0.21)
                var ink = mix(Vec3(23, 49, 52), Vec3(98, 113, 67), patch)
                ink = ink + Vec3(60, 22, 0) * self.dawn
                self.tri(a, b, c, ink)
                self.tri(c, b, d, ink * 1.03)

    def field(mut self, near: Float32 = 0.12):
        # Each tuft has a stable world seed. The same gust bends nearby stems.
        var cloak = traveler()
        for i in range(108000):
            var x = (rnd(i + 3958) - 0.5) * 36
            var z = (rnd(i + 151000) - 0.5) * 32
            var p = Vec3(x, 0, z)
            var rel = p - self.eye
            var distance = rel.dot(self.front)
            if distance < near or abs(rel.dot(self.right)) > distance * 0.83 + 0.8:
                continue
            p.y = height(x, z)
            var base = self.project(p)
            if base.y > Float32(self.h) + self.lens * base.z * 1.05:
                continue
            var clump = simplex2d(x * 0.19, z * 0.32)
            var seed = rnd(i + 72000)
            var wind = sin(x * 1.65 + z * 0.65 + self.t * 3) + 0.5 * cos(z * 2.4 + self.t * 4)
            var wave = ease(-1.3, 1.3, (self.t - 10.75) * 4.5 - sqrt(x * x + (z - 1) * (z - 1)))
            var tall = (0.13 + 0.244 * seed + clump * 0.09) * (
                1 - 0.7 * ease(0.95, 0.26, (p - cloak).length())
            )
            var tip = p + Vec3((-0.21 + wind * 0.23) * tall, tall, 0.1 * tall)
            var tint = clip(0.35 + 0.37 * clump + 0.32 * rnd(i))
            var shadow = (
                1
                - 0.45 * ease(1.35, 0, (p - cloak).length())
                - 0.42 * ease(3.4, 0, (p - Vec3(4.6, 0, 2.4)).length())
            )
            var green = mix(Vec3(56, 46, 29), Vec3(204, 180, 82), tint) + Vec3(30, 20, 0) * wave
            var blade = self.right * (0.006 + 0.011 * seed)
            green = green * shadow
            self.tri(p - blade, p + blade, tip, green)
            self.tri(p, p + blade * 1.6, tip + Vec3(0.11, -0.055, 0.07), green * 0.83)
            var bloom = ease(
                -0.018, 0.018, 0.129 + 0.14 * wave + max(Float32(0), clump) * 0.24 - rnd(i + 820000)
            )
            if bloom <= 0:
                continue
            var top = tip + Vec3(-0.036, 0.12 + 0.1 * seed, 0)
            self.tri(p - blade * 0.21, p + blade * 0.21, top, green)
            var f = rnd(i + 341234)
            var red = mix(Vec3(189, 36, 51), Vec3(255, 103, 52), seed)
            var tone = red if f < 0.62 else (Vec3(255, 194, 67) if f < 0.88 else Vec3(255, 235, 191))
            if f > 0.944 and seed > 0.42:
                tone = Vec3(103, 84, 174)
            tone = tone * shadow * (0.78 + 0.28 * wave + 0.14 * rnd(i + 72))
            var radius = (0.025 + 0.039 * seed) * (0.79 + 0.29 * wave) * bloom
            var last = Vec3(radius, 0.58 * radius, 0)
            for j in range(1, 7):
                var angle = TAU * Float32(j) / 6
                var petal = (
                    Vec3(cos(angle), -0.27 * sin(angle) + 0.46 + 0.39 * rnd(i + j), sin(angle)) * radius
                )
                var tip2 = (last + petal) * 0.73 + Vec3(0, radius * 0.31, 0)
                self.tri(top, top + last, top + petal, tone * (0.64 + 0.36 * rnd(i + j)))
                if distance < 12:
                    self.tri(top + last, top + tip2, top + petal, tone * (0.91 + 0.24 * rnd(i + 5 * j)))
                last = petal
            if distance < 9:
                self.tri(
                    top - blade * 0.5, top + blade * 0.5, top + Vec3(0, 0.04, -0.018), Vec3(67, 26, 42)
                )

    def portrait(mut self, center: Vec3):
        var t = self.t
        var skin = Vec3(249, 186, 127)
        var rust = Vec3(137, 46, 14)
        var dark = Vec3(48, 15, 14)
        var lean = -0.02 - 0.16 * lift(t) + 0.21 * casting(t)
        # Profile rings store forehead, cheek and jaw cross sections. Rotating
        # the entire profile keeps the features together through the wind-up.
        var profile: List[Vec3] = [
            Vec3(0.108, -0.229, 0.012),
            Vec3(0.171, -0.205, 0.074),
            Vec3(0.191, -0.156, 0.122),
            Vec3(0.198, -0.106, 0.152),
            Vec3(0.204, -0.047, 0.17),
            Vec3(0.197, -0.008, 0.178),
            Vec3(0.204, 0.056, 0.181),
            Vec3(0.195, 0.118, 0.171),
            Vec3(0.15, 0.193, 0.152),
            Vec3(0.04, 0.244, 0.052),
        ]
        for i in range(1, len(profile)):
            var prev = center
            var below = center
            for j in range(49):
                var a = TAU * Float32(j) / 48
                var pair = Array[Vec3, 2](fill=center)
                for k in range(2):
                    var ring = profile[i - 1 + k]
                    var back = 0.08 * ease(-0.13, -0.23, ring.y)
                    var local = Vec3(back + (ring.x - back) * cos(a), ring.y, ring.z * sin(a))
                    pair[k] = center + turn(local, lean)
                if j > 0:
                    var tone = 0.70 + 0.22 * cos(a) + 0.06 * sin(a) + 0.07 * sin(Float32(i) * 0.43)
                    var cheek = exp(-0.83 * Float32((i - 4) * (i - 4))) * abs(sin(2 * a))
                    var color = skin * tone + Vec3(8, -16, -11) * cheek
                    self.tri(prev, below, pair[0], color)
                    self.tri(pair[0], below, pair[1], color)
                prev = pair[0]
                below = pair[1]
        var nose = center + turn(Vec3(0.233, -0.063, 0), lean)
        var bridge = center + turn(Vec3(0.2, 0.027, 0), lean)
        var chin = center + turn(Vec3(0.198, -0.085, 0), lean)
        var mouth = center + turn(Vec3(0.198, -0.126, 0), lean)
        for i in range(2):
            var s = Float32(i * 2 - 1)
            var nostril = center + turn(Vec3(0.202, -0.071, s * 0.026), lean)
            self.tri(bridge, nose, nostril, skin * 0.89)
            self.tri(chin, nose, nostril, skin * 0.71)
            self.oval(center + Vec3(-0.036, -0.041, s * 0.17), Vec3(0.046, 0.067, 0.03), skin, 0.28)
            self.oval(
                center + Vec3(-0.037, -0.041, s * 0.188),
                Vec3(0.028, 0.043, 0.014),
                Vec3(176, 83, 49),
                0.28,
            )
            var open_eye = 1 - 0.96 * ease(0.14, 0, abs(t - 4.47))
            var upper = center
            var lower = center
            var brow = center
            for j in range(17):
                var f = Float32(j) / 16
                var z = 0.036 + 0.099 * f
                var x = 0.203 * sqrt(1 - (z / 0.183) * (z / 0.183)) + 0.002
                var y = -0.009 + 0.015 * f
                var arc = sin(f * TAU * 0.5) * open_eye
                var hi = center + turn(Vec3(x, y + 0.021 * arc, z * s), lean)
                var lo = center + turn(Vec3(x, y - 0.026 * arc, z * s), lean)
                var above = center + turn(
                    Vec3(x + 0.003, y + 0.028 + 0.026 * f + 0.009 * sin(f * 3), z * s), lean
                )
                if j > 0:
                    self.tri(upper, lower, hi, Vec3(255, 236, 200))
                    self.tri(lower, hi, lo, Vec3(255, 236, 200))
                    self.limb(upper, hi, 0.005, 0.005, dark)
                    self.limb(brow, above, 0.011 - 0.008 * f, 0.011 - 0.008 * f, Vec3(84, 30, 11))
                upper = hi
                lower = lo
                brow = above
            var iris = center + turn(Vec3(0.187, -0.004, s * 0.077), lean)
            self.oval(iris, Vec3(0.009, 0.023 * open_eye, 0.018), Vec3(58, 89, 53))
            self.oval(iris + Vec3(0.006, 0, 0), Vec3(0.007, 0.018 * open_eye, 0.011), dark)
            self.oval(
                iris + Vec3(0.013, 0.006, -0.004),
                Vec3(0.004, 0.005 * open_eye, 0.005),
                Vec3(255, 255, 218),
            )
            self.limb(
                mouth,
                center + turn(Vec3(0.185, -0.132, 0.051 * s), lean),
                0.004,
                0.002,
                Vec3(109, 38, 26),
            )
        self.oval(center + Vec3(-0.05, 0.104, 0), Vec3(0.21, 0.203, 0.205), rust, -0.16)
        # Layered, windswept locks. Short bangs leave the eyes exposed.
        for i in range(78):
            var a = Float32(i) * 2.39996
            var side = sin(a)
            var fore = cos(a)
            var root = center + Vec3(-0.036 + 0.098 * fore, 0.246, 0.102 * side)
            var mid = center + Vec3(0.195 * fore - 0.031, 0.173 + 0.084 * rnd(i + 201), 0.176 * side)
            var x = 0.256 * fore - 0.087 + 0.113 * rnd(i + 408) + 0.022 * sin(t * 5 + side)
            var tip = center + Vec3(
                x,
                0.039 + fore * 0.114 + 0.112 * rnd(i) - 0.027 * sin(Float32(i) * 0.3 + t * 4),
                0.202 * side,
            )
            var color = mix(Vec3(119, 34, 9), Vec3(249, 122, 31), rnd(i + 18))
            self.limb(root, mid, 0.046, 0.027, color)
            self.limb(mid, tip, 0.032, 0.001, color)
        for i in range(26):
            var f = Float32(i) / 25
            var z = 0.31 * (f - 0.5)
            var arc = 1 - abs(f * 2 - 1)
            var start = center + Vec3(0.001, 0.255 + 0.033 * arc, z)
            var mid = center + Vec3(0.138, 0.234 + 0.044 * arc, z - 0.043)
            var tip = center + Vec3(
                0.199 + 0.086 * rnd(i + 7),
                0.069 + 0.123 * rnd(i + 3) + 0.017 * sin(4 * t + f),
                z - 0.054,
            )
            var ginger = mix(Vec3(181, 55, 10), Vec3(255, 146, 42), rnd(i + 123))
            self.limb(start, mid, 0.038, 0.029, ginger)
            self.limb(mid, tip, 0.033, 0.001, ginger)
        # Curved locks overlap the temple and break up the silhouette.
        for i in range(70):
            var f = rnd(i + 813)
            var a = -2.49 + f * 2.24
            var b = a - 0.45
            var wind = sin(4 * t + Float32(i) * 0.2)
            var start = center + Vec3(-0.056, 0.283, 0.117 * sin(a))
            var mid = center + Vec3(0.219 * cos(a) - 0.04, 0.179 + 0.102 * rnd(i + 52), 0.209 * sin(a))
            var end = center + Vec3(
                0.294 * cos(b) - 0.023 - 0.019 * wind, 0.049 + 0.18 * rnd(i + 644), 0.225 * sin(b)
            )
            var color = mix(Vec3(142, 35, 10), Vec3(255, 139, 49), rnd(i + 93))
            var prev = start
            for k in range(1, 6):
                var u = Float32(k) / 5
                var pt = mix(mix(start, mid, u), mix(mid, end, u), u)
                self.limb(prev, pt, 0.041 * (1.2 - u), 0.041 * (1 - u), color)
                prev = pt
        for i in range(11):
            var root = center + Vec3(-0.04, 0.26, 0.13 * (rnd(i) - 0.5))
            var tip = root + Vec3(
                0.32 * rnd(i + 11) - 0.18, 0.012 + 0.074 * rnd(i + 145), 0.13 * (rnd(i + 6) - 0.5)
            )
            self.limb(root, tip, 0.022, 0.001, Vec3(243, 105, 24))

    def pilgrim(mut self, texture: NativeImage, relief: NativeImage):
        var p = traveler()
        var t = self.t
        var torso = chest(t)
        if t >= 4 and t < 7.5:
            self.painted_traveler(
                torso + Vec3(0.118 + 0.06 * casting(t), 0.4 + 0.012 * sin(3 * t), 0), texture, relief
            )
            return
        var shoulder = torso + Vec3(0, 0.042, 0)
        var wool = Vec3(113, 124, 54)
        var tan = Vec3(162, 97, 42)
        var leather = Vec3(70, 32, 21)
        var skin = Vec3(245, 170, 105)
        var cast = casting(t)
        var ready = lift(t)
        for i in range(2):
            var s = Float32(2 * i - 1)
            var foot = p + Vec3(0.24 * s, 0.11, 0.136 * s)
            var knee = mix(foot, p + Vec3(0, 0.89, 0.13 * s), 0.53) + Vec3(0.13 + 0.13 * cast, 0, 0)
            self.limb(foot, knee, 0.075, 0.098, leather)
            self.limb(knee, torso + Vec3(0, -0.47, 0.09 * s), 0.114, 0.139, Vec3(79, 54, 35))
            self.oval(foot + Vec3(0.053, 0, 0), Vec3(0.167, 0.105, 0.099), leather)
        self.limb(torso + Vec3(-0.065, -0.60, 0), torso, 0.21, 0.253, leather)
        self.limb(torso + Vec3(-0.05, -0.48, 0), torso + Vec3(-0.05, -0.39, 0), 0.248, 0.242, tan)
        self.limb(torso, torso + Vec3(0.078, 0.28, 0), 0.108, 0.085, Vec3(176, 85, 47))
        # Mantle opens on the chest and billows away from the casting arm.
        for row in range(21):
            var prev = p
            var below = p
            for col in range(45):
                var a = 0.72 + Float32(col) * (TAU - 1.44) / 44
                var fold = 0.061 * sin(a * 9 + t * 0.66)
                var pair = Array[Vec3, 2](fill=Vec3())
                for j in range(2):
                    var u = Float32(row + j) / 21
                    var width = 0.237 + u * (0.35 + fold)
                    var billow = sin(5 * u - 4 * t + 2 * a)
                    pair[j] = shoulder + Vec3(
                        width * cos(a) - u * (0.42 + u * (0.35 + 0.19 * billow + 0.6 * cast)),
                        0.095 - 1.24 * u + u * u * (0.11 * billow + 0.078 * cos(5 * a) + 0.39 * cast),
                        width * sin(a) + 0.1 * u * sin(3 * t + 4 * u),
                    )
                if col > 0:
                    var color = tan if row == 19 or col == 1 or col == 44 else wool * (1.0 + fold * 3)
                    self.lit(prev, pair[0], below, color)
                    self.lit(below, pair[0], pair[1], color)
                prev = pair[0]
                below = pair[1]
        self.mantle(shoulder)
        var center = torso + Vec3(0.118 + 0.06 * cast, 0.4 + 0.012 * sin(3 * t), 0)
        self.portrait(center)
        for i in range(2):
            var s = Float32(i * 2 - 1)
            var upper = shoulder + Vec3(0, -0.044, 0.216 * s)
            var wrist = torso + Vec3(
                0.1 + 0.29 * ready + 0.27 * cast + 0.103 * ease(5.6, 6.5, t) * ready,
                -0.62 + ready * 0.57 + 0.18 * cast,
                (0.39 - 0.182 * ready + 0.234 * ease(5.28, 6.7, t) - 0.02 * cast) * s,
            )
            var elbow = mix(upper, wrist, 0.45) + Vec3(0, -0.21 * ready + 0.11 * cast, 0.125 * s)
            self.limb(upper, elbow, 0.096, 0.073, skin)
            self.limb(upper, mix(upper, elbow, 0.58), 0.121, 0.104, wool)
            self.oval(elbow, Vec3(0.079, 0.084, 0.077), skin)
            self.limb(elbow, wrist, 0.073, 0.051, skin)
            self.limb(mix(elbow, wrist, 0.29), wrist, 0.087, 0.053, leather)
            for j in range(4):
                var u = 0.166 * Float32(j) + 0.32
                self.limb(
                    mix(elbow, wrist, u),
                    mix(elbow, wrist, u + 0.056),
                    0.099 - u * 0.042,
                    0.098 - u * 0.042,
                    tan,
                )
            var hand = wrist + Vec3(0.046, -0.071 + 0.125 * ready, 0)
            self.oval(hand, Vec3(0.063, 0.074, 0.035), skin, -0.54)
            for j in range(4):
                var spread = Float32(j) - 1.5
                var root = hand + Vec3(0.028 * spread + 0.019, 0.045, 0)
                var tip = root + Vec3(0.054 + 0.042 * spread, 0.13 - 0.031 * abs(spread), -0.042 * s)
                self.limb(root, tip, 0.014, 0.009, skin)
                self.oval(tip, Vec3(0.009, 0.01, 0.009), skin)
            self.limb(hand, hand + Vec3(-0.067, 0.071, -0.046 * s), 0.026, 0.017, skin)

    def trunk(mut self, a: Vec3, b: Vec3, r: Float32, tip: Float32, seed: Int):
        # Twist ridged cables of wood around each animated bone.
        var axis = (b - a).normalized()
        var u = axis.cross(Vec3(0, 0, 1)).normalized()
        var v = axis.cross(u)
        self.limb(a, b, r * 0.92, tip * 0.92, Vec3(32, 20, 19))
        for j in range(23):
            var ink = mix(Vec3(34, 21, 19), Vec3(108, 78, 45), rnd(j + seed))
            var prev = a
            var prev_width = r * 0.23
            for k in range(9):
                var f = Float32(k) / 8
                var angle = TAU * Float32(j) / 23 + f * 1.82 + 0.18 * sin(7 * f + Float32(j))
                var radius = r + (tip - r) * f
                var p = mix(a, b, f) + (u * cos(angle) + v * sin(angle)) * (
                    radius * (0.78 + 0.19 * rnd(j * 32 + k + seed))
                )
                var thick = radius * (0.14 + 0.11 * rnd(seed + j + k))
                if k > 0:
                    self.limb(prev, p, prev_width, thick, ink)
                    if k == 5 and j % 3 == 0:
                        var thorn = p + (p - mix(a, b, f)) * 0.52 + axis * 0.24
                        self.limb(p, thorn, thick, 0.002, ink)
                prev = p
                prev_width = thick

    def sentinel(mut self):
        var t = self.t
        var core = heart(t)
        var raise_arms = ease(1.5, 7.8, t) - ease(10.65, 13.58, t)
        var awaken = ease(10.44, 11.47, t)
        self.guardian(core, raise_arms, awaken, t)

    def guardian(
        mut self, core: Vec3, raise_arms: Float32, awaken: Float32, t: Float32, slam: Float32 = 0
    ):
        var side = Vec3(0.83, 0, -0.56)
        var front = Vec3(-0.56, 0, -0.83)
        var up = Vec3(0, 1, 0)
        var bark = Vec3(55, 36, 27)
        var hip = Vec3(3.62, 2.51, 2.65)
        var crown = core + up * (1.19 + 0.22 * raise_arms) + front * (0.95 - 0.57 * raise_arms)
        self.trunk(hip, core, 0.78, 1.24, 1415)
        self.oval(core, Vec3(1.32, 1.24, 1.07), bark)
        # Braided roots turn around the chest and converge at the collar.
        for j in range(26):
            var prev = hip
            var seed = rnd(240 + j)
            var twist = Float32(j) * 2.39996
            var ink = mix(Vec3(25, 17, 18), Vec3(84, 58, 36), seed)
            for k in range(15):
                var f = Float32(k) / 14
                var a = twist + 1.34 * f + 0.35 * sin(8 * f + twist + t * 0.25)
                var span = 0.64 + 0.65 * sin(2.8 * f) + 0.065 * cos(12 * f + twist)
                var pt = mix(hip, core + up * 0.96, f) + (side * cos(a) + front * (0.9 * sin(a))) * span
                if k > 0:
                    self.limb(prev, pt, 0.136 - 0.078 * f, 0.13 - 0.078 * f, ink)
                prev = pt
        self.trunk(core, crown, 0.69, 0.49, 456)
        self.oval(crown, Vec3(0.74, 0.74, 0.66), Vec3(45, 29, 24))
        # Strands of bark twist up the face and trail below the jaw.
        for j in range(35):
            var a = Float32(j) * 2.39
            var offset = side * (0.68 * sin(a)) + front * (0.54 * cos(a))
            var start = crown + offset + up * 0.31
            var tip = crown + offset * 0.72 - up * (0.74 + 0.74 * rnd(130 + j)) + front * 0.18
            var knot = mix(start, tip, 0.51) + offset * 0.48 + side * (0.13 * sin(a + t))
            var tone = mix(Vec3(20, 16, 16), Vec3(81, 60, 37), rnd(430 + j))
            self.limb(start, knot, 0.088, 0.069, tone)
            self.limb(knot, tip, 0.069, 0.005, tone)
        var muzzle = crown + front * 0.81 - up * 0.29
        self.trunk(crown, muzzle, 0.52, 0.374, 234)
        self.oval(muzzle, Vec3(0.38, 0.29, 0.38), Vec3(26, 13, 15))
        for i in range(2):
            var s = Float32(2 * i - 1)
            var across = side * s
            var knee = hip + across * 0.98 + front * (0.38 + s * 0.18) - up * 1.21
            var foot = hip + across * 1.17 + front * (0.24 + s * 0.58)
            foot.y = height(foot.x, foot.z) + 0.14
            self.trunk(hip + across * 0.43, knee, 0.646, 0.42, 31 + i)
            self.trunk(knee, foot, 0.433, 0.378, 86 + i)
            self.oval(foot, Vec3(0.58, 0.39, 0.59), bark)
            for j in range(6):
                var angle = Float32(j) * 1.0472
                var toe = foot + Vec3(cos(angle), 0, sin(angle)) * (0.84 + 0.5 * rnd(j))
                toe.y = height(toe.x, toe.z)
                self.limb(foot + up * 0.34, toe, 0.24, 0.015, bark)
            var shoulder = core + across * 1.12 + up * 0.27
            var elbow = (
                shoulder
                + across * (0.65 + 0.74 * raise_arms)
                + up * (-1.46 + 1.92 * raise_arms)
                + front * 0.33
            )
            var swing = -1.05 + 2.14 * raise_arms
            var palm = (
                elbow
                + across * (0.39 + 0.12 * s)
                + up * (1.77 * sin(swing))
                + front * (1.77 * cos(swing))
            )
            if i == 1 and slam > 0:
                palm = mix(palm, traveler() + Vec3(1.74, 0.41, 0.12), slam)
                elbow = mix(elbow, (shoulder + palm) * 0.5 + Vec3(0.82, 0.69, -0.74), slam)
            self.trunk(core, shoulder, 0.85, 0.83, 11 + i)
            self.oval(shoulder, Vec3(0.87, 0.83, 0.81), bark)
            self.trunk(shoulder, elbow, 0.63, 0.45, 491 + i)
            self.trunk(elbow, palm, 0.51, 0.332, 251 + i)
            self.oval(palm, Vec3(0.422, 0.498, 0.338), bark)
            for j in range(5):
                var offset = Float32(j - 2)
                var root = palm + across * (0.147 * offset)
                var joint = (
                    root
                    + up * (2 * raise_arms - 1) * (0.57 - 0.07 * abs(offset))
                    + across * (offset * 0.123)
                    + front * 0.18
                )
                var tip = joint + front * 0.29 - across * 0.14 + up * (0.21 * raise_arms - 0.15)
                self.limb(root, joint, 0.138, 0.091, bark)
                self.limb(joint, tip, 0.097, 0.003, bark)
            var ear = crown + across * 0.52
            self.limb(ear, ear + across * 0.81 + up * 0.28, 0.254, 0.016, bark)
            var eye = crown + across * 0.365 + front * 0.653 + up * 0.057
            self.limb(
                eye - across * 0.18 - up * 0.06,
                eye + across * 0.154 + up * 0.052,
                0.044,
                0.074,
                Vec3(255, 172 + 58 * awaken, 43),
            )
            self.limb(eye - across * 0.24, eye + across * 0.37 + up * 0.22, 0.072, 0.151, bark)
            self.glow(eye + front * 0.054, 0.51, Vec3(61, 21, 3))
            var prev = crown + across * 0.382 + up * 0.38
            var origin = prev
            for j in range(1, 17):
                var f = Float32(j) / 16
                var pt = (
                    origin
                    + across * (0.76 * sin(f * 2.18))
                    + up * (2.17 * f)
                    + front * (1.45 * f * f - 0.33 * f)
                )
                var w = 0.261 * (1 - f)
                var horn = mix(Vec3(57, 36, 24), Vec3(176, 123, 69), f * f)
                self.limb(prev, pt, w + 0.029, w + 0.005, horn)
                prev = pt
            for j in range(17):
                var root = (
                    shoulder + across * rnd(j + 3) * 0.56 + front * (0.39 + 0.36 * rnd(j)) + up * 0.24
                )
                var tip = (
                    root
                    + across * (0.26 + 0.12 * sin(4 * t + Float32(j)))
                    - up * (0.54 + 1.42 * rnd(j + 20))
                )
                self.limb(root, tip, 0.105, 0.002, bark)
        # Pigment races along the grain from the point of contact.
        for i in range(27):
            var last = core + front * 1.24
            var angle = Float32(i) * 2.39996
            var length = ease(10.33 + 0.43 * rnd(i), 12.52, t) * (1.03 + 0.29 * rnd(i + 27))
            for j in range(1, 15):
                var f = Float32(j) / 14
                var a = angle + 0.21 * sin(8 * f + angle)
                var next = (
                    core
                    + front * (1.23 - 0.48 * f * f * length)
                    + (side * cos(a) + up * sin(a)) * (f * length)
                )
                if length > 0.01:
                    self.limb(last, next, 0.053 * length, 0.044 * length, pigment(i))
                last = next

    def prism(mut self):
        var t = self.t
        if t < 5.25 or t > 10.87:
            return
        var center = mote(t)
        var radius = (
            0.158 * ease(4.96, 5.38, t) + 0.32 * ease(6.90, 8.22, t) + 0.3 * ease(7.56, 9.6, t)
        ) * (1 - ease(10.4, 10.87, t))
        var multi = ease(6.48, 7.36, t)
        var scarlet = mix(Vec3(255, 246, 217), Vec3(178, 12, 9), ease(4.93, 5.35, t))
        self.orb(center, radius, scarlet, multi, t)

    def orb(mut self, center: Vec3, radius: Float32, scarlet: Vec3, multi: Float32, t: Float32):
        self.oval(center, Vec3(radius, radius, radius) * 0.958, scarlet)
        for i in range(50):
            var band = Float32(i) / 49
            var color = mix(scarlet, pigment(i + 85), multi) * (0.79 + 0.24 * rnd(i + 19))
            var prev = Vec3()
            var prev_edge = Vec3()
            for j in range(35):
                var f = Float32(j) / 34
                var angle = f * 4.9 + Float32(i) * 2.39996 + t * 3.4
                var y = (band - 0.5) * 1.81 + 0.089 * sin(4 * angle - t * 13 + Float32(i))
                var width = 0.137 * sin(f * TAU * 0.5)
                var edge = max(Float32(-0.999), min(Float32(0.999), y + width))
                var point = Vec3(
                    cos(angle) * sqrt(max(Float32(0), 1 - y * y)),
                    y,
                    sin(angle) * sqrt(max(Float32(0), 1 - y * y)),
                )
                var other = Vec3(
                    cos(angle) * sqrt(1 - edge * edge), edge, sin(angle) * sqrt(1 - edge * edge)
                )
                var scale = radius * (1 + 0.067 * rnd(i))
                var a = center + turn(point, 0.6) * scale
                var b = center + turn(other, 0.6) * scale
                if j > 0:
                    self.tri(prev, prev_edge, b, color)
                    self.tri(prev, b, a, color)
                prev = a
                prev_edge = b
        self.glow(center, radius * 2.8, Vec3(77, 22, 8), False)

    def magic(mut self):
        var t = self.t
        var spark = mote(t)
        var burst = ease(10.26, 10.74, t) * (1 - ease(10.74, 11.81, t))
        self.prism()
        if t >= 5.25 and t < 6.99:
            # Streams of pigment converge on the hand, tapering as they join.
            for strand in range(26):
                var seed = rnd(strand + 544)
                var side = Float32(-1) if strand % 4 == 0 else Float32(1)
                var prev = spark
                var other = spark
                var start = 0.04 + 0.65 * rnd(strand + 611)
                var length = 0.23 + 0.74 * rnd(strand + 736)
                var phase = (t - 5.25) * 0.62 + seed
                var ink = Vec3(204, 25, 21) * (0.72 + 0.37 * seed)
                for j in range(37):
                    var q = Float32(j) / 36
                    var f = start + length * q - 0.29 * sin(phase * 4)
                    var lift = (
                        0.67 + 0.15 * sin(11 * seed + t * 4) + 0.41 * seed if side
                        > 0 else Float32(0.19) + 0.17 * seed
                    )
                    var p = spark + Vec3(
                        1.71 * side * f,
                        f * f * 0.34 + f * lift + 0.032 * sin(f * 11 + seed * 6 + 5 * t),
                        0.13 + seed * 0.16,
                    )
                    var width = (
                        (0.013 + seed * seed * 0.112)
                        * sin(q * 3.14159)
                        * ease(0.04, 0.83, f)
                        * (1 - ease(6.38, 6.99, t))
                    )
                    var edge = p + Vec3(-0.3 * side, 1, 0) * width
                    if j > 0 and f > 0.065:
                        self.tri(prev, p, edge, ink)
                        self.tri(prev, edge, other, ink)
                    prev = p
                    other = edge
        if t > 6.82 and t < 10.85:
            for strand in range(6):
                var prev = spark
                var prev_edge = spark
                for j in range(1, 44):
                    var f = Float32(j) / 43
                    var a = Float32(strand) * 1.0472 + t * 6 - 8 * f
                    var normal = Vec3(0.58 * cos(a), sin(a), cos(a))
                    var p = mote(max(Float32(6.9), t - f * 0.94)) + normal * (0.22 + f * 0.29) * ease(
                        7.34, 8.10, t
                    )
                    var edge = p + normal * (0.109 * (1 - f) * ease(7.34, 8.1, t))
                    self.tri(prev, prev_edge, edge, pigment(strand))
                    self.tri(prev, edge, p, pigment(strand))
                    prev = p
                    prev_edge = edge
        self.glow(spark, burst * 4.8, Vec3(216, 138, 57) * burst, False)
        for i in range(750):
            var seed = rnd(i + 290)
            var age = t - 10.43 - 0.68 * seed
            if age <= 0:
                continue
            var angle = TAU * rnd(i + 86)
            var speed = 1.5 + 4.3 * rnd(i + 34)
            var step = (1 - exp(-age * 0.93)) * speed
            var pos = mote(10.43) + Vec3(
                cos(angle) * step,
                step * sin(angle) + 0.54 * age - 0.35 * age * age,
                (rnd(i + 243) - 0.5) * step * 1.7,
            )
            var amount = 1 - ease(0.9, 3.92, age)
            if amount > 0 and pos.y > 0:
                self.glow(pos, 0.048 + 0.11 * seed, pigment(i) * amount)
                self.glow(pos, 0.067 * seed, pigment(i) * amount)
        for i in range(830):
            var phase = TAU * rnd(i + 81)
            var height_seed = rnd(i + 91)
            var f = rnd(i + 37)
            var x = 26 * (rnd(i + 939) - 0.5) - t * 0.28 + sin(phase + t)
            var z = 14 * rnd(i + 281) - 6.2
            var y = 0.1 + height_seed * height_seed * 5.1 + 0.28 * sin(t * 1.81 + phase)
            var pos = Vec3(x, y, z)
            var strength = (0.65 + 0.35 * sin(phase + t * 3.15)) * (0.36 + 0.64 * self.dawn)
            if i % 4 == 0:
                var size = 0.022 + 0.056 * f
                var edge = Vec3(cos(phase + 4 * t), sin(phase + 4 * t), 0.2) * size
                var side = Vec3(-edge.y, edge.x, sin(t * 6) * size) * 0.55
                self.tri(pos - edge, pos + edge, pos + side, Vec3(245, 71, 29))
                self.tri(pos - edge, pos + edge, pos - side, Vec3(239, 104, 28))
            else:
                self.glow(pos, 0.093 * f, Vec3(154, 91, 16) * strength)
                self.glow(pos, 0.038 * f, Vec3(255, 222, 117) * strength)
        var sun_dir = Vec3(-0.078, 0.245, 1).normalized()
        if t < 4 or t >= 7.5:
            self.glow(self.eye + sun_dir * 100, 47, Vec3(67, 39, 9), False)

    def focus(mut self):
        # Rack focus from the eyes to the departing orb and then to the giant.
        var subject = traveler() + Vec3(0, 1.2, 0)
        var aperture = Float32(0.008)
        if self.t >= 4 and self.t < 7.5:
            subject = mix(
                chest(self.t) + Vec3(0.16, 0.36, -0.09), mote(self.t), ease(6.55, 7.38, self.t)
            )
            aperture = 0.006
        elif self.t >= 7.5 and self.t < 11.5:
            subject = mix(mote(self.t), heart(self.t), ease(7.5, 9.8, self.t))
            aperture = 0.012
        elif self.t >= 11.5:
            subject = Vec3(0, 2, 1)
        self.rack(subject, aperture)

    def rack(mut self, subject: Vec3, aperture: Float32):
        var target = self.project(subject).z
        var row = List[Vec3](length=self.w + 1, fill=Vec3())
        for pass_index in range(2):
            var across = pass_index == 0
            var size = self.w if across else self.h
            var lines = self.h if across else self.w
            var stride = 1 if across else self.w
            for line in range(lines):
                var offset = line * self.w if across else line
                for i in range(size):
                    row[i + 1] = row[i] + self.color[offset + i * stride]
                for i in range(size):
                    var k = offset + i * stride
                    var radius = min(
                        Float32(self.h) * 0.027,
                        Float32(self.h) * 0.00074 + abs(self.depth[k] - target) * self.lens * aperture,
                    )
                    var lo = max(0, i - Int(radius))
                    var hi = min(size, i + 1 + Int(radius))
                    var avg = (row[hi] - row[lo]) * (1 / Float32(hi - lo))
                    var left = max(0, lo - 1)
                    var right = min(size, hi + 1)
                    var wide = (row[right] - row[left]) * (1 / Float32(right - left))
                    self.color[k] = mix(avg, wide, radius - floor(radius))

    def drain_color(mut self):
        # Keep the paint saturated while the color returns to the scenery
        # as a circular wave. This pass precedes all airborne pigment.
        if self.t < 5.37 or self.t >= 15.8:
            return
        var strength = ease(6.48, 7.62, self.t)
        for y in range(self.h):
            var ray = self.front + self.up * ((Float32(self.h) * 0.5 - Float32(y)) / self.lens)
            for x in range(self.w):
                var k = y * self.w + x
                var ink = self.color[k]
                var gray = ink.dot(Vec3(0.29, 0.58, 0.13))
                var amount = strength * (1 - self.dawn)
                if self.t >= 10.4 and self.depth[k] > 0.024:
                    var d = ray + self.right * ((Float32(x) - Float32(self.w) * 0.5) / self.lens)
                    var world = self.eye + d * (1 / self.depth[k])
                    var distance = sqrt(world.x * world.x + (world.z - 1) * (world.z - 1))
                    amount = 1 - ease(-1.3, 1.3, (self.t - 10.75) * 4.5 - distance)
                    if world.y > 2 and max(ink.x, ink.z) > 170:
                        amount = 0
                self.color[k] = mix(ink, Vec3(gray * 0.97, gray, gray + 3), amount * 0.97)

    def painted_traveler(mut self, center: Vec3, texture: NativeImage, relief: NativeImage):
        # Each cut has its own capture camera. Scale the estimated depth around
        # the head plane and constrain sky/foreground leaks at the silhouette.
        var t = self.t
        var profile = t >= 5.25
        var origin = 1280 if profile else 0
        var pitch = Float32(-0.14) if profile else Float32(-0.27)
        var yaw = Float32(1.56) if profile else Float32(0.49)
        var scale = Float32(0.00126) if profile else Float32(0.00112)
        var cx = Float32(884) if profile else Float32(933)
        var cy = Float32(243) if profile else Float32(322)
        var right = Vec3(sin(yaw), 0, cos(yaw))
        var up = Vec3(-sin(pitch) * cos(yaw), cos(pitch), sin(pitch) * sin(yaw))
        var normal = Vec3(cos(yaw) * cos(pitch), sin(pitch), -sin(yaw) * cos(pitch))
        var gust = sin(5.9 * t) + 0.33 * sin(12.1 * t)
        var cast = casting(t)
        var surface = CaptureSurface(1280, 1080, 4)
        for i in range(len(surface.source)):
            var uv = surface.source[i]
            var u = (uv.x - cx) * scale
            var v = (cy - uv.y) * scale
            var j = min(539, Int(uv.y) // 2) * relief.width + origin // 2 + min(639, Int(uv.x) // 2)
            var code = Float32(relief.pixels[j] & 255)
            var z = code / 128 if code > 0 else Float32(1.02)
            var d = max(Float32(-0.15), min(Float32(0.30), (1.04 - z) * 1.32))
            var head = ease(-0.28, -0.12, v) * ease(-0.37, -0.20, u)
            var fringe = head * ease(0.025, 0.23, v)
            var cape = ease(-0.24, -0.88, u) * ease(-0.74, -0.43, v)
            var ripple = sin(6 * t + 9 * u + 4 * v)
            var hand = ease(850, 926, uv.x) * ease(424, 450, uv.y)
            var elbow = ease(571, 725, uv.x) * ease(550, 650, uv.y)
            var arm = max(hand, elbow) * ease(847, 707, uv.y) if profile else Float32(0)
            d += (0.265 - d) * arm
            if profile:
                d = d * (1 - head) + head * max(Float32(-0.015), min(Float32(0.045), d))
            var rest = 2.05 - d
            surface.source[i].z = rest
            var local = turn(Vec3(u, v, 0) * (rest / 2.05), head * (0.022 * sin(4 * t) + 0.11 * cast))
            var p = center + right * (local.x + 0.017 * fringe * gust + arm * 0.131 * cast)
            p = p + up * (
                local.y
                + 0.007 * fringe * sin(8 * t + 22 * u)
                + 0.063 * cape * ripple
                + arm * ((0.085 + 0.24 * u) * cast + 0.01 * sin(t * 5))
            )
            p = p + normal * (
                d + 0.082 * cape * cos(7 * u + 5 * t) + 0.024 * fringe * sin(6 * t + u * 19)
            )
            surface.projected[i] = self.project(p)
        surface.draw(texture, origin, self.w, self.color, self.depth, 1.5)
        if profile:
            self.poppies(center)

    def poppies(mut self, center: Vec3):
        # Flower cups along the near edge of the field. Each overlapping
        # petal is a curved fan with its own scalloped, wind-driven lip.
        for i in range(52):
            var seed = rnd(i + 89)
            var x = 3.25 * rnd(i + 177) - 1.35
            if x > -0.24 and x < 0.48:
                continue
            var base = center + Vec3(x, -1.14, -0.49 + 0.61 * rnd(i + 18))
            var wind = sin(4 * self.t + 3 * x + seed * 4)
            var top = base + Vec3(-0.07 + 0.034 * wind, 0.24 + 0.30 * seed, 0.011 * wind)
            var ivory = i % 4 != 0
            var paint = Vec3(228, 221, 205) if ivory else Vec3(230, 42, 29)
            var radius = 0.041 + 0.036 * rnd(i + 419)
            self.limb(base, top, 0.004, 0.002, Vec3(121, 108, 72))
            for petal in range(5):
                var phase = Float32(petal) * 2.39996 + seed * 3.6
                var prev = top
                var below = top
                for j in range(9):
                    var f = Float32(j) / 8
                    var a = phase + 1.93 * f
                    var normal = Vec3(cos(a), 0, sin(a))
                    var flare = 0.66 + 0.28 * sin(f * 3.14159)
                    var height = 0.54 + 0.48 * sin(f * 3.14159) + 0.081 * sin(a * 14 + wind)
                    var rim = (
                        top
                        + (normal * flare + Vec3(-0.3 + 0.23 * wind, height + 0.24 * cos(a), 0)) * radius
                    )
                    var mid = top + (normal * 0.61 + Vec3(-0.1, 0.23, 0)) * radius
                    if j > 0:
                        var color = paint * (0.76 + 0.17 * cos(a) + 0.07 * wind)
                        self.tri(top, below, mid, color * 0.66)
                        self.tri(mid, below, rim, color)
                        self.tri(below, prev, rim, color * 1.06)
                    below = mid
                    prev = rim

    def mantle(mut self, shoulder: Vec3):
        var t = self.t
        var gust = sin(4.2 * t) + 0.3 * sin(6.5 * t)
        var green = Vec3(120, 128, 54)
        var hem = Vec3(155, 122, 62)
        # The empty hood trails from the back of the neck. Each loop is a
        # cross section of the fabric, tapering toward the loose point.
        for k in range(28):
            var prev = shoulder
            var below = shoulder
            for j in range(49):
                var a = TAU * Float32(j) / 48
                var pair = Array[Vec3, 2](fill=shoulder)
                for n in range(2):
                    var f = Float32(k + n) / 28
                    var taper = (1 - f * f) * (0.165 + 0.019 * cos(a * 4 + f * 3))
                    pair[n] = shoulder + Vec3(
                        -0.043 - f * 0.495,
                        0.069 + 0.138 * sin(f * 3.6) + taper * cos(a) + 0.032 * f * gust,
                        taper * sin(a) * 1.36 + 0.031 * sin(f * 4 + t * 3) * f,
                    )
                if j > 0:
                    var col = green * (0.74 + 0.38 * cos(a) + 0.12 * sin(a * 5 + Float32(k) * 0.13))
                    self.tri(prev, below, pair[1], col)
                    self.tri(pair[1], prev, pair[0], col)
                prev = pair[0]
                below = pair[1]
        # Shoulder cape and folded cowl. Gather folds toward the sternum.
        for layer in range(2):
            for row in range(42):
                var left = shoulder
                var lower = shoulder
                for col in range(85):
                    var a = TAU * Float32(col) / 84
                    var facing = cos(a)
                    var side = sin(a)
                    var pair = Array[Vec3, 2](fill=shoulder)
                    var brightness = Float32(0)
                    for j in range(2):
                        var f = Float32(row + j) / 42
                        var fold = 22 * f + 3.2 * side + 1.6 * sin(a * 3 + f * 4 + 0.35 * gust)
                        var ridge = sin(fold) + 0.33 * sin(fold * 2)
                        if layer == 0:
                            var width = 0.156 + 0.304 * f + 0.021 * ridge
                            pair[j] = shoulder + Vec3(
                                (0.182 + 0.123 * f) * facing - 0.18 * f * (1 - facing),
                                0.091
                                - 0.31 * f * f
                                - 0.056 * facing
                                + 0.03 * ridge
                                + 0.054 * gust * f * f * side,
                                side * width,
                            )
                            brightness = 0.68 + 0.18 * ridge + 0.12 * cos(a * 2.6) + 0.12 * (1 - f)
                        else:
                            var radius = 0.135 + 0.152 * f + 0.012 * ridge
                            pair[j] = shoulder + Vec3(
                                0.022 + radius * facing,
                                0.144 - 0.114 * f - 0.108 * facing - 0.076 * f * facing + 0.016 * ridge,
                                side * (radius + 0.032),
                            )
                            brightness = 0.63 + 0.21 * ridge - 0.16 * facing + 0.06 * cos(fold * 3)
                    if col > 0:
                        var cloth = mix(green, hem, ease(0.55, 0.9, side))
                        var color = cloth * brightness + Vec3(6, 3, 5)
                        if layer == 0 and row == 40:
                            color = hem * 0.83
                        self.tri(left, lower, pair[1], color)
                        self.tri(left, pair[0], pair[1], color)
                    left = pair[0]
                    lower = pair[1]
        # A leather strap rides over the near shoulder and down the chest.
        var last = shoulder
        for j in range(38):
            var u = Float32(j) / 37
            var pt = shoulder + Vec3(
                -0.24 + 0.57 * ease(0, 0.58, u) - 0.105 * ease(0.6, 1, u),
                0.107 + 0.076 * sin(u * 5) - 0.69 * u * u,
                -0.278 + 0.39 * u * u - 0.066 * sin(5 * u),
            )
            if j > 0:
                self.limb(last, pt, 0.027, 0.027, Vec3(132, 78, 34))
                self.limb(
                    last + Vec3(0.005, 0.009, -0.019),
                    pt + Vec3(0.005, 0.009, -0.019),
                    0.006,
                    0.006,
                    Vec3(190, 133, 72),
                )
            last = pt

    def finish(mut self) -> List[UInt32]:
        var out_pixels = List[UInt32](capacity=self.w * self.h)
        for y in range(self.h):
            for x in range(self.w):
                var k = y * self.w + x
                var u = Float32(x) / Float32(self.w) - 0.5
                var v = Float32(y) / Float32(self.h) - 0.5
                var light = 1.035 - 0.35 * (u * u + v * v)
                var grain = (rnd(k + Int(self.t * 24) * 777) - 0.5) * 5
                var ink = self.color[k] * light + Vec3(grain, grain, grain)
                var r = UInt32(min(Float32(255), max(Float32(0), ink.x)))
                var g = UInt32(min(Float32(255), max(Float32(0), ink.y)))
                var b = UInt32(min(Float32(255), max(Float32(0), ink.z)))
                out_pixels.append(0xFF000000 | (r << 16) | (g << 8) | b)
        return out_pixels^


def main() raises:
    var args = argv()
    if len(args) != 5:
        raise Error("Usage: render START END WIDTH DIRECTORY")
    var start = Int(String(args[1]))
    var end = Int(String(args[2]))
    var width = Int(String(args[3]))
    if start < 0 or end > 384 or end <= start or width < 160 or width % 16 != 0:
        raise Error("Expected frames within [0,384) and a width divisible by 16")
    if start == 0:
        var audio = score()
        if not write_bytes(String(args[4]) + "/score.wav", audio):
            raise Error("Audio write failed")
    var texture = NativeImage()
    var relief = NativeImage()
    var env = NativeImage()
    if start < 180 and end > 96:
        texture = decode_png(read_bytes("examples/films/where_dawn_lands/traveler.png"), 4096)
        env = decode_png(read_bytes("examples/films/where_dawn_lands/meadow.png"), 2048)
        if env.width != 656 or env.height != 1080:
            raise Error("Missing meadow strip")
        relief = decode_png(read_bytes("examples/films/where_dawn_lands/traveler-depth.png"), 2048)
        if (
            texture.width != 2560
            or texture.height != 1080
            or relief.width != 1280
            or relief.height != 540
        ):
            raise Error("Missing traveler portrait atlas")
    for frame in range(start, end):
        var scene = Scene(width, Float32(frame) / Float32(FPS))
        if frame >= 96 and frame < 180:
            scene.skyline(env)
        else:
            scene.sky()
            scene.wilds()
            scene.field()
            scene.sentinel()
        scene.pilgrim(texture, relief)
        scene.drain_color()
        scene.magic()
        scene.focus()
        var pixels = scene.finish()
        var png = encode_png(pixels, scene.w, scene.h, "Flint | Where Dawn Lands")
        if not write_bytes(String(args[4]) + "/" + String(frame) + ".png", png):
            raise Error("Frame write failed")


def voice(
    mut bus: List[Float32],
    time: Float32,
    frequency: Float32,
    gain: Float32,
    pan: Float32,
    sustained: Bool,
):
    # Warm, slowly detuned strings under a short struck-glass overtone.
    var start = Int(time * 48000)
    var duration = Float32(6.2) if sustained else Float32(3.6)
    for i in range(min(len(bus) // 2 - start, Int(48000 * duration))):
        var age = Float32(i) / 48000
        var phase = TAU * frequency * age
        var value: Float32
        if sustained:
            var shape = ease(0, 1.2, age) * (1 - ease(2.3, duration, age))
            var tremolo = 0.08 * sin(28 * age)
            value = shape * (
                sin(phase + tremolo)
                + 0.49 * sin(phase * 1.003)
                + 0.22 * sin(phase * 2.001)
                + 0.11 * sin(phase * 2.995)
            )
        else:
            var shape = ease(0, 0.009, age) * exp(-1.55 * age) * (1 - ease(3, duration, age))
            value = shape * (
                sin(phase)
                + 0.54 * sin(phase * 2.004) * exp(-age * 2)
                + 0.22 * sin(phase * 4.015) * exp(-age * 5)
            )
        var k = 2 * (start + i)
        bus[k] += value * gain * (1 - pan)
        bus[k + 1] += value * gain * (1 + pan)


def score() -> List[UInt8]:
    var bus = List[Float32](length=16 * 48000 * 2, fill=0)
    var harmony: List[Float32] = [
        73.42,
        110,
        146.83,
        220,
        329.63,
        58.27,
        116.54,
        174.61,
        220,
        293.66,
        65.41,
        98,
        146.83,
        196,
        329.63,
        87.31,
        130.81,
        174.61,
        220,
        329.63,
        73.42,
        110,
        146.83,
        220,
        369.99,
    ]
    var entrances: List[Float32] = [0, 3.1, 6.4, 9.55, 12.55]
    for i in range(len(harmony)):
        voice(
            bus,
            entrances[i // 5] + 0.068 * Float32(i % 5),
            harmony[i],
            0.037,
            0.5 * sin(Float32(i)),
            True,
        )
    var cues: List[Float32] = [
        0.64,
        1.58,
        2.14,
        3.92,
        4.68,
        5.52,
        5.88,
        6.22,
        7.47,
        8.18,
        9.48,
        10.43,
        10.57,
        10.75,
        11.03,
        11.5,
        12.67,
        13.24,
        14.28,
    ]
    var pitches: List[Float32] = [
        440,
        659.25,
        587.33,
        349.23,
        440,
        880,
        1174.66,
        1318.51,
        784,
        659.25,
        392,
        293.66,
        587.33,
        880,
        1174.66,
        1760,
        739.99,
        659.25,
        587.33,
    ]
    for i in range(len(cues)):
        voice(
            bus,
            cues[i],
            pitches[i],
            0.1 if pitches[i] < 900 else Float32(0.058),
            0.28 * cos(Float32(i) * 1.56),
            False,
        )
    var pcm = List[Int16](capacity=len(bus))
    var air = Float32(0)
    for i in range(len(bus)):
        var t = Float32(i // 2) / 48000
        if i >= 32642:
            bus[i] += 0.23 * bus[(i - 32642) ^ 1]
        if i >= 46992:
            bus[i] += 0.15 * bus[i - 46992]
        air = air * 0.978 + 0.022 * (rnd(i) - 0.5)
        var wind = air * (0.13 + 0.31 * exp(-4 * (t - 10.7) * (t - 10.7)) + 0.08 * sin(1.9 * t))
        var sample = (bus[i] + wind) * ease(0, 0.43, t) * (1 - ease(14.52, 16, t))
        pcm.append(Int16(max(Float32(-32000), min(Float32(32000), sample * 44200))))
    return encode_wav16(pcm, 48000, 2)
