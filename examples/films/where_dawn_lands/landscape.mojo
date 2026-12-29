"""World-space meadow, eroded hills and a moving bank of participating media."""
from flint.core.math import Vec3
from std.math import min, max, sin, cos, abs, sqrt, exp
from flint.procedural.noise import simplex2d, fbm2d
from main import Scene, mix, ease, rnd, TAU, height, clip


def clouds(mut sc: Scene):
    # Integrate extinction along a ray through overlapping ellipsoidal lobes.
    # The samples use screen-space bins, but the centres stay in world space.
    var step = max(1, sc.w // 524)
    var w = sc.w // step + 2
    var h = sc.h // step + 2
    var layer = List[Vec3](length=w * h, fill=Vec3())
    var lens = sc.lens / Float32(step)
    for y in range(h):
        var alt = (sc.front + sc.up * ((0.5 * Float32(h) - Float32(y)) / lens)).normalized().y
        var horizon = mix(Vec3(186, 185, 168), Vec3(53, 78, 109), ease(-0.08, 0.34, alt))
        var blue = mix(Vec3(149, 184, 218), Vec3(37, 83, 184), ease(-0.03, 0.25, alt))
        for x in range(w):
            var sky = mix(horizon, blue, sc.dawn)
            if sc.t >= 20.28 and sc.t < 35.625:
                # Three height slices of a wind-sheared high cloud deck.
                var ray = (
                    sc.front * lens
                    + sc.up * (Float32(h) * 0.5 - Float32(y))
                    + sc.right * (Float32(x) - Float32(w) * 0.5)
                ).normalized()
                var haze = Float32(0)
                var density = Float32(0)
                for slice in range(3):
                    var travel = (Float32(20 + slice * 8) - sc.eye.y) / max(Float32(0.17), ray.y + 0.21)
                    var p = sc.eye + ray * travel
                    var mass = fbm2d(
                        p.x * 0.042 + 0.047 * sc.t, p.z * 0.038 + 0.013 * sc.t, 4, 2.12, 0.51, 24 + slice
                    )
                    var tau = ease(-0.59, 0.62, mass) * 0.66
                    haze += (1 - density) * tau * (0.84 + 0.16 * mass)
                    density += (1 - density) * tau
                var ink = mix(Vec3(119, 116, 119), Vec3(231, 229, 226), ease(0.11, 0.87, haze))
                sky = mix(sky, ink, ease(20.28, 21.8, sc.t))
            layer[y * w + x] = sky
    for bank in range(26):
        var a = TAU * Float32(bank) / 26
        var base = Vec3(cos(a) * 72 + sc.t * 0.29, 2.9 + 2.7 * rnd(bank + 90), 72 * sin(a))
        var high = 0.34 + 0.70 * rnd(bank + 48)
        if bank == 2 or bank == 5 or bank == 19 or bank == 11:
            high = 2.16
        for l in range(34):
            var seed = bank * 67 + l
            var u = rnd(seed + 7) * 2 - 1
            var mass = (1 - abs(u)) * high
            var p = base + Vec3(-sin(a) * u * 13, 10.7 * mass * rnd(seed + 407), cos(a) * u * 13)
            p = p + Vec3(cos(a), 0, sin(a)) * (6 * rnd(seed + 541) - 3)
            var q = sc.project(p)
            if q.z <= 0 or q.z > 0.036:
                continue
            var rx = (3.4 + 5.4 * rnd(seed + 56)) * lens * q.z
            var ry = rx * (0.29 + 0.51 * mass)
            var cx = q.x / Float32(step)
            var cy = q.y / Float32(step)
            for y in range(max(0, Int(cy - ry * 1.14)), min(h, Int(cy + ry * 1.14) + 1)):
                var dy = (Float32(y) - cy) / ry
                for x in range(max(0, Int(cx - rx * 1.14)), min(w, Int(cx + rx * 1.14) + 1)):
                    var dx = (Float32(x) - cx) / rx
                    var f = 1 - dx * dx - dy * dy
                    if f < -0.19:
                        continue
                    var brush = simplex2d(3.3 * dx + Float32(seed), dy * 2.7) + 0.29 * simplex2d(
                        dx * 11, dy * 8
                    )
                    var chord = sqrt(max(Float32(0), f + 0.18 * brush))
                    var alpha = 1 - exp(-3.4 * chord * chord)
                    var light = clip(0.76 - 0.48 * dy + 0.19 * dx - 0.12 * chord + 0.13 * brush)
                    var ink = mix(Vec3(130, 119, 111), Vec3(255, 249, 226), light)
                    layer[y * w + x] = mix(layer[y * w + x], ink, alpha)
    for y in range(sc.h):
        var b = Float32(y % step) / Float32(step)
        for x in range(sc.w):
            var a = Float32(x % step) / Float32(step)
            var k = (y // step) * w + x // step
            sc.color[y * sc.w + x] = mix(
                mix(layer[k], layer[k + 1], a), mix(layer[k + w], layer[k + w + 1], a), b
            )


def hill(x: Float32, z: Float32) -> Vec3:
    var r = sqrt(x * x + z * z)
    var h = height(x, z) * (1 - 0.70 * ease(7, 21, r))
    var ridge = 0.48 + 0.43 * sin(0.14 * x + 0.026 * z) + 0.38 * simplex2d(x * 0.078, z * 0.077)
    h += ease(9, 29, r) * (0.55 + 3.41 * ridge + 0.24 * simplex2d(0.32 * x, 0.17 * z))
    return Vec3(x, h, z)


def landscape(mut sc: Scene):
    clouds(sc)
    # Continuous, two-sided terrain mesh, with warm bands of exposed rock.
    var last = List[Vec3](length=205, fill=Vec3())
    var colors = List[Vec3](length=205, fill=Vec3())
    for j in range(-102, 103):
        var near = Vec3()
        var upper = Vec3()
        var near_c = Vec3()
        var upper_c = Vec3()
        for i in range(-102, 103):
            var p = hill(Float32(i) * 0.58, Float32(j) * 0.58)
            var far = last[i + 102]
            var far_c = colors[i + 102]
            var d = (p - sc.eye).length()
            var streak = simplex2d(0.12 * p.x + 0.06 * p.z, 0.19 * p.z + p.y * 0.64)
            var moss = clip(0.61 + streak * 0.41 + 0.18 * sin(p.y * 18 + p.x * 0.33))
            var c = mix(Vec3(92, 77, 36), Vec3(210, 173, 74), moss)
            var rock = ease(1.02, 2.37, p.y + 0.61 * streak)
            c = mix(c, mix(Vec3(57, 48, 43), Vec3(148, 133, 95), moss), rock)
            c = mix(c, Vec3(200, 186, 168), 0.65 * ease(14, 58, d))
            var a = sc.project(p)
            if j > -102 and i > -102 and (p - sc.eye).dot(sc.front) > 0:
                sc.shaded(a, far, near, c, far_c, near_c)
                sc.shaded(near, far, upper, near_c, far_c, upper_c)
            last[i + 102] = a
            colors[i + 102] = c
            upper = far
            upper_c = far_c
            near = a
            near_c = c
    for i in range(245):
        var angle = TAU * rnd(i + 12)
        var r = 14 + 28 * rnd(873 + i)
        var p = hill(r * cos(angle), r * sin(angle))
        var s = 0.11 + 0.53 * rnd(i + 198)
        if (p - sc.eye).dot(sc.front) > 1:
            sc.oval(p, Vec3(1.31 * s, 0.84 * s, s), Vec3(83, 76, 55), 0.27 * sin(angle * 17))
    sc.field(Float32(1.62 if sc.t > 4.6 and sc.t < 11.63 or sc.t > 36.2 and sc.t < 38.21 else 0.76))


def foreground(mut sc: Scene, t: Float32, focus: Vec3):
    # Bent stems and cupped petals at three distances from the camera.
    var center = focus - sc.front * 0.47
    for i in range(53):
        var seed = rnd(i + 182)
        var shift = t - 8.83
        var x = (rnd(i + 39) - 0.5) * 2.38 - shift * 0.29
        var z = 0.32 * seed - 0.32
        var y = -0.52 + 0.19 * rnd(31 + i)
        var r = 0.029 + 0.046 * seed
        if i < 4:
            x = Float32(i) * 0.49 - 0.66 - 0.33 * shift
            y = -0.297 - 0.036 * Float32(i)
            z = -0.44 + 0.078 * Float32(i)
            r = 0.059 + 0.016 * Float32(i)
        var gust = sin(t * 5 + seed * 14)
        var root = center + sc.right * x + sc.front * z - sc.up * 0.69
        var cup = center + sc.right * (x + 0.052 * gust) + sc.up * y + sc.front * z
        var mid = mix(root, cup, 0.5) - sc.right * 0.042
        sc.limb(root, mid, 0.005, 0.004, Vec3(104, 91, 43))
        sc.limb(mid, cup, 0.004, 0.003, Vec3(115, 98, 47))
        var red = i == 1 or i == 3 or seed > 0.73
        var ink = Vec3(221, 49, 33) if red else Vec3(232, 224, 211)
        for j in range(5):
            var last = cup
            var midrib = cup
            var hue = ink * (0.76 + 0.27 * rnd(i * 53 + j))
            for k in range(10):
                var u = Float32(k) / 9
                var a = Float32(j) * TAU / 5 + 1.88 * u + seed * 2.4 + 0.1 * t
                var radial = sc.right * cos(a) + sc.front * sin(a)
                var fold = sin(3.1416 * u)
                var p = (
                    cup
                    + radial * (r * (0.72 + 0.32 * fold))
                    + sc.up * (r * (0.48 + 0.53 * fold + 0.13 * sin(13 * a)))
                    + sc.right * (r * gust * 0.43)
                )
                var b = cup + radial * (r * 0.49) + sc.up * (r * 0.24)
                if k > 0:
                    sc.tri(cup, midrib, b, hue * 0.47)
                    sc.tri(midrib, last, b, hue * 0.82)
                    sc.tri(last, p, b, hue)
                last = p
                midrib = b
