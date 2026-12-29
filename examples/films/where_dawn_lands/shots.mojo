"""Shot list in source time. Composition follows the moving hands and head."""
from flint.core.math import Vec3, Mat4
from std.math import sin, cos, sqrt, max, abs, min
from main import Scene, mix, ease, traveler, heart, TAU, pigment, rnd, height
from performance import local, look, joint
from skeleton import pulse, slide


def guardian_time(t: Float32) -> Float32:
    return 1 + 5.6 * ease(0, 23, t) + 3.73 * ease(23, 30.98, t) + 3.1 * ease(31, 34.18, t)


def radius_at(t: Float32) -> Float32:
    return (
        0.077 * ease(6.26, 7.46, t)
        + 0.128 * ease(7.56, 10.3, t)
        + 0.079 * ease(13.65, 15.49, t)
        + 0.095 * ease(16, 18.59, t)
        + 0.26 * ease(25.5, 29.55, t)
    ) * (1 - ease(31.14, 31.75, t))


def orb_center(t: Float32, world: List[Mat4]) -> Vec3:
    var wrists = (joint(world, 13) + joint(world, 36)) * 0.5
    var grow = ease(7.36, 10.71, t)
    var overhead = ease(25.08, 28.98, t)
    var grip = wrists + local(
        Vec3(
            0.043 + 0.092 * grow - 0.131 * overhead + 0.177 * ease(15.7, 18.57, t),
            0.092 + 0.024 * grow + 0.485 * overhead,
            0,
        )
    )
    # Use both palm centres and finger joints. Project the sphere out of
    # penetrating fingers while keeping the hold centred between wrists.
    var radius = radius_at(t)
    if t >= 6.28 and t < 25.65:
        var centre = grip
        for _ in range(5):
            for side in range(2):
                var first = 14 + 23 * side
                for j in range(first, first + 15):
                    var delta = grip - joint(world, j)
                    var d = delta.length()
                    if d < radius + 0.011 and d > 0.0001:
                        grip = grip + delta * ((radius + 0.011 - d) * 0.72 / d)
            var shift = grip - centre
            if shift.length() > 0.095:
                grip = centre + shift.normalized() * 0.095
        grip = mix(centre, grip, pulse(6.28, 6.69, 24.88, 25.64, t))
    var launch = traveler() + local(Vec3(slide(t) + 0.59, 2.09, 0))
    var release = ease(29.85, 30.30, t)
    var f = ease(30.08, 31.23, t)
    return mix(mix(grip, launch, release), heart(guardian_time(t)) - local(Vec3(1.04, 0, 0)), f) + Vec3(
        0, 0.57 * sin(3.14159 * f), 0
    )


def camera_cut(mut sc: Scene, t: Float32, w: List[Mat4], orb: Vec3) -> Vec3:
    var root = joint(w, 0)
    var head = joint(w, 4) + Vec3(0, 0.12, 0)
    var core = heart(guardian_time(t))
    var focus: Vec3
    var offset: Vec3
    var fov: Float32
    if t < 2.66666:
        var f = ease(0, 2.66666, t)
        focus = root + local(Vec3(0.29, 0.31 + 0.06 * f, -0.252))
        offset = Vec3(-3.21 + 0.49 * f, -0.38, -0.74 - 0.46 * f)
        fov = 47
    elif t < 3.625:
        focus = core + Vec3(0, 1.12, 0)
        offset = Vec3(-3.61, -0.53, -2.21)
        fov = 48
    elif t < 4.625:
        focus = traveler() + local(Vec3(1.7, 0.61, 0))
        offset = Vec3(-1.12, 0.89, -1.71)
        fov = 32
    elif t < 6.0416:
        var f = ease(4.625, 6.042, t)
        focus = head + local(Vec3(0, -0.152 + 0.101 * (1 - f), 0))
        offset = Vec3(1.94 - 0.41 * f, 0.45 - 0.69 * f, -0.97 + 0.12 * f)
        fov = 32
    elif t < 7.625:
        focus = orb + Vec3(0, 0.025, 0)
        offset = Vec3(0.97 - 0.19 * ease(6, 7.625, t), 0.065, -0.26)
        fov = 32
    elif t < 9.625:
        var f = ease(7.625, 9.625, t)
        focus = mix(head, orb, 0.48) + local(Vec3(-0.012, -0.086, 0))
        offset = Vec3(-1.09 + 1.71 * f, -0.125, -2.06)
        fov = 30
    elif t < 11.625:
        focus = orb - local(Vec3(0.053, 0, 0))
        offset = Vec3(0.23 - 0.94 * ease(9.625, 11.625, t), 0.26, -1.16)
        fov = 30
    elif t < 13.625:
        focus = root + local(Vec3(1.48, 0, 0))
        offset = Vec3(-2.6, 5.48, -3.28)
        fov = 53
    elif t < 15.625:
        focus = orb
        offset = Vec3(-1.4 + 0.84 * ease(13.625, 15.625, t), 0.19, -1.56)
        fov = 36
    elif t < 18.625:
        focus = root + local(Vec3(3.35, 0.71, 0))
        offset = Vec3(-0.94, 1.31, -9.59 + 1.5 * ease(15.625, 18.625, t))
        fov = 43
    elif t < 20.28:
        focus = mix(orb, core, 0.31)
        offset = Vec3(-4.4, -1.18, -2.24)
        fov = 55
    elif t < 22.625:
        var sky = pulse(20.28, 20.98, 21.33, 22.18, t)
        focus = orb + local(Vec3(0.76, 1.23 + 8 * sky, 0))
        offset = Vec3(-2.6 - 2 * ease(21.45, 22.61, t), -0.64 - 7.96 * sky, -2.39)
        fov = 57
    elif t < 25.625:
        var f = ease(22.625, 25.625, t)
        focus = head + local(Vec3(0.119, -0.14, 0.065))
        offset = Vec3(0.94 + f * 0.48, 0.18 - 0.31 * f, -1.31)
        fov = 25
    elif t < 29.625:
        var zoom = ease(25.625, 29.625, t)
        focus = mix(root + Vec3(0, 1.70, 0), core, 0.38 - 0.31 * zoom)
        offset = Vec3(-6.45 + 3.1 * zoom, -1.76, -8.01 + 5.19 * zoom)
        fov = 48
    elif t < 31.625:
        var f = ease(29.98, 31.54, t)
        focus = mix(head, core, 0.18 + 0.69 * f)
        offset = Vec3(-2.61 - 0.99 * f, -1.59, -2.61 - 2.66 * f)
        fov = 49
    elif t < 33.625:
        focus = core
        offset = Vec3(-4.07, -0.47, -0.59)
        fov = 43
    elif t < 35.625:
        focus = mix(root, core, 0.52)
        offset = Vec3(-1.41, 0.24, -9.32)
        fov = 54
    elif t < 36.209:
        focus = root + local(Vec3(1.7, 0.68, 0))
        offset = Vec3(-1.59, 0, -4.57)
        fov = 46
    elif t < 38.209:
        focus = head + local(Vec3(0.014, -0.222, 0))
        offset = Vec3(1.35 + 0.94 * ease(36.2, 38.2, t), -0.141, -2.01)
        fov = 22
    else:
        var pull = ease(38.21, 43.3, t)
        focus = root + local(Vec3(3.51, 0.39, 0))
        offset = Vec3(-5.5 - 1.2 * pull, 5.4 + 1.7 * pull, -6.8 - 1.8 * pull)
        fov = 47
    var eye = focus + local(offset)
    if t >= 18.625 and t < 22.625:
        eye.y = max(Float32(0.82), eye.y)
    eye.y = max(eye.y, height(eye.x, eye.z) + 0.76)
    look(sc, eye, focus, fov)
    return focus


def wash(mut sc: Scene, t: Float32):
    var desat = pulse(13.65, 17.13, 36.24, 37.29, t)
    if desat <= 0:
        return
    for y in range(sc.h):
        for x in range(sc.w):
            var k = y * sc.w + x
            var ink = sc.color[k]
            var value = ink.dot(Vec3(0.30, 0.55, 0.15))
            var amount = desat
            if t < 25.4:
                if sc.depth[k] > 0.36:
                    amount *= ease(22.62, 23.62, t)
                    if ink.z > ink.x * 1.2 or ink.x > ink.y * 1.55 and ink.z > ink.y * 1.22:
                        amount *= 0.06
                elif sc.depth[k] < 0.0001:
                    amount *= ease(20.45, 22.49, t)
            if t >= 36.2:
                amount = 1 - ease(0, 0.18, (t - 36.21) * 1.36 + Float32(x) / Float32(sc.w) - 0.99)
            sc.color[k] = mix(ink, Vec3(value * 0.98, value, value * 1.01), amount)


def ribbon(
    mut sc: Scene,
    start: Vec3,
    end: Vec3,
    side: Vec3,
    ink: Vec3,
    width: Float32,
    seed: Float32,
    t: Float32,
):
    var last = start
    var edge = start
    var dir = (end - start).normalized()
    var other = dir.cross(side).normalized()
    for j in range(1, 41):
        var u = Float32(j) / 40
        var a = seed * 17 + u * 5.1 - t * 4.1
        var v = side * cos(a) + other * sin(a)
        var wave = sin(u * 3.14159)
        var point = mix(start, end, u) + v * (wave * width * (1.61 + 0.37 * sin(a * 5)))
        var tip = point + (side * sin(a) - other * cos(a)) * (width * wave * (0.73 + 0.26 * sin(19 * a)))
        sc.tri(last, edge, tip, ink)
        sc.tri(last, tip, point, ink * 0.91)
        last = point
        edge = tip


def paint(mut sc: Scene, t: Float32, orb: Vec3):
    var core = heart(guardian_time(t))
    if t >= 6.22 and t < 31.8:
        var radius = radius_at(t)
        var red = mix(Vec3(255, 251, 232), Vec3(192, 20, 14), ease(7.53, 8.51, t))
        vortex(sc, orb, radius, red, ease(13.72, 15.59, t), t)
        if t > 7.56 and t < 18.8:
            for i in range(36):
                var a = rnd(i + 61) * TAU
                var z = rnd(i + 95)
                var ray = Vec3(5 * cos(a), 2.1 + 2 * sin(a), 6 * sin(a))
                var p = orb + ray * (0.48 + 0.61 * z)
                p.y = mix(p, Vec3(0, height(p.x, p.z) + 0.16, 0), ease(10.9, 11.8, t)).y
                if t < 11.55:
                    var sign = Float32(1 if i % 4 != 0 else -1)
                    p = (
                        orb
                        + sc.right * (sign * (1.6 + 2.48 * z))
                        + sc.up * (0.17 + 1.82 * rnd(i + 94))
                        + sc.front * (0.68 + 2 * z)
                    )
                    if i % 3 != 0:
                        continue
                var color = mix(red, pigment(i), ease(13.63, 14.41, t))
                var power = (
                    pulse(7.58, 8.08, 10.47, 11.54, t)
                    + pulse(13.69, 14.2, 14.88, 15.56, t)
                    + pulse(16.1, 16.8, 17.52, 18.7, t)
                )
                if power > 0:
                    ribbon(
                        sc,
                        p,
                        orb + sc.front * 0.076,
                        Vec3(0, 1, 0),
                        color,
                        (0.042 + z * 0.092) * power,
                        z,
                        t,
                    )
        if t > 21.24 and t < 24.84:
            for i in range(24):
                var seed = rnd(i + 3)
                var start = orb + Vec3(2 * seed - 1, 11, -1 + 2 * rnd(i + 71))
                var blue = mix(Vec3(25, 80, 249), Vec3(115, 223, 41), ease(22.3, 23.1, t))
                ribbon(
                    sc,
                    start,
                    orb,
                    Vec3(1, 0, 0),
                    blue * (0.67 + 0.48 * seed),
                    0.235 * pulse(21.24, 21.79, 22.82, 24.84, t),
                    seed,
                    t,
                )
        if t > 29.91:
            var origin = traveler() + local(Vec3(slide(t) + 0.453, 2.05, 0))
            for i in range(46):
                var seed = rnd(i + 31)
                var age = ease(30.85, 31.71, t)
                var a = TAU * seed
                var from_point = mix(origin, orb, age) + Vec3(0, cos(a), sin(a)) * 0.18
                ribbon(
                    sc,
                    from_point,
                    orb,
                    Vec3(0, 1, 0),
                    pigment(i),
                    0.31 * pulse(29.93, 30.39, 31.16, 31.74, t),
                    seed,
                    t,
                )
    # Dirt and petals thrown up by the two ground contacts.
    for impact in range(2):
        var age = t - Float32(1.34 if impact == 0 else 11.68)
        if age > 0 and age < 1.74:
            var center = traveler() + Vec3(1.74, 0.15, 0.12)
            for i in range(420):
                var a = TAU * rnd(i + 9)
                var speed = 2.3 + 4 * rnd(i + 138)
                var v = Vec3(cos(a) * 2.8, speed, sin(a) * 2.8)
                var p = center + v * age - Vec3(0, 5.7 * age * age, 0)
                var size = 0.004 + 0.024 * rnd(i + 299)
                var color = Vec3(107, 72, 43) * (0.53 + 0.81 * rnd(i + 104))
                if p.y > 0 and (p - sc.eye).dot(sc.front) > 0.59:
                    var tip = p - (v - Vec3(0, 11.4 * age, 0)) * (size * 0.54)
                    var side = sc.right * size + sc.up * (size * cos(a + age * 13))
                    sc.tri(p + side, p - side, tip, color)
                    sc.tri(p - side, p + side, p + sc.up * size, color * 1.2)
    if t >= 22.625 and t < 25.58:
        # A stream of colour flows under the chin into the sphere.
        var flow = pulse(22.63, 23.59, 24.34, 25.55, t)
        for lane in range(15):
            var seed = rnd(lane + 51)
            var a = orb
            var b = orb
            for i in range(1, 63):
                var f = Float32(i) / 62
                var theta = f * 3.97 + 0.18 * sin(t * 4 + seed)
                var curve = 0.053 * seed + 0.009 * sin(42 * f + seed * 4 + t * 5)
                var p = (
                    orb
                    + sc.right * ((0.47 + curve) * cos(theta + 1.07) - 0.272)
                    + sc.up * (0.418 - (0.42 + curve) * sin(theta + 1.07))
                    - sc.front * ((0.21 + 0.17 * f) * ease(0, 0.18, f))
                )
                var tip = (
                    p
                    + sc.up * ((0.018 + 0.017 * seed) * flow * sin(3.14159 * f))
                    + sc.right * (0.023 * flow)
                )
                var hue = Vec3(103, 184, 55) * (0.79 + 0.47 * seed)
                if i > 1 and f < flow:
                    sc.tri(a, b, p, hue)
                    sc.tri(b, tip, p, hue * 1.04)
                a = p
                b = tip
    if t >= 31.61 and t < 31.81:
        sc.glow(core, 9, Vec3(279, 241, 190) * pulse(31.61, 31.667, 31.72, 31.81, t), False)
    if t > 31.31 and t < 34.27:
        for i in range(19):
            var a = TAU * rnd(i + 26)
            var p = core - local(Vec3(1.38, 0, 0))
            var vel = local(Vec3(0.45, cos(a), sin(a)))
            var size = pulse(31.32, 32.44, 33.84, 34.25, t)
            for j in range(14):
                var f = Float32(j) / 14
                var end = (
                    p
                    + vel * (size * 0.147)
                    + Vec3(sin(a + f * 23), cos(f * 31), sin(a - f * 17)) * (size * 0.064)
                )
                sc.limb(p, end, 0.045 * size * (1 - f), 0.027 * size, pigment(i))
                p = end
    if t > 33.59 and t < 38.76:
        var age = t - 33.59
        burst(sc, core, age)
        sc.glow(core, 4, Vec3(294, 177, 65) * pulse(33.61, 33.91, 34.09, 34.83, t), False)


def flecks(mut sc: Scene, t: Float32):
    var kick = pulse(1.12, 1.54, 2.71, 4.62, t) + pulse(11.57, 12.1, 12.35, 13.78, t)
    var bloom = pulse(35.6, 36.67, 38.15, 42.29, t)
    for i in range(790):
        var phase = rnd(i + 208)
        var f = rnd(i + 773)
        var base = traveler() + local(Vec3(9 * rnd(i) - 4, 0, 8 * f - 4))
        var lift = 0.22 + 1.88 * phase + sin(t * 3 + f * 21) * 0.37
        var p = base + Vec3(
            -0.67 * sin(t * 1.7 + phase * 22),
            lift * (0.44 + kick + bloom),
            0.37 * cos(t * 2.71 + phase * 8),
        )
        if (p - sc.eye).dot(sc.front) < 0.76:
            continue
        var size = (0.011 + f * 0.034) * (0.26 + kick + 0.63 * bloom)
        var side = Vec3(cos(t * 4 + f * 11), sin(t * 4 + f * 11), 0.4) * size
        var tip = Vec3(-side.y, side.x, side.z) * 0.51
        var ink = mix(Vec3(209, 46, 28), pigment(i), bloom)
        if kick > 0.4 and i % 2 == 0:
            ink = Vec3(101, 64, 34)
        sc.tri(p - side, p + tip, p + side, ink)
        sc.tri(p - side, p - tip, p + side, ink * 0.85)


def poppy_closeup(mut sc: Scene, t: Float32, anchor: Vec3):
    # Wind strips the pigment from the cups before it reaches the ground.
    for i in range(11):
        var f = Float32(i) / 10
        var age = ease(3.68 + f * 0.48, 4.11 + f * 0.48, t)
        var seed = rnd(i + 122)
        var offset = (f - 0.5) * 2.45
        var pos = anchor + sc.right * offset + sc.front * ((seed - 0.51) * 0.53)
        var root = Vec3(pos.x, height(pos.x, pos.z) - 0.02, pos.z)
        var end = (
            pos
            + Vec3(0, 0.012 + 0.185 * sin(31 * f) - 0.12 * age, 0)
            + sc.right * (0.079 * sin(6 * t + seed * 12))
        )
        var mid = mix(root, end, 0.5) + sc.right * 0.074
        var green = mix(Vec3(65, 79, 27), Vec3(91, 82, 69), age)
        sc.limb(root, mid, 0.009, 0.007, green)
        sc.limb(mid, end, 0.007, 0.005, green)
        sc.oval(end, Vec3(0.043, 0.04, 0.043), Vec3(51, 30, 19))
        for k in range(6):
            var color = mix(Vec3(230, 39, 29), Vec3(233, 227, 214), age) * (0.74 + 0.31 * rnd(i * 7 + k))
            var last = end
            var below = end
            for j in range(11):
                var u = Float32(j) / 10
                var a = Float32(k) * 2.4 + 1.59 * u + t * 0.23
                var normal = Vec3(cos(a), 0, sin(a))
                var wave = sin(u * 3.14159)
                var p = (
                    end
                    + normal * (0.105 + 0.036 * wave)
                    + Vec3(-age * 0.088, 0.058 + 0.091 * wave + 0.018 * sin(13 * a), 0)
                )
                var b = end + normal * 0.079 + Vec3(0, 0.017 + wave * 0.014, 0)
                if j > 0:
                    sc.tri(end, below, b, color * 0.57)
                    sc.tri(below, last, b, color * 0.77)
                    sc.tri(last, b, p, color)
                last = p
                below = b


from flint.procedural.noise import simplex2d


def vortex(mut sc: Scene, center: Vec3, radius: Float32, red: Vec3, multi: Float32, t: Float32):
    # Ray/sphere intersection leaves the fingertips in front of the paint.
    var rel = center - sc.eye
    var d = rel.dot(sc.front)
    if radius < 0.0005 or d < radius + 0.08:
        return
    var mid = sc.project(center)
    var ext = radius * sc.lens / (d - radius) * 1.48
    var spin = t * 2.16
    var cs = cos(spin)
    var sn = sin(spin)
    var c = rel.dot(rel) - radius * radius
    for y in range(max(0, Int(mid.y - ext)), min(sc.h, Int(mid.y + ext) + 1)):
        var line = sc.front + sc.up * ((Float32(sc.h) * 0.5 - Float32(y) - 0.5) / sc.lens)
        for x in range(max(0, Int(mid.x - ext)), min(sc.w, Int(mid.x + ext) + 1)):
            var k = y * sc.w + x
            var ray = line + sc.right * ((Float32(x) + 0.5 - Float32(sc.w) * 0.5) / sc.lens)
            var a = ray.dot(ray)
            var b = ray.dot(rel)
            var disc = b * b - a * c
            if disc <= 0:
                continue
            var z = (b - sqrt(disc)) / a
            if sc.depth[k] * z > 1:
                continue
            var n = (ray * z - rel) * (1 / radius)
            var u = n.x * cs + n.z * sn
            var v = n.y + 0.35 * u
            var w = n.z * cs - n.x * sn
            var fleck = simplex2d(16 * u + 6 * w, 35 * v - 4 * w)
            var sweep = (
                0.56 * simplex2d(2 * u + w, 3 * v)
                + 0.069 * fleck
                + 0.16 * simplex2d(6 * u - 3 * v, 7 * w + 5 * v)
            )
            var curl = sin(9 * v + 4 * w + 3 * sweep + 0.9 * sin(4 * u))
            var accent = sin(7 * u - 5 * w + 5 * v + 4 * sweep)
            var hue = mix(Vec3(198, 25, 42), Vec3(251, 65, 36), 0.5 + 0.5 * accent)
            var gold = mix(Vec3(254, 161, 26), Vec3(255, 233, 73), ease(-0.55, 0.79, accent))
            var blue = mix(Vec3(162, 24, 167), Vec3(38, 84, 187), ease(-0.65, 0.76, accent))
            hue = mix(hue, blue, ease(-0.04, 0.28, curl))
            hue = mix(hue, Vec3(132, 192, 59), ease(0.63, 0.88, accent) * ease(-0.35, 0.6, curl))
            hue = mix(hue, gold, ease(0.26, 0.48, -curl) * ease(-0.36, 0.33, -accent))
            var lit = 0.86 + 0.17 * n.y + 0.15 * abs(n.dot(sc.front)) + 0.055 * fleck + 0.046 * curl
            var gloss = ease(0.76, 1, n.dot(sc.up * 0.64 - sc.front * 0.72 - sc.right * 0.27))
            sc.color[k] = (
                mix(red, hue, multi) * lit
                + Vec3(47, 32, 22) * (gloss + 0.32 * sweep)
                + Vec3(73, 66, 54) * gloss * ease(0.43, 0.68, fleck)
            )
            sc.depth[k] = 1 / z
    sc.glow(center, radius * 1.95, Vec3(39, 13, 6), False)


# Deterministic streams of viscous droplets. Each filament has a moving
# leader and five connected beads. Replaying from birth makes seeking exact.
def burst(mut sc: Scene, center: Vec3, t: Float32):
    for i in range(865):
        var seed = rnd(432 + i)
        var a = TAU * rnd(i + 211)
        var v = 2 * rnd(i + 891) - 1
        var dir = Vec3(sqrt(1 - v * v) * cos(a), v, sqrt(1 - v * v) * sin(a))
        var speed = 0.47 + seed * 6.92
        var age = t - (0.32 + 0.52 * (1 - seed)) * rnd(i + 332)
        if age < 0:
            continue
        var pigment_color = mix(pigment(i), Vec3(237, 65, 19), 0.51 * rnd(i + 95)) * (
            0.72 + 0.44 * rnd(i)
        )
        var p = Array[Vec3, 6](fill=center)
        var velocity = Array[Vec3, 6](fill=Vec3())
        for j in range(6):
            velocity[j] = dir * (speed * (1 - 0.071 * Float32(j)))
        var steps = Int(age * 36) + 1
        var dt = age / Float32(steps)
        for n in range(steps):
            for j in range(6):
                var wind = Vec3(
                    0.49 * sin(a + Float32(n) * 0.09), -1.89, 0.63 * cos(Float32(n) * 0.17 + a)
                )
                var force = wind - velocity[j] * 0.28
                if j > 0:
                    var d = p[j - 1] - p[j]
                    var dist = d.length()
                    if dist > 0.052 and dist < 0.44:
                        force = (
                            force
                            + d * (15 * (dist - 0.052) / dist)
                            + (velocity[j - 1] - velocity[j]) * 1.68
                        )
                velocity[j] = velocity[j] + force * dt
                p[j] = p[j] + velocity[j] * dt
                if p[j].y < 0.6:
                    var floor = height(p[j].x, p[j].z) + 0.026
                    if p[j].y < floor:
                        p[j].y = floor
                        velocity[j].y = abs(velocity[j].y) * 0.28
                        velocity[j] = velocity[j] * 0.68
        var width = (0.13 - 0.058 * seed + 0.09 * rnd(i + 382)) * ease(4.71, 1.36, t)
        var tangent = dir.cross(sc.front)
        if (p[0] - sc.eye).dot(sc.front) < 0.53:
            continue
        for j in range(5):
            var side = tangent * (width * (1 - Float32(j) * 0.17))
            var c = pigment_color * (1.07 - 0.068 * Float32(j))
            sc.tri(p[j] + side, p[j] - side, p[j + 1] + side * 0.72, c)
            sc.tri(p[j + 1] + side * 0.72, p[j] - side, p[j + 1] - side * 0.72, c * 0.94)
        sc.oval(p[0], Vec3(width, width, width) * 0.81, pigment_color)
        if i % 7 == 0:
            sc.glow(p[0], width * 3.1, pigment_color * 0.54)
