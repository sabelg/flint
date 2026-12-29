"""Closed lofts with shared rings. Positions are in the skeleton's bind space."""
from flint.assets.model import NativeMesh, NativeModel, NativeNode
from flint.assets.retopo_bake import inspect_mesh_topology
from flint.procedural.part_mating import MatingContract, check_assembly_mating
from flint.core.math import Vec3
from std.math import sin, cos, sqrt, abs, min, max, exp
from skeleton import ramp, CAPE
from capture import numbers

comptime PI = Float32(3.14159265)


def byte(v: Float32) -> UInt8:
    # COLOR_0 is linear in glTF.
    var x = max(Float32(0), min(Float32(255), v))
    return UInt8(x * x / 255 + 0.5)


def vertex(mut mesh: NativeMesh, p: Vec3, n: Vec3, c: Vec3, j: Int, k: Int = 0, w: Float32 = 0):
    mesh.positions.append(p.x)
    mesh.positions.append(p.y)
    mesh.positions.append(p.z)
    mesh.normals.append(n.x)
    mesh.normals.append(n.y)
    mesh.normals.append(n.z)
    mesh.colors.append(byte(c.x))
    mesh.colors.append(byte(c.y))
    mesh.colors.append(byte(c.z))
    mesh.colors.append(255)
    mesh.joints.append(UInt16(j))
    mesh.joints.append(UInt16(k))
    mesh.joints.append(0)
    mesh.joints.append(0)
    mesh.weights.append(1 - w)
    mesh.weights.append(w)
    mesh.weights.append(0)
    mesh.weights.append(0)


def tri(mut m: NativeMesh, a: Int, b: Int, c: Int):
    m.indices.append(a)
    m.indices.append(b)
    m.indices.append(c)


def close_rings(mut m: NativeMesh, start: Int, n: Int, rows: Int, caps: Bool = True):
    for i in range(n):
        var a = start + i
        var b = start + (i + 1) % n
        for _ in range(rows - 1):
            tri(m, a, b, a + n)
            tri(m, b, b + n, a + n)
            a += n
            b += n
        if not caps:
            continue
        if i > 0 and i < n - 1:
            tri(m, start, start + i + 1, start + i)
            tri(m, start + (rows - 1) * n, a, b)


def loft(
    mut m: NativeMesh,
    a: Vec3,
    b: Vec3,
    r: Float32,
    s: Float32,
    c: Vec3,
    j: Int,
    aspect: Float32 = 1,
    other: Int = -1,
    bow: Vec3 = Vec3(),
    sections: Int = 12,
    roundness: Float32 = 0.18,
):
    var axis = (b - a).normalized()
    var u = Vec3(0, 0, 1)
    if abs(axis.z) > 0.88:
        u = Vec3(1, 0, 0)
    var v = axis.cross(u).normalized()
    u = v.cross(axis)
    var base = m.vertex_count()
    for h in range(9):
        var f = Float32(h) / 8
        var radius = (r + (s - r) * f) * (1 - roundness * (1 - sin(PI * f)))
        var p = a + (b - a) * f + bow * (4 * f * (1 - f))
        for l in range(sections):
            var theta = 2 * PI * Float32(l) / Float32(sections)
            var radial = u * (cos(theta) * aspect) + v * sin(theta)
            var normal = (
                u * (cos(theta) / aspect) + v * sin(theta) + axis * ((2 * f - 1) * roundness * 2)
            ).normalized()
            vertex(
                m,
                p + radial * radius,
                normal,
                c * (0.95 + 0.05 * sin(3 * theta + f)),
                j,
                max(other, 0),
                ramp(0, 1, f) if other >= 0 else Float32(0),
            )
    close_rings(m, base, sections, 9)


def core(mut model: NativeModel, r: List[Vec3]) raises:
    var body = NativeMesh()
    var neck = NativeMesh()
    loft(
        body,
        Vec3(-0.017, 0.84, 0),
        Vec3(0, 1.39, 0),
        0.126,
        0.155,
        Vec3(77, 45, 34),
        0,
        1.33,
        2,
        Vec3(),
        24,
        0.10,
    )
    loft(neck, Vec3(0, 1.355, 0), Vec3(0.035, 1.58, 0), 0.092, 0.086, Vec3(192, 103, 65), 3, 1, 4)
    var parts = List[NativeMesh]()
    parts.append(body^)
    parts.append(neck^)
    var names: List[String] = ["Doublet", "Neck"]
    var joins: List[MatingContract] = [MatingContract.socket("Doublet", "Neck", 0.002, 0.10)]
    var report = check_assembly_mating(parts, names, joins, True, 2.0)
    print(report.to_json(compact=True))
    if not report.passed or abs(r[8].y - 0.104) > 0.0001:
        raise Error("Invalid bind envelope")
    for i in range(2):
        parts[i].name = names[i]
        model.meshes.append(parts[i].copy())


def finish(mut model: NativeModel) raises:
    var node = NativeNode()
    node.name = "Traveler"
    node.skin = 0
    node.mesh = 0
    for j in range(len(model.meshes)):
        ref m = model.meshes[j]
        m.skin = 0
        m.double_sided = True
        m.material_name = m.name
        # glTF requires zero for unused influence slots, including the
        # zero-weight ends of the two-bone and four-bone blends.
        for k in range(len(m.weights)):
            if m.weights[k] == 0:
                m.joints[k] = 0
        node.mesh_indices.append(j)
        var stats = inspect_mesh_topology(m)
        if not stats.watertight:
            raise Error("Open seam on " + m.name)
        print(m.name, m.vertex_count(), m.triangle_count())
    model.roots.append(len(model.nodes))
    model.nodes.append(node^)


def costume(mut model: NativeModel, r: List[Vec3]):
    var m = NativeMesh()
    m.name = "Leather, linen and hands"
    var leather = Vec3(94, 50, 31)
    var boot = Vec3(65, 36, 29)
    var green = Vec3(113, 123, 53)
    var skin = Vec3(255, 192, 127)
    var gold = Vec3(207, 157, 88)
    var linen = Vec3(194, 152, 98)
    var down = Vec3(0, -1, 0)
    var fwd = Vec3(1, 0, 0)
    for side in range(2):
        var k = 6 + side * 23
        var s = Float32(2 * side - 1)
        var axis = Vec3(0, 0, s)
        var hip = r[k]
        var knee = r[k + 1]
        var ankle = r[k + 2]
        loft(m, hip - down * 0.067, knee + down * 0.058, 0.123, 0.093, Vec3(72, 47, 39), k, 0.92)
        loft(m, knee - down * 0.069, ankle, 0.098, 0.065, boot, k + 1, 0.93)
        loft(m, knee - down * 0.043, knee + down * 0.094, 0.108, 0.102, leather, k + 1)
        loft(
            m,
            knee + down * 0.026,
            knee + down * 0.046,
            0.109,
            0.108,
            linen,
            k + 1,
            1,
            -1,
            Vec3(),
            16,
            0.02,
        )
        for t in range(5):
            var b = knee + down * (0.113 + 0.053 * Float32(t))
            var radius = 0.098 - 0.007 * Float32(t)
            loft(
                m,
                b,
                b + down * 0.045,
                radius,
                radius - 0.003,
                leather * (1 - 0.06 * Float32(t)),
                k + 1,
                0.92,
            )
        loft(
            m,
            ankle - fwd * 0.08 + down * 0.025,
            ankle + fwd * 0.205 + down * 0.056,
            0.078,
            0.049,
            boot,
            k + 2,
            1.13,
            k + 3,
            Vec3(),
            16,
            0.31,
        )
        loft(
            m,
            ankle + down * 0.103 + fwd * 0.06,
            ankle + down * 0.077 + fwd * 0.06,
            0.156,
            0.157,
            Vec3(45, 24, 18),
            k + 2,
            0.53,
            -1,
            Vec3(),
            18,
            0.015,
        )
        var a = r[k + 5]
        var e = r[k + 6]
        var w = r[k + 7]
        loft(m, r[k + 4], a + axis * 0.035, 0.081, 0.092, green, k + 4, 1, k + 5)
        # A continuous arm with a weighted elbow, tapered wrist and overlapping cuff.
        var start = m.vertex_count()
        for row in range(45):
            var f = Float32(row) / 44
            var y = 0.665 * f - 0.054
            var radius = (
                0.082
                - 0.029 * f
                - 0.011 * ramp(0.41, 0.54, f)
                + 0.012 * exp(-115 * (f - 0.64) * (f - 0.64))
            )
            for j in range(20):
                var angle = Float32(j) * PI / 10
                var normal = Vec3(cos(angle), 0, sin(angle))
                var p = a + down * y + normal * (radius * (1 + 0.055 * cos(3 * angle + f)))
                vertex(
                    m,
                    p,
                    normal,
                    skin * (0.93 + 0.069 * sin(angle * 2)),
                    k + 5,
                    k + 6,
                    ramp(0.251, 0.355, y),
                )
        close_rings(m, start, 20, 45)
        loft(m, a - down * 0.048, a + down * 0.196, 0.105, 0.092, linen, k + 5, 1, -1, Vec3(), 20, 0.12)
        loft(
            m,
            a + down * 0.14,
            a + down * 0.196,
            0.107,
            0.099,
            Vec3(134, 84, 46),
            k + 5,
            1,
            -1,
            Vec3(),
            20,
            0.12,
        )
        # Folded wool dips over the upper arm and lifts towards the back.
        start = m.vertex_count()
        for row in range(28):
            var f = Float32(row) / 27
            for j in range(44):
                var angle = Float32(j) * PI / 22
                var fold = f * 13 + 2.6 * cos(angle) + 0.59 * sin(4 * angle + f)
                var ridge = sin(fold) + 0.27 * sin(2 * fold - 0.3)
                var radius = 0.112 + 0.009 * f + 0.003 * ridge
                var axis_n = Vec3(cos(angle), 0, sin(angle))
                var p = a + down * (0.239 * f - 0.099 + 0.023 * cos(angle + 1.4)) + axis_n * radius
                var n = (axis_n + down * (0.30 * cos(fold))).normalized()
                var ink = green * (0.81 + 0.14 * ridge + 0.09 * sin(5 * angle))
                if row == 27:
                    ink = Vec3(57, 53, 26)
                vertex(m, p, n, ink, k + 5, 2, 0.37 * (1 - ramp(0, 0.32, f)))
        close_rings(m, start, 44, 28)
        loft(
            m, e + down * 0.121, w + down * 0.014, 0.066, 0.052, leather, k + 6, 1, -1, Vec3(), 20, 0.05
        )
        for j in range(4):
            var pos = e + down * (0.13 + 0.044 * Float32(j))
            var width = 0.071 - 0.004 * Float32(j)
            loft(
                m,
                pos + fwd * 0.007,
                pos + down * 0.035 - fwd * 0.003,
                width,
                width - 0.002,
                leather * (0.84 + 0.13 * cos(Float32(j) * 3)),
                k + 6,
                1,
                -1,
                Vec3(),
                18,
                0.051,
            )
        loft(
            m, w - down * 0.012, w + down * 0.105, 0.039, 0.055, skin, k + 7, 0.47, -1, Vec3(), 18, 0.19
        )
        for finger in range(5):
            for j in range(3):
                var joint = k + 8 + 3 * finger + j
                var a0 = r[joint]
                var radius = 0.0122 - Float32(j) * 0.0013
                var length = Float32(0.039)
                if j == 2:
                    length -= 0.006 * abs(Float32(finger - 2))
                loft(
                    m,
                    a0 - down * 0.007,
                    a0 + down * length,
                    radius,
                    radius * 0.90,
                    skin,
                    joint,
                    0.94,
                    -1,
                    Vec3(),
                    8,
                    0.25,
                )
    # Irregular bound folds along the waist of the quilted doublet.
    var coat = m.vertex_count()
    for j in range(42):
        var f = Float32(j) / 41
        for i in range(56):
            var a = Float32(i) * PI / 28
            var phase = 27 * f + 3.5 * sin(2 * a + f * 1.7) + sin(7 * a + f)
            var crease = sin(phase) + 0.31 * sin(2 * phase + 0.7)
            var normal = Vec3(cos(a), -0.37 * cos(phase), sin(a)).normalized()
            var p = Vec3(
                (0.154 + 0.006 * crease) * cos(a), 0.93 + 0.383 * f, (0.212 + 0.007 * crease) * sin(a)
            )
            var tone = Vec3(72, 43, 32) * (0.83 + 0.18 * crease + 0.12 * sin(5 * a))
            vertex(m, p, normal, tone, 0, 2, ramp(0.08, 0.86, f))
    close_rings(m, coat, 56, 42)
    loft(m, Vec3(0, 0.784, 0), Vec3(0, 0.96, 0), 0.169, 0.145, boot, 0, 1.39)
    loft(m, Vec3(0, 0.94, 0), Vec3(0, 1.025, 0), 0.15, 0.146, leather, 0, 1.36)
    for j in range(2):
        var y = 0.952 + 0.037 * Float32(j)
        loft(
            m,
            Vec3(0, y, 0),
            Vec3(0, y + 0.011, 0),
            0.161,
            0.162,
            Vec3(131, 85, 52),
            0,
            1.36,
            -1,
            Vec3(0.008, 0, 0),
            24,
            0.01,
        )
    loft(m, Vec3(0.163, 0.94, 0), Vec3(0.163, 1.019, 0), 0.02, 0.02, gold, 0, 2.6, -1, Vec3(), 8)
    loft(
        m,
        Vec3(0.112, 0.965, 0.153),
        Vec3(0.117, 1.385, -0.182),
        0.018,
        0.023,
        leather,
        1,
        1,
        2,
        Vec3(0.062, 0, 0),
    )
    # Scabbard, crosspiece and grip are bound to the upper back.
    var h = Vec3(-0.215, 1.331, -0.255)
    var slope = Vec3(-0.16, 0.67, -0.67).normalized()
    loft(m, h - slope * 0.81, h, 0.031, 0.058, boot, 2)
    loft(m, h, h + slope * 0.253, 0.028, 0.023, leather, 2)
    loft(m, h + slope * 0.229, h + slope * 0.28, 0.039, 0.033, gold, 2)
    var cross = Vec3(0, 0.127, 0.127)
    loft(m, h - cross, h + cross, 0.032, 0.032, linen, 2, 1, -1, Vec3(), 6, 0.04)
    # Drape a continuous pleated mantle from the neck out across both shoulders.
    var base = m.vertex_count()
    for j in range(52):
        var outer = j < 26
        var f = Float32(j if outer else 51 - j) / 25
        for i in range(128):
            var a = Float32(i) * PI / 64
            var c = cos(a)
            var s = sin(a)
            var phase = f * 14 + sin(3 * a + f) * 1.86 + 1.4 * sin(5 * a + 2 * f)
            var crease = sin(phase) + 0.36 * sin(2 * phase + 1.12)
            var width = 0.137 + 0.202 * f + 0.009 * crease
            var x = (0.14 + 0.071 * f + 0.009 * crease) * c - 0.037 * (1 - c)
            var y = 1.481 - 0.282 * f - 0.091 * c + 0.044 * sin(a * 2 + f * 2) - 0.009 * crease
            var n = Vec3(c, 0.49 + 0.57 * cos(phase), s).normalized()
            var p = Vec3(x, y, s * width)
            if not outer:
                p = p - Vec3(0.01 * c, 0.012, 0.011 * s)
                n = -n
            var color = Vec3(118, 128, 55) * (0.77 + 0.21 * crease + 0.087 * cos(a * 8 + f))
            if not outer or f > 0.993:
                color = color * 0.54
            var bone = 11 if s < 0 else 34
            vertex(m, p, n, color, 2, bone, 0.56 * ramp(0.29, 0.96, f) * abs(s))
    close_rings(m, base, 128, 52, False)
    for i in range(128):
        var a = base + i
        var b = base + (i + 1) % 128
        tri(m, a, a + 51 * 128, b)
        tri(m, b, a + 51 * 128, b + 51 * 128)
    # Raised hood with pinched trailing point and a turned edge.
    base = m.vertex_count()
    for j in range(31):
        var f = Float32(j) / 30
        for i in range(56):
            var a = Float32(i) * PI / 28
            var fold = sin(a * 5 + f * 2)
            var radius = (0.145 + 0.098 * sin(PI * f)) * (1 - 0.91 * f)
            var p = Vec3(-0.105 - f * 0.38, 1.381 + 0.091 * f + radius * cos(a), radius * 1.55 * sin(a))
            p.y += 0.012 * fold + 0.027 * sin(f * PI)
            var n = Vec3(-0.47, cos(a), sin(a)).normalized()
            vertex(m, p, n, green * (0.72 + 0.16 * fold + 0.09 * sin(a * 9)), 2, 69, ramp(0.11, 0.91, f))
    close_rings(m, base, 56, 31)
    # Pleated side panels bridge each sleeve to the animated mantle.
    for side in range(2):
        var sign = Float32(2 * side - 1)
        var arm = 11 + side * 23
        var panel = m.vertex_count()
        for row in range(31):
            var f = Float32(row) / 30
            for i in range(50):
                var outer = i < 25
                var u = Float32(i if outer else 49 - i) / 24
                var phase = u * 14 - 3 * f + sin(5 * u + f)
                var fold = sin(phase) + 0.25 * sin(2 * phase)
                var front = Vec3(
                    0.039 - 0.078 * u, 1.433 - 0.247 * u, sign * (0.247 + 0.088 * sin(2 * u))
                )
                var back = Vec3(-0.521 - 0.126 * u, 0.973 - 0.465 * u, sign * (0.231 + 0.299 * u))
                var p = front + (back - front) * f
                p.z += sign * (0.033 * fold + 0.058 * sin(f * PI))
                p.y += 0.023 * fold
                var n = Vec3(-0.16, 0.32 + 0.74 * cos(phase), sign).normalized()
                if not outer:
                    p.z -= sign * 0.013
                    n = -n
                var ink = green * (0.74 + 0.22 * fold + 0.095 * cos(7 * u + 9 * f))
                if not outer or u > 0.99:
                    ink = ink * 0.55
                var blend = ramp(0.03, 0.90, f)
                vertex(m, p, n, ink, arm, 88 + side, 0)
                var k = len(m.weights) - 4
                var bone = CAPE + 10 * side
                m.weights[k] = (1 - blend) * u
                m.weights[k + 1] = (1 - blend) * (1 - u)
                m.weights[k + 2] = blend * (1 - f)
                m.weights[k + 3] = blend * f
                m.joints[k + 2] = UInt16(bone)
                m.joints[k + 3] = UInt16(bone + 2)
        close_rings(m, panel, 50, 31, False)
        for i in range(24):
            var a = panel + i
            var b = panel + 49 - i
            tri(m, a, b, a + 1)
            tri(m, a + 1, b, b - 1)
            a += 1500
            b += 1500
            tri(m, a, a + 1, b)
            tri(m, a + 1, b - 1, b)
    # The shoulder strap lies outside the wool and follows the chest.
    loft(
        m,
        Vec3(0.154, 0.944, 0.128),
        Vec3(0.115, 1.397, -0.204),
        0.021,
        0.026,
        Vec3(131, 77, 37),
        1,
        1.44,
        2,
        Vec3(0.098, 0, 0),
        12,
        0.03,
    )
    model.meshes.append(m^)


def cloak(mut model: NativeModel):
    var m = NativeMesh()
    m.name = "Wind mantle"
    for j in range(41):
        var f = Float32(j) / 40
        for l in range(98):
            var outer = l < 49
            var u = Float32(l if outer else 97 - l) / 24 - 1
            var lane = min(1, Int(u + 1))
            var h = min(3, Int(4 * f))
            var bone = CAPE + 5 * lane + h
            var blend = u + 1 - Float32(lane)
            var along = 4 * f - Float32(h)
            var crease = sin(16 * u + f * 4) + 0.33 * cos(29 * u - 3 * f)
            var width = 0.248 + 0.369 * f
            var p = Vec3(
                -0.19 - f * 0.565 + u * u * 0.088 + crease * (0.031 + f * 0.063),
                1.382 - f * 1.139 + 0.09 * f * f * f * cos(12 * u) + 0.075 * f * sin(u * 7 + f * 3),
                u * width,
            )
            var normal = Vec3(-1, 0.36, 0.49 * cos(16 * u + f * 4) + 0.31 * u).normalized()
            if not outer:
                p.x += 0.019
                normal = -normal
            var ink = Vec3(119, 125, 55) * (0.86 - 0.29 * crease + 0.078 * sin(34 * u + f * 7))
            if j == 39 or abs(u) > 0.979:
                ink = Vec3(94, 86, 38)
            vertex(m, p, normal, ink, bone, bone + 1, along)
            var k = len(m.weights) - 4
            m.weights[k] = (1 - along) * (1 - blend)
            m.weights[k + 1] = along * (1 - blend)
            m.weights[k + 2] = (1 - along) * blend
            m.weights[k + 3] = along * blend
            m.joints[k + 2] = UInt16(bone + 5)
            m.joints[k + 3] = UInt16(bone + 6)
    close_rings(m, 0, 98, 41, False)
    # Bridge the two skins across each hem without spanning the folds.
    for i in range(48):
        var end = 40 * 98 + i
        tri(m, i, 97 - i, i + 1)
        tri(m, i + 1, 97 - i, 96 - i)
        tri(m, end, end + 1, end + 97 - 2 * i)
        tri(m, end + 1, end + 96 - 2 * i, end + 97 - 2 * i)
    model.meshes.append(m^)


from flint.assets.image import NativeImage


def portrait(mut model: NativeModel, tex: NativeImage) raises:
    var fit = numbers("examples/films/where_dawn_lands/shape.txt", 6)
    # Inverse-map the cheek and eye region from the three-quarter capture.
    # A tapered jaw, bridge, forehead and occiput give a closed head from all sides.
    var m = NativeMesh()
    m.name = "Portrait"
    var center = Vec3(0.027, 1.623, 0)
    for j in range(129):
        var lat = Float32(j) / 128 * 3.10 - 1.55
        var y = 0.196 * sin(lat)
        var taper = ramp(-0.066, -0.192, y)
        for i in range(256):
            var theta = Float32(i) * 2 * PI / 256
            var z = (0.159 * 0.42 + fit[0] * 0.58) * sin(theta) * cos(lat) * (1 - 0.005 * taper)
            var x = (
                0.174 * cos(theta) * cos(lat)
                + (0.092 + 0.59 * (fit[4] - 0.117)) * taper
                + 0.004 * exp(-550 * (y + 0.09) * (y + 0.09))
            )
            var nose = exp(-z * z * 1260 - (y + 0.057) * (y + 0.057) * 710) * ramp(0.07, 0.13, x)
            var front = ramp(0.053, 0.139, x)
            var orbit = abs(z) - 0.064
            var eye = exp(-orbit * orbit * 690 - y * y * 3100) * front
            var lip = exp(-z * z * 1020 - (y + 0.111) * (y + 0.111) * 6400) * front
            var cheek = exp(-orbit * orbit * 510 - (y + 0.046) * (y + 0.046) * 970) * front
            x += (0.042 + 0.45 * (fit[2] - 0.209)) * nose + 0.008 * cheek - 0.006 * eye
            x += (0.005 + fit[3] - 0.187) * lip + (fit[5] - 0.015) * cheek
            x += front * 0.004 * exp(-orbit * orbit * 540 - (y - 0.031) * (y - 0.031) * 2700)
            x += 0.004 * front * exp(-z * z * 780 - (y + 0.119) * (y + 0.119) * 14000)
            var p = center + Vec3(x, y, z)
            var n = Vec3(cos(theta) * cos(lat), sin(lat), sin(theta) * cos(lat)).normalized()
            var base = Vec3(247, 174, 114) * (0.95 + 0.09 * n.x)
            var amount = ramp(0.14, 0.62, cos(theta)) * ramp(0.157, 0.113, abs(z)) * ramp(0.12, 0.048, y)
            var sx = 1015 - abs(z) * 952 * (0.094 / fit[1])
            var sy = 352 - y * 926
            amount *= 1 - ramp(0.084, 0.149, -y) * ramp(0.039, 0.094, abs(z))
            amount *= 1 - ramp(0.134, 0.161, -y)
            var pixel = tex.pixels[
                min(481, max(238, Int(sy))) * tex.width + min(1075, max(843, Int(sx)))
            ]
            var ink = Vec3(
                Float32((pixel >> 16) & 255), Float32((pixel >> 8) & 255), Float32(pixel & 255)
            )
            if y > -0.028 and y < 0.053:
                # Preserve contrast at the lashes after vertex filtering.
                var sharp = ramp(-0.028, -0.012, y) * ramp(0.053, 0.037, y)
                ink = ink + (ink - Vec3(168, 110, 74)) * (sharp * 0.22)
            var jaw = ramp(-0.089, -0.153, y) * ramp(-0.02, 0.11, x)
            var driver = 5
            var weight = jaw
            if x > 0.088 and y > -0.047 and y < 0.089:
                var side = 0 if z < 0 else 1
                var mask = ramp(0.005, 0.031, abs(z)) * ramp(0.137, 0.098, abs(z))
                if y > 0.019:
                    driver = 72 + 3 * side
                    weight = mask * ramp(0.019, 0.035, y) * ramp(0.088, 0.053, y)
                else:
                    driver = 70 + 3 * side + (1 if y < -0.006 else 0)
                    weight = mask * ramp(0, 0.019, abs(y + 0.006)) * ramp(0.040, 0.018, abs(y + 0.006))
            var g = 76 + 3 * Int(z > 0)
            if front > 0.72 and y < -0.031 and y > -0.092:
                driver = g + 1
                weight = cheek * 0.73
            elif lip > 0.052 and abs(z) > 0.012:
                driver = g + 2
                weight = lip * 0.88
            elif eye > 0.28 and abs(y) < 0.011:
                driver = g
                weight = eye * 0.78
            var sculpt = Vec3(5.5 * eye, -3.4 * cheek + 9 * eye * y, 4 * orbit * cheek)
            vertex(
                m, p, (n + sculpt * 0.056).normalized(), base + (ink - base) * amount, 4, driver, weight
            )
    close_rings(m, 0, 256, 129)
    for i in range(2):
        var s = Float32(i * 2 - 1)
        var ear = center + Vec3(-0.011, -0.044, s * 0.164)
        loft(
            m,
            ear + Vec3(0, -0.047, 0),
            ear + Vec3(-0.024, 0.055, 0.011 * s),
            0.03,
            0.041,
            Vec3(252, 172, 111),
            4,
            0.76,
            -1,
            Vec3(),
            14,
            0.62,
        )
        var inset = ear + Vec3(-0.011, 0, 0.022 * s)
        loft(
            m,
            inset + Vec3(0, -0.018, 0),
            inset + Vec3(-0.011, 0.039, 0.01 * s),
            0.014,
            0.023,
            Vec3(175, 84, 49),
            4,
            0.59,
        )
    model.meshes.append(m^)
    var hair = NativeMesh()
    hair.name = "Copper locks"
    # Each lock follows a curved spine with a flattened cross-section. The
    # layered temple, part and crown have different roots and wind weights.
    for i in range(54):
        var a = Float32(i) * 2.39996
        var f = 0.5 + 0.5 * sin(61 * a)
        var front = max(Float32(0), cos(a))
        var side = sin(a)
        var outer = Vec3(cos(a), 0, side)
        var root = Vec3(-0.007, 0.181, -0.042) + outer * 0.041
        var crown = outer * 0.159 + Vec3(-0.035, 0.222 + 0.021 * f, 0)
        var rim = outer * (0.208 + 0.026 * f) + Vec3(-0.017, 0.095 + 0.073 * front, 0)
        var tip = outer * (0.174 + 0.023 * f) + Vec3(-0.016, -0.089 + 0.173 * front + 0.041 * f, 0.015)
        if cos(a) > 0.38:
            tip.y += 0.056
        if abs(side) > 0.89:
            tip.y += 0.031
        var tint = Vec3(117, 48, 28) * (0.84 + 0.41 * f + 0.25 * front)
        lock(hair, center, root, crown, rim, tip, 0.050 + 0.019 * f, tint, 68)
    # The fringe leaves the left temple open and sweeps across the forehead.
    for i in range(23):
        var f = Float32(i) / 22
        var v = sin(41 * f)
        var root = Vec3(0.076 + 0.048 * f, 0.159 + 0.013 * v, -0.114 + 0.016 * f)
        var crest = Vec3(0.178 + 0.038 * f, 0.201 + 0.031 * v, -0.104 + 0.084 * f)
        var bend = Vec3(0.232 - 0.058 * f, 0.123 + 0.047 * v, 0.216 * f - 0.081)
        var tip = Vec3(0.175 - 0.077 * f * f, 0.039 + 0.064 * f + 0.027 * v, -0.032 + 0.269 * f)
        if i % 5 == 0:
            tip.z += 0.031
            tip.y += 0.042
        lock(
            hair,
            center,
            root,
            crest,
            bend,
            tip,
            0.028 + 0.012 * f,
            Vec3(209, 126, 59) * (0.79 + 0.099 * sin(23 * f) + 0.075 * f),
            67,
        )
    for i in range(14):
        var a = Float32(i) * 2.39996
        var root = Vec3(0.047, 0.171, -0.078)
        var end = Vec3(-0.126 + 0.121 * sin(a), 0.205 + 0.065 * cos(a), 0.159 * sin(a))
        if i == 0:
            end = Vec3(0.053, 0.308, 0.173)
        lock(
            hair,
            center,
            root,
            Vec3(0.036, 0.256, -0.012),
            end + Vec3(0.083, 0.015 * sin(a), -0.029),
            end,
            0.009 + 0.010 * abs(cos(a)),
            Vec3(222, 121, 54),
            68,
        )
    for i in range(9):
        var f = Float32(i) / 8
        lock(
            hair,
            center,
            Vec3(0.096, 0.143, -0.10),
            Vec3(0.089, 0.167, -0.183),
            Vec3(0.054 + 0.04 * f, 0.023, -0.167),
            Vec3(0.032 + 0.040 * f, -0.040 + 0.087 * f, -0.141),
            0.019,
            Vec3(134, 59, 32) * (0.8 + 0.6 * f),
            67,
        )
    # Loose locks follow the part toward the brow. CharBaby's orientation
    # field in the two lit views gives a fringe angle of 22 to 43 degrees.
    for j in range(16):
        var f = Float32(j) / 15
        var wave = sin(17 * f)
        var a = Vec3(0.092, 0.153, -0.11)
        var b = Vec3(0.144 + 0.07 * f, 0.229 + 0.021 * wave, -0.145)
        var c = Vec3(0.224, 0.115 + 0.064 * f, -0.081 + 0.18 * f)
        var d = Vec3(0.179 + 0.027 * wave, 0.023 + 0.085 * f + 0.017 * wave, -0.051 + 0.238 * f)
        lock(
            hair,
            center,
            a,
            b,
            c,
            d,
            0.008 + 0.008 * f,
            Vec3(209, 126, 59) * (0.75 + 0.23 * sin(f * 28)),
            67,
        )
    for i in range(10):
        var f = Float32(i) / 9
        var end = Vec3(-0.171 - 0.037 * sin(f * 18), 0.006 + 0.141 * f, -0.134)
        lock(
            hair,
            center,
            Vec3(0.072, 0.159, -0.127),
            Vec3(-0.041, 0.159, -0.242),
            end + Vec3(0.03, -0.048, -0.06),
            end,
            0.016 + 0.011 * f,
            Vec3(137, 66, 35) * (0.79 + 0.32 * f),
            68,
        )
    # Thin guide strands above the large locks are partitioned by root.
    for j in range(152):
        var f = Float32(j) / 152
        var a = Float32(j) * 2.39996
        var u = sin(a * 4.3)
        var v = cos(a * 2.1)
        var root = Vec3(0.049 + 0.035 * v, 0.149 + 0.018 * u, -0.098)
        var b = Vec3(0.163 + 0.052 * u, 0.245 + 0.019 * v, -0.132 + 0.081 * f)
        var c = Vec3(0.213 + 0.014 * v, 0.128 + 0.046 * u, -0.124 + 0.292 * f)
        var end = Vec3(0.188 - 0.098 * f + 0.017 * u, 0.047 + 0.071 * f + 0.026 * v, -0.088 + 0.338 * f)
        var bone = 82 + (j // 2) % 3
        if j % 3 == 0:
            b = Vec3(0.037 + 0.06 * u, 0.268 + 0.021 * u, -0.124 + 0.021 * v)
            c = Vec3(-0.112 + 0.128 * v, 0.217 + 0.09 * u, 0.129 * v)
            end = Vec3(-0.163 + 0.129 * v, 0.169 + 0.109 * u, 0.149 * v)
            bone = 85 + (j // 3) % 3
        var tint = Vec3(208, 122, 57) * (0.81 + 0.21 * u + 0.10 * v)
        lock(hair, center, root, b, c, end, 0.0014 + 0.0012 * abs(v), tint, bone)
    model.meshes.append(hair^)


def lock(
    mut m: NativeMesh,
    origin: Vec3,
    a: Vec3,
    b: Vec3,
    c: Vec3,
    d: Vec3,
    width: Float32,
    tint: Vec3,
    bone: Int,
):
    var start = m.vertex_count()
    var side = Vec3(0, 0, 1)
    for j in range(16):
        var t = Float32(j) / 15
        var s = 1 - t
        var p = a * (s * s * s) + b * (3 * s * s * t) + c * (3 * s * t * t) + d * (t * t * t)
        var axis = ((b - a) * (s * s) + (c - b) * (2 * s * t) + (d - c) * (t * t)).normalized()
        var n = p.normalized()
        var across = axis.cross(n).normalized()
        if j > 0 and across.dot(side) < 0:
            across = -across
        side = across
        var outwards = side.cross(axis).normalized()
        if outwards.dot(n) < 0:
            outwards = -outwards
        var radius = width * (0.59 + 0.59 * sin(PI * t)) * (1 - t * t + 0.009)
        for l in range(12):
            var theta = Float32(l) * PI / 6
            var nrm = (side * (0.24 * cos(theta)) + outwards * sin(theta)).normalized()
            var pos = origin + p + (side * cos(theta) + outwards * (0.35 * sin(theta))) * radius
            var spec = exp(-90 * (t - 0.42) * (t - 0.42)) * max(Float32(0), sin(theta))
            var shade = 0.80 + 0.169 * sin(theta) + 0.087 * sin(3 * theta + t * 3) + 0.078 * t
            vertex(m, pos, nrm, tint * shade + Vec3(44, 34, 14) * spec, 4, bone, ramp(0.17, 1, t))
    close_rings(m, start, 12, 16)
