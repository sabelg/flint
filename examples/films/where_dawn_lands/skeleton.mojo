"""Traveler skeleton in meters, Y up, looking along +X. The clip runs at 24 Hz."""
from std.math import sin, cos, sqrt, acos, max, min, abs
from flint.assets.model import NativeModel, NativeAnimation, NativeChannel, NativeNode, NativeSkin
from flint.core.math import Vec3, Quat, Mat4

comptime FRAMES = 1039
comptime HEAD = 4
comptime CAPE = 52
comptime BONES = 90
from capture import measurements


def ramp(a: Float32, b: Float32, t: Float32) -> Float32:
    var v = max(Float32(0), min(Float32(1), (t - a) / (b - a)))
    return v * v * (3 - 2 * v)


def pulse(a: Float32, b: Float32, c: Float32, d: Float32, t: Float32) -> Float32:
    return ramp(a, b, t) - ramp(c, d, t)


def rx(a: Float32) -> Quat:
    return Quat.from_axis_angle(Vec3(1, 0, 0), a)


def ry(a: Float32) -> Quat:
    return Quat.from_axis_angle(Vec3(0, 1, 0), a)


def rz(a: Float32) -> Quat:
    return Quat.from_axis_angle(Vec3(0, 0, 1), a)


def point_down(v: Vec3) -> Quat:
    var u = v.normalized()
    return Quat(-u.z, 0, u.x, 1 - u.y).normalized()


def bone(mut m: NativeModel, mut rest: List[Vec3], name: String, parent: Int, p: Vec3):
    var node = NativeNode()
    node.name = name
    node.translation = p
    if parent >= 0:
        m.nodes[parent].children.append(len(rest))
        node.translation = p - rest[parent]
    node.base_translation = node.translation
    m.nodes.append(node^)
    rest.append(p)


def skeleton(mut m: NativeModel) -> List[Vec3]:
    var r = List[Vec3]()
    m.roots.append(0)
    bone(m, r, "Hips", -1, Vec3(0, 0.92, 0))
    bone(m, r, "Spine", 0, Vec3(0, 1.03, 0))
    bone(m, r, "Chest", 1, Vec3(0, 1.21, 0))
    bone(m, r, "Neck", 2, Vec3(0, 1.415, 0))
    bone(m, r, "Head", 3, Vec3(0.015, 1.494, 0))
    bone(m, r, "Jaw", 4, Vec3(0.045, 1.551, 0))
    for i in range(2):
        var s = Float32(2 * i - 1)
        var side = ".R" if i == 0 else ".L"
        var k = len(r)
        bone(m, r, "UpperLeg" + side, 0, Vec3(0, 0.92, 0.099 * s))
        bone(m, r, "LowerLeg" + side, k, Vec3(0, 0.512, 0.099 * s))
        bone(m, r, "Foot" + side, k + 1, Vec3(0, 0.104, 0.099 * s))
        bone(m, r, "Toes" + side, k + 2, Vec3(0.118, 0.055, 0.099 * s))
        bone(m, r, "Clavicle" + side, 2, Vec3(0, 1.348, 0.075 * s))
        bone(m, r, "UpperArm" + side, k + 4, Vec3(0, 1.348, 0.211 * s))
        bone(m, r, "Forearm" + side, k + 5, Vec3(0, 1.042, 0.211 * s))
        bone(m, r, "Hand" + side, k + 6, Vec3(0, 0.755, 0.211 * s))
        var names: List[String] = ["Thumb", "Index", "Middle", "Ring", "Little"]
        for j in range(5):
            var base = Vec3(0.039 - 0.020 * Float32(j), 0.672, 0.211 * s)
            if j == 0:
                base = Vec3(0.046, 0.715, 0.202 * s)
            for segment in range(3):
                var parent = k + 7 if segment == 0 else len(r) - 1
                bone(
                    m,
                    r,
                    names[j] + String(segment + 1) + side,
                    parent,
                    base - Vec3(0, 0.033 * Float32(segment), 0),
                )
    for i in range(3):
        for j in range(5):
            var f = Float32(j) / 4
            bone(
                m,
                r,
                "Cloak." + String(i) + "." + String(j),
                2 if j == 0 else len(r) - 1,
                Vec3(-0.157 - f * 0.35, 1.364 - f * 0.976, Float32(i - 1) * (0.191 + 0.245 * f)),
            )
    bone(m, r, "Fringe", 4, Vec3(0.08, 1.754, 0))
    bone(m, r, "Crown", 4, Vec3(0, 1.78, 0))
    bone(m, r, "Hood", 2, Vec3(-0.15, 1.39, 0))
    for side in range(2):
        var suffix = ".R" if side == 0 else ".L"
        var z = 0.065 * Float32(2 * side - 1)
        bone(m, r, "LidUpper" + suffix, 4, Vec3(0.039, 1.616, z))
        bone(m, r, "LidLower" + suffix, 4, Vec3(0.039, 1.616, z))
        bone(m, r, "Brow" + suffix, 4, Vec3(0.071, 1.657, z))
    for i in range(2):
        var sign = Float32(2 * i - 1)
        var suffix = ".R" if i == 0 else ".L"
        bone(m, r, "Gaze" + suffix, 4, Vec3(0.138, 1.622, 0.064 * sign))
        bone(m, r, "Cheek" + suffix, 4, Vec3(0.119, 1.555, 0.080 * sign))
        bone(m, r, "Smile" + suffix, 4, Vec3(0.158, 1.516, 0.027 * sign))
    for i in range(6):
        bone(m, r, "Tress." + String(i), 67 if i < 3 else 68, Vec3(0.065, 1.787, -0.06))
    for i in range(2):
        bone(m, r, "MantleEdge." + String(i), 2, Vec3(-0.127, 1.361, Float32(2 * i - 1) * 0.167))
    var skin = NativeSkin()
    skin.name = "Traveler"
    for i in range(len(r)):
        skin.joints.append(i)
        var mat = Mat4()
        mat.set(0, 3, -r[i].x)
        mat.set(1, 3, -r[i].y)
        mat.set(2, 3, -r[i].z)
        for j in range(16):
            skin.inverse_bind.append(mat.values[j])
    m.skins.append(skin^)
    return r^


def slide(t: Float32) -> Float32:
    return -1.16 * ramp(11.74, 13.48, t) + 0.23 * ramp(29.5, 30.51, t) + 2.32 * ramp(39.05, 43.3, t)


def choreography(t: Float32, mut q: List[Quat], curves: List[Float32], sample: Int) -> Vec3:
    var ix = sample * 12
    var brace = pulse(1.15, 1.67, 4.89, 5.79, t)
    var crouch = pulse(1.25, 1.73, 18.45, 19.45, t) + pulse(19.48, 20.09, 24.82, 26.5, t)
    var strain = pulse(11.5, 11.9, 13.28, 14.1, t)
    var down = pulse(33.4, 34.16, 35.97, 37.52, t)
    var draw = pulse(5.81, 6.38, 29.8, 30.36, t)
    var thrust = pulse(29.76, 30.31, 37.52, 39.06, t)
    var overhead = pulse(25.08, 28.98, 29.87, 30.45, t)
    var walk = ramp(39, 39.32, t)
    var step = (t - 39) * 5.91
    var spring = pulse(4.44, 5.15, 5.91, 6.39, t)
    var release = pulse(35.84, 36.4, 38.18, 38.93, t)
    var lean = (
        0.25 * spring
        + 0.17 * draw
        + 0.14 * release
        + 0.065
        + 0.52 * brace
        + 0.43 * crouch
        + 0.57 * down
        + 0.21 * thrust
        - 0.30 * overhead
        + 0.14 * strain
        + 0.02 * sin(3 * t)
    )
    var tilt = (
        0.12 * sin(t * 2) + 0.39 * strain - 0.34 * thrust + 0.22 * pulse(7.5, 8.18, 10.24, 11.04, t)
    )
    q[1] = rz(-lean * 0.54)
    q[2] = rz(-lean * 0.46) * ry(tilt)
    q[3] = rz(lean * 0.54)
    q[4] = ry(
        -tilt * 0.84 + 0.11 * sin(2.5 * t) + 0.28 * release + 0.33 * pulse(22.38, 22.8, 25.42, 25.7, t)
    ) * rz(
        0.119
        + 0.23 * overhead
        - 0.095 * pulse(4.53, 5.07, 5.92, 6.25, t)
        + 0.227 * spring
        + 0.151 * draw
        - 0.061 * release
        - 0.32 * pulse(6.32, 7.3, 23.2, 25.15, t)
        + 0.045 * sin(t * 4.3)
    )
    q[5] = rz(-0.10 * thrust - 0.07 * strain - 0.12 * pulse(36.65, 37.14, 38.6, 39.8, t))
    var strain_face = pulse(22.47, 23.28, 25.25, 25.92, t)
    q[4] = q[4] * ry(-0.58 * curves[ix]) * rx(0.71 * curves[ix + 1])
    q[5] = q[5] * rz(-min(Float32(0.065), curves[ix + 2] * 0.24))
    var torso = q[1] * q[2]
    var drop = 0.32 * crouch + 0.18 * down + 0.06 * strain + 0.027 + 0.019 * walk * cos(2 * step)
    for i in range(2):
        var s = Float32(i * 2 - 1)
        var k = 6 + i * 23
        var swing = s * sin(step)
        var reach = 0.14 * s * (0.54 + crouch) + walk * (0.182 * swing - 0.075 * s)
        var rise = walk * max(Float32(0), s * cos(step)) * 0.085
        var dy = 0.816 - drop - rise
        var leg = sqrt(dy * dy + reach * reach)
        var knee = acos(min(Float32(1), leg / 0.816))
        var angle = acos(min(Float32(1), dy / leg)) * Float32(1 if reach >= 0 else -1)
        q[k] = rz(knee + angle)
        q[k + 1] = rz(-2 * knee)
        q[k + 2] = rz(knee - angle - 0.18 * rise * 10)
        q[k + 3] = rz(0.9 * rise)
        q[k + 4] = rx(-s * 0.11 * overhead)
        var base = torso * q[k + 4]
        # Two-link arm solve with the elbow pole outside and below the wrist.
        var idle = Vec3(0.038 - 0.195 * walk * swing, -0.532, 0.067 * s)
        var clap = pulse(5.94, 6.32, 6.56, 7.49, t)
        var spread = ramp(7.6, 11.2, t)
        var target = Vec3(
            0.36 + 0.095 * spread - 0.225 * overhead,
            -0.216 + 0.633 * overhead + 0.03 * sin(3.7 * t),
            s * (-0.083 - 0.076 * clap + 0.155 * spread),
        )
        target = target + (Vec3(0.568, -0.04 - 0.26 * ramp(36.7, 38.9, t), 0.046 * s) - target) * thrust
        var goal = idle + (target - idle) * min(Float32(1), draw + thrust)
        goal = goal + Vec3(-0.22, 0.072, 0.154 * s) * brace
        goal = goal + Vec3(-0.262, 0.071, 0.247 * s) * spring
        goal = goal + Vec3(-0.078, 0.025, 0.062 * s) * pulse(7.45, 8.12, 9.61, 10.2, t)
        goal = goal + Vec3(-0.034, 0.013 - 0.046 * s, 0.11 * s) * release
        # Filtered image-plane motion of the near hand, in the current shot basis.
        var hand_dx = max(Float32(-0.17), min(Float32(0.17), curves[ix + 6]))
        var hand_dy = max(Float32(-0.20), min(Float32(0.20), curves[ix + 7]))
        goal = goal + Vec3(hand_dx * 0.51, -hand_dy * 0.58, s * hand_dx * 0.15) * Float32(
            1.0 if i == 0 else 0.39
        )
        var hold = pulse(6.24, 6.47, 7.54, 8.03, t)
        goal.z = goal.z + (s * (-0.211 + 0.048 + 0.079 * ramp(6.25, 7.54, t)) - goal.z) * hold
        var dist = min(Float32(0.592), goal.length())
        var axis = goal.normalized()
        var pole = Vec3(-0.39, -0.72, 0.53 * s) + Vec3(0, 0.50, 0.4 * s) * release
        var across = (pole - axis * axis.dot(pole)).normalized()
        var along = (dist * dist + 0.306 * 0.306 - 0.287 * 0.287) / (2 * dist)
        var elbow = axis * along + across * sqrt(max(Float32(0), 0.306 * 0.306 - along * along))
        var upper = point_down(elbow)
        var lower = point_down(axis * dist - elbow)
        q[k + 5] = base.inverse() * upper
        q[k + 6] = upper.inverse() * lower
        var palm = rz(2.87 * draw + (1.35 + 0.15 * sin(6 * t) - 0.17 * s) * thrust) * ry(
            s * (0.18 + 0.19 * draw + 1.12 * release)
        )
        q[k + 7] = lower.inverse() * palm
        for finger in range(5):
            var j = k + 8 + 3 * finger
            var curl = 0.134 + 0.12 * spread * draw - 0.19 * clap - 0.16 * thrust
            curl += 0.16 * draw * sin(
                2.17 + Float32(finger) * 0.43 + 1.1 * t
            ) + 0.29 * release * Float32(1 if i == 1 else 0)
            curl += 0.17 * hold * ramp(6.6, 7.43, t)
            q[j] = rz(
                (2.36 - Float32(finger)) * (0.09 + 0.243 * draw + 0.07 * release)
                + Float32(0.46 if finger == 0 else 0.0)
            ) * rx(s * curl)
            q[j + 1] = rx(s * curl * 0.80)
            q[j + 2] = rx(s * curl * 0.52)
    for lane in range(3):
        for j in range(5):
            var wind = sin(t * 5.13 - Float32(j) * 1.1 + Float32(lane) * 0.53)
            var a = 0.091 * wind
            if j == 0:
                a += (
                    lean
                    - 0.27
                    - 0.45 * crouch
                    - 0.18 * draw
                    - 0.5 * down
                    - 0.35 * spring
                    - 0.47 * release
                    - 0.10 * draw
                )
            q[CAPE + 5 * lane + j] = (
                ry(
                    (-0.48 * spring - 0.12 * release + 0.55 * (1 - ramp(2.53, 3.15, t)))
                    * Float32(1 if j == 0 else 0)
                )
                * rz(a)
                * rx(
                    0.079 * cos(t * 4.09 - Float32(j))
                    + (0.42 * spring + 0.43 * draw + 0.29 * release) * Float32(1 if j == 0 else 0)
                )
            )
    q[67] = rz(0.072 * sin(6 * t) + 0.035 * sin(13 * t))
    q[68] = rx(0.16 * sin(5 * t)) * rz(0.14 * cos(7 * t))
    q[69] = rz(0.11 * sin(5 * t) - 0.18 * crouch)
    var blink = Float32(0)
    var beats: List[Float32] = [1.44, 4.82, 6.21, 11.78, 19.68, 23.42, 30.25, 34.28, 36.41, 40.47]
    for beat in beats:
        blink += pulse(beat - 0.081, beat, beat + 0.021, beat + 0.141, t)
    blink = max(blink, min(Float32(1), curves[ix + 4] * 0.74))
    for side in range(2):
        var j = 70 + side * 3
        var direction = Float32(side * 2 - 1)
        q[j] = rz(-0.115 * blink + 0.033 * release)
        q[j + 1] = rz(0.074 * blink)
        q[j + 2] = rz(
            0.094 * ramp(35.92, 37.05, t) - 0.031 * strain + 0.015 * sin(5 * t + direction)
        ) * rx(0.17 * direction * ramp(35.92, 37.5, t))
        var g = 76 + 3 * side
        q[g] = ry(0.087 * sin(t * 1.96) - 0.12 * release) * rz(
            -0.12 * draw + 0.19 * overhead + 0.084 * release
        )
        q[g + 1] = rz(0.088 * curves[ix + 3] - 0.082 * strain_face + 0.04 * blink)
        q[g + 2] = rz(-0.085 * strain_face - 0.096 * curves[ix + 5] - 0.092 * release)
        q[j + 2] = q[j + 2] * rz(0.072 * curves[ix + 3]) * rx(-0.22 * direction * strain_face)
    return Vec3(slide(t), 0.92 - drop, 0.015 * sin(step) * walk)


def animate(mut m: NativeModel) raises:
    var curves = measurements()
    var dynamics = Secondary()
    var clip = NativeAnimation()
    clip.name = "Where Dawn Lands"
    clip.loop = False
    clip.duration = Float32(FRAMES) / 24
    for i in range(BONES):
        var c = NativeChannel()
        c.node = i
        c.path = 0 if i == 0 else 1
        clip.channels.append(c^)
    var q = List[Quat](length=BONES, fill=Quat())
    for f in range(FRAMES + 1):
        var t = Float32(f) / 24
        var root = choreography(t, q, curves, f)
        dynamics.advance(q, root, t, f)
        for i in range(BONES):
            ref c = clip.channels[i]
            c.times.append(t)
            if i == 0:
                c.values.append(root.x)
                c.values.append(root.y)
                c.values.append(root.z)
            else:
                var a = q[i].normalized()
                var n = len(c.values)
                if (
                    n >= 4
                    and a.x * c.values[n - 4]
                    + a.y * c.values[n - 3]
                    + a.z * c.values[n - 2]
                    + a.w * c.values[n - 1]
                    < 0
                ):
                    a = Quat(-a.x, -a.y, -a.z, -a.w)
                c.values.append(a.x)
                c.values.append(a.y)
                c.values.append(a.z)
                c.values.append(a.w)
    m.animations.append(clip^)


# A damped spring drives each tuft and hood. The cloak uses three linked
# four-segment chains. Integrate once in chronological order, then export keys
# so random frame access and parallel rendering are deterministic.
struct Secondary:
    var x: List[Vec3]
    var prior: List[Vec3]
    var angle: List[Float32]
    var velocity: List[Float32]

    def __init__(out self):
        self.x = List[Vec3](length=15, fill=Vec3())
        self.prior = List[Vec3](length=15, fill=Vec3())
        self.angle = List[Float32](length=9, fill=0)
        self.velocity = List[Float32](length=9, fill=0)

    def advance(mut self, mut q: List[Quat], root: Vec3, t: Float32, frame: Int):
        var gust = (
            0.55 * sin(6 * t)
            + 0.30 * sin(10.2 * t)
            + 1.3 * pulse(4.21, 4.76, 5.28, 6.37, t)
            + 1.1 * pulse(33, 34, 36, 37.87, t)
        )
        for i in range(9):
            var f = Float32(i)
            var target = 0.13 * sin(6 * t + f * 2.4) + 0.12 * gust + 0.041 * sin(16 * t + f)
            var stiffness = Float32(188 if i < 6 else 72)
            for _ in range(4):
                self.velocity[i] += ((target - self.angle[i]) * stiffness - 11 * self.velocity[i]) / 96
                self.angle[i] += self.velocity[i] / 96
            var a = self.angle[i]
            if i < 6:
                q[82 + i] = rz(a) * ry(0.38 * a * sin(4 * t + f))
            elif i == 6:
                q[69] = q[69] * rz(a * 0.57)
            else:
                q[81 + i] = rx(Float32(1 if i == 7 else -1) * a * 0.55) * rz(a * 0.49)
        var torso = q[1] * q[2]
        var chest = root + Vec3(0, 0.11, 0) + q[1].rotate(Vec3(0, 0.18, 0))
        var handles = List[Vec3](capacity=15)
        for l in range(3):
            var p = chest + torso.rotate(Vec3(-0.157, 0.154, Float32(l - 1) * 0.191))
            var rot = torso
            for j in range(5):
                var k = l * 5 + j
                handles.append(p)
                if frame == 0 or j == 0:
                    self.x[k] = p
                    self.prior[k] = p
                else:
                    var old = self.x[k]
                    var force = Vec3(-1.7 - 3 * gust, -2.8 + gust, 1.8 * sin(t * 4 - Float32(j)))
                    self.x[k] = (
                        old
                        + (old - self.prior[k]) * 0.84
                        + (p - old) * 0.36
                        + force * (1 / Float32(576))
                    )
                    self.prior[k] = old
                rot = rot * q[CAPE + k]
                p = p + rot.rotate(Vec3(-0.0875, -0.244, Float32(l - 1) * 0.06125))
        for _ in range(6):
            for l in range(3):
                for j in range(1, 5):
                    var k = 5 * l + j
                    var parent = self.x[k - 1]
                    var p = self.x[k]
                    if l > 0:
                        var across = p - self.x[k - 5]
                        var length = (handles[k] - handles[k - 5]).length()
                        var delta = across.normalized() * ((across.length() - length) * 0.23)
                        self.x[k - 5] = self.x[k - 5] + delta
                        p = p - delta
                    var away = p - (root + Vec3(0, 0.07, 0))
                    if away.length() < 0.239:
                        p = p + away.normalized() * (0.239 - away.length())
                    p.y = max(Float32(0.049), p.y)
                    self.x[k] = (
                        parent + (p - parent).normalized() * (handles[k] - handles[k - 1]).length()
                    )
        for l in range(3):
            var rot = torso
            for j in range(4):
                var k = 5 * l + j
                var from_dir = Vec3(-0.0875, -0.244, Float32(l - 1) * 0.06125).normalized()
                var q0 = q[CAPE + k]
                var towards = (rot * q0).inverse().rotate((self.x[k + 1] - self.x[k]).normalized())
                var axis = from_dir.cross(towards)
                var correction = Quat(axis.x, axis.y, axis.z, 1 + from_dir.dot(towards))
                if from_dir.dot(towards) > -0.97:
                    q[CAPE + k] = q0 * Quat().slerp(correction.normalized(), 0.78)
                rot = rot * q[CAPE + k]
