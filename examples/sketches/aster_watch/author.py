"""Aster Watch. Run in factory-startup Blender. Design coordinates are metres, Y up."""

import itertools
import json
from collections import defaultdict
from math import cos, pi, sin, sqrt, tau
from pathlib import Path
from random import Random

import bmesh
import bpy
from mathutils import Vector

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "build/night-audit"
OUT.mkdir(exist_ok=True, parents=True)
(HERE / "assets").mkdir(exist_ok=True)
rng = Random(125)
u = rng.uniform
pick = rng.choice
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = "METRIC"
scene.render.resolution_x = 1600
scene.render.resolution_y = 900
scene.render.resolution_percentage = 100
groups = defaultdict(lambda: [[], [], []])
stone = ["777b95", "89849a", "737692", "9592a1", "646d8c"]
slate = ["20375c", "274670", "345383", "2d4772"]
trim = "c1b293"
shadow = "263453"
gold = "d59c4f"
amber = "ffb248"
bright = "ffdf8a"
ivory = "ffebc3"
teal = "56cfd6"
dark = "162444"


def rgb(code):
    return tuple((int(code[k : k + 2], 16) / 255) ** 2.2 for k in (0, 2, 4)) + (1.0,)


def mesh(c, vs, fs, kind="stone"):
    verts, faces, colors = groups[district, kind]
    base = len(verts)
    verts.extend((x, -z, y) for x, y, z in vs)
    colors.extend([rgb(c)] * len(vs) if isinstance(c, str) else map(rgb, c))
    faces.extend([base + i for i in f] for f in fs)


def connect(n, k=2, cap=True):
    fs = [
        (a + i, a + (i + 1) % n, a + (i + 1) % n + n, a + i + n)
        for a in range(0, (k - 1) * n, n)
        for i in range(n)
    ]
    if cap:
        fs.extend([tuple(reversed(range(n))), tuple(range((k - 1) * n, k * n))])
    return fs


def box(c, x, y, z, w, h, d, a=0, kind="stone"):
    ca, sa = cos(a), sin(a)
    mesh(
        c,
        [
            (x + i * w * ca + j * d * sa, y + k * h, z - i * w * sa + j * d * ca)
            for k in (-0.5, 0.5)
            for i, j in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))
        ],
        connect(4),
        kind,
    )


def lathe(c, x, z, profile, n=12, kind="stone", a=0):
    mesh(
        c,
        [
            (x + r * sin(tau * i / n + a), h, z + r * cos(tau * i / n + a))
            for h, r in profile
            for i in range(n)
        ],
        connect(n, len(profile)),
        kind,
    )


def drum(c, x, y, z, r, h, n=12, kind="stone", top=None):
    lathe(c, x, z, [(y, r), (y + h, r if top is None else top)], n, kind, pi / n)


def beam(c, p, q, r, kind="stone", n=5):
    axis = (Vector(q) - Vector(p)).normalized()
    side = axis.orthogonal().normalized() * r
    other = axis.cross(side)
    mesh(
        c,
        [
            Vector(v) + side * cos(tau * i / n) + other * sin(tau * i / n)
            for v in (p, q)
            for i in range(n)
        ],
        connect(n),
        kind,
    )


def orbit(c, x, y, z, r, t, tilt=0, az=0, kind="metal", n=64):
    vs = []
    for i in range(n):
        a = tau * i / n
        for b, h in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            X = (r + t * b) * cos(a)
            Z = (r + t * b) * sin(a)
            D = Z * cos(tilt) + t * h * sin(tilt)
            vs.append(
                (
                    x + X * cos(az) + D * sin(az),
                    y + Z * sin(tilt) - t * h * cos(tilt),
                    z - X * sin(az) + D * cos(az),
                )
            )
    mesh(c, vs, [[j % len(vs) for j in f] for f in connect(4, n + 1, False)], kind)


def gem(c, x, y, z, r, kind="light", n=8):
    lathe(
        c,
        x,
        z,
        [
            (y - r, r * 0.08),
            (y - r * 0.6, r * 0.8),
            (y, r),
            (y + r * 0.6, r * 0.8),
            (y + r, r * 0.08),
        ],
        n,
        kind,
    )


district = "Firmament"
# Inward-facing painted dome. The horizon and zenith share a vertex-colour ramp.
bands = [
    (-105, "714f79"),
    (-5, "ed8a78"),
    (16, "ca797f"),
    (38, "76548a"),
    (76, "30407c"),
    (125, "142859"),
    (205, "071436"),
    (280, "060e29"),
    (319, "050d25"),
]
N = 80
v = [
    (
        sqrt(320**2 - y * y) * sin(i * tau / N),
        y,
        sqrt(320**2 - y * y) * cos(i * tau / N),
    )
    for y, c in bands
    for i in range(N)
]
mesh(
    [c for y, c in bands for i in range(N)],
    v,
    [f[::-1] for f in connect(N, len(bands), False)],
    "sky",
)
for i in range(1680):
    a = u(0, tau)
    el = u(0.06, 1.48)
    r = 278 * cos(el)
    x, y, z = r * sin(a), 278 * sin(el), r * cos(a)
    s = 0.19 + 0.52 * rng.random() ** 5
    c = pick(["a6c9ff", "d4dbff", "b9cede", "ffddaa"])
    if i % 25 == 0:
        s = 0.83
    mesh(
        c,
        [
            (x - s * cos(a), y, z + s * sin(a)),
            (x, y + s * 1.5, z),
            (x + s * cos(a), y, z - s * sin(a)),
            (x, y - s * 1.5, z),
            (x - 0.13 * sin(a), y, z - 0.13 * cos(a)),
        ],
        [(0, 1, 2, 3), (0, 4, 1), (1, 4, 2), (2, 4, 3), (3, 4, 0)],
        "light",
    )
moon = (43, 83, -244)
beam(ivory, moon, (43, 83, -242), 20, "light", 64)
for rad in (22, 22.5, 28):
    orbit("f1bd81", *moon, rad, 0.15, pi / 2, 0, "light", 96)
district = "Cinder peaks"
for j, (r, col, lo, hi) in enumerate(
    [
        (212, "644f7d", 19, 55),
        (154, "393968", 14, 37),
        (110, "212f55", 6, 23),
        (85, "142443", 3, 13),
    ]
):
    for i in range(60):
        a = i * tau / 60
        h = u(lo, hi)
        x = r * sin(a)
        z = r * cos(a)
        s = r * u(0.10, 0.23)
        vs = [
            (x + s * sin(k * tau / 7), -10, z + s * cos(k * tau / 7)) for k in range(7)
        ]
        off = u(-s * 0.45, s * 0.45)
        vs.extend(
            (
                x + off + s * 0.04 * sin(k * tau / 7),
                h + u(-1, 1),
                z + s * 0.04 * cos(k * tau / 7),
            )
            for k in range(7)
        )
        mesh(col, vs, connect(7), "rock")
        if j == 0 and h > 38:
            drum("be9cb0", x + off, h - 5, z, s * 0.12, 5.2, 7, "rock", 0.12)

district = "Glasswater"
drum("142e50", 0, -2, 0, 225, 2, 80, "water")
for i in range(1280):
    x, z = u(-72, 72), u(-65, 78)
    if x * x + z * z < 23**2:
        continue
    c = pick(["26446c", "29537b", "1b3b63", "456189"])
    if abs(x - 27 + z * 0.065) < u(1, 6):
        c = pick(["f0b763", "ca95bd", "ffdfa1"])
    box(
        c,
        x,
        u(0.02, 0.055),
        z,
        u(0.25, 2.9),
        0.02,
        u(0.04, 0.21),
        u(-0.12, 0.12),
        "glints",
    )


def tree(x, y, z, h):
    drum("392932", x, y, z, h * 0.05, h * 0.58, 5)
    for j in range(3):
        drum(
            pick(["10313e", "153749", "1e4451", "1a3043"]),
            x,
            y + h * (0.13 + j * 0.21),
            z,
            h * (0.24 - j * 0.045),
            h * 0.46,
            7,
            "stone",
            0.018,
        )


district = "Fir islands"
for i in range(16):
    a = i * tau / 16 + 0.18
    r = u(48, 78)
    x = r * sin(a)
    z = r * cos(a)
    if abs(x) < 12 and z > 0:
        continue
    size = u(4, 13)
    drum("283450", x, -2, z, size, 4, 9, "rock", size * 0.72)
    for k in range(14):
        b = u(0, tau)
        l = u(0, size * 0.66)
        tree(x + l * sin(b), 2, z + l * cos(b), u(2, 9))

district = "Basalt foundations"
drum("232942", 0, -4, 0, 24, 9.95, 48, "rock", 22.5)
for i in range(98):
    a = tau * i / 98
    r = u(21.4, 23)
    x, z = r * sin(a), r * cos(a)
    if abs(x) < 4 and z > 0:
        continue
    drum(
        pick(["323e59", "333651", "454765", "242d49"]),
        x,
        -2,
        z,
        u(1.1, 2.5),
        u(4.7, 7.9),
        6,
        "rock",
        u(0.55, 1.8),
    )
    if i % 3 == 0:
        tree(x, 3.2, z, u(3.4, 7))
drum("69708a", 0, 5.6, 0, 22.7, 0.4, 64)
for i in range(56):
    a = tau * i / 56
    if abs(sin(a)) < 0.19 and cos(a) > 0:
        continue
    box(shadow, 22 * sin(a), 6.38, 22 * cos(a), 2.51, 0.76, 0.5, a)
    box(trim, 22 * sin(a), 6.8, 22 * cos(a), 2.53, 0.14, 0.62, a)


def lamp(x, z, y=6):
    drum(shadow, x, y, z, 0.35, 0.42, 8, "stone", 0.27)
    drum(gold, x, y + 0.42, z, 0.105, 1.6, 8, "metal", 0.075)
    drum(gold, x, y + 1.94, z, 0.32, 0.16, 6, "metal", 0.23)
    drum(amber, x, y + 2.1, z, 0.2, 0.63, 6, "light", 0.29)
    drum(dark, x, y + 2.73, z, 0.39, 0.32, 6, "metal", 0.045)
    gem(bright, x, y + 3.07, z, 0.075)
    for k in range(3):
        a = k * tau / 3
        beam(
            gold,
            (x + 0.22 * sin(a), y + 2.1, z + 0.22 * cos(a)),
            (x + 0.31 * sin(a), y + 2.75, z + 0.31 * cos(a)),
            0.027,
            "metal",
        )


district = "Processional bridge"
for i in range(6):
    z = 21 + i * 8
    box(shadow, 0, 2, z, 5.95, 6, 1.28)
    for s in (-1, 1):
        drum("555774", s * 2.8, -1, z, 1.0, 6.45, 8, "stone", 0.66)
        lamp(s * 2.86, z)
    if i == 5:
        break
    for k in range(13):
        a, b = k * pi / 13, (k + 1) * pi / 13
        vs = [
            (side, 1.36 + r * sin(t), z + 4 + r * cos(t))
            for side in (-2.94, 2.94)
            for r, t in [(3.44, a), (3.44, b), (4.02, b), (4.02, a)]
        ]
        mesh(pick(stone), vs, connect(4))
    box(shadow, 0, 5.57, z + 4, 6, 0.66, 8)
    for s in (-1, 1):
        box(trim, s * 2.92, 5.89, z + 4, 0.6, 0.22, 8)
        box("596079", s * 2.92, 6.4, z + 4, 0.36, 0.8, 8)
        box(trim, s * 2.92, 6.84, z + 4, 0.51, 0.13, 8)
        box(gold, s * 2.18, 6.01, z + 4, 0.06, 0.025, 8, 0, "metal")
    for k in range(8):
        for j in range(3):
            box(pick(stone), (j - 1) * 1.81, 5.94, z + k + 0.5, 1.79, 0.12, 0.975)

# Inlaid waymarks are flush with the stone road.
for z in range(25, 61, 8):
    orbit(gold, 0, 6.021, z, 0.74, 0.022, kind="metal", n=32)
    for k in range(8):
        a = k * pi / 4
        box(
            gold,
            0.43 * sin(a),
            6.024,
            z + 0.43 * cos(a),
            0.088,
            0.024,
            0.79 if k % 2 == 0 else 0.49,
            a,
            "metal",
        )
    gem("f9b655", 0, 6.03, z, 0.115)


def window(x, y, z, a, w, h, lit=True):
    def pane(c, offset, width, height, kind="stone"):
        # Five-sided lancet with a recessed brass surround.
        points = [(-0.5, 0), (0.5, 0), (0.5, 0.75), (0, 1), (-0.5, 0.75)]
        mesh(
            c,
            [
                (
                    x + i * width * cos(a) + d * sin(a),
                    y + j * height,
                    z - i * width * sin(a) + d * cos(a),
                )
                for d in (offset - 0.11, offset)
                for i, j in points
            ],
            connect(5),
            kind,
        )

    pane(shadow, 0, w * 1.42, h * 1.1)
    pane(
        pick([amber, bright, "ff8c3a"]) if lit else "182040",
        0.035,
        w,
        h,
        "light" if lit else "stone",
    )
    box(
        gold,
        x + 0.06 * sin(a),
        y + h * 0.38,
        z + 0.06 * cos(a),
        0.05,
        h * 0.76,
        0.05,
        a,
        "metal",
    )
    box(trim, x, y, z, w * 1.6, 0.13, 0.34, a)


def dome(x, y, z, r, n=16):
    lathe(
        "1e5a73",
        x,
        z,
        [(y + r * sin(t * pi / 16), r * cos(t * pi / 16)) for t in range(8)],
        n,
    )
    for i in range(n):
        a = i * tau / n
        path = [
            (
                x + r * sin(a) * cos(t * pi / 16),
                y + r * sin(t * pi / 16),
                z + r * cos(a) * cos(t * pi / 16),
            )
            for t in range(8)
        ]
        for p, q in itertools.pairwise(path):
            beam(gold, p, q, 0.052, "metal", 4)
    drum(gold, x, y, z, r * 1.03, 0.22, n, "metal")
    drum(gold, x, y + 0.93 * r, z, r * 0.23, 0.32, n, "metal", r * 0.15)


def tower(x, z, r, levels, roof):
    n = 12 if r > 2.7 else 8
    drum(shadow, x, 5.8, z, r + 0.38, 0.93, n)
    for j in range(levels):
        y = 6.62 + j * 3.83
        drum(pick(stone), x, y, z, r, 3.84, n)
        drum(trim, x, y, z, r + 0.13, 0.2, n)
        drum(shadow, x, y + 0.2, z, r + 0.06, 0.19, n)
        for k in range(n):
            a = k * tau / n
            d = r * cos(pi / n) + 0.028
            window(
                x + d * sin(a),
                y + 0.87,
                z + d * cos(a),
                a,
                min(0.9, r * 0.32),
                2.22,
                rng.random() < 0.69,
            )
            a += pi / n
            if k % 2 == 0:
                box(
                    "9e99a7",
                    x + r * sin(a),
                    y + 1.92,
                    z + r * cos(a),
                    0.34,
                    3.85,
                    0.27,
                    a,
                )
    top = 6.62 + levels * 3.83
    lathe(
        shadow,
        x,
        z,
        [(top - 0.48, r), (top - 0.05, r + 0.43), (top + 0.26, r + 0.43)],
        n,
        a=pi / n,
    )
    drum(gold, x, top + 0.2, z, r + 0.46, 0.16, n, "metal")
    if roof == "spire":
        for j in range(4):
            w = (r + 0.61) * (1 - j * 0.235)
            drum(
                pick(slate),
                x,
                top + 0.37 + j * r * 0.6,
                z,
                w,
                r * 0.65,
                n,
                "stone",
                max(0.12, w - (r + 0.61) * 0.29),
            )
        top += r * 2.6
    else:
        dome(x, top + 0.36, z, r + 0.33, n)
        top += r + 0.68
    drum(gold, x, top - 0.22, z, 0.23, 2.15, 8, "metal", 0.035)
    gem(bright, x, top + 1.44, z, 0.23)
    orbit(gold, x, top + 1.44, z, 0.57, 0.045, pi / 2, 0.12, "metal", 24)


district = "Selenite towers"
for spec in [
    (-14, -6, 3.85, 5, "spire"),
    (-17, 3, 2.55, 3, "spire"),
    (-10, 10, 3.1, 2, "dome"),
    (13, -9, 3.6, 4, "dome"),
    (16, 1, 3.15, 3, "spire"),
    (11, 10, 2.75, 2, "spire"),
    (6, -16, 2.7, 6, "spire"),
    (-7, -16, 2.65, 4, "dome"),
]:
    tower(*spec)
for s in (-1, 1):
    for i in range(5):
        tree(s * (14.3 + i * 0.59), 6, 11.1 - i * 1.85, u(3, 7.6))

district = "Meridian hall"
# Open rotunda with a coffered ceiling, inset gallery and twelve radial piers.
for i in range(12):
    a = (i + 0.5) * tau / 12
    x, z = 7.5 * sin(a), -5 + 7.5 * cos(a)
    drum(shadow, x, 6, z, 0.69, 0.56, 8)
    drum(trim, x, 6.56, z, 0.57, 0.36, 8, "stone", 0.41)
    drum("91879b", x, 6.92, z, 0.415, 7.55, 10, "stone", 0.32)
    for y in [7.14, 13.62, 14.21]:
        drum(gold, x, y, z, 0.49, 0.16, 10, "metal")
    drum(trim, x, 14.39, z, 0.46, 0.62, 8, "stone", 0.85)
    for k in range(7):

        def arc(t, r, d, a=a):
            return (
                (7.247 + d) * sin(a + pi / 12) + r * cos(t) * cos(a + pi / 12),
                12.85 + r * sin(t),
                -5 + (7.247 + d) * cos(a + pi / 12) - r * cos(t) * sin(a + pi / 12),
            )

        mesh(
            pick(stone),
            [
                arc(t, r, d)
                for d in (-0.37, 0.37)
                for r, t in [
                    (1.59, k * pi / 7),
                    (1.59, (k + 1) * pi / 7),
                    (2.1, (k + 1) * pi / 7),
                    (2.1, k * pi / 7),
                ]
            ],
            connect(4),
        )
    if 3 <= i <= 8:
        box(shadow, x, 10.5, z, 3.92, 9, 0.58, a)
        window(x - 0.33 * sin(a), 7.8, z - 0.33 * cos(a), a + pi, 1.8, 5.4)
        # Stained glass medallions and horizontal glazing bars on the hall side.
        for h in [8.38, 9.53, 10.72, 11.88]:
            box(
                shadow,
                x - 0.44 * sin(a),
                h,
                z - 0.44 * cos(a),
                1.82,
                0.067,
                0.06,
                a,
                "metal",
            )
        for h, r in [(9.53, 0.38), (10.72, 0.72), (11.88, 0.38)]:
            cx, cz = x - 0.48 * sin(a), z - 0.48 * cos(a)
            orbit(shadow, cx, h, cz, r, 0.046, pi / 2, a, "metal", 24)
            for k in range(4):
                b = k * pi / 2
                box(
                    shadow,
                    cx + r * 0.63 * cos(b) * cos(a),
                    h + r * 0.63 * sin(b),
                    cz - r * 0.63 * cos(b) * sin(a),
                    0.094,
                    0.094,
                    0.13,
                    a,
                )
            gem(teal, cx, h, cz, r * 0.34)
    if i % 2 == 0:
        lamp(x * 0.8, -5 + (z + 5) * 0.8)
drum(shadow, 0, 14.93, -5, 8.24, 0.7, 24)
drum(gold, 0, 15.57, -5, 8.35, 0.2, 24, "metal")
drum("666783", 0, 15.77, -5, 7.8, 3.93, 24)
for k in range(24):
    a = k * tau / 24
    window(7.77 * sin(a), 16.2, -5 + 7.77 * cos(a), a, 0.85, 2.69, k % 4 != 0)
dome(0, 19.7, -5, 8.15, 24)
for r in (1.75, 2, 3.7, 5.2, 5.4, 7.15):
    orbit(gold, 0, 6.027, -5, r, 0.035, kind="metal")
for i in range(24):
    a = i * tau / 24
    box(gold, 4.55 * sin(a), 6.022, -5 + 4.55 * cos(a), 0.075, 0.04, 1.21, a, "metal")
    gem(teal, 3.7 * sin(a), 6.08, -5 + 3.7 * cos(a), 0.11)
for y, r in [(6, 1.7), (6.25, 1.5), (6.55, 1.2), (6.85, 0.89)]:
    drum(shadow, 0, y, -5, r, 0.28, 16)
    drum(gold, 0, y + 0.24, -5, r + 0.04, 0.07, 16, "metal")
for r in (2.5, 4.5, 6.3):
    orbit(gold, 0, 14.81, -5, r, 0.08, kind="metal")
for i in range(24):
    a = tau * i / 24
    x, z = 4.5 * sin(a), -5 + 4.5 * cos(a)
    y = u(11.7, 14)
    beam(gold, (x, y, z), (x, 14.9, z), 0.022, "metal")
    gem(bright, x, y, z, 0.16)
# Zodiac starburst on the soffit.
for i in range(24):
    a = tau * i / 24
    for sign in [-1, 1]:
        b = a + sign * pi / 24
        beam(
            gold,
            (2.5 * sin(a), 14.82, -5 + 2.5 * cos(a)),
            (6.3 * sin(b), 14.82, -5 + 6.3 * cos(b)),
            0.027,
            "metal",
        )
district = "Sun court"
for i in range(2, 22):
    for j in range(-2, 3):
        box(pick(stone), j * 1.45, 6.005, i + 0.5, 1.42, 0.025, 0.97)
for s in (-1, 1):
    box(gold, 2.18 * s, 6.048, 11, 0.072, 0.035, 19, 0, "metal")
    for z in [5, 10, 15, 19]:
        lamp(4 * s, z)
        drum(shadow, 5.65 * s, 6, z, 0.85, 0.6, 8)
        tree(5.65 * s, 6.6, z, 3.45)
    for z in [6, 13]:
        for k in range(4):
            box("674044", s * (7 + k * 0.16), 6.59, z, 0.15, 0.13, 2.25)
        for t in (-1, 1):
            box(shadow, s * 7.23, 6.28, z + t * 0.78, 0.63, 0.55, 0.14)
for i in range(150):
    x, z = u(-16, 16), u(-15, 15)
    if abs(x) > 5 and x * x + z * z < 385:
        gem(amber, x, u(6.25, 9), z, u(0.015, 0.052), n=4)

# Export moving assemblies at local origin, and position them in the editable master.
pivots = {"Crown": (0, 33, -5), "Orrery": (0, 9.6, -5), "Ember": (0, 9.6, -5)}
district = "Crown"
for r, t, a in [(4.85, 1.57, 0), (4.25, 0.67, 0.5), (3.8, 2.18, 2.3), (4.62, 1.57, 0)]:
    orbit(gold, 0, 0, 0, r, 0.086, t, a, "metal")
for i in range(32):
    a = tau * i / 32
    beam(
        gold,
        (4.8 * sin(a), 4.8 * cos(a), 0),
        (
            (5.55 if i % 4 == 0 else 5.1) * sin(a),
            (5.55 if i % 4 == 0 else 5.1) * cos(a),
            0,
        ),
        0.075,
        "metal",
    )
gem("ffda74", 0, 0, 0, 1.35, "metal", 16)
for i in range(12):
    a = tau * i / 12
    beam(
        bright,
        (1.55 * sin(a), 1.55 * cos(a), 0),
        (2.35 * sin(a), 2.35 * cos(a), 0),
        0.081,
        "metal",
    )
district = "Orrery"
for r, t, a in [
    (2.25, 1.14, 0),
    (1.96, 0.16, 1.17),
    (1.64, -0.68, 0.93),
    (1.19, 1.5, 1.75),
]:
    orbit(gold, 0, 0, 0, r, 0.044, t, a, "metal")
    gem(gold, r * cos(a), 0, -r * sin(a), 0.24, "metal")
district = "Ember"
gem(bright, 0, 0, 0, 0.77, "light", 24)

materials = {}
collections = {}
objects = defaultdict(list)
report = {}
for (name, kind), (v, f, cols) in groups.items():
    if name not in collections:
        coll = bpy.data.collections.new(name)
        scene.collection.children.link(coll)
        collections[name] = coll
    if kind not in materials:
        mat = bpy.data.materials.new(kind)
        if mat.node_tree is None:
            mat.use_nodes = True
        shader = mat.node_tree.nodes.get("Principled BSDF")
        color = mat.node_tree.nodes.new("ShaderNodeVertexColor")
        color.layer_name = "Color"
        color.location = (-400, 200)
        mat.node_tree.links.new(color.outputs[0], shader.inputs["Base Color"])
        shader.inputs["Roughness"].default_value = {"water": 0.28, "metal": 0.36}.get(
            kind, 0.85
        )
        shader.inputs["Metallic"].default_value = {"water": 0.25, "metal": 0.38}.get(
            kind, 0
        )
        emission = {
            "sky": 0.84,
            "light": 3.5,
            "glints": 0.9,
            "rock": 0.33,
            "metal": 0.43,
        }.get(kind, 0)
        if emission:
            shader.inputs["Emission Color"].default_value = (1, 1, 1, 1)
            shader.inputs["Emission Strength"].default_value = emission
        materials[kind] = mat
    data = bpy.data.meshes.new(name + " / " + kind)
    data.from_pydata(v, [], f)
    assert not data.validate(), name
    bm = bmesh.new()
    bm.from_mesh(data)
    if kind != "sky":
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bad = sum(not e.is_manifold for e in bm.edges)
    assert bad == (160 if kind == "sky" else 0), (name, bad)
    assert min(face.calc_area() for face in bm.faces) > 1e-9, name
    bm.to_mesh(data)
    bm.free()
    data.update()
    layer = data.color_attributes.new(name="Color", type="FLOAT_COLOR", domain="POINT")
    layer.data.foreach_set("color", [val**0.47 for rgba in cols for val in rgba])
    data.materials.append(materials[kind])
    ob = bpy.data.objects.new(data.name, data)
    collections[name].objects.link(ob)
    objects[name if name in pivots else "Watch"].append(ob)
    report[ob.name] = {
        "vertices": len(v),
        "triangles": sum(len(p.vertices) - 2 for p in data.polygons),
        "boundary": bad,
    }
for file, parts in objects.items():
    bpy.ops.object.select_all(action="DESELECT")
    for ob in parts:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.export_scene.gltf(
        filepath=str(HERE / "assets" / (file + ".glb")),
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_animations=False,
        export_cameras=False,
        export_lights=False,
        export_apply=True,
        export_vertex_color="ACTIVE",
    )
    for ob in parts:
        x, y, z = pivots.get(file, (0, 0, 0))
        ob.location = (x, -z, y)
        if file in ("Crown", "Orrery"):
            for frame, angle in [(1, 0), (241, (-1 if file == "Orrery" else 1) * tau)]:
                ob.rotation_euler.z = angle
                ob.keyframe_insert(data_path="rotation_euler", frame=frame)
scene.frame_end = 240
scene.frame_set(1)
# The Flint web shader expects sRGB tint bytes. Keep linear paint in the master.
for (name, kind), (_, _, cols) in groups.items():
    data = bpy.data.meshes[name + " / " + kind]
    data.color_attributes["Color"].data.foreach_set(
        "color", [v for rgba in cols for v in rgba]
    )
# In Blender emissions use the same paint as the base layer. Flint multiplies emitted light by vertex colour.
for mat in materials.values():
    tree = mat.node_tree
    tree.links.new(
        tree.nodes.get("Color Attribute").outputs[0],
        tree.nodes.get("Principled BSDF").inputs["Emission Color"],
    )
bpy.ops.object.camera_add(location=(23, -66, 15))
cam = bpy.context.object
cam.rotation_euler = (
    (Vector((0, 0, 15)) - cam.location).to_track_quat("-Z", "Y").to_euler()
)
cam.data.lens = 36
scene.camera = cam
bpy.ops.object.light_add(
    type="SUN", location=(35, -18, 70), rotation=(0.59, -0.72, 0.34)
)
bpy.context.object.data.energy = 2.5
bpy.ops.object.light_add(type="POINT", location=(0, 5, 9.6))
bpy.context.object.data.energy = 1800
bpy.context.object.data.color = (1, 0.46, 0.11)
scene.world = bpy.data.worlds.new("Indigo")
scene.world.color = (0.12, 0.17, 0.35)
for area in bpy.context.screen.areas:
    if area.type == "VIEW_3D":
        area.spaces.active.region_3d.view_perspective = "CAMERA"
        area.spaces.active.overlay.show_overlays = False
        area.spaces.active.shading.color_type = "VERTEX"
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(
    filepath=str(HERE / "assets" / "Aster-Watch.blend"), compress=True
)
(OUT / "geometry.json").write_text(json.dumps(report, indent=2))
print("Triangles:", sum(r["triangles"] for r in report.values()))
