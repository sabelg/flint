"""Flint Place: the ride itself, in freestanding WebAssembly. Heights, surfaces, the bicycle and what it touches.

Memory is laid out by the page: heights (u16, 2 m), ground classes (u8, 1 m), road and path distances (u8, 1 m)."""

from std.math import abs, cos, max, min, sin, sqrt


struct Ride:
    var wide: Int32
    var deep: Int32
    var heights: Int
    var cover: Int
    var maps: Int  # road, walk, path, water distances one after another
    var decks: Int  # bridge pieces: ax, az, ay, bx, bz, by, half width, pad
    var deck_count: Int32
    var low: Float32
    var scale: Float32
    var x: Float32
    var y: Float32
    var z: Float32
    var yaw: Float32
    var v: Float32
    var bar: Float32
    var lean: Float32
    var pitch: Float32
    var crank: Float32
    var shake: Float32
    var up: Float32  # height above the ground while in the air
    var rise: Float32
    var ground: Int32  # 0 road, 1 pavement, 2 path, 3 grass, 4 water
    var bump: Int32
    var far: Float32
    var roofs: Int  # tops of the buildings, u16 in 1/32 m, one for every 2 m
    var vx: Float32
    var vy: Float32
    var vz: Float32


@always_inline
def _r(p: Int) -> Pointer[Ride, MutAnyOrigin]:
    return Pointer[Ride, MutAnyOrigin](unsafe_from_address=p)


@always_inline
def _u16(base: Int, i: Int) -> Float32:
    return Float32(Int(Pointer[UInt16, MutAnyOrigin](unsafe_from_address=base + i * 2)[]))


@always_inline
def _u8(base: Int, i: Int) -> Int:
    return Int(Pointer[UInt8, MutAnyOrigin](unsafe_from_address=base + i)[])


@always_inline
def _f32(base: Int, i: Int) -> Float32:
    return Pointer[Float32, MutAnyOrigin](unsafe_from_address=base + i * 4)[]


def _height(s: Pointer[Ride, MutAnyOrigin], x: Float32, z: Float32) -> Float32:
    var w = Int(s[].wide) // 2
    var h = Int(s[].deep) // 2
    var fx = max(Float32(0), min(Float32(w) - 1.001, x * 0.5 - 0.5))
    var fz = max(Float32(0), min(Float32(h) - 1.001, z * 0.5 - 0.5))
    var i = Int(fx)
    var j = Int(fz)
    var a = fx - Float32(i)
    var b = fz - Float32(j)
    var q = j * w + i
    var top = _u16(s[].heights, q) * (1 - a) + _u16(s[].heights, q + 1) * a
    var bot = _u16(s[].heights, q + w) * (1 - a) + _u16(s[].heights, q + w + 1) * a
    return s[].low + (top * (1 - b) + bot * b) * s[].scale


def _floor(s: Pointer[Ride, MutAnyOrigin], x: Float32, z: Float32, y: Float32) -> Float32:
    """Ground, or the bridge you are on: a deck counts when it is not far above you."""
    var g = _height(s, x, z)
    for k in range(Int(s[].deck_count)):
        var o = k * 8
        var ax = _f32(s[].decks, o)
        var az = _f32(s[].decks, o + 1)
        var bx = _f32(s[].decks, o + 3)
        var bz = _f32(s[].decks, o + 4)
        var dx = bx - ax
        var dz = bz - az
        var l2 = max(dx * dx + dz * dz, Float32(0.01))
        var t = ((x - ax) * dx + (z - az) * dz) / l2
        if t < -0.02 or t > 1.02:
            continue
        var ex = x - ax - dx * t
        var ez = z - az - dz * t
        var hw = _f32(s[].decks, o + 6)
        if ex * ex + ez * ez > hw * hw:
            continue
        var d = _f32(s[].decks, o + 2) * (1 - t) + _f32(s[].decks, o + 5) * t
        if d > g and d < y + 1.6:
            g = d
    return g


@always_inline
def _map(s: Pointer[Ride, MutAnyOrigin], which: Int, x: Float32, z: Float32) -> Float32:
    var w = Int(s[].wide) // 2  # these four are kept at 2 m
    var h = Int(s[].deep) // 2
    var i = max(0, min(w - 1, Int(x) // 2))
    var j = max(0, min(h - 1, Int(z) // 2))
    return (Float32(_u8(s[].maps + which * w * h, j * w + i)) - 128) * 0.063


@always_inline
def _solid(s: Pointer[Ride, MutAnyOrigin], x: Float32, z: Float32) -> Bool:
    var w = Int(s[].wide)
    if x < 3 or z < 3 or x > Float32(w) - 3 or z > Float32(Int(s[].deep)) - 3:
        return True
    return _u8(s[].cover, Int(z) * w + Int(x)) == 13


@export("ride_size")
def ride_size() abi("C") -> Int32:
    return 160


@export("ride_set")
def ride_set(
    p: Int, wide: Int32, deep: Int32, heights: Int, cover: Int, maps: Int, decks: Int, deck_count: Int32, low: Float32, scale: Float32
) abi("C"):
    var s = _r(p)
    s[].wide = wide
    s[].deep = deep
    s[].heights = heights
    s[].cover = cover
    s[].maps = maps
    s[].decks = decks
    s[].deck_count = deck_count
    s[].low = low
    s[].scale = scale


@export("ride_height")
def ride_height(p: Int, x: Float32, z: Float32) abi("C") -> Float32:
    return _height(_r(p), x, z)


@export("ride_place")
def ride_place(p: Int, x: Float32, z: Float32, yaw: Float32) abi("C"):
    var s = _r(p)
    s[].x = x
    s[].z = z
    s[].yaw = yaw
    s[].v = 0
    s[].bar = 0
    s[].lean = 0
    s[].up = 0
    s[].rise = 0
    s[].pitch = 0
    s[].shake = 0
    s[].bump = 0
    s[].vx = 0
    s[].y = _floor(s, x, z, 99999)


@always_inline
def _roof(s: Pointer[Ride, MutAnyOrigin], x: Float32, z: Float32) -> Float32:
    """Top of the building here, or 0 where there is none."""
    var w = Int(s[].wide)
    if x < 4 or z < 4 or x > Float32(w) - 4 or z > Float32(Int(s[].deep)) - 4:
        return 0
    if _u8(s[].cover, Int(z) * w + Int(x)) != 13:
        return 0
    var i = Int(x) // 2
    var j = Int(z) // 2
    var h = _u16(s[].roofs, j * (w // 2) + i)
    if h == 0:  # the edge of a roof: ask next door
        for b in range(-1, 2):
            for a in range(-1, 2):
                h = max(h, _u16(s[].roofs, (j + b) * (w // 2) + i + a))
    return h / 32


@always_inline
def _wall(s: Pointer[Ride, MutAnyOrigin], x: Float32, z: Float32, y: Float32, step: Float32) -> Bool:
    """Is a building, or the edge of the map, in the way at this height?"""
    if x < 4 or z < 4 or x > Float32(Int(s[].wide)) - 4 or z > Float32(Int(s[].deep)) - 4:
        return True
    return _solid(s, x, z) and _roof(s, x, z) > y + step


@always_inline
def _i16(a: Int) -> Float32:
    return Float32(Int(Pointer[Int16, MutAnyOrigin](unsafe_from_address=a)[]))


@export("roof_tile")
def roof_tile(p: Int, roofs: Int, verts: Int, index: Int, count: Int32, ox: Float32, oz: Float32) abi("C"):
    """Draw one tile of buildings from above into the map of roof heights."""
    var s = _r(p)
    s[].roofs = roofs
    var w = Int(s[].wide) // 2
    var h = Int(s[].deep) // 2
    for t in range(Int(count) // 3):
        var a0 = verts + Int(Pointer[UInt32, MutAnyOrigin](unsafe_from_address=index + t * 12)[]) * 20
        var a1 = verts + Int(Pointer[UInt32, MutAnyOrigin](unsafe_from_address=index + t * 12 + 4)[]) * 20
        var a2 = verts + Int(Pointer[UInt32, MutAnyOrigin](unsafe_from_address=index + t * 12 + 8)[]) * 20
        var x0 = (ox + _i16(a0) / 64) * 0.5 - 0.5
        var x1 = (ox + _i16(a1) / 64) * 0.5 - 0.5
        var x2 = (ox + _i16(a2) / 64) * 0.5 - 0.5
        var y0 = _i16(a0 + 2) + 32000
        var y1 = _i16(a1 + 2) + 32000
        var y2 = _i16(a2 + 2) + 32000
        var z0 = (oz + _i16(a0 + 4) / 64) * 0.5 - 0.5
        var z1 = (oz + _i16(a1 + 4) / 64) * 0.5 - 0.5
        var z2 = (oz + _i16(a2 + 4) / 64) * 0.5 - 0.5
        var e = (x1 - x0) * (z2 - z0) - (x2 - x0) * (z1 - z0)
        if abs(e) < 0.02:
            continue
        var i0 = max(0, Int(min(x0, min(x1, x2))))
        var i1 = min(w - 1, Int(max(x0, max(x1, x2))) + 1)
        var j0 = max(0, Int(min(z0, min(z1, z2))))
        var j1 = min(h - 1, Int(max(z0, max(z1, z2))) + 1)
        for j in range(j0, j1 + 1):
            for i in range(i0, i1 + 1):
                var fx = Float32(i) - x0
                var fz = Float32(j) - z0
                var b = (fx * (z2 - z0) - (x2 - x0) * fz) / e
                var c = ((x1 - x0) * fz - fx * (z1 - z0)) / e
                if b < -0.02 or c < -0.02 or b + c > 1.02:
                    continue
                var q = Pointer[UInt16, MutAnyOrigin](unsafe_from_address=roofs + (j * w + i) * 2)
                var top = max(Float32(0), min(Float32(65535), y0 + b * (y1 - y0) + c * (y2 - y0)))
                if top > Float32(Int(q[])):
                    q[] = UInt16(Int(top))


@always_inline
def _slide(s: Pointer[Ride, MutAnyOrigin], dt: Float32, r: Float32, step: Float32):
    """Move by the present speed; along walls instead of through them."""
    var y = s[].y
    var nx = s[].x + s[].vx * dt
    var nz = s[].z + s[].vz * dt
    var ax = r if s[].vx >= 0 else -r
    var az = r if s[].vz >= 0 else -r
    if _wall(s, s[].x, s[].z, y, step):  # never stay stuck inside
        s[].x = nx
        s[].z = nz
        return
    if not _wall(s, nx + ax, s[].z, y, step):
        s[].x = nx
    else:
        s[].vx = 0
    if not _wall(s, s[].x, nz + az, y, step):
        s[].z = nz
    else:
        s[].vz = 0


@export("walk_step")
def walk_step(p: Int, dt: Float32, go: Float32, side: Float32, fast: Float32, hop: Int32, yaw: Float32) abi("C"):
    """On foot: anywhere, over grass, up slopes, along roofs."""
    var s = _r(p)
    s[].yaw = yaw
    var road = _map(s, 0, s[].x, s[].z)
    var walk = _map(s, 1, s[].x, s[].z)
    var path = _map(s, 2, s[].x, s[].z)
    var wet = _map(s, 3, s[].x, s[].z)
    s[].ground = Int32(0 if road > -0.2 else (1 if walk > -0.2 else (2 if path > -0.3 else (4 if wet > 0.6 else 3))))
    var n = max(Float32(1), sqrt(go * go + side * side))
    var top = 1.7 + 3.9 * fast
    if s[].ground == 4 and s[].y < _height(s, s[].x, s[].z) + 0.4:
        top *= 0.5
    var tx = (sin(yaw) * go + cos(yaw) * side) / n * top
    var tz = (-cos(yaw) * go + sin(yaw) * side) / n * top
    var k = min(Float32(1), dt * (Float32(9) if s[].up <= 0 else Float32(2)))
    s[].vx += (tx - s[].vx) * k
    s[].vz += (tz - s[].vz) * k
    var x0 = s[].x
    var z0 = s[].z
    _slide(s, dt, 0.38, 0.6)
    var far = sqrt((s[].x - x0) * (s[].x - x0) + (s[].z - z0) * (s[].z - z0))
    s[].v = far / max(dt, Float32(0.0001))
    s[].far += far
    s[].crank += far * 2.1
    var fl = _floor(s, s[].x, s[].z, s[].y)
    var roof = _roof(s, s[].x, s[].z)
    if roof <= s[].y + 0.7:
        fl = max(fl, roof)
    if hop != 0 and s[].up <= 0:
        s[].rise = 4.2
        s[].up = 0.01
    if s[].up > 0:
        s[].rise -= 9.8 * dt
        s[].y += s[].rise * dt
        s[].up = s[].y - fl
        if s[].up <= 0:
            s[].y = fl
            s[].up = 0
            s[].rise = 0
    elif s[].y - fl > 0.7:  # off an edge
        s[].up = s[].y - fl
        s[].rise = 0
    else:
        s[].y += (fl - s[].y) * min(Float32(1), dt * 14)
    s[].shake = 0
    s[].bar = 0
    s[].lean = 0
    s[].pitch = 0


@export("air_step")
def air_step(p: Int, dt: Float32, go: Float32, side: Float32, lift: Float32, fast: Float32, yaw: Float32, pitch: Float32) abi("C"):
    """Flying: forward is where you look, quicker the higher you are, over and between the buildings."""
    var s = _r(p)
    s[].yaw = yaw
    var fl = max(_floor(s, s[].x, s[].z, s[].y), _roof(s, s[].x, s[].z))
    var h = max(Float32(0), s[].y - fl)
    var sp = min(Float32(75), 9 + h * 0.32) * (1 + 1.5 * fast)
    var c = cos(pitch)
    var tx = (sin(yaw) * go * c + cos(yaw) * side) * sp
    var tz = (-cos(yaw) * go * c + sin(yaw) * side) * sp
    var ty = (sin(pitch) * go + lift * 0.7) * sp
    var k = min(Float32(1), dt * 2.6)
    s[].vx += (tx - s[].vx) * k
    s[].vy += (ty - s[].vy) * k
    s[].vz += (tz - s[].vz) * k
    var x0 = s[].x
    var z0 = s[].z
    _slide(s, dt, 1.0, 1.0)
    s[].v = sqrt(s[].vx * s[].vx + s[].vz * s[].vz + s[].vy * s[].vy)
    s[].far += abs(s[].x - x0) + abs(s[].z - z0)
    s[].y += s[].vy * dt
    fl = max(_floor(s, s[].x, s[].z, s[].y), _roof(s, s[].x, s[].z)) + 1.3
    if s[].y < fl:
        s[].y += (fl - s[].y) * min(Float32(1), dt * 9)
        s[].vy = max(s[].vy, Float32(0))
    s[].y = min(s[].y, Float32(1900))
    s[].up = s[].y - fl + 1.3
    var lean = max(Float32(-0.16), min(Float32(0.16), -side * 0.13))
    s[].lean += (lean - s[].lean) * min(Float32(1), dt * 3)
    s[].bar = 0
    s[].shake = 0
    s[].pitch = 0
    s[].ground = 3


@export("ride_move")
def ride_move(p: Int, x: Float32, z: Float32) abi("C"):
    """Pushed aside, everything else unchanged."""
    var s = _r(p)
    s[].x = x
    s[].z = z


@export("ride_set_down")
def ride_set_down(p: Int, x: Float32, y: Float32, z: Float32, yaw: Float32, roof: Int32) abi("C"):
    """Stand at this place: on the roof if there is one, or at the given height when it is not 0."""
    ride_place(p, x, z, yaw)
    var s = _r(p)
    s[].vx = 0
    s[].vy = 0
    s[].vz = 0
    if roof != 0:
        s[].y = max(s[].y, _roof(s, x, z))
    if y > s[].y:
        s[].y = y


@export("ride_step")
def ride_step(p: Int, dt: Float32, pedal: Float32, brake: Float32, steer: Float32, hop: Int32) abi("C"):
    """One moment of riding. Heading 0 is north, growing clockwise."""
    var s = _r(p)
    var dx = sin(s[].yaw)
    var dz = -cos(s[].yaw)
    var road = _map(s, 0, s[].x, s[].z)
    var walk = _map(s, 1, s[].x, s[].z)
    var path = _map(s, 2, s[].x, s[].z)
    var wet = _map(s, 3, s[].x, s[].z)
    var here = _floor(s, s[].x, s[].z, s[].y)
    var deck = here > _height(s, s[].x, s[].z) + 0.4
    var g = 3
    var drag: Float32 = 0.36
    var rough: Float32 = 0.75
    if road > -0.2 or deck:
        g = 0
        drag = 0.10
        rough = 0.06
    elif walk > -0.2:
        g = 1
        drag = 0.12
        rough = 0.10
    elif path > -0.3:
        g = 2
        drag = 0.24
        rough = 0.34
    elif wet > 0.6:
        g = 4
        drag = 1.3
    s[].ground = Int32(g)
    var front = _floor(s, s[].x + dx * 0.9, s[].z + dz * 0.9, s[].y)
    var back = _floor(s, s[].x - dx * 0.9, s[].z - dz * 0.9, s[].y)
    var slope = max(Float32(-0.6), min(Float32(0.6), (front - back) / 1.8))
    var v = s[].v
    var push = pedal * 3.2 * max(Float32(0), 1 - v / 13)
    var roll: Float32 = 1 if v > 0.05 else 0
    var pull: Float32 = 0.30 if slope > 0 else 0.8  # uphill is a little kinder than it should be
    var a = push - roll * (drag + 0.0062 * v * v) - 9.8 * slope * pull - brake * 5.2 * roll
    v += a * dt
    if v < 0:
        if brake > 0 or slope < 0.12:
            v = 0
        else:
            v = max(v, Float32(-1.2))
    if brake > 0 and pedal == 0 and v < 0.25:
        v = max(min(s[].v, Float32(0)) - brake * 1.6 * dt, Float32(-1.5))  # standing still: walk it backwards
    s[].v = v
    var want = steer * 0.62 / (1 + abs(v) * 0.21)
    s[].bar += (want - s[].bar) * min(Float32(1), dt * 7)
    var turn = v * s[].bar / 1.05 * 0.95
    s[].yaw += (turn + steer * 1.5 * max(Float32(0), 1 - abs(v) / 1.6)) * dt  # turn round on the spot
    var tilt = max(Float32(-0.42), min(Float32(0.42), -v * turn / 9.8))
    s[].lean += (tilt - s[].lean) * min(Float32(1), dt * 5)
    var nx = s[].x + sin(s[].yaw) * v * dt
    var nz = s[].z - cos(s[].yaw) * v * dt
    s[].bump = 0
    var ahead: Float32 = 0.75 if v >= 0 else -0.75
    if _solid(s, nx + dx * ahead, nz + dz * ahead) and not _solid(s, s[].x, s[].z):  # slide along walls
        s[].bump = 1
        if not _solid(s, nx + dx * ahead, s[].z + dz * ahead):
            nz = s[].z
        elif not _solid(s, s[].x + dx * ahead, nz + dz * ahead):
            nx = s[].x
        else:
            nx = s[].x
            nz = s[].z
        s[].v = v * (1 - min(Float32(1), dt * 9))
    var step = sqrt((nx - s[].x) * (nx - s[].x) + (nz - s[].z) * (nz - s[].z))
    s[].far += step
    s[].x = nx
    s[].z = nz
    var fl = _floor(s, nx, nz, s[].y)
    if hop != 0 and s[].up <= 0.001:
        s[].rise = 3.1
        s[].up = 0.01
    var base = s[].y - s[].up
    if s[].up > 0:
        s[].rise -= 9.8 * dt
        var yy = s[].y + s[].rise * dt
        if yy <= fl:
            s[].shake = min(Float32(1), s[].shake + 0.5)
            s[].up = 0
            s[].rise = 0
            s[].y = fl
        else:
            s[].y = yy
            s[].up = yy - fl
    else:
        var drop = base - fl
        if drop > 0.35 and v > 3:  # off a kerb or a crest
            s[].up = drop
            s[].rise = 0
        else:
            s[].y = fl + (base - fl) * max(Float32(0), 1 - dt * 22)
    s[].pitch += (slope - s[].pitch) * min(Float32(1), dt * 7)
    s[].crank += pedal * (1.1 + v * 0.42) * dt * 3.6
    s[].shake += (rough * min(Float32(1), v / 6) - s[].shake) * min(Float32(1), dt * 5)


@export("ride_slow")
def ride_slow(p: Int, f: Float32) abi("C"):
    """Keep only this share of the speed."""
    _r(p)[].v *= f


@export("ride_turn")
def ride_turn(p: Int, a: Float32) abi("C"):
    """Turn on the spot by this angle."""
    _r(p)[].yaw += a


@always_inline
def _car_hits(s: Pointer[Ride, MutAnyOrigin], x: Float32, z: Float32, dx: Float32, dz: Float32) -> Bool:
    """Do any of the eight points round the body lie in a building?"""
    for i in range(-1, 2):
        for j in range(-1, 2):
            if i == 0 and j == 0:
                continue
            var a = Float32(i) * 2.3
            var b = Float32(j) * 0.95
            if _solid(s, x + dx * a - dz * b, z + dz * a + dx * b):
                return True
    return False


@export("car_step")
def car_step(p: Int, dt: Float32, gas: Float32, brake: Float32, steer: Float32, hand: Float32, grip: Float32) abi("C"):
    """One moment of driving. x, z is the middle of the car; brake from standing still goes backwards."""
    var s = _r(p)
    var dx = sin(s[].yaw)
    var dz = -cos(s[].yaw)
    var road = _map(s, 0, s[].x, s[].z)
    var walk = _map(s, 1, s[].x, s[].z)
    var path = _map(s, 2, s[].x, s[].z)
    var wet = _map(s, 3, s[].x, s[].z)
    var here = _floor(s, s[].x, s[].z, s[].y)
    var deck = here > _height(s, s[].x, s[].z) + 0.4
    var g = 3
    var drag: Float32 = 0.9
    var rough: Float32 = 0.8
    var hold: Float32 = 4.6 * grip
    if road > -0.2 or deck:
        g = 0
        drag = 0.16
        rough = 0.05
        hold = 7.6 * grip
    elif walk > -0.2:
        g = 1
        drag = 0.2
        rough = 0.12
        hold = 7.0 * grip
    elif path > -0.3:
        g = 2
        drag = 0.5
        rough = 0.4
        hold = 5.2 * grip
    elif wet > 0.6:
        g = 4
        drag = 4.5
    s[].ground = Int32(g)
    var fa = _floor(s, s[].x + dx * 1.42 - dz * 0.78, s[].z + dz * 1.42 + dx * 0.78, s[].y)
    var fb = _floor(s, s[].x + dx * 1.42 + dz * 0.78, s[].z + dz * 1.42 - dx * 0.78, s[].y)
    var ra = _floor(s, s[].x - dx * 1.42 - dz * 0.78, s[].z - dz * 1.42 + dx * 0.78, s[].y)
    var rb = _floor(s, s[].x - dx * 1.42 + dz * 0.78, s[].z - dz * 1.42 - dx * 0.78, s[].y)
    var slope = max(Float32(-0.6), min(Float32(0.6), (fa + fb - ra - rb) / 5.68))
    var tilt = max(Float32(-0.4), min(Float32(0.4), (fa + ra - fb - rb) / 3.12))
    var v = s[].v
    var sp = abs(v)
    var on = Float32(1) if s[].up <= 0 else Float32(0)
    var moving = sp > 0.02
    var a = -9.8 * slope * on
    if gas > 0 and v > -0.3:
        a += gas * min(hold, 4.8 * max(Float32(0), 1 - v / 33)) * on
    if brake > 0 and v < 0.3:
        a -= brake * min(hold, 3.4 * max(Float32(0), 1 + v / 6.5)) * on
    var stop = 0.0025 * v * v * 0.35 + drag * on
    if (brake > 0 and v >= 0.3) or (gas > 0 and v <= -0.3):
        stop += min(hold, Float32(8.2)) * max(brake, gas) * on
    if gas == 0 and brake == 0:
        stop += 1.7 * on
        if sp < 0.4:
            stop += 9.8 * abs(slope) * on + 1  # it stays where it is on a hill
    stop += hand * hold * on
    v += a * dt
    var loss = stop * dt
    if not moving and gas == 0 and brake == 0:
        v = 0
    elif abs(v) <= loss and gas == 0 and brake == 0:
        v = 0
    elif v > 0:
        v = max(Float32(0), v - loss)
    else:
        v = min(Float32(0), v + loss)
    s[].v = v
    # full lock when slow; faster, only as much as gives a brisk, safe bend
    var lock = min(Float32(0.60), 4.9 * grip * 2.84 / max(v * v, Float32(1)))
    var want = steer * lock
    s[].bar += (want - s[].bar) * min(Float32(1), dt * (Float32(9) if abs(want) < abs(s[].bar) else Float32(6)))
    var tb = sin(s[].bar) / max(cos(s[].bar), Float32(0.2))
    var turn = v * tb / 2.84
    var most = hold / max(sp, Float32(1))
    turn = max(-most, min(most, turn)) * on
    if hand > 0 and sp > 3:
        turn *= 1.45
    s[].yaw += turn * dt
    # the car wants to go on the way it went; the tyres pull it straight, less so on snow or with the handbrake on
    var slip = s[].vx - v * sin(turn * dt)
    slip *= max(Float32(0), 1 - dt * 13 * grip * grip * (Float32(0.22) if hand > 0 else Float32(1)))
    slip = max(Float32(-4.5), min(Float32(4.5), slip)) if sp > 0.6 else Float32(0)
    s[].vx = slip
    var side = 0.5 * tb  # the middle of the car points a little into the bend
    dx = sin(s[].yaw)
    dz = -cos(s[].yaw)
    var l = sqrt(1 + side * side)
    var mx = ((dx - dz * side) / l * v - dz * slip) * dt
    var mz = ((dz + dx * side) / l * v + dx * slip) * dt
    s[].bump = 0
    var nx = s[].x + mx
    var nz = s[].z + mz
    if _car_hits(s, nx, nz, dx, dz) and not _solid(s, s[].x, s[].z):
        s[].bump = 1
        if not _car_hits(s, nx, s[].z, dx, dz):
            nz = s[].z
            s[].v = v * max(Float32(0), 1 - dt * 5)
        elif not _car_hits(s, s[].x, nz, dx, dz):
            nx = s[].x
            s[].v = v * max(Float32(0), 1 - dt * 5)
        else:
            nx = s[].x
            nz = s[].z
            s[].v = -v * 0.15 if sp > 1.5 else Float32(0)
            s[].yaw -= turn * dt
    var step = sqrt((nx - s[].x) * (nx - s[].x) + (nz - s[].z) * (nz - s[].z))
    s[].far += step
    s[].crank += (step if v >= 0 else -step) / 0.415
    s[].x = nx
    s[].z = nz
    var fl = (fa + fb + ra + rb) * 0.25
    if s[].up > 0:
        s[].rise -= 9.8 * dt
        var yy = s[].y + s[].rise * dt
        if yy <= fl:
            s[].shake = 1
            s[].up = 0
            s[].rise = 0
            s[].y = fl
        else:
            s[].y = yy
            s[].up = yy - fl
    elif s[].y - fl > 0.5 and sp > 6:
        s[].up = s[].y - fl
        s[].rise = 0
    else:
        s[].y += (fl - s[].y) * min(Float32(1), dt * 16)
    s[].pitch += (slope - s[].pitch) * min(Float32(1), dt * 9)
    s[].lean += (tilt + v * turn * 0.011 - s[].lean) * min(Float32(1), dt * 6)
    s[].shake += (rough * min(Float32(1), sp / 9) - s[].shake) * min(Float32(1), dt * 5)


@export("ride_get")
def ride_get(p: Int, k: Int32) abi("C") -> Float32:
    var s = _r(p)
    if k == 0: return s[].x
    if k == 1: return s[].y
    if k == 2: return s[].z
    if k == 3: return s[].yaw
    if k == 4: return s[].v
    if k == 5: return s[].bar
    if k == 6: return s[].lean
    if k == 7: return s[].pitch
    if k == 8: return s[].crank
    if k == 9: return s[].shake
    if k == 10: return s[].up
    if k == 11: return Float32(Int(s[].ground))
    if k == 12: return Float32(Int(s[].bump))
    if k == 14: return s[].vx
    return s[].far


@export("undo_rows")
def undo_rows(src: Int, dst: Int, wide: Int32, deep: Int32) abi("C"):
    """Row-wise differences back to values."""
    for j in range(Int(deep)):
        var a = 0
        for i in range(Int(wide)):
            var q = j * Int(wide) + i
            a = (a + _u8(src, q)) & 255
            Pointer[UInt8, MutAnyOrigin](unsafe_from_address=dst + q)[] = UInt8(a)


@export("undo_heights")
def undo_heights(low: Int, high: Int, dst: Int, wide: Int32, deep: Int32) abi("C"):
    """Two byte planes of left differences (first column: from above) back to 16-bit heights."""
    var w = Int(wide)
    var first = 0
    for j in range(Int(deep)):
        var a = 0
        for i in range(w):
            var q = j * w + i
            var d = _u8(low, q) | (_u8(high, q) << 8)
            if i == 0:
                first = (first + d) & 65535
                a = first
            else:
                a = (a + d) & 65535
            Pointer[UInt16, MutAnyOrigin](unsafe_from_address=dst + q * 2)[] = UInt16(a)


@export("undo_columns")
def undo_columns(src: Int, dst: Int, count: Int32, size: Int32) abi("C"):
    """Byte planes of differences back to records of the given size."""
    var n = Int(count)
    var k = Int(size)
    for c in range(k):
        var a = 0
        for i in range(n):
            a = (a + _u8(src, c * n + i)) & 255
            Pointer[UInt8, MutAnyOrigin](unsafe_from_address=dst + i * k + c)[] = UInt8(a)


@export("undo_index")
def undo_index(src: Int, dst: Int, count: Int32) abi("C"):
    """Four byte planes of zigzag differences back to indices."""
    var n = Int(count)
    var a = 0
    for i in range(n):
        var z = _u8(src, i) | (_u8(src, n + i) << 8) | (_u8(src, 2 * n + i) << 16) | (_u8(src, 3 * n + i) << 24)
        a += (z >> 1) if (z & 1) == 0 else -((z + 1) >> 1)
        Pointer[UInt32, MutAnyOrigin](unsafe_from_address=dst + i * 4)[] = UInt32(a)
