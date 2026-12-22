"""Pure-Mojo 1.2 deterministic procedural noise (`flint.procedural.noise`).

Uses pure IEEE-754 single-precision arithmetic (`+`, `-`, `*`, `/`, `floor`, `sqrt`)
and integer bit-mixing hashes (zero `libm` `sinf`/`cosf` calls) for bit-identical
cross-platform determinism under `--fp-mode contract=off`.
"""
from std.math import abs, floor, isfinite, max, min, sqrt
from std.memory import bitcast


@always_inline
def _hash_u32(x: UInt32) -> UInt32:
    var h = x
    h ^= h >> 16
    h *= 0x85EBCA6B
    h ^= h >> 13
    h *= 0xC2B2AE35
    h ^= h >> 16
    return h


@always_inline
def _hash2(ix: Int, iy: Int, seed: Int) -> UInt32:
    var h = UInt32(seed) * 0x9E3779B1 + UInt32(0x27D4EB2D)
    h = _hash_u32(h ^ UInt32(ix) * 0x85EBCA6B)
    h = _hash_u32(h ^ UInt32(iy) * 0xC2B2AE35)
    return h


@always_inline
def _hash3(ix: Int, iy: Int, iz: Int, seed: Int) -> UInt32:
    var h = UInt32(seed) * 0x9E3779B1 + UInt32(0x27D4EB2D)
    h = _hash_u32(h ^ UInt32(ix) * 0x85EBCA6B)
    h = _hash_u32(h ^ UInt32(iy) * 0xC2B2AE35)
    h = _hash_u32(h ^ UInt32(iz) * 0x165667B1)
    return h


@always_inline
def _u32_to_unit01(h: UInt32) -> Float32:
    return Float32(h >> 8) * Float32(5.9604644775390625e-08)


@always_inline
def _safe_floor_i64(v: Float64) -> Int:
    if not isfinite(v):
        return 0
    var f = floor(v)
    if not isfinite(f):
        return 0
    return Int(max(-4.0e18, min(4.0e18, f)))


@always_inline
def _wrap_noise_coord(v: Float32) -> Float32:
    if abs(v) <= Float32(1.0e6):
        return v
    if abs(v) <= Float32(1.0e14):
        var d = Float64(v)
        var period = 65521.0
        var w = d - floor(d / period) * period
        return Float32(w)
    # Beyond 1e14, Float32 ULP >= 8e6 so modulo collapses; fold IEEE-754 bits deterministically.
    var bits = bitcast[DType.uint32](v)
    var h = _hash_u32(bits ^ UInt32(0x9E3779B9))
    var cell = Float32(h & UInt32(0x1FFF))
    var frac = Float32((h >> UInt32(13)) & UInt32(0x7FFFF)) * Float32(1.9073486328125e-06)
    return cell + frac


@always_inline
def _grad2_dot(h: UInt32, x: Float32, y: Float32) -> Float32:
    # 8 equal-length unit gradients evenly spaced around the circle (cos/sin of k*pi/4 + pi/8).
    comptime C0: Float32 = 0.9238795325
    comptime S0: Float32 = 0.3826834324
    var idx = Int(h & 7)
    if idx == 0:
        return C0 * x + S0 * y
    elif idx == 1:
        return -C0 * x + S0 * y
    elif idx == 2:
        return C0 * x - S0 * y
    elif idx == 3:
        return -C0 * x - S0 * y
    elif idx == 4:
        return S0 * x + C0 * y
    elif idx == 5:
        return -S0 * x + C0 * y
    elif idx == 6:
        return S0 * x - C0 * y
    else:
        return -S0 * x - C0 * y


@always_inline
def _grad3_dot(h: UInt32, x: Float32, y: Float32, z: Float32) -> Float32:
    # 12 equal-length gradients along cube edge midpoints (all length sqrt(2)).
    var idx = Int(h % 12)
    if idx == 0:
        return x + y
    elif idx == 1:
        return -x + y
    elif idx == 2:
        return x - y
    elif idx == 3:
        return -x - y
    elif idx == 4:
        return x + z
    elif idx == 5:
        return -x + z
    elif idx == 6:
        return x - z
    elif idx == 7:
        return -x - z
    elif idx == 8:
        return y + z
    elif idx == 9:
        return -y + z
    elif idx == 10:
        return y - z
    else:
        return -y - z


def simplex2d(x: Float32, y: Float32, seed: Int = 0) -> Float32:
    """Deterministic 2D simplex noise in `[-1.0, 1.0]`."""
    if not (isfinite(x) and isfinite(y)):
        return Float32(0.0)
    var wx = _wrap_noise_coord(x)
    var wy = _wrap_noise_coord(y)
    comptime F2: Float32 = 0.3660254037844386
    comptime G2: Float32 = 0.21132486540518713

    var s = (wx + wy) * F2
    var fi = floor(wx + s)
    var fj = floor(wy + s)
    var i = _safe_floor_i64(Float64(fi))
    var j = _safe_floor_i64(Float64(fj))

    var t = (fi + fj) * G2
    var x0 = wx - (fi - t)
    var y0 = wy - (fj - t)

    var i1 = 1 if x0 > y0 else 0
    var j1 = 0 if x0 > y0 else 1

    var x1 = x0 - Float32(i1) + G2
    var y1 = y0 - Float32(j1) + G2
    var x2 = x0 - Float32(1.0) + Float32(2.0) * G2
    var y2 = y0 - Float32(1.0) + Float32(2.0) * G2

    var n0 = Float32(0.0)
    var t0 = Float32(0.5) - x0 * x0 - y0 * y0
    if t0 > Float32(0.0):
        t0 *= t0
        n0 = t0 * t0 * _grad2_dot(_hash2(i, j, seed), x0, y0)

    var n1 = Float32(0.0)
    var t1 = Float32(0.5) - x1 * x1 - y1 * y1
    if t1 > Float32(0.0):
        t1 *= t1
        n1 = t1 * t1 * _grad2_dot(_hash2(i + i1, j + j1, seed), x1, y1)

    var n2 = Float32(0.0)
    var t2 = Float32(0.5) - x2 * x2 - y2 * y2
    if t2 > Float32(0.0):
        t2 *= t2
        n2 = t2 * t2 * _grad2_dot(_hash2(i + 1, j + 1, seed), x2, y2)

    return max(Float32(-1.0), min(Float32(1.0), Float32(99.0) * (n0 + n1 + n2)))


def simplex3d(x: Float32, y: Float32, z: Float32, seed: Int = 0) -> Float32:
    """Deterministic 3D simplex noise in `[-1.0, 1.0]`."""
    if not (isfinite(x) and isfinite(y) and isfinite(z)):
        return Float32(0.0)
    var wx = _wrap_noise_coord(x)
    var wy = _wrap_noise_coord(y)
    var wz = _wrap_noise_coord(z)
    comptime F3: Float32 = 0.3333333333333333
    comptime G3: Float32 = 0.16666666666666666

    var s = (wx + wy + wz) * F3
    var fi = floor(wx + s)
    var fj = floor(wy + s)
    var fk = floor(wz + s)
    var i = _safe_floor_i64(Float64(fi))
    var j = _safe_floor_i64(Float64(fj))
    var k = _safe_floor_i64(Float64(fk))

    var t = (fi + fj + fk) * G3
    var x0 = wx - (fi - t)
    var y0 = wy - (fj - t)
    var z0 = wz - (fk - t)

    var i1: Int
    var j1: Int
    var k1: Int
    var i2: Int
    var j2: Int
    var k2: Int
    if x0 >= y0:
        if y0 >= z0:
            i1 = 1; j1 = 0; k1 = 0; i2 = 1; j2 = 1; k2 = 0
        elif x0 >= z0:
            i1 = 1; j1 = 0; k1 = 0; i2 = 1; j2 = 0; k2 = 1
        else:
            i1 = 0; j1 = 0; k1 = 1; i2 = 1; j2 = 0; k2 = 1
    else:
        if y0 < z0:
            i1 = 0; j1 = 0; k1 = 1; i2 = 0; j2 = 1; k2 = 1
        elif x0 < z0:
            i1 = 0; j1 = 1; k1 = 0; i2 = 0; j2 = 1; k2 = 1
        else:
            i1 = 0; j1 = 1; k1 = 0; i2 = 1; j2 = 1; k2 = 0

    var x1 = x0 - Float32(i1) + G3
    var y1 = y0 - Float32(j1) + G3
    var z1 = z0 - Float32(k1) + G3
    var x2 = x0 - Float32(i2) + Float32(2.0) * G3
    var y2 = y0 - Float32(j2) + Float32(2.0) * G3
    var z2 = z0 - Float32(k2) + Float32(2.0) * G3
    var x3 = x0 - Float32(1.0) + Float32(3.0) * G3
    var y3 = y0 - Float32(1.0) + Float32(3.0) * G3
    var z3 = z0 - Float32(1.0) + Float32(3.0) * G3

    var n0 = Float32(0.0)
    var t0 = Float32(0.6) - x0 * x0 - y0 * y0 - z0 * z0
    if t0 > Float32(0.0):
        t0 *= t0
        n0 = t0 * t0 * _grad3_dot(_hash3(i, j, k, seed), x0, y0, z0)

    var n1 = Float32(0.0)
    var t1 = Float32(0.6) - x1 * x1 - y1 * y1 - z1 * z1
    if t1 > Float32(0.0):
        t1 *= t1
        n1 = t1 * t1 * _grad3_dot(_hash3(i + i1, j + j1, k + k1, seed), x1, y1, z1)

    var n2 = Float32(0.0)
    var t2 = Float32(0.6) - x2 * x2 - y2 * y2 - z2 * z2
    if t2 > Float32(0.0):
        t2 *= t2
        n2 = t2 * t2 * _grad3_dot(_hash3(i + i2, j + j2, k + k2, seed), x2, y2, z2)

    var n3 = Float32(0.0)
    var t3 = Float32(0.6) - x3 * x3 - y3 * y3 - z3 * z3
    if t3 > Float32(0.0):
        t3 *= t3
        n3 = t3 * t3 * _grad3_dot(_hash3(i + 1, j + 1, k + 1, seed), x3, y3, z3)

    return max(Float32(-1.0), min(Float32(1.0), Float32(32.0) * (n0 + n1 + n2 + n3)))


def fbm2d(
    x: Float32,
    y: Float32,
    octaves: Int = 4,
    lacunarity: Float32 = 2.0,
    gain: Float32 = 0.5,
    seed: Int = 0,
) -> Float32:
    """2D Fractal Brownian Motion normalized to `[-1.0, 1.0]`."""
    if not (isfinite(x) and isfinite(y)):
        return Float32(0.0)
    var oct = max(1, min(16, octaves))
    var lac = lacunarity if (isfinite(lacunarity) and lacunarity > Float32(0.0)) else Float32(2.0)
    var g = max(Float32(0.0), min(Float32(1.0), gain)) if isfinite(gain) else Float32(0.5)
    var freq = Float32(1.0)
    var amp = Float32(1.0)
    var sum_v = Float32(0.0)
    var sum_a = Float32(0.0)
    for o in range(oct):
        if not isfinite(freq):
            break
        sum_v += amp * simplex2d(x * freq, y * freq, seed + o * 1013)
        sum_a += amp
        freq *= lac
        amp *= g
    if sum_a <= Float32(1e-7):
        return Float32(0.0)
    return max(Float32(-1.0), min(Float32(1.0), sum_v / sum_a))


def fbm3d(
    x: Float32,
    y: Float32,
    z: Float32,
    octaves: Int = 4,
    lacunarity: Float32 = 2.0,
    gain: Float32 = 0.5,
    seed: Int = 0,
) -> Float32:
    """3D Fractal Brownian Motion normalized to `[-1.0, 1.0]`."""
    if not (isfinite(x) and isfinite(y) and isfinite(z)):
        return Float32(0.0)
    var oct = max(1, min(16, octaves))
    var lac = lacunarity if (isfinite(lacunarity) and lacunarity > Float32(0.0)) else Float32(2.0)
    var g = max(Float32(0.0), min(Float32(1.0), gain)) if isfinite(gain) else Float32(0.5)
    var freq = Float32(1.0)
    var amp = Float32(1.0)
    var sum_v = Float32(0.0)
    var sum_a = Float32(0.0)
    for o in range(oct):
        if not isfinite(freq):
            break
        sum_v += amp * simplex3d(x * freq, y * freq, z * freq, seed + o * 1013)
        sum_a += amp
        freq *= lac
        amp *= g
    if sum_a <= Float32(1e-7):
        return Float32(0.0)
    return max(Float32(-1.0), min(Float32(1.0), sum_v / sum_a))


def fbm(
    x: Float32,
    y: Float32,
    octaves: Int = 4,
    lacunarity: Float32 = 2.0,
    gain: Float32 = 0.5,
    seed: Int = 0,
) -> Float32:
    """2D FBM overload in `[-1.0, 1.0]`."""
    return fbm2d(x, y, octaves=octaves, lacunarity=lacunarity, gain=gain, seed=seed)


def fbm(
    x: Float32,
    y: Float32,
    z: Float32,
    octaves: Int = 4,
    lacunarity: Float32 = 2.0,
    gain: Float32 = 0.5,
    seed: Int = 0,
) -> Float32:
    """3D FBM overload in `[-1.0, 1.0]`."""
    return fbm3d(x, y, z, octaves=octaves, lacunarity=lacunarity, gain=gain, seed=seed)


def ridged2d(
    x: Float32,
    y: Float32,
    octaves: Int = 4,
    lacunarity: Float32 = 2.0,
    gain: Float32 = 0.5,
    seed: Int = 0,
) -> Float32:
    """2D Ridged multifractal noise normalized to `[0.0, 1.0]`."""
    if not (isfinite(x) and isfinite(y)):
        return Float32(0.0)
    var oct = max(1, min(16, octaves))
    var lac = lacunarity if (isfinite(lacunarity) and lacunarity > Float32(0.0)) else Float32(2.0)
    var g = max(Float32(0.0), min(Float32(1.0), gain)) if isfinite(gain) else Float32(0.5)
    var freq = Float32(1.0)
    var amp = Float32(1.0)
    var weight = Float32(1.0)
    var sum_v = Float32(0.0)
    var sum_a = Float32(0.0)
    for o in range(oct):
        if not isfinite(freq):
            break
        var n = Float32(1.0) - abs(simplex2d(x * freq, y * freq, seed + o * 1597))
        var sig = n * n * weight
        weight = max(Float32(0.2), min(Float32(1.0), sig * Float32(1.8)))
        sum_v += sig * amp
        sum_a += amp
        freq *= lac
        amp *= g
    if sum_a <= Float32(1e-7):
        return Float32(0.0)
    return max(Float32(0.0), min(Float32(1.0), sum_v / sum_a))


def ridged3d(
    x: Float32,
    y: Float32,
    z: Float32,
    octaves: Int = 4,
    lacunarity: Float32 = 2.0,
    gain: Float32 = 0.5,
    seed: Int = 0,
) -> Float32:
    """3D Ridged multifractal noise normalized to `[0.0, 1.0]`."""
    if not (isfinite(x) and isfinite(y) and isfinite(z)):
        return Float32(0.0)
    var oct = max(1, min(16, octaves))
    var lac = lacunarity if (isfinite(lacunarity) and lacunarity > Float32(0.0)) else Float32(2.0)
    var g = max(Float32(0.0), min(Float32(1.0), gain)) if isfinite(gain) else Float32(0.5)
    var freq = Float32(1.0)
    var amp = Float32(1.0)
    var weight = Float32(1.0)
    var sum_v = Float32(0.0)
    var sum_a = Float32(0.0)
    for o in range(oct):
        if not isfinite(freq):
            break
        var n = Float32(1.0) - abs(simplex3d(x * freq, y * freq, z * freq, seed + o * 1597))
        var sig = n * n * weight
        weight = max(Float32(0.2), min(Float32(1.0), sig * Float32(1.8)))
        sum_v += sig * amp
        sum_a += amp
        freq *= lac
        amp *= g
    if sum_a <= Float32(1e-7):
        return Float32(0.0)
    return max(Float32(0.0), min(Float32(1.0), sum_v / sum_a))


def ridged(
    x: Float32,
    y: Float32,
    octaves: Int = 4,
    lacunarity: Float32 = 2.0,
    gain: Float32 = 0.5,
    seed: Int = 0,
) -> Float32:
    """2D ridged noise overload in `[0.0, 1.0]`."""
    return ridged2d(x, y, octaves=octaves, lacunarity=lacunarity, gain=gain, seed=seed)


def ridged(
    x: Float32,
    y: Float32,
    z: Float32,
    octaves: Int = 4,
    lacunarity: Float32 = 2.0,
    gain: Float32 = 0.5,
    seed: Int = 0,
) -> Float32:
    """3D ridged noise overload in `[0.0, 1.0]`."""
    return ridged3d(x, y, z, octaves=octaves, lacunarity=lacunarity, gain=gain, seed=seed)


def _cellular_2d(x: Float32, y: Float32, seed: Int, jitter: Float32) -> Tuple[Float32, Float32]:
    var j = max(Float32(0.0), min(Float32(1.0), jitter)) if isfinite(jitter) else Float32(1.0)
    var wx = _wrap_noise_coord(x)
    var wy = _wrap_noise_coord(y)
    var ix = _safe_floor_i64(Float64(wx))
    var iy = _safe_floor_i64(Float64(wy))
    var best_d2 = Float32(1e9)
    var best_hash = Float32(0.0)
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            var cx = ix + dx
            var cy = iy + dy
            var h0 = _hash2(cx, cy, seed)
            var h1 = _hash_u32(h0 ^ 0x9E3779B9)
            var h2 = _hash_u32(h1 ^ 0x85EBCA6B)
            var px = Float32(cx) + Float32(0.5) + (_u32_to_unit01(h0) - Float32(0.5)) * j
            var py = Float32(cy) + Float32(0.5) + (_u32_to_unit01(h1) - Float32(0.5)) * j
            var vx = px - wx
            var vy = py - wy
            var d2 = vx * vx + vy * vy
            if d2 < best_d2:
                best_d2 = d2
                best_hash = _u32_to_unit01(h2)
    var f1 = max(Float32(0.0), min(Float32(1.0), sqrt(best_d2)))
    return (f1, best_hash)


def _cellular_3d(x: Float32, y: Float32, z: Float32, seed: Int, jitter: Float32) -> Tuple[Float32, Float32]:
    var j = max(Float32(0.0), min(Float32(1.0), jitter)) if isfinite(jitter) else Float32(1.0)
    var wx = _wrap_noise_coord(x)
    var wy = _wrap_noise_coord(y)
    var wz = _wrap_noise_coord(z)
    var ix = _safe_floor_i64(Float64(wx))
    var iy = _safe_floor_i64(Float64(wy))
    var iz = _safe_floor_i64(Float64(wz))
    var best_d2 = Float32(1e9)
    var best_hash = Float32(0.0)
    for dz in range(-1, 2):
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                var cx = ix + dx
                var cy = iy + dy
                var cz = iz + dz
                var h0 = _hash3(cx, cy, cz, seed)
                var h1 = _hash_u32(h0 ^ 0x9E3779B9)
                var h2 = _hash_u32(h1 ^ 0x85EBCA6B)
                var h3 = _hash_u32(h2 ^ 0xC2B2AE35)
                var px = Float32(cx) + Float32(0.5) + (_u32_to_unit01(h0) - Float32(0.5)) * j
                var py = Float32(cy) + Float32(0.5) + (_u32_to_unit01(h1) - Float32(0.5)) * j
                var pz = Float32(cz) + Float32(0.5) + (_u32_to_unit01(h2) - Float32(0.5)) * j
                var vx = px - wx
                var vy = py - wy
                var vz = pz - wz
                var d2 = vx * vx + vy * vy + vz * vz
                if d2 < best_d2:
                    best_d2 = d2
                    best_hash = _u32_to_unit01(h3)
    var f1 = max(Float32(0.0), min(Float32(1.0), sqrt(best_d2)))
    return (f1, best_hash)


def voronoi2d(x: Float32, y: Float32, seed: Int = 0, jitter: Float32 = 1.0) -> Float32:
    """2D Voronoi cell value hash in `[0.0, 1.0]`."""
    if not (isfinite(x) and isfinite(y)):
        return Float32(0.0)
    return _cellular_2d(x, y, seed, jitter)[1]


def voronoi3d(x: Float32, y: Float32, z: Float32, seed: Int = 0, jitter: Float32 = 1.0) -> Float32:
    """3D Voronoi cell value hash in `[0.0, 1.0]`."""
    if not (isfinite(x) and isfinite(y) and isfinite(z)):
        return Float32(0.0)
    return _cellular_3d(x, y, z, seed, jitter)[1]


def voronoi(x: Float32, y: Float32, seed: Int = 0, jitter: Float32 = 1.0) -> Float32:
    """2D Voronoi overload in `[0.0, 1.0]`."""
    return voronoi2d(x, y, seed=seed, jitter=jitter)


def voronoi(x: Float32, y: Float32, z: Float32, seed: Int = 0, jitter: Float32 = 1.0) -> Float32:
    """3D Voronoi overload in `[0.0, 1.0]`."""
    return voronoi3d(x, y, z, seed=seed, jitter=jitter)


def worley2d(x: Float32, y: Float32, seed: Int = 0, jitter: Float32 = 1.0) -> Float32:
    """2D Worley F1 Euclidean distance in `[0.0, 1.0]`."""
    if not (isfinite(x) and isfinite(y)):
        return Float32(0.0)
    return _cellular_2d(x, y, seed, jitter)[0]


def worley3d(x: Float32, y: Float32, z: Float32, seed: Int = 0, jitter: Float32 = 1.0) -> Float32:
    """3D Worley F1 Euclidean distance in `[0.0, 1.0]`."""
    if not (isfinite(x) and isfinite(y) and isfinite(z)):
        return Float32(0.0)
    return _cellular_3d(x, y, z, seed, jitter)[0]


def worley(x: Float32, y: Float32, seed: Int = 0, jitter: Float32 = 1.0) -> Float32:
    """2D Worley F1 overload in `[0.0, 1.0]`."""
    return worley2d(x, y, seed=seed, jitter=jitter)


def worley(x: Float32, y: Float32, z: Float32, seed: Int = 0, jitter: Float32 = 1.0) -> Float32:
    """3D Worley F1 overload in `[0.0, 1.0]`."""
    return worley3d(x, y, z, seed=seed, jitter=jitter)
