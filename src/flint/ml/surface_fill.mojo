"""Estimate hidden RGB from observed material, surface orientation and exposure."""
from std.math import cos, sin, sqrt
from flint.core.math import Vec3

comptime FEATURE_COUNT = 8
comptime ROW_WIDTH = FEATURE_COUNT + 3


def _exposure(
    points: List[Vec3], normals: List[Vec3], region: List[UInt8]
) -> List[Float32]:
    # Orthographic depth buffers estimate unoccluded solid angle. The small
    # depth tolerance and dilation account for gaps in surface sampling.
    comptime WIDTH = 176
    var n = len(points)
    var visible = List[Float32](length=n, fill=0)
    var total = List[Float32](length=n, fill=0)
    var ids = List[Int](length=n, fill=0)
    var depths = List[Float32](length=n, fill=0)
    for j in range(24):
        var y = (Float32(j) + 0.5) / 12 - 1
        var r = sqrt(1 - y * y)
        var phi = Float32(j) * 2.39996323
        var look = Vec3(cos(phi) * r, y, sin(phi) * r)
        var right = Vec3(sin(phi), 0, -cos(phi))
        var up = look.cross(right)
        var buffer = List[Float32](length=WIDTH * WIDTH, fill=-10)
        for i in range(n):
            if not region[i]:
                continue
            var x = max(
                1, min(WIDTH - 2, Int(points[i].dot(right) * 96 + 88.5))
            )
            var v = max(1, min(WIDTH - 2, Int(points[i].dot(up) * 96 + 88.5)))
            var k = v * WIDTH + x
            ids[i] = k
            depths[i] = points[i].dot(look)
            buffer[k] = max(buffer[k], depths[i])
        for i in range(n):
            if not region[i]:
                continue
            var front = Float32(-10)
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    front = max(front, buffer[ids[i] + dy * WIDTH + dx])
            var w = max(Float32(0.08), normals[i].dot(look))
            total[i] += w
            if front - depths[i] < 0.035:
                visible[i] += w
    for i in range(n):
        if region[i]:
            visible[i] /= total[i]
    return visible^


def _accumulate(
    mut matrix: List[Float64],
    offset: Int,
    weight: Float64,
    features: SIMD[DType.float32, 8],
    rgba: List[UInt8],
    sample: Int,
):
    for row in range(FEATURE_COUNT):
        var value = weight * Float64(features[row])
        var base = offset + row * ROW_WIDTH
        for col in range(FEATURE_COUNT):
            matrix[base + col] += value * Float64(features[col])
        for c in range(3):
            matrix[base + FEATURE_COUNT + c] += value * Float64(
                rgba[4 * sample + c]
            )


def _solve(mut matrix: List[Float64], penalty: Float64):
    # Solve the normal equations for three channels with a shared ridge
    # penalty. A seeded intercept and positive regularization make this SPD.
    for j in range(1, FEATURE_COUNT):
        matrix[j * ROW_WIDTH + j] += penalty
    for col in range(FEATURE_COUNT):
        var pivot = matrix[col * ROW_WIDTH + col]
        for j in range(col, ROW_WIDTH):
            matrix[col * ROW_WIDTH + j] /= pivot
        for row in range(FEATURE_COUNT):
            if row == col:
                continue
            var factor = matrix[row * ROW_WIDTH + col]
            for j in range(col, ROW_WIDTH):
                matrix[row * ROW_WIDTH + j] -= (
                    factor * matrix[col * ROW_WIDTH + j]
                )


comptime BANDS = 16
comptime MATRIX_SIZE = FEATURE_COUNT * ROW_WIDTH


def _projected_detail(
    pixels: List[Int],
    known: List[UInt8],
    rgba: List[UInt8],
    xyz: List[UInt8],
    features: List[SIMD[DType.float32, 8]],
    mut detail: List[SIMD[DType.float32, 4]],
    width: Int,
):
    # Build a small observed texture in each projection. Copy only within-tile
    # variation, so the color model still determines the finish of a hidden part.
    comptime TILE = 8
    var across = width // TILE
    for axis in range(3):
        var colors = List[SIMD[DType.float32, 4]](length=width * width, fill=0)
        var means = List[SIMD[DType.float32, 4]](length=across * across, fill=0)
        var coverage = List[Int](length=across * across, fill=0)
        var nearest = List[Int](length=across * across, fill=-1)
        var queue = List[Int]()
        var horizontal = (axis + 1) % 3
        var vertical = (axis + 2) % 3
        for i in pixels:
            if not known[i] or abs(features[i][4 + axis]) < 0.4:
                continue
            var x = Int(xyz[3 * i + horizontal]) * width // 256
            var y = Int(xyz[3 * i + vertical]) * width // 256
            var k = y * width + x
            var tile = y // TILE * across + x // TILE
            if colors[k][3] == 0:
                coverage[tile] += 1
            var sample = SIMD[DType.float32, 4](
                Float32(rgba[4 * i]),
                Float32(rgba[4 * i + 1]),
                Float32(rgba[4 * i + 2]),
                1,
            )
            colors[k] += sample
            means[tile] += sample
        for t in range(len(means)):
            if coverage[t] >= TILE * TILE // 2:
                queue.append(t)
                nearest[t] = t
        var head = 0
        while head < len(queue):
            var t = queue[head]
            head += 1
            for d in range(4):
                var x = t % across + (1 if d == 0 else (-1 if d == 1 else 0))
                var y = t // across + (1 if d == 2 else (-1 if d == 3 else 0))
                var u = y * across + x
                if 0 <= x < across and 0 <= y < across and nearest[u] < 0:
                    nearest[u] = nearest[t]
                    queue.append(u)
        for i in pixels:
            if known[i]:
                continue
            var x = Int(xyz[3 * i + horizontal]) * width // 256
            var y = Int(xyz[3 * i + vertical]) * width // 256
            var tile = nearest[y // TILE * across + x // TILE]
            if tile < 0:
                continue
            var u = (tile % across) * TILE + x % TILE
            var v = (tile // across) * TILE + y % TILE
            var sample = colors[v * width + u]
            if sample[3] == 0:
                continue
            var delta = sample / sample[3] - means[tile] / means[tile][3]
            var w = features[i][4 + axis] * features[i][4 + axis]
            for c in range(3):
                detail[i][c] += w * max(
                    Float32(-32), min(Float32(32), delta[c])
                )


def complete_surface_color(
    mut rgba: List[UInt8],
    known: List[UInt8],
    region: List[UInt8],
    xyz: List[UInt8],
    normal_bytes: List[UInt8],
    detail_width: Int = 128,
) raises -> List[UInt8]:
    """Fit height-local color models and project observed texture variation across hidden surfaces."""
    var n = len(region)
    if (
        (detail_width != 128 and detail_width != 256 and detail_width != 0)
        or len(rgba) != n * 4
        or len(known) != n
        or len(xyz) != n * 3
        or len(normal_bytes) != n * 3
    ):
        raise Error("Invalid surface atlas dimensions")
    var points = List[Vec3]()
    var normals = List[Vec3]()
    var status = List[UInt8](length=n, fill=0)
    var groups = List[List[Int]]()
    for _ in range(256):
        groups.append(List[Int]())
    for i in range(n):
        var p = i * 3
        points.append(
            Vec3(Float32(xyz[p]), Float32(xyz[p + 1]), Float32(xyz[p + 2]))
            * (1.0 / 255)
            - Vec3(0.5, 0.5, 0.5)
        )
        normals.append(
            Vec3(
                Float32(normal_bytes[p]),
                Float32(normal_bytes[p + 1]),
                Float32(normal_bytes[p + 2]),
            )
            * (2.0 / 255)
            - Vec3(1, 1, 1)
        )
        if region[i]:
            groups[Int(region[i])].append(i)
    var exposure = _exposure(points, normals, region)
    var features = List[SIMD[DType.float32, 8]]()
    for i in range(n):
        var p = points[i]
        var v = normals[i]
        features.append(
            SIMD[DType.float32, 8](1, p.x, p.y, p.z, v.x, v.y, v.z, exposure[i])
        )
    var detail = List[SIMD[DType.float32, 4]](length=n, fill=0)
    for label in range(1, 256):
        ref pixels = groups[label]
        if not len(pixels):
            continue
        var matrix = List[Float64](length=FEATURE_COUNT * ROW_WIDTH, fill=0)
        var local = List[Float64](length=BANDS * MATRIX_SIZE, fill=0)
        var mass = List[Float64](length=BANDS, fill=0)
        var minimum = List[SIMD[DType.float32, 8]](length=BANDS, fill=2)
        var maximum = List[SIMD[DType.float32, 8]](length=BANDS, fill=-2)
        var seeds = 0
        for i in pixels:
            if not known[i]:
                continue
            seeds += 1
            status[i] = 255
            var height = Float64(xyz[3 * i + 1]) * (BANDS - 1) / 255
            var start = max(0, Int(height) - 1)
            var end = min(BANDS, Int(height) + 3)
            _accumulate(matrix, 0, 1, features[i], rgba, i)
            for band in range(start, end):
                var w = max(Float64(0), 1 - abs(height - Float64(band)) / 1.5)
                if w > 0:
                    mass[band] += w
                    minimum[band] = min(minimum[band], features[i])
                    maximum[band] = max(maximum[band], features[i])
                    _accumulate(
                        local, band * MATRIX_SIZE, w, features[i], rgba, i
                    )
        if not seeds:
            continue
        _solve(matrix, Float64(seeds) * 0.005)
        var models = List[SIMD[DType.float32, 8]]()
        for band in range(BANDS):
            var m = matrix.copy()
            # Sparse bands inherit the whole-region fit. Shrink populated
            # bands toward the same fit in poorly sampled feature directions.
            if mass[band] >= 16:
                var prior = mass[band] * 0.005
                for k in range(FEATURE_COUNT):
                    var regularizer = prior if k > 0 else mass[band] * 0.001
                    for j in range(ROW_WIDTH):
                        var value = local[
                            band * MATRIX_SIZE + k * ROW_WIDTH + j
                        ]
                        if j == k:
                            value += regularizer
                        if j >= FEATURE_COUNT:
                            value += regularizer * matrix[k * ROW_WIDTH + j]
                        m[k * ROW_WIDTH + j] = value
                _solve(m, 0)
            for c in range(3):
                var coefficients = SIMD[DType.float32, 8](0)
                for k in range(FEATURE_COUNT):
                    coefficients[k] = Float32(
                        m[k * ROW_WIDTH + FEATURE_COUNT + c]
                    )
                models.append(coefficients)
        if detail_width:
            _projected_detail(
                pixels, known, rgba, xyz, features, detail, detail_width
            )
        for i in pixels:
            if known[i]:
                continue
            var height = Float32(xyz[3 * i + 1]) * (BANDS - 1) / 255
            var lo = Int(height)
            var frac = height - Float32(lo)
            # Near the back of a band the local predictor can extrapolate
            # far outside all observed positions or normals. Fall back smoothly
            # to the whole material's orientation and exposure response there.
            var weights = SIMD[DType.float32, 2](0)
            for j in range(2):
                var band = min(BANDS - 1, lo + j)
                var gap = max(
                    max(
                        minimum[band] - features[i], features[i] - maximum[band]
                    ),
                    SIMD[DType.float32, 8](0),
                )
                var scaled = gap * SIMD[DType.float32, 8](
                    0, 8, 8, 8, 2, 2, 2, 5
                )
                weights[j] = (frac if j else 1 - frac) / (
                    1 + (scaled * scaled).reduce_add()
                )
            for c in range(3):
                var low = models[3 * lo + c]
                var high = models[3 * min(BANDS - 1, lo + 1) + c]
                var coeff = low * weights[0] + high * weights[1]
                for k in range(FEATURE_COUNT):
                    coeff[k] += (1 - weights.reduce_add()) * Float32(
                        matrix[k * ROW_WIDTH + FEATURE_COUNT + c]
                    )
                var estimate = (
                    coeff * features[i]
                ).reduce_add() + 0.65 * detail[i][c]
                rgba[4 * i + c] = UInt8(
                    Int(min(Float32(255), max(Float32(0), estimate)) + 0.5)
                )
            status[i] = 128
    return status^
