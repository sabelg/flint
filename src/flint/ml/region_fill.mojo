"""Propagate observed material samples through a region's local 3D grid."""


def complete_region_atlas(
    mut rgba: List[UInt8],
    known: List[UInt8],
    region: List[UInt8],
    xyz: List[UInt8],
    grid: Int = 32,
) raises -> List[UInt8]:
    """XYZ is an isotropically normalized local position in [0,255] per axis.
    Region zero is off-surface. Status 255 is observed, 128 inferred, 0 unknown.
    Only observed samples seed a region, including when UV islands are disjoint.
    """
    var n = len(region)
    if (
        len(known) != n
        or len(xyz) != 3 * n
        or len(rgba) != 4 * n
        or grid < 2
        or grid > 64
    ):
        raise Error("Invalid region atlas dimensions")
    var status = List[UInt8](length=n, fill=0)
    var groups = List[List[Int]]()
    for _ in range(256):
        groups.append(List[Int]())
    for i in range(n):
        if region[i]:
            groups[Int(region[i])].append(i)
            if known[i]:
                status[i] = 255
    var cells = grid * grid * grid
    for label in range(1, 256):
        ref pixels = groups[label]
        if not len(pixels):
            continue
        var count = List[Int](length=cells, fill=0)
        var sums = List[Int](length=cells * 4, fill=0)
        var nearest = List[Int](length=cells, fill=-1)
        var queue = List[Int]()
        var histogram = List[Int](length=4 * 256, fill=0)
        var seeds = 0
        for i in pixels:
            if not known[i]:
                continue
            var cell = 0
            for axis in range(3):
                cell = (
                    cell * grid
                    + (Int(xyz[i * 3 + axis]) * (grid - 1) + 127) // 255
                )
            count[cell] += 1
            seeds += 1
            for c in range(4):
                var value = Int(rgba[i * 4 + c])
                sums[cell * 4 + c] += value
                histogram[c * 256 + value] += 1
        for cell in range(cells):
            if count[cell]:
                nearest[cell] = cell
                queue.append(cell)
        if not len(queue):
            continue
        var median = SIMD[DType.float32, 4](0)
        for c in range(4):
            var cumulative = 0
            for value in range(256):
                cumulative += histogram[c * 256 + value]
                if cumulative * 2 >= seeds:
                    median[c] = Float32(value)
                    break
        var head = 0
        while head < len(queue):
            var cell = queue[head]
            head += 1
            var stride = 1
            for _ in range(3):
                var coord = cell // stride % grid
                for direction in range(2):
                    var step = 2 * direction - 1
                    var neighbor = cell + step * stride
                    if 0 <= coord + step < grid and nearest[neighbor] < 0:
                        nearest[neighbor] = nearest[cell]
                        queue.append(neighbor)
                stride *= grid
        for i in pixels:
            if known[i]:
                continue
            var rgb = SIMD[DType.float32, 4](0)
            var pos = SIMD[DType.float32, 4](0)
            for axis in range(3):
                pos[axis] = Float32(xyz[i * 3 + axis]) * Float32(grid - 1) / 255
            for corner in range(8):
                var cell = 0
                var weight = Float32(1)
                for axis in range(3):
                    var high = (corner >> axis) & 1
                    var lo = Int(pos[axis])
                    var frac = pos[axis] - Float32(lo)
                    weight *= frac if high else 1 - frac
                    cell = cell * grid + min(grid - 1, lo + high)
                var src = nearest[cell]
                # A distant point on the opposite side of the prop is weak evidence
                # for a local marking. Decay smoothly to the regional median.
                var d2 = Float32(0)
                var stride = 1
                for _ in range(3):
                    var delta = Float32(
                        cell // stride % grid - src // stride % grid
                    )
                    d2 += delta * delta
                    stride *= grid
                var radius = max(Float32(1), Float32(grid - 1) * 0.075)
                var local_weight = radius * radius / (radius * radius + d2)
                for c in range(4):
                    var local_mean = Float32(sums[src * 4 + c]) / Float32(
                        count[src]
                    )
                    rgb[c] += weight * (
                        median[c] + local_weight * (local_mean - median[c])
                    )
            for c in range(4):
                rgba[i * 4 + c] = UInt8(min(255, max(0, Int(rgb[c] + 0.5))))
            status[i] = 128
    return status^
