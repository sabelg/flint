"""Freestanding glTF accessor decoding and indexed triangle cluster bounds."""
from std.math import isfinite
from std.memory import bitcast


def decode_accessor(src: Int, size: Int, stride: Int, count: Int, width: Int,
                    component: Int, normalized: Int, dest: Int) -> Int:
    var bytes = 4 if component >= 5125 else (2 if component >= 5122 else 1)
    if src <= 0 or dest <= 0 or count < 1 or count > 1048576 or width < 1 or width > 16 or stride < width * bytes or size < width * bytes or (count - 1) > (size - width * bytes) // stride:
        return -1
    var inp = Pointer[UInt8, AnyOrigin[mut=False]](unsafe_from_address=src)
    var outp = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=dest)
    for i in range(count):
        for j in range(width):
            var raw = UInt32(0)
            for k in range(bytes):
                raw |= UInt32(inp[unsafe_offset=i * stride + j * bytes + k]) << UInt32(8*k)
            var v: Float32
            if component == 5126:
                v = bitcast[DType.float32](raw)
                if not isfinite(v):
                    return -1
            elif component == 5125 and width == 1 and normalized == 0:
                outp[unsafe_offset=i * width + j] = raw
                continue
            elif component == 5120 or component == 5122:
                var signed = Int32(Int8(raw)) if bytes == 1 else Int32(Int16(raw))
                v = Float32(signed)
                if normalized:
                    v = max(Float32(-1), v / (Float32(127) if bytes == 1 else Float32(32767)))
            elif component == 5121 or component == 5123 or component == 5125:
                v = Float32(raw)
                if normalized:
                    v /= Float32(255) if bytes == 1 else (Float32(65535) if bytes == 2 else Float32(4294967295))
            else:
                return -1
            outp[unsafe_offset=i * width + j] = bitcast[DType.uint32](v)
    return count


def cluster_bounds(pos: Int, stride: Int, vertices: Int, idx: Int, count: Int, dest: Int) -> Int:
    if min(pos, min(idx, dest)) <= 0 or stride < 3 or vertices <= 0 or count < 3 or count % 3 != 0:
        return -1
    var p = Pointer[Float32, AnyOrigin[mut=False]](unsafe_from_address=pos)
    var indices = Pointer[UInt32, AnyOrigin[mut=False]](unsafe_from_address=idx)
    var bounds = Pointer[Float32, MutAnyOrigin](unsafe_from_address=dest)
    for start in range(0, count, 192):
        var slot = (start // 192) * 8
        var end = min(count, start + 192)
        for k in range(start, end):
            var v = Int(indices[unsafe_offset=k])
            if v < 0 or v >= vertices:
                return -1
            for axis in range(3):
                var x = p[unsafe_offset=v * stride + axis]
                if not isfinite(x):
                    return -1
                var lo = slot + axis
                var hi = lo + 4
                bounds[unsafe_offset=lo] = x if k == start else min(x, bounds[unsafe_offset=lo])
                bounds[unsafe_offset=hi] = x if k == start else max(x, bounds[unsafe_offset=hi])
        bounds[unsafe_offset=slot + 3] = Float32(start)
        bounds[unsafe_offset=slot + 7] = Float32(end - start)
    return (count + 191) // 192
