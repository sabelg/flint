"""Lossless indexed triangle packing for position-only depth and coverage."""

from std.collections import Dict

comptime _Words = Pointer[UInt32, MutAnyOrigin]


def depth_geometry(
    pos: _Words, indices: _Words, vertices: Int, count: Int, narrow: Bool = True
) raises -> Tuple[List[UInt32], List[UInt32], Bool]:
    """Return compact xyz bits, index words and whether those words hold uint16 pairs.

    The caller owns 3 * vertices readable float32 words and count globally
    rebased uint32 indices for the duration of the call. Keep draw counts and
    firstIndex unchanged and use baseVertex zero. The vertex shader must read
    only xyz from the vertex and select all other data by draw or instance.

    Distinct bit patterns (including signed zero) stay distinct. The first
    index in each packed word occupies its low bits. An odd tail has zero
    high bits and does not contribute an extra index to the draw count.
    """
    if (
        vertices < 1 or vertices > 0x7FFFFFFF
        or count < 1 or count > 0x7FFFFFFF or count % 3 != 0
        or Int(pos) % 4 != 0 or Int(indices) % 4 != 0
    ):
        raise Error("Invalid depth geometry input")
    var unique = Dict[Tuple[UInt32, UInt32, UInt32], UInt32]()
    var xyz = List[UInt32](capacity=3 * min(vertices, count))
    var remap = List[UInt32](length=vertices, fill=0)
    var ids = List[UInt32](capacity=count)
    for i in range(count):
        var src = Int(indices[unsafe_offset=i])
        if src >= vertices:
            raise Error("Depth vertex index out of range")
        # One-based IDs distinguish unmapped slots from the first vertex.
        var mapped = remap[src]
        if mapped == 0:
            var x = pos[unsafe_offset=3 * src]
            var y = pos[unsafe_offset=3 * src + 1]
            var z = pos[unsafe_offset=3 * src + 2]
            var key = (x, y, z)
            mapped = unique.get(key, UInt32(0))
            if mapped == 0:
                mapped = UInt32(len(xyz) // 3 + 1)
                unique[key] = mapped
                xyz.append(x)
                xyz.append(y)
                xyz.append(z)
            remap[src] = mapped
        ids.append(mapped - 1)

    # Avoid the 0xffff primitive-restart sentinel even for a triangle list.
    if narrow and len(xyz) <= 3 * 65535:
        var packed = List[UInt32](capacity=(count + 1) // 2)
        for i in range(0, count - 1, 2):
            packed.append(ids[i] | (ids[i + 1] << 16))
        if count % 2:
            packed.append(ids[count - 1])
        return (xyz^, packed^, True)
    return (xyz^, ids^, False)
