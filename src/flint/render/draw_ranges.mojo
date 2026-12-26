"""Ordered indexed-instance batching. Freestanding for both native and wasm32."""

comptime DrawInts = Pointer[Int32, MutAnyOrigin]


def merge_draw_ranges(layout: DrawInts, span_count: Int, visible: DrawInts, count: Int,
                      dest: DrawInts, capacity: Int) -> Int:
    """Write (first span ID, instance count) pairs. Return run count, or -1.

    Layout triples are (state key, first instance, count). Equal keys must
    identify identical mesh, buffers, pipeline and bind state. Submit separate
    lists across pass boundaries. Caller supplies non-aliasing arrays and
    capacity in pairs. Never fill a visibility gap or change input order.
    """
    if count < 0 or capacity < 0 or span_count < 0 or span_count > 178956970:
        return -1
    var size = 0
    var last_key = Int32(0)
    var end = Int64(-1)
    for j in range(count):
        var span = Int(visible[unsafe_offset=j])
        if span < 0 or span >= span_count:
            return -1
        var k = 3*span
        var key = layout[unsafe_offset=k]
        var start = Int64(layout[unsafe_offset=k+1])
        var n = layout[unsafe_offset=k+2]
        if start < 0 or n <= 0 or start+Int64(n) > 2147483647:
            return -1
        if start == end and last_key == key:
            dest[unsafe_offset=2*size-1] += n
        else:
            if size >= capacity:
                return -1
            dest[unsafe_offset=2*size] = Int32(span)
            dest[unsafe_offset=2*size+1] = n
            size += 1
        last_key = key
        end = start+Int64(n)
    return size
