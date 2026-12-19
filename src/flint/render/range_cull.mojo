"""Static triangle ranges shared by the SIMD and native GPU cullers.

Supply ten consecutive, equal-length columns of uint32 words in draw order.
The first six contain float32 bits for the world AABB (min xyz, max xyz),
then draw ID, page tag, first index, exclusive end. Vertex indices are global.
Each view row contains six inward-facing world planes as 24 float32 bit
patterns, followed by a nonzero selected page tag per draw (zero hides it).
Use conservative bounds and finite planes in the same coordinate space.
"""

from std.math import abs, isfinite
from std.memory import bitcast

comptime RANGE_TILE = 1024
comptime _U = Pointer[UInt32, MutAnyOrigin]
comptime _F = Pointer[Float32, MutAnyOrigin]


@always_inline
def range_mask[w: Int](boxes: _F, n: Int, i: Int, planes: _F) -> SIMD[DType.bool, w]:
    """Positive support corner, with a scale-dependent float32 guard.

    The camera plane sign is uniform across lanes. Inputs must be finite
    and boxes must already enclose any transform/animation error.
    """
    comptime V = SIMD[DType.float32, w]
    var visible = SIMD[DType.bool, w](fill=True)
    comptime for k in range(6):
        var a = planes[unsafe_offset=k * 4]
        var b = planes[unsafe_offset=k * 4 + 1]
        var c = planes[unsafe_offset=k * 4 + 2]
        var d = planes[unsafe_offset=k * 4 + 3]
        var x = boxes.unsafe_load[width=w](i + (3 * n if a >= 0 else 0)) * V(a)
        var y = boxes.unsafe_load[width=w](i + (4 * n if b >= 0 else n)) * V(b)
        var z = boxes.unsafe_load[width=w](i + (5 * n if c >= 0 else 2 * n)) * V(c)
        var pad = (abs(x) + abs(y) + abs(z) + V(abs(d) + 1)) * V(Float32(1e-5))
        visible &= ~((x + y + z + V(d)).lt(-pad))
    return visible


@always_inline
def _emit(mut count: Int, mut previous: Int, dst: _U, table: _U, i: Int, draw: Int, n: Int):
    var first = table[unsafe_offset=8 * n + i]
    var end = table[unsafe_offset=9 * n + i]
    if (
        previous == i - 1
        and i % RANGE_TILE != 0
        and table[unsafe_offset=6 * n + i - 1] == UInt32(draw)
        and table[unsafe_offset=9 * n + i - 1] == first
        and table[unsafe_offset=7 * n + i - 1] == table[unsafe_offset=7 * n + i]
    ):
        dst[unsafe_offset=1 + 5 * (count - 1)] += end - first
    else:
        var at = 1 + 5 * count
        dst[unsafe_offset=at] = end - first
        dst[unsafe_offset=at + 1] = 1
        dst[unsafe_offset=at + 2] = first
        dst[unsafe_offset=at + 3] = 0
        dst[unsafe_offset=at + 4] = UInt32(draw)
        count += 1
    previous = i


@no_inline
def _cpu(table: _U, cameras: _U, dst: _U, n: Int, draws: Int, views: Int):
    for j in range(views):
        var row = cameras.unsafe_offset(j * (24 + draws))
        var out = dst.unsafe_offset(j * (1 + 5 * n))
        var count = 0
        var previous = -2
        var i = 0
        while i + 4 <= n:
            var mask = range_mask[4](table.unsafe_bitcast[Float32](), n, i, row.unsafe_bitcast[Float32]())
            comptime for k in range(4):
                var draw = Int(table[unsafe_offset=6 * n + i + k])
                if mask[k] and row[unsafe_offset=24 + draw] == table[unsafe_offset=7 * n + i + k]:
                    _emit(count, previous, out, table, i + k, draw, n)
            i += 4
        while i < n:
            var draw = Int(table[unsafe_offset=6 * n + i])
            if row[unsafe_offset=24 + draw] == table[unsafe_offset=7 * n + i] and (
                range_mask[1](table.unsafe_bitcast[Float32](), n, i, row.unsafe_bitcast[Float32]())
            ):
                _emit(count, previous, out, table, i, draw, n)
            i += 1
        out[unsafe_offset=0] = UInt32(count)


struct RangeTable(Movable):
    """Shared immutable geometry. Use cull for a single camera or small
    CPU batches. Optional GpuRangeCull consumes exactly the same input.
    """

    var columns: List[UInt32]
    var draws: Int
    var n: Int

    def __init__(out self, var columns: List[UInt32], draws: Int) raises:
        var n = len(columns) // 10
        if n <= 0 or n > 0x7FFFFFFF or len(columns) != n * 10 or draws < 1 or draws > 0x7FFFFFFF:
            raise Error("Invalid range table dimensions")
        for i in range(n):
            for k in range(3):
                var lo = bitcast[DType.float32](columns[k * n + i])
                var hi = bitcast[DType.float32](columns[(k + 3) * n + i])
                if not isfinite(lo) or not isfinite(hi) or lo > hi:
                    raise Error("Invalid range bounds")
            if Int(columns[6 * n + i]) >= draws or columns[7 * n + i] == 0:
                raise Error("Invalid draw ID or page tag")
            var first = columns[8 * n + i]
            var end = columns[9 * n + i]
            if first >= end or (end - first) % 3 != 0:
                raise Error("Invalid triangle range")
        self.columns = columns^
        self.n = n
        self.draws = draws

    def cull(self, rows: List[UInt32], start: Int, count: Int, mut output: List[UInt32]) raises:
        """Write one count plus up to n five-word indexed commands per view.
        The stride is 1+5*n. Only the first count records are valid.
        """
        var stride = 24 + self.draws
        if (
            start < 0
            or count < 1
            or len(rows) % stride != 0
            or start > len(rows) // stride - count
            or count > len(output) // (1 + 5 * self.n)
        ):
            raise Error("Invalid culling batch")
        _cpu(
            _U(unsafe_from_address=Int(self.columns.unsafe_ptr())),
            _U(unsafe_from_address=Int(rows.unsafe_ptr()) + start * stride * 4),
            _U(unsafe_from_address=Int(output.unsafe_ptr())),
            self.n,
            self.draws,
            count,
        )
