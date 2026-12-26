"""Optional native Mojo range culling for static, indexed triangle lists.

The caller supplies conservative world-space boxes, six inward-facing world
planes per view and one selected page tag per source draw (zero hides it).
Use the same index buffer with globally rebased indices and index the draw
table with firstInstance. Output is a count followed by tightly packed
VkDrawIndexedIndirectCommand records per view. The tail is undefined. Never
submit it with a fixed-count fallback. This pass does not select LOD or sort.

One thread block per view. Work in source order in tiles of 1024 ranges. Compact
runs without atomics, merging only contiguous indices within the same draw,
page and tile. Each group of 32 threads shares two bit masks with the rest of
its block: a warp reduction builds them on NVIDIA, group memory on every other
GPU, whose subgroups may be 16, 32 or 64 threads wide.
"""

from std.bit import count_trailing_zeros, pop_count
from std.math import isfinite
from std.memory import bitcast, stack_allocation
from std.sys import is_nvidia_gpu
from max.gpu import barrier, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.primitives.warp import sum as warp_sum
from flint.ml.vk_interop import DT_U32, SharedGpuBuffer
from flint.platform.vulkan import CommandRecorder

from flint.render.range_cull import RANGE_TILE, RangeTable, range_mask
from flint.ml.gpu import max_stream_handle

comptime _U = Pointer[UInt32, MutAnyOrigin]


@always_inline
def _ballot[threads: Int](flag: Bool, t: Int) -> UInt32:
    """One bit per thread of the caller's group of 32, for every thread in it.

    Every thread in the block must call it.
    """
    comptime if is_nvidia_gpu():
        return warp_sum(UInt32(flag) << UInt32(t & 31))
    else:
        var flags = stack_allocation[threads, UInt32, address_space=AddressSpace.shared]()
        flags[unsafe_offset=t] = UInt32(flag)
        barrier()
        var mask = UInt32(0)
        var base = t & ~31
        for i in range(32):
            mask |= flags[unsafe_offset=base + i] << UInt32(i)
        # The next call reuses the flags.
        barrier()
        return mask


def _cull_ranges[
    threads: Int
](table: _U, cameras: _U, output: _U, ranges: Int32, sources: Int32, first_view: Int32):
    comptime warps = threads // 32
    var n = Int(ranges)
    var draws = Int(sources)
    var start = Int(first_view)
    var view = Int(block_idx.x)
    var t = Int(thread_idx.x)
    var w = t >> 5
    var lane = UInt32(t & 31)
    var bit = UInt32(1) << lane
    var camera = cameras.unsafe_offset((view + start) * (24 + draws))
    var dst = output.unsafe_offset(view * (1 + 5 * n))
    var hits = stack_allocation[warps, UInt32, address_space=AddressSpace.shared]()
    var stops = stack_allocation[warps, UInt32, address_space=AddressSpace.shared]()
    var counts = stack_allocation[warps, UInt32, address_space=AddressSpace.shared]()
    var total: UInt32 = 0
    for tile in range(0, n, RANGE_TILE):
        var i = tile + t
        var active = False
        var boundary = False
        var draw: UInt32 = 0
        if i < n:
            draw = table[unsafe_offset=6 * n + i]
            boundary = table[unsafe_offset=10 * n + i] != 0
            if camera[unsafe_offset=24 + Int(draw)] == table[unsafe_offset=7 * n + i]:
                active = Bool(
                    range_mask[1](table.unsafe_bitcast[Float32](), n, i, camera.unsafe_bitcast[Float32]())
                )
        # All lanes participate, including the padding in the final partial tile.
        var mask = _ballot[threads](active, t)
        if lane == 0:
            hits[unsafe_offset=w] = mask
        barrier()
        var carry = UInt32(0) if w == 0 else hits[unsafe_offset=w - 1] >> 31
        var head = active and (boundary or (((mask << 1) | carry) & bit) == 0)
        var heads = _ballot[threads](head, t)
        if lane == 0:
            stops[unsafe_offset=w] = ~mask | heads
            counts[unsafe_offset=w] = UInt32(pop_count(heads))
        barrier()
        var slot = total + UInt32(pop_count(heads & (bit - 1)))
        comptime if warps == 32 and is_nvidia_gpu():
            var warp_count = counts[unsafe_offset=Int(lane)]
            slot += warp_sum(warp_count if Int(lane) < w else UInt32(0))
            total += warp_sum(warp_count)
        else:
            comptime for j in range(warps):
                var size = counts[unsafe_offset=j]
                if j < w:
                    slot += size
                total += size
        if head:
            # Find the first hole or next run head, also across warp edges.
            var k = w
            var end_bits = stops[unsafe_offset=k] & ~((bit - 1) | bit)
            while end_bits == 0 and k + 1 < warps:
                k += 1
                end_bits = stops[unsafe_offset=k]
            var end = tile + threads
            if end_bits != 0:
                end = tile + 32 * k + Int(count_trailing_zeros(end_bits))
            var first = table[unsafe_offset=8 * n + i]
            var at = 1 + 5 * Int(slot)
            dst[unsafe_offset=at] = table[unsafe_offset=9 * n + end - 1] - first
            dst[unsafe_offset=at + 1] = 1
            dst[unsafe_offset=at + 2] = first
            dst[unsafe_offset=at + 3] = 0
            dst[unsafe_offset=at + 4] = draw
        barrier()
    if t == 0:
        dst[unsafe_offset=0] = total


struct GpuRangeCull(Movable):
    """Immutable validated scene plus a persistent camera queue on a MAX stream.

    The ten input columns are lo.xyz, hi.xyz (float32 bit patterns), draw
    ID, nonzero page tag, first index, exclusive end index (uint32). View
    rows are 24 float32 plane coefficients followed by uint32 tags. Stream
    order protects writes on this context. The caller must synchronize any
    Vulkan consumers before reusing or destroying a shared output buffer.
    """

    var ctx: DeviceContext[]
    var table: DeviceBuffer[DType.uint32]
    var cameras: DeviceBuffer[DType.uint32]
    var n: Int
    var draws: Int
    var capacity: Int
    var ready: Int
    var stream: Int

    def __init__(out self, ctx: DeviceContext[], scene: RangeTable, capacity: Int) raises:
        var n = scene.n
        var draws = scene.draws
        ref columns = scene.columns
        if capacity <= 0 or capacity > 0x7FFFFFFF or capacity > (1 << 59) // max(1 + 5 * n, 24 + draws):
            raise Error("Invalid view capacity")
        var host = ctx.enqueue_create_host_buffer[DType.uint32](11 * n)
        for i in range(n):
            host[10 * n + i] = UInt32(
                i == 0
                or columns[6 * n + i - 1] != columns[6 * n + i]
                or columns[7 * n + i - 1] != columns[7 * n + i]
                or columns[9 * n + i - 1] != columns[8 * n + i]
            )
        for i in range(n * 10):
            host[i] = columns[i]
        self.stream = max_stream_handle(ctx)
        self.ctx = ctx
        self.n = n
        self.draws = draws
        self.capacity = capacity
        self.ready = 0
        self.table = ctx.enqueue_create_buffer[DType.uint32](11 * n)
        self.cameras = ctx.enqueue_create_buffer[DType.uint32](capacity * (24 + draws))
        ctx.enqueue_copy(self.table, host)
        ctx.synchronize()
        _ = host[0]

    def upload_views(mut self, rows: List[UInt32]) raises:
        """Blocking host import for resident batches. For a stream producer
        enqueue into cameras directly, then call publish_views on this stream.
        """
        var stride = 24 + self.draws
        var count = len(rows) // stride
        if count < 1 or count > self.capacity or count * stride != len(rows):
            raise Error("Invalid camera rows")
        var h = self.ctx.enqueue_create_host_buffer[DType.uint32](len(rows))
        for i in range(len(rows)):
            if i % stride < 24 and not isfinite(bitcast[DType.float32](rows[i])):
                raise Error("Invalid camera plane")
            h[i] = rows[i]
        self.ctx.enqueue_copy(self.cameras.create_sub_buffer[DType.uint32](0, len(rows)), h)
        self.ctx.synchronize()
        _ = h[0]
        self.publish_views(count)

    def publish_views(mut self, count: Int) raises:
        if count < 1 or count > self.capacity:
            raise Error("Invalid view count")
        self.ready = count

    def words(self, count: Int) raises -> Int:
        if count < 1 or count > self.capacity:
            raise Error("Invalid output view count")
        return (1 + 5 * self.n) * count

    def _check_output(self, output: SharedGpuBuffer, count: Int) raises:
        if (
            self.stream == 0
            or self.stream != output.stream_handle
            or not output.is_zero_copy()
            or output.dtype != DT_U32
            or output.byte_size < 4 * self.words(count)
            or output.max_device_addr() == 0
        ):
            raise Error("Expected a live, sufficiently large shared uint32 buffer")

    def enqueue(self, output: SharedGpuBuffer, start: Int, count: Int) raises:
        """Asynchronous, no allocation or host readback. First output view is
        always at byte zero. Signal the Vulkan timeline after the last write.
        """
        self._check_output(output, count)
        if start < 0 or start > self.ready - count:
            raise Error("Camera batch out of bounds")
        if self.n <= 64:
            self._launch[64](output, start, count)
        elif self.n <= 256:
            self._launch[256](output, start, count)
        else:
            self._launch[RANGE_TILE](output, start, count)

    def _launch[threads: Int](self, output: SharedGpuBuffer, start: Int, count: Int) raises:
        self.ctx.enqueue_function[_cull_ranges[threads]](
            _U(unsafe_from_address=Int(self.table.unsafe_ptr())),
            _U(unsafe_from_address=Int(self.cameras.unsafe_ptr())),
            output.max_device_u32_ptr(),
            Int32(self.n),
            Int32(self.draws),
            Int32(start),
            grid_dim=count,
            block_dim=threads,
        )

    def record(self, mut cmd: CommandRecorder, output: SharedGpuBuffer, view: Int) raises:
        """Record inside a compatible render pass after binding pipeline,
        index and vertex buffers. Require drawIndirectFirstInstance and a
        queue wait on the producer timeline at DRAW_INDIRECT.
        """
        if (
            view < 0
            or view >= self.capacity
            or cmd.fn_draw_indexed_indirect_count == 0
            or cmd.cmd_buffer == 0
        ):
            raise Error("Invalid output view or indirect count unavailable")
        self._check_output(output, view + 1)
        var offset = view * (1 + 5 * self.n) * 4
        cmd.draw_indexed_indirect_count(output.vk_buffer, offset + 4, output.vk_buffer, offset, self.n)
