"""Hardware regression for native, ordered range compaction. Requires a CUDA or HIP GPU + Vulkan."""
from std.memory import bitcast
from std.testing import assert_equal, assert_true
from max.gpu.host import DeviceContext
from flint.ml.vk_interop import DT_U32, SharedGpuBuffer, SharedGpuTimeline
from flint.platform.vulkan import VulkanGpu
from flint.render.range_cull import RangeTable
from flint.render.range_cull_gpu import GpuRangeCull


def check(n: Int, ctx: DeviceContext[], mut vk: VulkanGpu, mut tl: SharedGpuTimeline) raises:
    var columns = List[UInt32](length=n * 10, fill=0)
    for i in range(n):
        var x = Float32(-1 if i % 64 == 31 or i % 64 == 32 else 1)
        columns[i] = bitcast[DType.uint32](x)
        columns[3 * n + i] = columns[i]
        columns[7 * n + i] = 1
        columns[8 * n + i] = UInt32(i * 3)
        columns[9 * n + i] = UInt32(i * 3 + 3)
    var t = RangeTable(columns^, 1)
    var c = GpuRangeCull(ctx, t, 4)
    var rows = List[UInt32](length=100, fill=0)
    # First view isn't part of the batch. Then all visible, holes spanning
    # warp boundaries, and none visible. All six planes accept exact contact.
    rows[49] = 1
    rows[50] = bitcast[DType.uint32](Float32(1))
    rows[74] = 1
    c.upload_views(rows)
    var words = c.words(3)
    var expected = List[UInt32](length=words, fill=0)
    t.cull(rows, 1, 3, expected)
    var buf = SharedGpuBuffer.from_vulkan_typed(vk, words, DT_U32, shared_ctx=ctx, require_zero_copy=True)
    var rejected = 0
    for k in range(3):
        try:
            if k == 0:
                c.enqueue(buf, 2, 3)
            elif k == 1:
                c.enqueue(buf, 0, 4)
            else:
                c.enqueue(buf, -1, 1)
        except:
            rejected += 1
    assert_equal(rejected, 3)
    c.enqueue(buf, 1, 3)
    var signal = tl.next_value()
    assert_true(tl.signal_from_max(signal))
    assert_true(tl.wait_on_vulkan_vk(vk, signal))
    var actual = buf.read_host_u32()
    assert_equal(actual[0], UInt32((n + 1023) // 1024))
    assert_equal(actual[1], UInt32(3 * min(n, 1024)))
    assert_equal(actual[2 * (5 * n + 1)], UInt32(0))
    for view in range(3):
        var at = view * (5 * n + 1)
        for k in range(1 + 5 * Int(expected[at])):
            assert_equal(actual[at + k], expected[at + k])
    buf.destroy_vulkan(vk)


def main() raises:
    var ctx = DeviceContext()
    var vk = VulkanGpu()
    assert_true(vk.initialize())
    var tl = SharedGpuTimeline.from_vulkan(vk, 0, shared_ctx=ctx)
    assert_true(tl.is_synchronized())
    var sizes: Array[Int, 14] = [1, 3, 31, 32, 33, 63, 64, 65, 255, 256, 257, 1023, 1024, 1025]
    for n in sizes:
        check(n, ctx, vk, tl)
    tl.destroy_vulkan(vk)
    vk.close()
    print("PASS ordered CPU and GPU range culling")
