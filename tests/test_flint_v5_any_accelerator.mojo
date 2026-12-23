"""What Flint needs from any MAX accelerator (NVIDIA, AMD or Apple), without naming one.

  1. `open_max_context` accepts only a GPU that really runs this binary's kernels.
  2. `det_sin`/`det_cos` past the Cody-Waite range without `Float64` (Apple GPUs have none).
  3. `SharedGpuTimeline` orders Vulkan and MAX work, natively or through the CPU.
  4. `GpuRangeCull` equals the CPU on every subgroup width.
  5. The renderer's MAX image pass really reads and writes the frame.

Parts 3 to 5 need Vulkan and a GPU that shares memory with it, and say so when they skip.
"""

from std.memory import bitcast
from std.random import random_float64, seed
from std.testing import assert_equal, assert_true
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Mat4, Vec3
from flint.core.detmath import _cos_large_f32, _sin_large_f32, det_cos, det_sin
from flint.ml.gpu import SHARED_IMG_FILTER_ACES_TONEMAP, SHARED_IMG_FILTER_SHARPEN
from flint.ml.vk_interop import DT_U32, SharedGpuBuffer, SharedGpuTimeline
from flint.platform.max_context import open_max_context, try_create_max_context
from flint.platform.vulkan import VulkanGpu
from flint.render.aaa_bsdf import AaaMaterial
from flint.render.aaa_renderer import FlintAaaVulkanRenderer
from flint.render.range_cull import RangeTable
from flint.render.range_cull_gpu import GpuRangeCull


def test_large_angles() raises:
    seed(11)
    var worst = Float64(0)
    for i in range(400000):
        var x = Float32(2.0 ** (15.0 + 112.9 * random_float64()))
        if i & 1:
            x = -x
        worst = max(worst, abs(Float64(_sin_large_f32(x)) - Float64(det_sin(x))))
        worst = max(worst, abs(Float64(_cos_large_f32(x)) - Float64(det_cos(x))))
    assert_true(worst <= 2.4e-7, "Float32-only trig reduction is off by " + String(worst))
    print("  large angles without Float64: ok, worst difference", worst)


def _slow_fill(dst: Pointer[UInt32, MutAnyOrigin], value: UInt32):
    """Long enough that a missing wait is visible."""
    var i = Int(global_idx.x)
    var h = UInt32(i)
    for k in range(200000):
        h = h * 1664525 + UInt32(k)
    dst[unsafe_offset=i] = value + UInt32(i) + (UInt32(1) if h == 12345 and value == 0 else UInt32(0))


def test_timeline(ctx: DeviceContext[], mut vk: VulkanGpu) raises -> Bool:
    comptime N = 4096
    var buf = SharedGpuBuffer.from_vulkan_typed(vk, N, DT_U32, shared_ctx=ctx)
    var tl = SharedGpuTimeline.from_vulkan(vk, 0, shared_ctx=ctx)
    if not buf.is_zero_copy():
        print("[SKIP] this GPU does not share memory with the Vulkan device")
        buf.destroy_vulkan(vk)
        tl.destroy_vulkan(vk)
        return False
    assert_true(tl.is_synchronized())
    assert_true(vk.allocate_command_buffers(1))
    var out = vk.create_buffer(N * 4, local=False, shared=False, cpu_reads=True)
    var seen = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=out.cpu_address)
    for round in range(1, 4):
        # MAX writes, Vulkan copies the result out once MAX has signalled.
        ctx.enqueue_function[_slow_fill](
            buf.max_device_u32_ptr(), UInt32(round * 100000), grid_dim=N // 64, block_dim=64
        )
        var done = tl.next_value()
        assert_true(tl.signal_from_max(done))
        var copied = tl.next_value()
        assert_true(vk.begin_commands(0))
        vk.copy_buffer(0, buf.vk_buffer, 0, out, 0, N * 4)
        assert_true(
            vk.submit_with_external_sync(
                0,
                wait_semaphore=tl.vk_semaphore,
                wait_value=done,
                signal_semaphore=tl.vk_semaphore,
                signal_value=copied,
            )
            != 0
        )
        # And back: MAX may continue only after the copy.
        assert_true(tl.wait_on_max(copied))
        assert_true(tl.wait_on_vulkan(copied))
        for i in range(N):
            assert_equal(seen[unsafe_offset=i], UInt32(round * 100000 + i))
    vk.wait_idle()
    vk.destroy_buffer(out)
    tl.destroy_vulkan(vk)
    buf.destroy_vulkan(vk)
    print("  Vulkan <-> MAX order:", "native" if tl.mode == 1 or tl.mode == 2 else "through the CPU", "ok")
    return True


def test_range_cull(ctx: DeviceContext[], mut vk: VulkanGpu) raises:
    var sizes: Array[Int, 10] = [1, 31, 33, 64, 65, 255, 257, 1023, 1024, 2500]
    for n in sizes:
        var columns = List[UInt32](length=n * 10, fill=0)
        seed(n)
        for i in range(n):
            var x = Float32(-1 if random_float64() < 0.4 else 1)
            columns[i] = bitcast[DType.uint32](x)
            columns[3 * n + i] = columns[i]
            columns[7 * n + i] = 1
            columns[8 * n + i] = UInt32(i * 3)
            columns[9 * n + i] = UInt32(i * 3 + 3)
        var table = RangeTable(columns^, 1)
        var cull = GpuRangeCull(ctx, table, 2)
        # The first view sees everything, the second only x >= 0.
        var rows = List[UInt32](length=50, fill=0)
        rows[24] = 1
        rows[25] = bitcast[DType.uint32](Float32(1))
        rows[49] = 1
        cull.upload_views(rows)
        var expected = List[UInt32](length=cull.words(2), fill=0)
        table.cull(rows, 0, 2, expected)
        var buf = SharedGpuBuffer.from_vulkan_typed(vk, len(expected), DT_U32, shared_ctx=ctx)
        cull.enqueue(buf, 0, 2)
        ctx.synchronize()
        var actual = buf.read_host_u32()
        for view in range(2):
            var at = view * (5 * n + 1)
            for k in range(1 + 5 * Int(expected[at])):
                assert_equal(actual[at + k], expected[at + k])
        buf.destroy_vulkan(vk)
    print("  range culling equals the CPU: ok")


def _frame(filter: Int, strength: Float32) raises -> Tuple[List[UInt32], Int]:
    """The third frame of a small scene and how often the MAX pass ran; no pass if `filter` < 0."""
    var ren = FlintAaaVulkanRenderer(width=128, height=96, max_draws=64, max_instances=64)
    assert_true(ren.active)
    var box = MeshBuilder()
    box.add_beveled_box(Vec3(0.0, 0.0, 0.0), Vec3(1.0, 1.0, 1.0), bevel=0.02)
    var paint = ren.add_material(AaaMaterial(base_color=Vec3(0.7, 0.5, 0.3), roughness=Float32(0.45)))
    var cube = ren.add_mesh(box^.finish(), paint, build_lods=False).mesh_id
    ren.tsr_history_weight = 0.0  # else a frame without the pass takes a fused upscale-and-tonemap shader
    ren.shared_ml_post_enabled = filter >= 0
    ren.ml_image_filter_mode = max(0, filter)
    ren.ml_image_filter_strength = strength
    for _ in range(3):
        ren.begin_frame(Vec3(1.2, 1.4, 3.2), Vec3(0.0, 0.0, 0.0))
        ren.draw_instance(cube, Mat4())
        assert_true(ren.render_frame(capture_readback=True, force_readback=True))
    var pixels = ren.readback_pixels()
    var ran = ren.shared_ml_post_passes_executed
    ren.shutdown()
    return (pixels^, ran)


def test_image_pass() raises:
    var plain = _frame(-1, 0.0)
    # Sharpening by nothing must return the frame unchanged, so the pixels made the whole trip.
    var same = _frame(SHARED_IMG_FILTER_SHARPEN, 0.0)
    var toned = _frame(SHARED_IMG_FILTER_ACES_TONEMAP, 1.0)
    assert_equal(plain[1], 0)
    assert_equal(same[1], 3)
    assert_equal(toned[1], 3)
    var off = 0
    var differ = 0
    var moved = 0
    for i in range(len(plain[0])):
        for c in range(3):
            var shift = UInt32(8 * c)
            var a = Int((plain[0][i] >> shift) & 255)
            var d = abs(a - Int((same[0][i] >> shift) & 255))
            off = max(off, d)
            differ += Int(d > 1)
            moved += abs(a - Int((toned[0][i] >> shift) & 255))
    print("  identity: worst", off, "pixels", differ, "of", len(plain[0]) * 3, "tone-mapped sum", moved)
    assert_true(off <= 1, "identity pass changed a pixel by " + String(off))
    assert_true(moved > len(plain[0]), "tone-mapping pass left the frame alone")
    print("  renderer image pass on MAX: ok")


def main() raises:
    test_large_angles()
    if not try_create_max_context():
        print("[SKIP] no MAX GPU here runs this build")
        return
    var ctx = open_max_context()
    print("  GPU:", ctx.device().get_name(), ctx.api())
    var vk = VulkanGpu()
    if not vk.initialize():
        print("[SKIP] no Vulkan device")
        return
    if test_timeline(ctx, vk):
        test_range_cull(ctx, vk)
        vk.close()
        test_image_pass()
    else:
        vk.close()
    print("ANY ACCELERATOR TESTS PASSED")
