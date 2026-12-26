"""Hardware regression and GPU timing of the resident Vulkan scene passes."""
from std.ffi import external_call
from std.math import abs, isfinite
from std.testing import assert_true, assert_equal
from flint.platform.amdgpu import GpuBuffer
from flint.platform.vulkan import (
    VulkanGpu,
    VkSubmit2SemaphoreDesc,
    PIPELINE_COMPUTE,
    PIPELINE_HOST,
    ACCESS_SHADER_WRITE,
    ACCESS_HOST_READ,
    BUFFER_USAGE_INDEX,
    BUFFER_USAGE_VERTEX,
)
from flint.render.gpu_scene import GpuDrawPlan, GpuSurface, GpuSkinClip

comptime FP = Pointer[Float32, MutAnyOrigin]


def allocate(mut vk: VulkanGpu, words: Int, flags: UInt32 = 0) raises -> GpuBuffer:
    var b = vk.create_buffer_bda(words * 4, extra_usage=flags, cpu_reads=True)
    if not b.cpu_address:
        raise Error("Missing hardware storage")
    _ = external_call["memset", Int](b.cpu_address, Int32(0), words * 4)
    return b^


def check(x: Float32, expected: Float32) raises:
    if not isfinite(x) or abs(x - expected) > 0.00002:
        raise Error("GPU mismatch " + String(x) + " vs " + String(expected))


def run(mut vk: VulkanGpu, w: Int, h: Int, n: Int, v: Int, iterations: Int) raises:
    var cells = w * h
    var a = allocate(vk, 4 * cells)
    var b = allocate(vk, 4 * cells)
    var mesh = allocate(vk, 8 * cells, BUFFER_USAGE_VERTEX)
    var water = allocate(vk, 8 * cells, BUFFER_USAGE_VERTEX)
    var index = allocate(vk, 6 * (w - 1) * (h - 1), BUFFER_USAGE_INDEX)
    var particles = allocate(vk, n * 12)
    var rest = allocate(vk, v * 16)
    var frames = allocate(vk, 64)
    var palette = allocate(vk, 32)
    var skin = allocate(vk, v * 8, BUFFER_USAGE_VERTEX)
    var p = FP(unsafe_from_address=particles.cpu_address)
    p[unsafe_offset=0] = 5
    p[unsafe_offset=2] = 4
    p[unsafe_offset=3] = 1
    p[unsafe_offset=5] = -1
    var m = FP(unsafe_from_address=frames.cpu_address)
    for i in range(4):
        for k in range(4):
            m[unsafe_offset=i * 16 + k * 5] = 1
    m[unsafe_offset=60] = 4
    var r = FP(unsafe_from_address=rest.cpu_address)
    for i in range(v):
        r[unsafe_offset=16 * i] = Float32(i)
        r[unsafe_offset=16 * i + 3] = 0.3
        r[unsafe_offset=16 * i + 5] = 1
        r[unsafe_offset=16 * i + 7] = 0.7
        r.unsafe_bitcast[UInt32]()[unsafe_offset=16 * i + 9] = 1
        r[unsafe_offset=16 * i + 12] = 0.25
        r[unsafe_offset=16 * i + 13] = 0.75
    var grid = GpuSurface(vk, w, h, 1, a, b, mesh, water, index, particles, n, 1, 0.1)
    var clip = GpuSkinClip(vk, 2, 2, v, frames, palette, rest, skin)
    assert_true(vk.begin_commands(0))
    var rejected = False
    try:
        grid.record(vk, 0, 2)
    except:
        rejected = True
    assert_true(rejected)
    for i in range(2):
        grid.record(vk, 0, 0.05, 2, 0.1, 0, 2, Float32(1 - i), 5, 4, 1)
        clip.record(vk, 0, 0, 1, Float32(i) * 0.5)
    vk.barrier(0, PIPELINE_COMPUTE, ACCESS_SHADER_WRITE, PIPELINE_HOST, ACCESS_HOST_READ)
    var fence = vk.submit(0)
    assert_true(fence != 0 and vk.wait(fence))
    var center = 4 * w + 5
    var surface = FP(unsafe_from_address=water.cpu_address)
    check(surface[unsafe_offset=8 * center + 1], 2.96)
    check(surface[unsafe_offset=8 * (center + 1) + 1], 2.01)
    check(surface[unsafe_offset=8 * center + 5], 1)
    assert_true(abs(FP(unsafe_from_address=mesh.cpu_address)[unsafe_offset=1]) > 0.001)
    var indices = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=index.cpu_address)
    var offsets: Array[Int, 6] = [0, w, 1, 1, w, w + 1]
    for quad in range((w - 1) * (h - 1)):
        var first = quad + quad // (w - 1)
        for j in range(6):
            assert_equal(Int(indices[unsafe_offset=quad * 6 + j]), first + offsets[j])
    # First tick bounces off the pulse at y=3, second tick advances upward.
    var bounce = (1.0 + 0.05 * 9.81) * 0.35 - 0.05 * 9.81
    check(p[unsafe_offset=1], Float32(3.0 + 0.05 * bounce))
    check(p[unsafe_offset=5], Float32(bounce))
    check(p[unsafe_offset=(n - 1) * 12 + 3], 2.95)
    var out = FP(unsafe_from_address=skin.cpu_address)
    check(out[unsafe_offset=0], 1.5)
    check(out[unsafe_offset=3], 0.3)
    check(out[unsafe_offset=5], 1)
    check(out[unsafe_offset=(v - 1) * 8], Float32(v - 1) + 1.5)
    var stamps = List[UInt64](length=2, fill=0)
    for _ in range(iterations):
        assert_true(vk.begin_commands(0))
        vk.reset_queries(0, 0, 2)
        vk.write_timestamp(0, 0)
        for j in range(64):
            grid.record(vk, 0, 0.016, 3, 0.05, 0.4, 2, Float32(0.05) if j == 0 else Float32(0), 5, 4, 2)
            clip.record(vk, 0, 0, 1, Float32(j) / 64)
        vk.write_timestamp(0, 1)
        fence = vk.submit(0)
        assert_true(fence != 0 and vk.wait(fence))
        assert_true(vk.read_queries(0, 2, Int(stamps.unsafe_ptr())))
        assert_true(stamps[1] > stamps[0])
        print("step_ns", Int(Float64(stamps[1] - stamps[0]) * vk.timestamp_period / 64))
    clip.close(vk)
    grid.close(vk)
    vk.destroy_buffer(skin)
    vk.destroy_buffer(palette)
    vk.destroy_buffer(frames)
    vk.destroy_buffer(rest)
    vk.destroy_buffer(particles)
    vk.destroy_buffer(index)
    vk.destroy_buffer(water)
    vk.destroy_buffer(mesh)
    vk.destroy_buffer(b)
    vk.destroy_buffer(a)
    print("PASS", cells, n, v)


def check_instance_replay(mut vk: VulkanGpu) raises:
    # Change only the camera buffer between submissions. The two commands
    # straddle the 64-lane boundary and must never return stale visible IDs.
    var table = allocate(vk, 66 * 20)
    var views = allocate(vk, 32)
    var commands = allocate(vk, 66 * 5)
    var positions = FP(unsafe_from_address=table.cpu_address)
    var pages = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=table.cpu_address)
    for i in range(66):
        positions[unsafe_offset=20 * i] = Float32(1 if i % 2 == 0 else -1)
        pages[unsafe_offset=20 * i + 17] = 3
    var direct = GpuDrawPlan(vk, table, views, commands, 66, 1, 1, instance=True, min_saved=256)
    assert_equal(direct.slots, 66)
    assert_equal(direct.instance_ids.vk_buffer, 0)
    direct.close(vk)
    var plan = GpuDrawPlan(vk, table, views, commands, 66, 1, 1, instance=True)
    assert_equal(plan.slots, 2)
    assert_true(vk.begin_commands(0, reusable=True))
    plan.record(vk, 0, 0, 1)
    vk.barrier(0, PIPELINE_COMPUTE, ACCESS_SHADER_WRITE, PIPELINE_HOST, ACCESS_HOST_READ)
    assert_true(vk.end_commands(0))
    var replay = List[Int]()
    replay.append(vk.command_buffers[0])
    var waits = List[VkSubmit2SemaphoreDesc]()
    var args = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=commands.cpu_address)
    var ids = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=plan.instance_ids.cpu_address)
    for i in range(4):
        FP(unsafe_from_address=views.cpu_address)[unsafe_offset=4] = Float32(1 if i % 2 == 0 else -1)
        var done = vk.submit_cmd_buffers2_timeline(replay, waits)
        assert_true(done != 0 and vk.wait(done))
        assert_equal(Int(args[unsafe_offset=1]), 32)
        assert_equal(Int(args[unsafe_offset=6]), 1)
        assert_equal(Int(args[unsafe_offset=9]), 64)
        for j in range(32):
            assert_equal(Int(ids[unsafe_offset=j]), 2 * j + i % 2)
        assert_equal(Int(ids[unsafe_offset=64]), 64 + i % 2)
    plan.close(vk)
    vk.destroy_buffer(commands)
    vk.destroy_buffer(views)
    vk.destroy_buffer(table)
    print("PASS cached camera replay")


def main() raises:
    var vk = VulkanGpu()
    if not vk.initialize() or not vk.allocate_command_buffers(1) or not vk.create_query_pool(2):
        raise Error("Hardware Vulkan required")
    check_instance_replay(vk)
    run(vk, 11, 9, 65, 3, 0)
    run(vk, 128, 128, 65536, 8192, 13)
    vk.close()
