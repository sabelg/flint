"""Check position-only mesh packing, Vulkan uploads and reusable command buffers."""
from std.benchmark import keep
from std.testing import assert_equal, assert_false, assert_true
from flint.platform.os import env_flag
from flint.platform.vulkan import INDEX_TYPE_UINT16, INDEX_TYPE_UINT32, VkSubmit2SemaphoreDesc, VulkanGpu
from flint.render.gpu_scene import GpuDepthMesh
from flint.render.depth_geometry import depth_geometry

comptime _U = Pointer[UInt32, MutAnyOrigin]


def _verify(pos: List[UInt32], indices: List[UInt32], expected: Int, small: Bool, narrow: Bool = True) raises:
    var result = depth_geometry(
        _U(unsafe_from_address=Int(pos.unsafe_ptr())),
        _U(unsafe_from_address=Int(indices.unsafe_ptr())),
        len(pos) // 3, len(indices), narrow,
    )
    ref xyz = result[0]
    ref ids = result[1]
    var packed = result[2]
    assert_equal(len(xyz), 3 * expected)
    assert_equal(packed, small)
    assert_equal(len(ids), (len(indices) + 1) // 2 if packed else len(indices))
    if packed and len(indices) % 2:
        assert_equal(ids[len(ids) - 1] >> 16, UInt32(0))
    for i in range(len(indices)):
        var id = Int((ids[i // 2] >> UInt32((i % 2) * 16)) & 65535) if packed else Int(ids[i])
        assert_true(id < expected)
        for k in range(3):
            assert_equal(xyz[3 * id + k], pos[3 * Int(indices[i]) + k])


def _verify_upload(p: _U, q: _U) raises:
    var vk = VulkanGpu()
    if not vk.initialize():
        assert_false(env_flag("FLINT_REQUIRE_GPU"), "Vulkan depth mesh test needs a device")
        return
    try:
        assert_true(vk.allocate_command_buffers(1))
        assert_false(vk.begin_commands(-1, reusable=True))
        assert_false(vk.begin_commands(1))
        for narrow in [True, False]:
            var mesh = GpuDepthMesh(vk, p, q, 5, 9, narrow=narrow)
            try:
                assert_equal(mesh.vertices, 3)
                assert_equal(mesh.index_count, 9)
                assert_equal(mesh.index_type, INDEX_TYPE_UINT16 if narrow else INDEX_TYPE_UINT32)
                assert_true(vk.begin_commands(0, reusable=True))
                mesh.bind_indices(vk, 0)
                var first = vk.submit(0)
                assert_true(first != 0 and vk.wait_timeline_semaphore(vk.timeline, first))
                var replay = List[Int]()
                replay.append(vk.command_buffers[0])
                var second = vk.submit_cmd_buffers2_timeline(replay, List[VkSubmit2SemaphoreDesc]())
                assert_true(second > first and vk.wait(second))
            finally:
                mesh.close(vk)
    finally:
        vk.close()


def main() raises:
    var pos: List[UInt32] = [
        0, 0, 0, 0x80000000, 0, 0, 0, 0x3F800000, 0, 0, 0, 0, 0, 0, 0x3F800000,
    ]
    var indices: List[UInt32] = [3, 1, 2, 2, 0, 3, 3, 3, 3]
    _verify(pos, indices, 3, True)
    _verify(pos, indices, 3, False, False)
    for n in range(65535, 65537):
        var points = List[UInt32](length=3 * n, fill=0)
        var order = List[UInt32]()
        for i in range(n):
            points[3 * i + 2] = UInt32(0x3F000000 + i)
            order.append(UInt32(i))
        while len(order) % 3:
            order.append(0)
        _verify(points, order, n, n == 65535)

    var p = _U(unsafe_from_address=Int(pos.unsafe_ptr()))
    var q = _U(unsafe_from_address=Int(indices.unsafe_ptr()))
    # Include empty, oversized and incomplete inputs plus a range overrun.
    var invalid: List[Tuple[Int, Int]] = [
        (0, 9), (0x80000000, 9), (5, 0), (5, 8), (3, 9)
    ]
    for dims in invalid:
        var rejected = False
        try:
            _ = depth_geometry(p, q, dims[0], dims[1])
        except:
            rejected = True
        assert_true(rejected)
    _verify_upload(p, q)
    keep(pos)
    keep(indices)
    print("PASS depth geometry packing, ordering, signed zero and bitwise equivalence")
