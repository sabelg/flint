"""Vulkan hardware depth replay. Use actual gallery geometry, projection,
draw IDs, welded indices and LOD. Compare regular vs compacted indirect lists.
FLINT_DEPTH_COMPARE=1 runs the same fused planner on both sides and swaps
only the persistent position and index buffers for the second measurement.
FLINT_INSTANCE_COMPARE=1 keeps both layouts packed. It tests instancing
and replays a command buffer only for identical, already known camera sets.
"""
from std.benchmark import keep
from std.ffi import external_call
from std.os import getenv
from std.sys import argv
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext
from flint.ml.vk_interop import DT_U32, SharedGpuBuffer, SharedGpuTimeline
from flint.platform.amdgpu import GpuBuffer
from flint.platform.os import read_bytes
from flint.platform.vulkan import (
    VulkanGpu,
    VulkanImage,
    VkSubmit2SemaphoreDesc,
    BUFFER_USAGE_INDEX,
    IMAGE_USAGE_DEPTH_ATTACHMENT,
    IMAGE_USAGE_TRANSFER_SRC,
    FORMAT_D32_SFLOAT,
    LAYOUT_DEPTH_ATTACHMENT,
    LAYOUT_TRANSFER_SRC,
    COMPARE_LESS_OR_EQUAL,
    PIPELINE_EARLY_FRAGMENT_TESTS,
    PIPELINE_LATE_FRAGMENT_TESTS,
    PIPELINE_TRANSFER,
    PIPELINE_ALL_COMMANDS,
    PIPELINE_HOST,
    PIPELINE_TOP,
    ACCESS_DEPTH_ATTACHMENT_WRITE,
    ACCESS_DEPTH_ATTACHMENT_READ,
    ACCESS_TRANSFER_READ,
    ACCESS_TRANSFER_WRITE,
    ACCESS_HOST_READ,
)
from flint.render.spirv import AaaSpirvModule, MODEL_VERTEX
from flint.render.range_cull_gpu import GpuRangeCull
from flint.render.range_cull import RangeTable
from flint.render.gpu_scene import GpuDrawPlan, GpuDepthMesh
from flint.platform.vulkan import PIPELINE_COMPUTE, ACCESS_SHADER_WRITE

comptime WIDTH = 800
comptime HEIGHT = 450
comptime DEPTH = PIPELINE_EARLY_FRAGMENT_TESTS | PIPELINE_LATE_FRAGMENT_TESTS
comptime PIXELS = WIDTH * HEIGHT
comptime U = Pointer[UInt32, MutAnyOrigin]


def vertex_shader(instance: Bool = False) -> List[UInt32]:
    var s = AaaSpirvModule(MODEL_VERTEX, push_words=16)
    var positions = s.buffer(0)
    var transforms = s.buffer(1)
    var pos = s.imul(s.vertex_index(), s.uint(3))
    var object_id = s.instance_index()
    if instance:
        var ids = s.buffer(2)
        object_id = s.load_word(ids, object_id)
    var base = s.imul(object_id, s.uint(36))
    var p = Array[UInt32, 3](fill=0)
    var world = Array[UInt32, 3](fill=0)
    var clip = Array[UInt32, 4](fill=0)
    for k in range(3):
        p[k] = s.load_float(positions, s.iadd(pos, s.uint(UInt32(k))))
    for k in range(3):
        world[k] = s.load_float(transforms, s.iadd(base, s.uint(UInt32(4 * k + 3))))
        for j in range(3):
            var a = s.load_float(transforms, s.iadd(base, s.uint(UInt32(4 * k + j))))
            world[k] = s.fma(a, p[j], world[k])
    for k in range(4):
        clip[k] = s.push_float(12 + k)
        for j in range(3):
            clip[k] = s.fma(s.push_float(4 * j + k), world[j], clip[k])
    # The packed camera projects into GL's [-w,+w] depth interval.
    var z = s.fmul(s.fadd(clip[2], clip[3]), s.float(0.5))
    s.write_clip_position(clip[0], clip[1], z, clip[3])
    return s.finish()


def upload(mut vk: VulkanGpu, p: U, words: Int, flags: UInt32 = 0) raises -> GpuBuffer:
    var dest = vk.create_buffer_bda(words * 4, extra_usage=flags)
    if dest.cpu_address == 0:
        raise Error("Unmapped Vulkan input")
    _ = external_call["memcpy", Int](dest.cpu_address, Int(p), 4 * words)
    return dest^


def verify_plan(plain: U, result: U, draws: Int, path: Int) raises:
    for view in range(128):
        var base = (path * 128 + view) * (1 + draws * 5)
        var count = Int(plain[unsafe_offset=base])
        var found = 0
        for j in range(draws):
            var k = (view * draws + j) * 5
            var p = base + 1 + found * 5
            var visible = found < count and plain[unsafe_offset=p + 4] == UInt32(j)
            if (
                result[unsafe_offset=k + 1] != UInt32(visible)
                or result[unsafe_offset=k + 3] != 0
                or result[unsafe_offset=k + 4] != UInt32(j)
            ):
                raise Error("GPU visibility or instance mismatch")
            if visible:
                if (
                    result[unsafe_offset=k] != plain[unsafe_offset=p]
                    or result[unsafe_offset=k + 2] != plain[unsafe_offset=p + 2]
                ):
                    raise Error("GPU LOD mismatch")
                found += 1
        if found != count:
            raise Error("GPU count mismatch")


def verify_instances(plain: U, result: U, plan: GpuDrawPlan, path: Int) raises:
    var ids = U(unsafe_from_address=plan.instance_ids.cpu_address)
    for view in range(128):
        var base = (path * 128 + view) * (1 + plan.draws * 5)
        var count = Int(plain[unsafe_offset=base])
        var found = 0
        for j in range(plan.slots):
            var k = (view * plan.slots + j) * 5
            var start = Int(result[unsafe_offset=k + 4])
            var copies = Int(result[unsafe_offset=k + 1])
            if (
                start < view * plan.draws or start + copies > (view + 1) * plan.draws
                or result[unsafe_offset=k + 3] != 0 or copies > 64
            ):
                raise Error("Invalid Vulkan instance bounds")
            for t in range(copies):
                var p = base + 1 + found * 5
                if (
                    found >= count or ids[unsafe_offset=start + t] != plain[unsafe_offset=p + 4]
                    or result[unsafe_offset=k] != plain[unsafe_offset=p]
                    or result[unsafe_offset=k + 2] != plain[unsafe_offset=p + 2]
                ):
                    raise Error("Vulkan instance order or detail mismatch")
                found += 1
        if found != count:
            raise Error("Missing visible instances")


def render_scene(
    ctx: Optional[DeviceContext[]],
    mut vk: VulkanGpu,
    mut tl: SharedGpuTimeline,
    mut depth: VulkanImage,
    readback: GpuBuffer,
    layout: Int,
    pipeline: Int,
    ds: Int,
    packed_ds: Int,
    instance_pipeline: Int,
    fixture: List[UInt8],
    mesh: List[UInt8],
    plans: List[UInt8],
    scene: Int,
    reps: Int,
) raises:
    if len(fixture) < 12 or len(mesh) < 8:
        raise Error("Missing geometry")
    var info = U(unsafe_from_address=Int(fixture.unsafe_ptr()))
    var n = Int(info[unsafe_offset=0])
    var draws = Int(info[unsafe_offset=1])
    var views = Int(info[unsafe_offset=2])
    var data = U(unsafe_from_address=Int(mesh.unsafe_ptr()))
    var vtx = Int(data[unsafe_offset=0])
    var idx = Int(data[unsafe_offset=1])
    var stride = 1 + 5 * draws
    if (
        views != 768
        or n < 1
        or draws < 1
        or vtx < 1
        or idx < 1
        or len(fixture) != 12 + 4 * (10 * n + (24 + draws) * views) + n * views
        or len(mesh) != 4 * (2 + 3 * vtx + 36 * draws + idx + 16 * views + stride * views)
    ):
        raise Error("Invalid fixture")
    var fused = not Bool(ctx)
    var c: Optional[GpuRangeCull] = None
    var plan: Optional[GpuDrawPlan] = None
    var merged: Optional[GpuDrawPlan] = None
    var driven = instance_pipeline != 0
    var compact = False
    var slots = draws
    var args = SharedGpuBuffer()
    var table = GpuBuffer()
    var views_buf = GpuBuffer()
    var commands = GpuBuffer()
    if fused:
        if len(plans) != 4 * (20 * draws + 32 * views):
            raise Error("Missing draw plan inputs")
        var src = U(unsafe_from_address=Int(plans.unsafe_ptr()))
        table = upload(vk, src, 20 * draws)
        views_buf = upload(vk, src.unsafe_offset(20 * draws), 32 * views)
        commands = vk.create_buffer(128 * draws * 20, local=False, cpu_reads=True)
        if commands.cpu_address == 0:
            raise Error("Unmapped command buffer")
        plan = GpuDrawPlan(vk, table, views_buf, commands, draws, views, 128)
        if driven:
            var minimum = 256 if getenv("FLINT_INSTANCE_COMPARE") == "auto" else 1
            merged = GpuDrawPlan(
                vk, table, views_buf, commands, draws, views, 128, instance=True, min_saved=minimum
            )
            slots = merged.value().slots
            compact = slots < draws
            print("slots", scene, draws, slots)
    else:
        var columns = List[UInt32](length=n * 10, fill=0)
        var rows = List[UInt32](length=(24 + draws) * views, fill=0)
        _ = external_call["memcpy", Int](Int(columns.unsafe_ptr()), Int(info) + 12, 40 * n)
        _ = external_call["memcpy", Int](Int(rows.unsafe_ptr()), Int(info) + 12 + 40 * n, 4 * len(rows))
        c = GpuRangeCull(ctx.value(), RangeTable(columns^, draws), views)
        c.value().upload_views(rows)
        args = SharedGpuBuffer.from_vulkan_typed(
            vk, c.value().words(128), DT_U32, shared_ctx=ctx.value(), require_zero_copy=True
        )
    var pos = data.unsafe_offset(2)
    var matrix = pos.unsafe_offset(3 * vtx)
    var indices = matrix.unsafe_offset(36 * draws)
    var vp = indices.unsafe_offset(idx)
    var plain = vp.unsafe_offset(16 * views)
    var verts = upload(vk, pos, 3 * vtx)
    var transforms = upload(vk, matrix, 36 * draws)
    var ib = upload(vk, indices, idx, BUFFER_USAGE_INDEX)
    var baseline = upload(vk, plain, stride * views)
    vk.write_descriptor(ds, 0, verts)
    vk.write_descriptor(ds, 1, transforms)
    var packed: Optional[GpuDepthMesh] = None
    var compare = packed_ds != 0
    if compare:
        packed = GpuDepthMesh(vk, pos, indices, vtx, idx)
        vk.write_descriptor(packed_ds, 0, packed.value().positions)
        vk.write_descriptor(packed_ds, 1, transforms)
        if driven:
            vk.write_descriptor(ds, 0, packed.value().positions)
            if compact:
                vk.write_descriptor(packed_ds, 2, merged.value().instance_ids)
        print("mesh", scene, vtx, packed.value().vertices, idx, Int(packed.value().index_type))
    var push = List[UInt32](length=16, fill=0)
    var query = List[UInt64](length=34, fill=0)
    var replay = List[Int]()
    var waits = List[VkSubmit2SemaphoreDesc]()
    if driven:
        replay.append(vk.command_buffers[1])
    var overlap = fused or getenv("FLINT_CULL_OVERLAP") == "1"
    for path in range(6):
        var populated = 0
        for rep in range(-1, reps):
            var wall = Array[Int, 2](fill=0)
            for turn in range(2):
                var mode = (turn + rep + 1 + path + scene) & 1
                # In the overlap experiment charge both paths for recording.
                # Start MAX work as soon as the views are available.
                var before = perf_counter_ns()
                var signal: UInt64 = 0
                if overlap and mode and not fused:
                    c.value().enqueue(args, path * 128, 128)
                    signal = tl.next_value()
                    if not tl.signal_from_max(signal):
                        raise Error("External semaphore signal")
                var cache = driven and mode == 1 and rep >= 0
                var slot = 1 if cache else 0
                var use_instances = compact and mode == 1
                if cache and rep > 0:
                    var done = vk.submit_cmd_buffers2_timeline(replay, waits)
                    if done == 0 or not vk.wait(done):
                        raise Error("Vulkan replay failed")
                    wall[mode] = Int(perf_counter_ns() - before)
                    continue
                if not vk.begin_commands(slot, reusable=cache):
                    raise Error("Command recording failed")
                var recorder = vk.make_command_recorder(slot)
                vk.reset_queries(slot, mode * 17, 17)
                var active_ds = ds
                var active_pipeline = pipeline
                if driven:
                    packed.value().bind_indices(vk, slot)
                    if use_instances:
                        active_pipeline = instance_pipeline
                        active_ds = packed_ds
                elif compare and mode:
                    packed.value().bind_indices(vk, slot)
                    active_ds = packed_ds
                else:
                    vk.bind_index_buffer(slot, ib)
                vk.set_viewport_and_scissor(slot, 0, 0, WIDTH, HEIGHT)
                if rep >= 0:
                    vk.write_timestamp(slot, mode * 17, PIPELINE_TOP)
                if use_instances:
                    merged.value().record(vk, slot, path * 128, 128)
                elif fused and (mode or compare):
                    plan.value().record(vk, slot, path * 128, 128)
                for j in range(2 if rep < 0 else 128):
                    var view = 83 * j if rep < 0 else j
                    var frame = path * 128 + view
                    _ = external_call["memcpy", Int](Int(push.unsafe_ptr()), Int(vp) + 64 * frame, 64)
                    var src = PIPELINE_TRANSFER if depth.layout == LAYOUT_TRANSFER_SRC else DEPTH
                    var acc = (
                        ACCESS_TRANSFER_READ if src == PIPELINE_TRANSFER else ACCESS_DEPTH_ATTACHMENT_WRITE
                    )
                    vk.transition_image(
                        slot,
                        depth,
                        LAYOUT_DEPTH_ATTACHMENT,
                        src,
                        acc,
                        DEPTH,
                        ACCESS_DEPTH_ATTACHMENT_WRITE | ACCESS_DEPTH_ATTACHMENT_READ,
                    )
                    vk.begin_rendering(
                        slot, 0, 0, WIDTH, HEIGHT, False, 0, False, 0, 0, True, depth.view, True, 1.0
                    )
                    vk.bind_graphics_pipeline(slot, active_pipeline, layout, active_ds, push)
                    if use_instances:
                        recorder.draw_indexed_indirect(commands, view * slots * 20, slots)
                    elif fused and (mode or compare):
                        recorder.draw_indexed_indirect(commands, view * draws * 20, draws)
                    elif mode:
                        c.value().record(recorder, args, view)
                    else:
                        var off = frame * stride * 4
                        recorder.draw_indexed_indirect_count(baseline, off + 4, baseline, off, draws)
                    vk.end_rendering(slot)
                    if rep < 0:
                        vk.transition_image(
                            slot,
                            depth,
                            LAYOUT_TRANSFER_SRC,
                            DEPTH,
                            ACCESS_DEPTH_ATTACHMENT_WRITE,
                            PIPELINE_TRANSFER,
                            ACCESS_TRANSFER_READ,
                        )
                        vk.copy_image_to_buffer(
                            slot, depth, readback, WIDTH, HEIGHT, (mode * 2 + j) * 4 * PIXELS
                        )
                        if driven:
                            # Every cached recording must start and end in the
                            # same layout, including right after validation.
                            vk.transition_image(
                                slot, depth, LAYOUT_DEPTH_ATTACHMENT, PIPELINE_TRANSFER, ACCESS_TRANSFER_READ,
                                DEPTH, ACCESS_DEPTH_ATTACHMENT_WRITE | ACCESS_DEPTH_ATTACHMENT_READ,
                            )
                    if rep >= 0 and j % 8 == 7:
                        vk.write_timestamp(slot, mode * 17 + 1 + j // 8)
                if rep < 0:
                    vk.barrier(slot, PIPELINE_TRANSFER, ACCESS_TRANSFER_WRITE, PIPELINE_HOST, ACCESS_HOST_READ)
                    if fused and (mode or compare):
                        vk.barrier(slot, PIPELINE_COMPUTE, ACCESS_SHADER_WRITE, PIPELINE_HOST, ACCESS_HOST_READ)
                # Serial mode charges for fresh compute and queue handoff
                # with pre-recorded draws. Hardware timestamps exclude the wait.
                if not overlap:
                    before = perf_counter_ns()
                var fence: UInt64
                if mode and not fused:
                    if not overlap:
                        c.value().enqueue(args, path * 128, 128)
                        signal = tl.next_value()
                        if not tl.signal_from_max(signal):
                            raise Error("External semaphore signal")
                    fence = vk.submit_with_external_sync(
                        0, wait_semaphore=tl.vk_semaphore, wait_value=signal, wait_stage=PIPELINE_ALL_COMMANDS
                    )
                else:
                    fence = vk.submit(slot)
                if fence == 0 or not vk.wait(fence):
                    raise Error("Depth submit failed")
                wall[mode] = Int(perf_counter_ns() - before)
                if rep < 0 and fused and (mode or compare):
                    var actual = U(unsafe_from_address=commands.cpu_address)
                    if use_instances:
                        verify_instances(plain, actual, merged.value(), path)
                    else:
                        verify_plan(plain, actual, draws, path)
            if rep < 0:
                var a = readback.cpu_address
                if external_call["memcmp", Int32](a, a + 8 * PIXELS, 8 * PIXELS) != 0:
                    raise Error("Depth images differ")
                var pixels = U(unsafe_from_address=a)
                for i in range(2 * PIXELS):
                    if pixels[unsafe_offset=i] != 0x3F800000:
                        populated += 1
                print("depth", scene, path, populated)
            else:
                if not vk.read_queries(0, 34, Int(query.unsafe_ptr())):
                    raise Error("Missing hardware timestamp")
                print("wall", scene, path, rep, wall[0], wall[1])
                for k in range(16):
                    var base = k
                    var comp = 17 + k
                    var a = Int(Float64(query[base + 1] - query[base]) * vk.timestamp_period)
                    var b = Int(Float64(query[comp + 1] - query[comp]) * vk.timestamp_period)
                    if min(a, b) <= 0:
                        raise Error("Invalid hardware timestamp")
                    print("vk", scene, path, rep, k, a, b)
    keep(fixture)
    keep(mesh)
    keep(plans)
    if fused:
        if driven:
            merged.value().close(vk)
        plan.value().close(vk)
        vk.destroy_buffer(commands)
        vk.destroy_buffer(views_buf)
        vk.destroy_buffer(table)
    else:
        args.destroy_vulkan(vk)
    if compare:
        packed.value().close(vk)
    vk.destroy_buffer(verts)
    vk.destroy_buffer(transforms)
    vk.destroy_buffer(ib)
    vk.destroy_buffer(baseline)


def main() raises:
    var args = argv()
    var ctx: Optional[DeviceContext[]] = None
    var policy = getenv("FLINT_INSTANCE_COMPARE")
    var driven = policy == "1" or policy == "auto"
    var bindings = 3 if driven else 2
    var compare = driven or getenv("FLINT_DEPTH_COMPARE") == "1"
    var fused = compare or getenv("FLINT_GPU_PLAN") == "1"
    if not fused:
        ctx = DeviceContext()
    var vk = VulkanGpu()
    if (
        not vk.initialize()
        or not vk.has_dynamic_rendering
        or not vk.has_draw_indirect_count
        or not vk.allocate_command_buffers(2 if driven else 1)
        or not vk.create_query_pool(34)
        or vk.timestamp_period <= 0
    ):
        raise Error("Need Vulkan dynamic rendering, timestamps and drawIndirectCount")
    var tl = SharedGpuTimeline()
    if not fused:
        tl = SharedGpuTimeline.from_vulkan(vk, 0, shared_ctx=ctx.value())
        if not tl.is_synchronized():
            raise Error("Need a MAX GPU that shares memory and a timeline with Vulkan")
    var depth = vk.create_image_2d(
        WIDTH, HEIGHT, FORMAT_D32_SFLOAT, IMAGE_USAGE_DEPTH_ATTACHMENT | IMAGE_USAGE_TRANSFER_SRC
    )
    var readback = vk.create_buffer(PIXELS * 16, local=False, cpu_reads=True)
    var dsl, layout = vk.create_aaa_layouts(bindings, 0, 0, False, 64)
    if depth.view == 0 or readback.cpu_address == 0 or layout == 0:
        raise Error("Depth resources unavailable")
    var pool, ds = vk.allocate_aaa_descriptor_set(dsl, bindings, 0, 0, False)
    var pipeline = vk.create_graphics_pipeline(
        layout,
        vertex_shader(),
        List[UInt32](),
        False,
        0,
        FORMAT_D32_SFLOAT,
        depth_compare=COMPARE_LESS_OR_EQUAL,
    )
    if ds == 0 or pipeline == 0:
        raise Error("Depth pipeline failed")
    var instance_pipeline = 0
    if driven:
        instance_pipeline = vk.create_graphics_pipeline(
            layout, vertex_shader(True), List[UInt32](), False, 0, FORMAT_D32_SFLOAT,
            depth_compare=COMPARE_LESS_OR_EQUAL,
        )
        if instance_pipeline == 0:
            raise Error("Vulkan instance pipeline failed")
    var packed_ds = 0
    var packed_pool = 0
    if compare:
        packed_pool, packed_ds = vk.allocate_aaa_descriptor_set(dsl, bindings, 0, 0, False)
        if packed_ds == 0:
            raise Error("Depth comparison descriptors unavailable")
    for i in range(3, len(args)):
        var scene = Int(String(args[i]))
        var root = String(args[1]) + "/" + String(scene)
        render_scene(
            ctx,
            vk,
            tl,
            depth,
            readback,
            layout,
            pipeline,
            ds,
            packed_ds,
            instance_pipeline,
            read_bytes(root + ".bin"),
            read_bytes(root + ".mesh"),
            read_bytes(root + ".plan") if fused else List[UInt8](),
            scene,
            Int(String(args[2])),
        )
    if compare:
        vk.destroy_aaa_descriptors(packed_pool, 0, 0)
    if driven:
        vk.destroy_pipeline(instance_pipeline)
    vk.destroy_pipeline(pipeline)
    vk.destroy_aaa_descriptors(pool, dsl, layout)
    vk.destroy_buffer(readback)
    vk.destroy_image(depth)
    tl.destroy_vulkan(vk)
    vk.close()
