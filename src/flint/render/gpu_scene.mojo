"""Resident Vulkan compute passes for static draw tables and dynamic geometry.

All work is recorded into the caller's command buffer. Buffers, pipeline
and descriptors must outlive submission. Never update bindings in flight.
"""
from std.benchmark import keep
from std.ffi import external_call
from std.math import isfinite
from std.memory import bitcast
from flint.platform.amdgpu import GpuBuffer
from flint.platform.vulkan import (
    VulkanGpu,
    BUFFER_USAGE_INDEX,
    INDEX_TYPE_UINT16,
    INDEX_TYPE_UINT32,
    PIPELINE_COMPUTE,
    PIPELINE_DRAW_INDIRECT,
    PIPELINE_TRANSFER,
    PIPELINE_VERTEX_SHADER,
    ACCESS_SHADER_READ,
    ACCESS_SHADER_WRITE,
    ACCESS_TRANSFER_WRITE,
    ACCESS_INDIRECT_READ,
)
from flint.render.depth_geometry import depth_geometry
from flint.render.spirv import (
    AaaSpirvModule,
    GROUP_OP_EXCLUSIVE_SCAN,
    GROUP_OP_REDUCE,
    MODEL_GL_COMPUTE,
)

comptime _PUSH = 16


struct GpuDepthMesh(Movable):
    """Immutable position-only geometry for depth or coverage passes.

    The shader reads xyz words at 3 * vertex_index from a storage buffer.
    Preserve globally rebased firstIndex and indexCount and use baseVertex 0.
    Use only where equal positions are interchangeable. Call close after the
    final fence. The original input arrays are only needed during creation.
    """

    var positions: GpuBuffer
    var indices: GpuBuffer
    var index_type: UInt32
    var vertices: Int
    var index_count: Int

    def __init__(
        out self,
        mut vk: VulkanGpu,
        pos: Pointer[UInt32, MutAnyOrigin],
        ids: Pointer[UInt32, MutAnyOrigin],
        vertices: Int,
        count: Int,
        narrow: Bool = True,
    ) raises:
        var packed = depth_geometry(pos, ids, vertices, count, narrow)
        ref xyz = packed[0]
        ref indices = packed[1]
        self.vertices = len(xyz) // 3
        self.index_count = count
        self.index_type = INDEX_TYPE_UINT16 if packed[2] else INDEX_TYPE_UINT32
        self.positions = vk.create_buffer_bda(len(xyz) * 4)
        self.indices = vk.create_buffer_bda(len(indices) * 4, extra_usage=BUFFER_USAGE_INDEX)
        if not self.positions.cpu_address or not self.indices.cpu_address:
            self.close(vk)
            raise Error("Unmapped depth mesh")
        _ = external_call["memcpy", Int](self.positions.cpu_address, Int(xyz.unsafe_ptr()), len(xyz) * 4)
        _ = external_call["memcpy", Int](
            self.indices.cpu_address, Int(indices.unsafe_ptr()), len(indices) * 4
        )
        keep(packed)

    def bind_indices(self, mut vk: VulkanGpu, frame: Int):
        vk.bind_index_buffer(frame, self.indices, index_type=self.index_type)

    def close(mut self, mut vk: VulkanGpu):
        vk.destroy_buffer(self.indices)
        vk.destroy_buffer(self.positions)


struct SceneKernel(Movable):
    """Persistent SPIR-V pipeline with its own immutable descriptor set."""

    var dsl: Int
    var layout: Int
    var pool: Int
    var ds: Int
    var pipeline: Int
    var bindings: Int
    var bound: Int

    def __init__(out self, mut vk: VulkanGpu, code: List[UInt32], bindings: Int) raises:
        if bindings < 1 or bindings > 8:
            raise Error("Expected one to eight storage bindings")
        self.bindings = bindings
        self.bound = 0
        self.dsl, self.layout = vk.create_aaa_layouts(bindings, 0, 0, False, 4 * _PUSH)
        if self.layout == 0:
            raise Error("Scene kernel layout unavailable")
        self.pool, self.ds = vk.allocate_aaa_descriptor_set(self.dsl, bindings, 0, 0, False)
        if self.ds == 0:
            vk.destroy_aaa_descriptors(self.pool, self.dsl, self.layout)
            raise Error("Scene descriptor allocation failed")
        self.pipeline = vk.create_aaa_compute_pipeline(self.layout, code)
        if self.pipeline == 0:
            vk.destroy_aaa_descriptors(self.pool, self.dsl, self.layout)
            raise Error("Scene pipeline compilation failed")

    def bind(mut self, mut vk: VulkanGpu, slot: Int, buffer: GpuBuffer, words: Int) raises:
        if (
            slot < 0
            or slot >= self.bindings
            or words < 1
            or words > buffer.size // 4
            or buffer.vk_buffer == 0
            or self.ds == 0
        ):
            raise Error("Invalid scene storage binding")
        vk.write_descriptor(self.ds, slot, buffer)
        self.bound |= 1 << slot

    def record(self, mut vk: VulkanGpu, frame: Int, params: List[UInt32], count: Int, views: Int = 1) raises:
        if (
            self.pipeline == 0
            or self.bound != (1 << self.bindings) - 1
            or len(params) != _PUSH
            or count < 1
            or count > 65535 * 64
            or views < 1
            or views > 65535
        ):
            raise Error("Invalid scene dispatch")
        vk.dispatch_aaa(frame, self.pipeline, self.layout, self.ds, params, (count + 63) // 64, views)

    def close(mut self, mut vk: VulkanGpu):
        if self.pipeline != 0:
            vk.destroy_pipeline(self.pipeline)
            vk.destroy_aaa_descriptors(self.pool, self.dsl, self.layout)
            self.pipeline = 0
            self.ds = 0


def _at(mut s: AaaSpirvModule, base: UInt32, k: Int) -> UInt32:
    return s.iadd(base, s.uint(UInt32(k)))


def _read(mut s: AaaSpirvModule, b: UInt32, base: UInt32, k: Int) -> UInt32:
    return s.load_float(b, _at(s, base, k))


def draw_plan_shader(instance: Bool = False, compact_visible: Bool = True) -> List[UInt32]:
    """Test the transformed box, choose LOD from projected error and emit
    five-word draws. When `compact_visible=True` (default), stream-compacts ONLY visible
    draws via subgroup ballot+count+elect and emits per-view `draw_count` at binding
    `5 if instance else 3` for `vkCmdDrawIndexedIndirectCount` (zero empty `instanceCount=0` commands!).
    Input layouts match tools/scene_stream/gpu.mjs. The camera origin is
    removed before dot products to retain precision on translated scenes.
    """
    var s = AaaSpirvModule(
        MODEL_GL_COMPUTE, group_width=64, group_height=1, push_words=_PUSH, enable_subgroups=compact_visible
    )
    var table = s.buffer(0)
    var cameras = s.buffer(1)
    var result = s.buffer(2)
    var i = s.invocation_axis(0)
    var v = s.invocation_axis(1)
    var n = s.push_word(0)
    var item = i
    if instance:
        # The last partial workgroup must reach the barrier in full.
        item = s.umin(i, s.isub(n, s.uint(1)))
    else:
        s.return_if(s.uge(i, n))
    var base = s.imul(item, s.uint(20))
    var eye = s.imul(s.iadd(v, s.push_word(1)), s.uint(32))
    var center = Array[UInt32, 3](fill=0)
    var axes = Array[UInt32, 9](fill=0)
    for k in range(3):
        center[k] = s.fsub(_read(s, table, base, k), _read(s, cameras, eye, k))
        for j in range(3):
            axes[3 * j + k] = _read(s, table, base, 4 + 4 * j + k)
    var visible = s.uint(1)
    var near_z = s.float(1)
    for p in range(6):
        var normal = Array[UInt32, 3](fill=0)
        var offset = _read(s, cameras, eye, 7 + 4 * p)
        var dist = s.float(0)
        var mag = s.fabs(offset)
        for k in range(3):
            normal[k] = _read(s, cameras, eye, 4 + 4 * p + k)
            var t = s.fmul(center[k], normal[k])
            dist = s.fadd(dist, t)
            mag = s.fadd(mag, s.fabs(t))
        var radius = s.float(0)
        for a in range(3):
            var dot = s.float(0)
            for k in range(3):
                dot = s.fadd(dot, s.fmul(axes[3 * a + k], normal[k]))
            radius = s.fadd(radius, s.fabs(dot))
        if p == 0:
            near_z = s.nmax(s.float(0.01), s.fsub(dist, radius))
        var pad = s.fma(s.fadd(mag, radius), s.float(1e-6), s.float(0.0001))
        var outside = s.flt(s.fadd(s.fadd(dist, offset), radius), s.fneg(pad))
        visible = s.select_u(outside, s.uint(0), visible)
    var depth = s.select_f(s.fgt(_read(s, cameras, eye, 28), s.float(0)), s.float(1), near_z)
    var threshold = _read(s, cameras, eye, 29)
    var proj = s.fmul(_read(s, table, base, 3), _read(s, cameras, eye, 3))
    var detail = s.logical_or(s.fge(s.float(0), threshold), s.fgt(proj, s.fmul(threshold, depth)))
    var fine = s.logical_and(detail, s.ine(s.load_word(table, _at(s, base, 19)), s.uint(0)))
    var page = s.iadd(base, s.select_u(fine, s.uint(18), s.uint(16)))
    var slot = i
    var slots = n
    var first = i
    if instance:
        var runs = s.buffer(3)
        var ids = s.buffer(4)
        var ptr, flags = s.workgroup_array_u32(64)
        var lane = s.local_axis(0)
        s.store_workgroup_u32(ptr, flags, lane, visible)
        s.workgroup_barrier()
        s.return_if(s.uge(i, n))
        var run = s.imul(i, s.uint(2))
        var length = s.load_word(runs, _at(s, run, 1))
        s.return_if(s.ieq(length, s.uint(0)))
        slot = s.load_word(runs, run)
        slots = s.push_word(2)
        first = s.iadd(s.imul(v, n), i)
        var cursor = s.uvar(s.uint(0))
        var copies = s.uvar(s.uint(0))
        s.begin_loop()
        var j = s.load_u(cursor)
        s.break_if(s.uge(j, length))
        var enabled = s.load_workgroup_u32(ptr, flags, s.iadd(lane, j))
        s.begin_if(s.ine(enabled, s.uint(0)))
        var count = s.load_u(copies)
        s.store_word(ids, s.iadd(first, count), s.iadd(i, j))
        s.store(copies, s.iadd(count, s.uint(1)))
        s.end_if()
        s.store(cursor, s.iadd(j, s.uint(1)))
        s.end_loop()
        visible = s.load_u(copies)
    if compact_visible:
        var counts = s.buffer(5 if instance else 3)
        s.return_if(s.ieq(visible, s.uint(0)))
        # Subgroup stream compaction per view `v` (uniform across 64x1 workgroup!)
        var mask = s.subgroup_ballot(s.bool_true())
        var sg_cnt = s.subgroup_ballot_bit_count(mask, GROUP_OP_REDUCE)
        var sg_off = s.subgroup_ballot_bit_count(mask, GROUP_OP_EXCLUSIVE_SCAN)
        var base_v = s.uvar(s.uint(0))
        s.begin_if(s.subgroup_elect())
        s.store(base_v, s.atomic_add_word(counts, v, sg_cnt))
        s.end_if()
        var out_slot = s.iadd(s.subgroup_broadcast_first(s.load_u(base_v)), sg_off)
        s.begin_if(s.ult(out_slot, slots))
        var dst = s.imul(s.iadd(s.imul(v, slots), out_slot), s.uint(5))
        s.store_word(result, dst, s.load_word(table, _at(s, page, 1)))
        s.store_word(result, _at(s, dst, 1), visible)
        s.store_word(result, _at(s, dst, 2), s.load_word(table, page))
        s.store_word(result, _at(s, dst, 3), s.uint(0))
        s.store_word(result, _at(s, dst, 4), first)
        s.end_if()
        return s.finish()
    var dst = s.imul(s.iadd(s.imul(v, slots), slot), s.uint(5))
    s.store_word(result, dst, s.load_word(table, _at(s, page, 1)))
    s.store_word(result, _at(s, dst, 1), visible)
    s.store_word(result, _at(s, dst, 2), s.load_word(table, page))
    s.store_word(result, _at(s, dst, 3), s.uint(0))
    s.store_word(result, _at(s, dst, 4), first)
    return s.finish()


struct GpuDrawPlan(Movable):
    """Stream-compacted GPU draw plan emitting per-view `draw_counts` for `vkCmdDrawIndexedIndirectCount`
    (zero empty `instanceCount=0` commands submitted to the GPU!).
    Supply globally rebased index ranges and enable drawIndirectFirstInstance.
    With instance=True, the mapped table must stay immutable and draws must
    share a material and pipeline.
    """

    var kernel: SceneKernel
    var draws: Int
    var slots: Int
    var runs: GpuBuffer
    var instance_ids: GpuBuffer
    var draw_counts: GpuBuffer
    var capacity: Int
    var views: Int
    var params: List[UInt32]

    def __init__(
        out self,
        mut vk: VulkanGpu,
        table: GpuBuffer,
        cameras: GpuBuffer,
        output: GpuBuffer,
        draws: Int,
        views: Int,
        capacity: Int,
        instance: Bool = False,
        min_saved: Int = 1,
    ) raises:
        if (
            draws < 1
            or draws > 65535 * 64
            or views < 1
            or views > 0x07FFFFFF
            or capacity < 1
            or capacity > min(views, 65535)
            or draws * capacity > 0xFFFFFFFF // 5
            or output.vk_buffer == table.vk_buffer
            or output.vk_buffer == cameras.vk_buffer
            or min_saved < 1
            or (instance and (not table.cpu_address or not table.vk_buffer or table.size < 80 * draws))
        ):
            raise Error("Invalid draw plan dimensions or alias")
        self.draws = draws
        self.slots = draws
        self.runs = GpuBuffer()
        self.instance_ids = GpuBuffer()
        self.draw_counts = GpuBuffer()
        self.views = views
        self.capacity = capacity
        self.params = List[UInt32](length=_PUSH, fill=0)
        self.params[0] = UInt32(draws)
        var runs = List[UInt32]()
        if instance and draws > min_saved:
            var pages = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=table.cpu_address)
            runs.resize(2 * draws, 0)
            var i = 0
            self.slots = 0
            while i < draws:
                var end = i + 1
                var a = i * 20 + 16
                while (
                    end < draws and end % 64 != 0
                    and pages[unsafe_offset=a + 3] == 0
                    and pages[unsafe_offset=end * 20 + 19] == 0
                    and pages[unsafe_offset=a] == pages[unsafe_offset=end * 20 + 16]
                    and pages[unsafe_offset=a + 1] == pages[unsafe_offset=end * 20 + 17]
                ):
                    end += 1
                for j in range(i, end):
                    runs[2 * j] = UInt32(self.slots)
                    runs[2 * j + 1] = UInt32(end - i if i == j else 0)
                self.slots += 1
                i = end
            if draws - self.slots < min_saved:
                self.slots = draws
        var compact = self.slots < draws
        self.kernel = SceneKernel(vk, draw_plan_shader(compact, compact_visible=True), 6 if compact else 4)
        try:
            self.kernel.bind(vk, 0, table, 20 * draws)
            self.kernel.bind(vk, 1, cameras, 32 * views)
            self.draw_counts = vk.create_buffer(max(4096, 4 * capacity), local=True)
            if not self.draw_counts.vk_buffer:
                raise Error("Draw count buffer unavailable")
            if compact:
                self.runs = vk.create_buffer(8 * draws, local=False)
                self.instance_ids = vk.create_buffer(4 * draws * capacity, local=False, cpu_reads=True)
                if not self.runs.cpu_address or not self.instance_ids.cpu_address:
                    raise Error("Instance buffers unavailable")
                self.kernel.bind(vk, 3, self.runs, 2 * draws)
                self.kernel.bind(vk, 4, self.instance_ids, draws * capacity)
                self.kernel.bind(vk, 5, self.draw_counts, capacity)
                _ = external_call["memcpy", Int](self.runs.cpu_address, Int(runs.unsafe_ptr()), draws * 8)
                keep(runs)
                self.params[2] = UInt32(self.slots)
            else:
                self.kernel.bind(vk, 3, self.draw_counts, capacity)
            self.kernel.bind(vk, 2, output, 5 * self.slots * capacity)
        except e:
            self.close(vk)
            raise e

    def record(mut self, mut vk: VulkanGpu, frame: Int, start: Int, count: Int) raises:
        if start < 0 or count < 1 or count > self.capacity or start > self.views - count:
            raise Error("Camera selection outside resident views")
        vk.fill_buffer(frame, self.draw_counts, 0, count * 4, 0)
        vk.barrier(frame, PIPELINE_TRANSFER, ACCESS_TRANSFER_WRITE, PIPELINE_COMPUTE, ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
        self.params[1] = UInt32(start)
        self.kernel.record(vk, frame, self.params, self.draws, count)
        var stage = PIPELINE_DRAW_INDIRECT
        var access = ACCESS_INDIRECT_READ
        if self.instance_ids.vk_buffer != 0:
            stage |= PIPELINE_VERTEX_SHADER
            access |= ACCESS_SHADER_READ
        vk.barrier(frame, PIPELINE_COMPUTE, ACCESS_SHADER_WRITE, stage, access)

    def draw_indexed_indirect_count(self, mut vk: VulkanGpu, frame: Int, view_index: Int, output: GpuBuffer):
        """Issues `vkCmdDrawIndexedIndirectCount` using the GPU-compacted visible draw count for `view_index`."""
        vk.draw_indexed_indirect_count(
            frame,
            output,
            view_index * self.slots * 20,
            self.draw_counts,
            view_index * 4,
            self.slots,
            20,
        )

    def close(mut self, mut vk: VulkanGpu):
        self.kernel.close(vk)
        if self.draw_counts.vk_buffer:
            vk.destroy_buffer(self.draw_counts)
        if self.instance_ids.vk_buffer:
            vk.destroy_buffer(self.instance_ids)
        if self.runs.vk_buffer:
            vk.destroy_buffer(self.runs)


def _neighbors(
    mut s: AaaSpirvModule, i: UInt32, x: UInt32, y: UInt32, w: UInt32, h: UInt32
) -> Array[UInt32, 4]:
    var one = s.uint(1)
    # Clamp edges to the center cell, giving a zero-flux boundary.
    return [
        s.select_u(s.ieq(x, s.uint(0)), i, s.isub(i, one)),
        s.select_u(s.uge(s.iadd(x, one), w), i, s.iadd(i, one)),
        s.select_u(s.ieq(y, s.uint(0)), i, s.isub(i, w)),
        s.select_u(s.uge(s.iadd(y, one), h), i, s.iadd(i, w)),
    ]


def field_shader() -> List[UInt32]:
    """Procedural terrain, explicit thermal diffusion and damped waves.
    Separate read/write fields avoid races between adjacent grid cells.
    State is terrain height, water displacement, vertical velocity, spare.
    """
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=64, group_height=1, push_words=_PUSH)
    var src = s.buffer(0)
    var dst = s.buffer(1)
    var i = s.invocation_axis(0)
    var w = s.push_word(0)
    var h = s.push_word(1)
    s.return_if(s.uge(i, s.imul(w, h)))
    var x = s.umod(i, w)
    var y = s.udiv(i, w)
    var fx = s.float_from_uint(x)
    var fy = s.float_from_uint(y)
    var base = s.imul(i, s.uint(4))
    var zero = s.float(0)
    var reset = s.ine(s.push_word(12), s.uint(0))
    var dx = s.fsub(fx, s.push_float(9))
    var dy = s.fsub(fy, s.push_float(10))
    var r = s.push_float(11)
    var a = s.nmax(zero, s.fsub(s.float(1), s.fdiv(s.fma(dx, dx, s.fmul(dy, dy)), s.fmul(r, r))))
    var pulse = s.fmul(s.push_float(8), s.fmul(a, a))
    # Reset is uniform across the grid. Only the first step evaluates the
    # procedural seed, and it never reads the uninitialized input surface.
    s.begin_if(reset)
    var seed = s.push_float(13)
    var ridge = s.fmul(
        s.fsin(s.fma(fx, s.float(0.173), seed)), s.fcos(s.fsub(s.fmul(fy, s.float(0.121)), seed))
    )
    var hills = s.fsin(s.fma(s.fadd(fx, fy), s.float(0.043), seed))
    var height = s.fmul(s.push_float(14), s.fma(ridge, s.float(0.35), s.fmul(hills, s.float(0.65))))
    s.store_float(dst, base, height)
    s.store_float(dst, _at(s, base, 1), pulse)
    s.store_float(dst, _at(s, base, 2), zero)
    s.begin_else()
    var neighbors = _neighbors(s, i, x, y, w, h)
    var lap = Array[UInt32, 2](fill=0)
    for k in range(2):
        lap[k] = s.fmul(_read(s, src, base, k), s.float(-4))
        for j in range(4):
            lap[k] = s.fadd(lap[k], _read(s, src, s.imul(neighbors[j], s.uint(4)), k))
    var dt = s.push_float(3)
    var factor = s.fdiv(s.push_float(4), s.push_float(2))
    var force = s.fmul(s.fmul(factor, factor), lap[1])
    var drag = s.nmax(zero, s.fsub(s.float(1), s.fmul(dt, s.push_float(6))))
    var vel = s.fmul(s.fma(force, dt, _read(s, src, base, 2)), drag)
    var land = s.fma(lap[0], s.push_float(5), _read(s, src, base, 0))
    var wave = s.fma(vel, dt, _read(s, src, base, 1))
    s.store_float(dst, base, land)
    s.store_float(dst, _at(s, base, 1), s.fadd(wave, pulse))
    s.store_float(dst, _at(s, base, 2), vel)
    s.end_if()
    s.store_float(dst, _at(s, base, 3), zero)
    return s.finish()


def grid_mesh_shader() -> List[UInt32]:
    """Generate terrain and water vertex streams plus shared uint32 topology.
    Vertices store position.xyz, u, normal.xyz, v. Index generation is optional.
    """
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=64, group_height=1, push_words=_PUSH)
    var src = s.buffer(0)
    var land = s.buffer(1)
    var water = s.buffer(2)
    var index = s.buffer(3)
    var i = s.invocation_axis(0)
    var w = s.push_word(0)
    var h = s.push_word(1)
    var pitch = s.push_float(2)
    s.return_if(s.uge(i, s.imul(w, h)))
    var x = s.umod(i, w)
    var y = s.udiv(i, w)
    var xmax = s.isub(w, s.uint(1))
    var ymax = s.isub(h, s.uint(1))
    var neighbors = _neighbors(s, i, x, y, w, h)
    var q = s.imul(i, s.uint(8))
    for k in range(2):
        var dst = land if k == 0 else water
        var samples = Array[UInt32, 4](fill=0)
        for j in range(4):
            samples[j] = _read(s, src, s.imul(neighbors[j], s.uint(4)), k)
        var dx = s.fsub(samples[0], samples[1])
        var dz = s.fsub(samples[2], samples[3])
        var dy = s.fmul(s.float(2), pitch)
        var norm = s.fsqrt(s.fma(dx, dx, s.fma(dy, dy, s.fmul(dz, dz))))
        var height = _read(s, src, s.imul(i, s.uint(4)), k)
        if k == 1:
            height = s.fadd(height, s.push_float(7))
        s.store_float(dst, q, s.fmul(s.float_from_uint(x), pitch))
        s.store_float(dst, _at(s, q, 1), height)
        s.store_float(dst, _at(s, q, 2), s.fmul(s.float_from_uint(y), pitch))
        s.store_float(dst, _at(s, q, 3), s.fdiv(s.float_from_uint(x), s.float_from_uint(xmax)))
        s.store_float(dst, _at(s, q, 4), s.fdiv(dx, norm))
        s.store_float(dst, _at(s, q, 5), s.fdiv(dy, norm))
        s.store_float(dst, _at(s, q, 6), s.fdiv(dz, norm))
        s.store_float(dst, _at(s, q, 7), s.fdiv(s.float_from_uint(y), s.float_from_uint(ymax)))
    s.return_if(s.logical_or(s.ieq(s.push_word(15), s.uint(0)), s.logical_or(s.uge(x, xmax), s.uge(y, ymax))))
    var at = s.imul(s.iadd(x, s.imul(y, xmax)), s.uint(6))
    var b = s.iadd(i, w)
    var ids: Array[UInt32, 6] = [i, b, _at(s, i, 1), _at(s, i, 1), b, _at(s, b, 1)]
    for j in range(6):
        s.store_word(index, _at(s, at, j), ids[j])
    return s.finish()


def surface_particles_shader() -> List[UInt32]:
    """Integrate particles against the current surface, without a depth readback.
    Particle rows are pos/life, velocity/size, color/seed. Push words 0..3
    hold width, height, cell spacing and dt, 4..7 count, gravity, bounce and
    sea level, 8..10 emitter position. Grid sampling is clamped at the edges.
    """
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=64, group_height=1, push_words=_PUSH)
    var field = s.buffer(0)
    var particles = s.buffer(1)
    var i = s.invocation_axis(0)
    s.return_if(s.uge(i, s.push_word(4)))
    var at = s.imul(i, s.uint(12))
    var dt = s.push_float(3)
    var life = s.fsub(_read(s, particles, at, 3), dt)
    var spawn = s.fge(s.float(0), life)
    var phi = s.fmul(s.float_from_uint(i), s.float(2.399963))
    var pos = Array[UInt32, 3](fill=0)
    var vel = Array[UInt32, 3](fill=0)
    var launch: Array[UInt32, 3] = [s.fcos(phi), s.float(2), s.fsin(phi)]
    for k in range(3):
        vel[k] = _read(s, particles, at, k + 4)
        if k == 1:
            vel[k] = s.fma(s.push_float(5), dt, vel[k])
        pos[k] = s.select_f(spawn, s.push_float(8 + k), s.fma(dt, vel[k], _read(s, particles, at, k)))
        vel[k] = s.select_f(spawn, launch[k], vel[k])
    var cell = Array[UInt32, 2](fill=0)
    for k in range(2):
        var grid = s.fdiv(pos[k * 2], s.push_float(2))
        var last = s.float_from_uint(s.isub(s.push_word(k), s.uint(1)))
        cell[k] = s.uint_from_float(s.nclamp(grid, s.float(0), last))
    var q = s.imul(s.iadd(cell[0], s.imul(cell[1], s.push_word(0))), s.uint(4))
    var floor = s.nmax(_read(s, field, q, 0), s.fadd(_read(s, field, q, 1), s.push_float(7)))
    vel[1] = s.select_f(s.flt(pos[1], floor), s.fmul(s.fabs(vel[1]), s.push_float(6)), vel[1])
    pos[1] = s.nmax(pos[1], floor)
    for k in range(3):
        s.store_float(particles, _at(s, at, k), pos[k])
        s.store_float(particles, _at(s, at, k + 4), vel[k])
    s.store_float(particles, _at(s, at, 3), s.select_f(spawn, s.float(3), life))
    return s.finish()


def pose_shader() -> List[UInt32]:
    """Sample two frames of a resident clip once per bone. The palette contains
    column-major skin matrices (global pose times inverse bind). Push words
    are bone count, frame A, frame B, fraction. Use rigid/uniform joint scale.
    """
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=64, group_height=1, push_words=_PUSH)
    var clip = s.buffer(0)
    var palette = s.buffer(1)
    var i = s.invocation_axis(0)
    var stride = s.imul(s.push_word(0), s.uint(16))
    s.return_if(s.uge(i, stride))
    var a = s.load_float(clip, s.iadd(i, s.imul(stride, s.push_word(1))))
    var b = s.load_float(clip, s.iadd(i, s.imul(stride, s.push_word(2))))
    s.store_float(palette, i, s.fma(s.fsub(b, a), s.push_float(3), a))
    return s.finish()


def resident_skin_shader() -> List[UInt32]:
    """Four-weight LBS. Rest vertices are pos/u, normal/v, four uint32 joints
    and normalized weights. Output matches grid_mesh_shader. Push words 0
    and 1 specify the vertex and bone counts.
    """
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=64, group_height=1, push_words=_PUSH)
    var rest = s.buffer(0)
    var bones = s.buffer(1)
    var out = s.buffer(2)
    var i = s.invocation_axis(0)
    s.return_if(s.uge(i, s.push_word(0)))
    var base = s.imul(i, s.uint(16))
    var dst = s.imul(i, s.uint(8))
    var blend = Array[UInt32, 12](fill=s.float(0))
    for j in range(4):
        var joint = s.umin(s.load_word(rest, _at(s, base, 8 + j)), s.isub(s.push_word(1), s.uint(1)))
        var addr = s.imul(joint, s.uint(16))
        var weight = _read(s, rest, base, 12 + j)
        for k in range(12):
            var m = _read(s, bones, addr, (k // 3) * 4 + k % 3)
            blend[k] = s.fma(m, weight, blend[k])
    var normal = Array[UInt32, 3](fill=s.float(0))
    var length_sq = s.float(1e-20)
    for k in range(3):
        var pos = blend[9 + k]
        for l in range(3):
            pos = s.fma(blend[3 * l + k], _read(s, rest, base, l), pos)
            normal[k] = s.fma(blend[3 * l + k], _read(s, rest, base, l + 4), normal[k])
        length_sq = s.fma(normal[k], normal[k], length_sq)
        s.store_float(out, _at(s, dst, k), pos)
    var length = s.fsqrt(length_sq)
    for k in range(3):
        s.store_float(out, _at(s, dst, 4 + k), s.fdiv(normal[k], length))
    for k in range(2):
        s.store_float(out, _at(s, dst, 3 + 4 * k), _read(s, rest, base, 3 + 4 * k))
    return s.finish()


# Vulkan vertex input stage, index and vertex-attribute read access.
comptime _VERTEX_INPUT = 0x4
comptime _INPUT_READ = UInt32(0x2 | 0x4)


def _publish(mut vk: VulkanGpu, frame: Int):
    vk.barrier(
        frame,
        PIPELINE_COMPUTE,
        ACCESS_SHADER_WRITE,
        PIPELINE_COMPUTE | PIPELINE_VERTEX_SHADER | _VERTEX_INPUT,
        ACCESS_SHADER_READ | ACCESS_SHADER_WRITE | _INPUT_READ,
    )


def _bits(value: Float32) -> UInt32:
    return bitcast[DType.uint32](value)


def _unique(handles: List[Int]) raises:
    for i in range(len(handles)):
        if handles[i] == 0:
            raise Error("Missing scene buffer")
        for j in range(i):
            if handles[j] == handles[i]:
                raise Error("Aliased scene buffers")


struct GpuSurface(Movable):
    """Two persistent simulation states and one shared pair of meshes.

    Caller owns buffers and synchronization across queue submissions.
    Each state is four words per cell. Terrain and water need eight each,
    indices need six per quad, and particles need twelve per slot. Initialize
    particles with finite state (zero starts a fresh particle). Vertex/index
    buffers must be allocated with their corresponding Vulkan usage flags.
    """

    var kernels: List[SceneKernel]
    var params: List[UInt32]
    var particle_params: List[UInt32]
    var count: Int
    var particles: Int
    var front: Int
    var first: Bool

    def __init__(
        out self,
        mut vk: VulkanGpu,
        width: Int,
        height: Int,
        spacing: Float32,
        a: GpuBuffer,
        b: GpuBuffer,
        terrain: GpuBuffer,
        water: GpuBuffer,
        indices: GpuBuffer,
        pool: GpuBuffer,
        particle_count: Int,
        seed: Float32 = 0,
        amplitude: Float32 = 2,
    ) raises:
        if (
            width < 2
            or height < 2
            or width > 65535 * 64 // height
            or particle_count < 0
            or particle_count > 65535 * 64
            or not isfinite(spacing)
            or spacing <= 0
            or not isfinite(seed)
            or not isfinite(amplitude)
        ):
            raise Error("Invalid surface dimensions")
        var buffers: List[Int] = [
            a.vk_buffer,
            b.vk_buffer,
            terrain.vk_buffer,
            water.vk_buffer,
            indices.vk_buffer,
        ]
        if particle_count:
            buffers.append(pool.vk_buffer)
        _unique(buffers)
        self.count = width * height
        self.particles = particle_count
        self.front = 0
        self.first = True
        self.params = List[UInt32](length=_PUSH, fill=0)
        self.params[0] = UInt32(width)
        self.params[1] = UInt32(height)
        self.params[2] = _bits(spacing)
        self.params[13] = _bits(seed)
        self.params[14] = _bits(amplitude)
        self.particle_params = self.params.copy()
        self.particle_params[4] = UInt32(particle_count)
        self.kernels = List[SceneKernel]()
        try:
            # One descriptor set per direction. Recording multiple steps never
            # changes descriptors already referenced by an earlier dispatch.
            for d in range(2):
                self.kernels.append(SceneKernel(vk, field_shader(), 2))
                self.kernels.append(SceneKernel(vk, grid_mesh_shader(), 4))
                if self.particles:
                    self.kernels.append(SceneKernel(vk, surface_particles_shader(), 2))
                var j = d * (3 if self.particles else 2)
                self.kernels[j].bind(vk, 0, a if d == 0 else b, 4 * self.count)
                self.kernels[j].bind(vk, 1, b if d == 0 else a, 4 * self.count)
                self.kernels[j + 1].bind(vk, 0, b if d == 0 else a, 4 * self.count)
                self.kernels[j + 1].bind(vk, 1, terrain, 8 * self.count)
                self.kernels[j + 1].bind(vk, 2, water, 8 * self.count)
                self.kernels[j + 1].bind(vk, 3, indices, 6 * (width - 1) * (height - 1))
                if self.particles:
                    self.kernels[j + 2].bind(vk, 0, b if d == 0 else a, 4 * self.count)
                    self.kernels[j + 2].bind(vk, 1, pool, particle_count * 12)
        except e:
            self.close(vk)
            raise e

    def record(
        mut self,
        mut vk: VulkanGpu,
        frame: Int,
        dt: Float32,
        speed: Float32 = 3,
        relax: Float32 = 0,
        drag: Float32 = 0.4,
        level: Float32 = 0,
        pulse: Float32 = 0,
        px: Float32 = 0,
        py: Float32 = 0,
        radius: Float32 = 3,
        reset: Bool = False,
        gravity: Float32 = -9.81,
        bounce: Float32 = 0.35,
        emitter_x: Float32 = 0,
        emitter_y: Float32 = 1,
        emitter_z: Float32 = 0,
    ) raises:
        """Use a fixed simulation step. Pulse centers and radius are in cells.
        Relaxation is a fraction per step. The wave stability limit is 0.7.
        """
        var inputs: Array[Float32, 14] = [
            dt,
            speed,
            relax,
            drag,
            level,
            pulse,
            px,
            py,
            radius,
            gravity,
            bounce,
            emitter_x,
            emitter_y,
            emitter_z,
        ]
        for value in inputs:
            if not isfinite(value):
                raise Error("Nonfinite surface parameter")
        if (
            not len(self.kernels)
            or dt < 0
            or speed < 0
            or speed * dt > 0.7 * bitcast[DType.float32](self.params[2])
            or relax < 0
            or relax > 0.25
            or drag < 0
            or radius <= 0
            or bounce < 0
            or bounce > 1
        ):
            raise Error("Invalid or unstable surface step")
        for k in range(9):
            self.params[3 + k] = _bits(inputs[k])
        self.params[12] = UInt32(reset or self.first)
        self.params[15] = UInt32(self.first)
        var j = self.front * (3 if self.particles else 2)
        self.kernels[j].record(vk, frame, self.params, self.count)
        vk.pass_barrier(frame)
        self.kernels[j + 1].record(vk, frame, self.params, self.count)
        if self.particles:
            self.particle_params[3] = _bits(dt)
            self.particle_params[5] = _bits(gravity)
            self.particle_params[6] = _bits(bounce)
            self.particle_params[7] = _bits(level)
            self.particle_params[8] = _bits(emitter_x)
            self.particle_params[9] = _bits(emitter_y)
            self.particle_params[10] = _bits(emitter_z)
            self.kernels[j + 2].record(vk, frame, self.particle_params, self.particles)
        _publish(vk, frame)
        self.front = 1 - self.front
        self.first = False

    def close(mut self, mut vk: VulkanGpu):
        for i in range(len(self.kernels)):
            self.kernels[i].close(vk)
        self.kernels.clear()


struct GpuSkinClip(Movable):
    """Frame-major baked palette clip. Sample and skin on the graphics queue."""

    var sample: SceneKernel
    var skin: SceneKernel
    var pose_params: List[UInt32]
    var skin_params: List[UInt32]
    var frames: Int
    var bones: Int
    var vertices: Int

    def __init__(
        out self,
        mut vk: VulkanGpu,
        frames: Int,
        bones: Int,
        vertices: Int,
        clip: GpuBuffer,
        palette: GpuBuffer,
        rest: GpuBuffer,
        output: GpuBuffer,
    ) raises:
        if (
            frames < 1
            or bones < 1
            or bones > 65535 * 4
            or frames > 0xFFFFFFFF // 16 // bones
            or vertices < 1
            or vertices > 65535 * 64
        ):
            raise Error("Invalid clip dimensions")
        _unique([clip.vk_buffer, palette.vk_buffer, rest.vk_buffer, output.vk_buffer])
        self.frames = frames
        self.bones = bones
        self.vertices = vertices
        self.pose_params = List[UInt32](length=_PUSH, fill=0)
        self.skin_params = List[UInt32](length=_PUSH, fill=0)
        self.pose_params[0] = UInt32(bones)
        self.skin_params[0] = UInt32(vertices)
        self.skin_params[1] = UInt32(bones)
        self.sample = SceneKernel(vk, pose_shader(), 2)
        try:
            self.skin = SceneKernel(vk, resident_skin_shader(), 3)
        except e:
            self.sample.close(vk)
            raise e
        try:
            self.sample.bind(vk, 0, clip, 16 * bones * frames)
            self.sample.bind(vk, 1, palette, 16 * bones)
            self.skin.bind(vk, 0, rest, 16 * vertices)
            self.skin.bind(vk, 1, palette, 16 * bones)
            self.skin.bind(vk, 2, output, 8 * vertices)
        except e:
            self.close(vk)
            raise e

    def record(mut self, mut vk: VulkanGpu, frame: Int, a: Int, b: Int, weight: Float32) raises:
        if (
            a < 0
            or b < 0
            or a >= self.frames
            or b >= self.frames
            or not isfinite(weight)
            or weight < 0
            or weight > 1
        ):
            raise Error("Invalid animation sample")
        self.pose_params[1] = UInt32(a)
        self.pose_params[2] = UInt32(b)
        self.pose_params[3] = _bits(weight)
        self.sample.record(vk, frame, self.pose_params, 16 * self.bones)
        vk.pass_barrier(frame)
        self.skin.record(vk, frame, self.skin_params, self.vertices)
        _publish(vk, frame)

    def close(mut self, mut vk: VulkanGpu):
        self.skin.close(vk)
        self.sample.close(vk)
