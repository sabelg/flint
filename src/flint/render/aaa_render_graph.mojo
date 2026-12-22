"""Milestone 4 (`V15`): Declarative `VK_KHR_synchronization2` `AaaRenderGraph`,
`OffsetAllocator` Transient Memory Aliasing, Async Compute Queue Scheduling &
Zero-Hitch Mip/Meshlet Residency Streaming (`aaa_render_graph.mojo`).
"""
from std.ffi import external_call
from flint.core.offset_allocator import OffsetAllocation, OffsetAllocator
from flint.platform.vulkan import (
    ACCESS_COLOR_ATTACHMENT_WRITE,
    ACCESS_DEPTH_ATTACHMENT_READ,
    ACCESS_DEPTH_ATTACHMENT_WRITE,
    ACCESS_INDIRECT_READ,
    ACCESS_MEMORY_READ,
    ACCESS_MEMORY_WRITE,
    ACCESS_SHADER_READ,
    ACCESS_SHADER_WRITE,
    ACCESS_TRANSFER_WRITE,
    ASPECT_COLOR,
    ASPECT_DEPTH,
    CommandRecorder,
    FORMAT_BC5_UNORM,
    FORMAT_BC6H_UFLOAT,
    FORMAT_BC7_SRGB,
    FORMAT_BC7_UNORM,
    FORMAT_D32_SFLOAT,
    FORMAT_R16G16B16A16_SFLOAT,
    FORMAT_R8_UNORM,
    FORMAT_R8G8B8A8_UNORM,
    IMAGE_USAGE_SAMPLED,
    IMAGE_USAGE_TRANSFER_TARGET,
    LAYOUT_COLOR_ATTACHMENT,
    LAYOUT_DEPTH_ATTACHMENT,
    LAYOUT_GENERAL,
    LAYOUT_SHADER_READ_ONLY,
    LAYOUT_TRANSFER_TARGET,
    LAYOUT_UNDEFINED,
    PIPELINE_ALL_COMMANDS,
    PIPELINE_BOTTOM,
    PIPELINE_COLOR_ATTACHMENT_OUTPUT,
    PIPELINE_COMPUTE,
    PIPELINE_DRAW_INDIRECT,
    PIPELINE_EARLY_FRAGMENT_TESTS,
    PIPELINE_FRAGMENT_SHADER,
    PIPELINE_LATE_FRAGMENT_TESTS,
    PIPELINE_TOP,
    PIPELINE_TRANSFER,
    VK_QUEUE_FAMILY_IGNORED,
    VkBarrierBatch,
    VkMemReq,
    VulkanGpu,
    VulkanImage,
)
from flint.render.aaa_pass_staging import (
    AsyncStagingRingTracker,
    FRAMES_IN_FLIGHT,
    LinearStagingRing,
)

comptime RG_QUEUE_GRAPHICS: Int = 0
comptime RG_QUEUE_ASYNC_COMPUTE: Int = 1
comptime RG_QUEUE_MAX_COMPUTE: Int = 2  # External MAX GPU Tensor-Core compute queue (`SharedGpuTimeline`)

comptime RG_USAGE_COMPUTE_READ: Int = 0
comptime RG_USAGE_COMPUTE_WRITE: Int = 1
comptime RG_USAGE_INDIRECT_ARGS: Int = 2
comptime RG_USAGE_COLOR_ATT_WRITE: Int = 3
comptime RG_USAGE_DEPTH_ATT_WRITE: Int = 4
comptime RG_USAGE_FRAGMENT_READ: Int = 5
comptime RG_USAGE_MAX_READ: Int = 6
comptime RG_USAGE_MAX_WRITE: Int = 7

comptime RG_UNIT_BYTES: Int = 256


@always_inline
def _rg_lcm_unit(al_b: Int) -> Int:
    """Computes `lcm(RG_UNIT_BYTES, al_b)` with overflow guard (`0` on invalid/overflow)."""
    if al_b <= 0:
        return 0
    var g_a = RG_UNIT_BYTES
    var g_b = al_b
    while g_b != 0:
        var g_t = g_a % g_b
        g_a = g_b
        g_b = g_t
    var factor = RG_UNIT_BYTES // g_a
    if al_b > Int.MAX // factor:
        return 0
    return factor * al_b


@fieldwise_init
struct ResourceVersion(Copyable, ImplicitlyCopyable, Movable):
    """SSA-versioned handle to a render graph resource `(resource_id, version)`."""
    var resource_id: Int
    var version: Int


@fieldwise_init
struct RgSsaEdge(Copyable, ImplicitlyCopyable, Movable):
    """Directed dependency edge in the compiled SSA render graph DAG."""
    var producer_pass: Int
    var consumer_pass: Int
    var resource_id: Int
    var version: Int
    var is_anti_dep: Bool


struct RgDynamicRenderingMergeGroup(Copyable, Movable):
    """Adjacent graphics passes sharing identical color/depth targets eligible for a single dynamic-rendering scope."""
    var group_id: Int
    var pass_indices: List[Int]
    var shared_color_rids: List[Int]
    var shared_depth_rid: Int

    def __init__(out self, group_id: Int = 0):
        self.group_id = group_id
        self.pass_indices = List[Int]()
        self.shared_color_rids = List[Int]()
        self.shared_depth_rid = -1


struct RgResourceDesc(Copyable, Movable):
    var name: String
    var size_bytes: Int
    var alignment_bytes: Int
    var memory_type_bits: UInt32
    var transient: Bool
    var is_image: Bool
    var exported: Bool
    var current_version: Int
    var first_pass: Int
    var last_pass: Int
    var aliased_offset_bytes: Int
    var vk_buffer: Int
    var bind_offset: Int
    var bind_size: Int
    var vk_image: Int
    var concurrent_sharing: Bool
    var image_aspect: UInt32
    var image_mip_levels: UInt32
    var image_layers: UInt32
    var image_layout: UInt32

    def __init__(
        out self,
        name: String,
        size_bytes: Int,
        transient: Bool = True,
        is_image: Bool = False,
        alignment_bytes: Int = RG_UNIT_BYTES,
        memory_type_bits: UInt32 = 0xFFFFFFFF,
        exported: Bool = False,
    ):
        self.name = name
        self.size_bytes = max(RG_UNIT_BYTES, size_bytes)
        self.alignment_bytes = max(1, alignment_bytes)
        self.memory_type_bits = memory_type_bits
        self.transient = transient
        self.is_image = is_image
        self.exported = exported
        self.current_version = 0
        self.first_pass = 999999
        self.last_pass = -1
        self.aliased_offset_bytes = 0
        self.vk_buffer = 0
        self.bind_offset = 0
        self.bind_size = 0
        self.vk_image = 0
        self.concurrent_sharing = False
        self.image_aspect = ASPECT_COLOR
        self.image_mip_levels = 1
        self.image_layers = 1
        self.image_layout = LAYOUT_UNDEFINED


@fieldwise_init
struct GpuBufferRegion(Copyable, Movable):
    """Named word-addressed sub-allocation inside a GPU storage buffer (`GpuBufferLayout`)."""
    var name: String
    var offset_words: Int
    var size_words: Int

    def end_words(self) -> Int:
        return self.offset_words + self.size_words


struct GpuBufferLayout(Copyable, Movable):
    """Centralized bounds-checked GPU storage buffer sub-allocator (32-bit word granularity).

    Eliminates manual `1024 + max_pix * N` magic offsets by tracking every reserved sub-region,
    enforcing 64-word alignment by default, verifying zero pairwise overlap between regions,
    and asserting the total footprint fits inside the allocated Vulkan buffer size.
    """
    var buffer_name: String
    var regions: List[GpuBufferRegion]
    var cursor_words: Int

    def __init__(out self, buffer_name: String = "gpu_ssbo"):
        self.buffer_name = buffer_name
        self.regions = List[GpuBufferRegion]()
        self.cursor_words = 0

    def reset(mut self):
        self.regions.clear()
        self.cursor_words = 0

    def reserve(mut self, name: String, size_words: Int, align_words: Int = 64) -> Int:
        """Reserve `size_words` words after the current cursor aligned up to `align_words`."""
        var al = max(1, align_words)
        var sz = max(0, size_words)
        var off = ((self.cursor_words + al - 1) // al) * al
        self.regions.append(GpuBufferRegion(name, off, sz))
        var end_w = off + sz
        if end_w > self.cursor_words:
            self.cursor_words = end_w
        return off

    def reserve_fixed(mut self, name: String, offset_words: Int, size_words: Int) raises -> Int:
        """Reserve a fixed `[offset_words .. offset_words + size_words)` region with overlap validation."""
        if offset_words < 0 or size_words < 0:
            raise Error(
                "GpuBufferLayout(" + self.buffer_name + "): invalid negative region '" + name + "'"
            )
        var end_w = offset_words + size_words
        for i in range(len(self.regions)):
            var r = self.regions[i].copy()
            if r.size_words > 0 and size_words > 0:
                if offset_words < r.end_words() and end_w > r.offset_words:
                    raise Error(
                        "GpuBufferLayout("
                        + self.buffer_name
                        + "): region '"
                        + name
                        + "' ["
                        + String(offset_words)
                        + ".."
                        + String(end_w)
                        + ") collides with '"
                        + r.name
                        + "' ["
                        + String(r.offset_words)
                        + ".."
                        + String(r.end_words())
                        + ")"
                    )
        self.regions.append(GpuBufferRegion(name, offset_words, size_words))
        if end_w > self.cursor_words:
            self.cursor_words = end_w
        return offset_words

    def find_offset(self, name: String) -> Int:
        """Look up the word offset of a named region (`-1` if not reserved)."""
        for i in range(len(self.regions)):
            if self.regions[i].name == name:
                return self.regions[i].offset_words
        return -1

    def total_words(self) -> Int:
        return self.cursor_words

    def total_bytes(self) -> Int:
        return self.cursor_words * 4

    def has_overlaps(self) -> Bool:
        """Returns True if any two non-empty reserved regions overlap."""
        var n = len(self.regions)
        for i in range(n):
            if self.regions[i].size_words <= 0:
                continue
            var a0 = self.regions[i].offset_words
            var a1 = self.regions[i].end_words()
            for j in range(i + 1, n):
                if self.regions[j].size_words <= 0:
                    continue
                var b0 = self.regions[j].offset_words
                var b1 = self.regions[j].end_words()
                if a0 < b1 and a1 > b0:
                    return True
        return False

    def assert_no_overlaps(self) raises:
        """Raise an error if any two reserved regions overlap."""
        var n = len(self.regions)
        for i in range(n):
            if self.regions[i].size_words <= 0:
                continue
            var a0 = self.regions[i].offset_words
            var a1 = self.regions[i].end_words()
            for j in range(i + 1, n):
                if self.regions[j].size_words <= 0:
                    continue
                var b0 = self.regions[j].offset_words
                var b1 = self.regions[j].end_words()
                if a0 < b1 and a1 > b0:
                    raise Error(
                        "GpuBufferLayout("
                        + self.buffer_name
                        + "): overlap between '"
                        + self.regions[i].name
                        + "' ["
                        + String(a0)
                        + ".."
                        + String(a1)
                        + ") and '"
                        + self.regions[j].name
                        + "' ["
                        + String(b0)
                        + ".."
                        + String(b1)
                        + ")"
                    )

    def assert_fits(self, allocated_words: Int) raises:
        """Raise an error if any region overlaps or exceeds `allocated_words`."""
        self.assert_no_overlaps()
        if self.cursor_words > allocated_words:
            raise Error(
                "GpuBufferLayout("
                + self.buffer_name
                + "): overrun — required "
                + String(self.cursor_words)
                + " words ("
                + String(self.cursor_words * 4)
                + " B) > allocated "
                + String(allocated_words)
                + " words ("
                + String(allocated_words * 4)
                + " B)"
            )


struct RgCommandBatch(Copyable, ImplicitlyCopyable, Movable):
    """Structured execution batch split across Graphics, Async Compute & MAX GPU `SharedGpuTimeline` handoffs.
    Tracks exact `ssa_edges`-derived `wait_batch_mask` / `signal_batch_mask` for graphics/async-compute overlap."""
    var batch_index: Int
    var queue_kind: Int
    var first_pass: Int
    var last_pass: Int
    var wait_timeline_step: Int
    var signal_timeline_step: Int
    var wait_batch_mask: UInt64
    var signal_batch_mask: UInt64
    var overlap_capable: Bool

    def __init__(
        out self,
        batch_index: Int = 0,
        queue_kind: Int = RG_QUEUE_GRAPHICS,
        first_pass: Int = 0,
        last_pass: Int = 0,
        wait_timeline_step: Int = 0,
        signal_timeline_step: Int = 0,
        wait_batch_mask: UInt64 = 0,
        signal_batch_mask: UInt64 = 0,
        overlap_capable: Bool = False,
    ):
        self.batch_index = batch_index
        self.queue_kind = queue_kind
        self.first_pass = first_pass
        self.last_pass = last_pass
        self.wait_timeline_step = wait_timeline_step
        self.signal_timeline_step = signal_timeline_step
        self.wait_batch_mask = wait_batch_mask
        self.signal_batch_mask = signal_batch_mask
        self.overlap_capable = overlap_capable


@fieldwise_init
struct RgAliasingMetrics(Copyable, ImplicitlyCopyable, Movable):
    """Snapshot of `OffsetAllocator` transient VRAM aliasing and compiled barrier counts."""
    var unaliased_bytes: Int
    var aliased_peak_bytes: Int
    var saved_bytes: Int
    var savings_ratio: Float32
    var transient_resource_count: Int
    var compiled_barrier_count: Int


struct RgResourceAccess(Copyable, Movable):
    var resource_id: Int
    var usage: Int
    var read_version: Int
    var write_version: Int

    def __init__(
        out self,
        resource_id: Int,
        usage: Int,
        read_version: Int = -1,
        write_version: Int = -1,
    ):
        self.resource_id = resource_id
        self.usage = usage
        self.read_version = read_version
        self.write_version = write_version


comptime RgPassFn = def(Int, Int, Int, Int, mut CommandRecorder) thin -> Bool


def _rg_noop_pass(ctx_addr: Int, pass_id: Int, cmd_slot: Int, batch_idx: Int, mut rec: CommandRecorder) -> Bool:
    _ = ctx_addr
    _ = pass_id
    _ = cmd_slot
    _ = batch_idx
    _ = rec.cmd_buffer
    return False


struct RgPassNode(Copyable, Movable):
    var name: String
    var queue_kind: Int
    var accesses: List[RgResourceAccess]
    var side_effect: Bool
    var can_merge_dynamic_rendering: Bool
    var culled: Bool
    var topo_rank: Int
    var merged_group_id: Int
    var callback: RgPassFn
    var has_callback: Bool

    def __init__(
        out self,
        name: String,
        queue_kind: Int = RG_QUEUE_GRAPHICS,
        side_effect: Bool = False,
        can_merge_dynamic_rendering: Bool = False,
        callback: RgPassFn = _rg_noop_pass,
        has_callback: Bool = False,
    ):
        self.name = name
        self.queue_kind = queue_kind
        self.accesses = List[RgResourceAccess]()
        self.side_effect = side_effect
        self.can_merge_dynamic_rendering = can_merge_dynamic_rendering
        self.culled = False
        self.topo_rank = -1
        self.merged_group_id = -1
        self.callback = callback
        self.has_callback = has_callback


comptime RG_QFOT_NONE: Int = 0
comptime RG_QFOT_RELEASE: Int = 1  # Producer-queue release barrier (emitted after producer pass, #002)
comptime RG_QFOT_ACQUIRE: Int = 2  # Consumer-queue acquire barrier (emitted before consumer pass, #002)


struct RgBarrierRecord(Copyable, Movable):
    var pass_index: Int
    var resource_id: Int
    var src_stage: Int
    var src_access: Int
    var dst_stage: Int
    var dst_access: Int
    var cross_queue_handoff: Bool
    var is_image_barrier: Bool
    var old_layout: UInt32
    var new_layout: UInt32
    var is_aliasing_barrier: Bool
    var buffer_handle: Int
    var buffer_offset: Int
    var buffer_size: Int
    var src_queue_kind: Int
    var dst_queue_kind: Int
    var qfot_role: Int

    def __init__(
        out self,
        pass_index: Int,
        resource_id: Int,
        src_stage: Int,
        src_access: Int,
        dst_stage: Int,
        dst_access: Int,
        cross_queue_handoff: Bool = False,
        is_image_barrier: Bool = False,
        old_layout: UInt32 = LAYOUT_UNDEFINED,
        new_layout: UInt32 = LAYOUT_UNDEFINED,
        is_aliasing_barrier: Bool = False,
        buffer_handle: Int = 0,
        buffer_offset: Int = 0,
        buffer_size: Int = 0,
        src_queue_kind: Int = RG_QUEUE_GRAPHICS,
        dst_queue_kind: Int = RG_QUEUE_GRAPHICS,
        qfot_role: Int = RG_QFOT_NONE,
    ):
        self.pass_index = pass_index
        self.resource_id = resource_id
        self.src_stage = src_stage
        self.src_access = src_access
        self.dst_stage = dst_stage
        self.dst_access = dst_access
        self.cross_queue_handoff = cross_queue_handoff
        self.is_image_barrier = is_image_barrier
        self.old_layout = old_layout
        self.new_layout = new_layout
        self.is_aliasing_barrier = is_aliasing_barrier
        self.buffer_handle = buffer_handle
        self.buffer_offset = buffer_offset
        self.buffer_size = buffer_size
        self.src_queue_kind = src_queue_kind
        self.dst_queue_kind = dst_queue_kind
        self.qfot_role = qfot_role


struct AaaGpuPassTiming(Copyable, Movable):
    """Hardware `VkQueryPool` GPU execution duration for a single `AaaRenderGraph` pass (`V19`)."""
    var pass_name: String
    var gpu_ns: UInt64
    var gpu_ms: Float64

    def __init__(out self, pass_name: String, gpu_ns: UInt64, gpu_ms: Float64):
        self.pass_name = pass_name
        self.gpu_ns = gpu_ns
        self.gpu_ms = gpu_ms


@always_inline
def _usage_to_vk_stage_access(usage: Int) -> Tuple[Int, Int, Bool]:
    """Maps logical `RG_USAGE_*` to `(VkPipelineStageFlags2, VkAccessFlags2, is_write)`."""
    if usage == RG_USAGE_COMPUTE_WRITE:
        return (PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), True)
    if usage == RG_USAGE_COMPUTE_READ:
        return (PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ), False)
    if usage == RG_USAGE_INDIRECT_ARGS:
        return (PIPELINE_DRAW_INDIRECT, Int(ACCESS_INDIRECT_READ), False)
    if usage == RG_USAGE_COLOR_ATT_WRITE:
        return (PIPELINE_COLOR_ATTACHMENT_OUTPUT, Int(ACCESS_COLOR_ATTACHMENT_WRITE), True)
    if usage == RG_USAGE_DEPTH_ATT_WRITE:
        return (
            PIPELINE_EARLY_FRAGMENT_TESTS | PIPELINE_LATE_FRAGMENT_TESTS,
            Int(ACCESS_DEPTH_ATTACHMENT_READ | ACCESS_DEPTH_ATTACHMENT_WRITE),
            True,
        )
    if usage == RG_USAGE_MAX_WRITE:
        return (PIPELINE_ALL_COMMANDS, Int(ACCESS_MEMORY_WRITE), True)
    if usage == RG_USAGE_MAX_READ:
        return (PIPELINE_ALL_COMMANDS, Int(ACCESS_MEMORY_READ), False)
    return (PIPELINE_FRAGMENT_SHADER, Int(ACCESS_SHADER_READ), False)


@always_inline
def _usage_to_vk_layout(usage: Int) -> UInt32:
    """Maps logical `RG_USAGE_*` to target `VkImageLayout` for image resources."""
    if usage == RG_USAGE_COLOR_ATT_WRITE:
        return LAYOUT_COLOR_ATTACHMENT
    if usage == RG_USAGE_DEPTH_ATT_WRITE:
        return LAYOUT_DEPTH_ATTACHMENT
    if usage == RG_USAGE_COMPUTE_WRITE:
        return LAYOUT_GENERAL
    return LAYOUT_SHADER_READ_ONLY


struct AaaRenderGraph(Movable):
    """Compiled declarative frame graph with `VK_KHR_synchronization2` barrier synthesis,
    `OffsetAllocator` transient VRAM aliasing, and hardware `VkQueryPool` pass timings."""
    var resources: List[RgResourceDesc]
    var passes: List[RgPassNode]
    var barriers: List[RgBarrierRecord]
    var command_batches: List[RgCommandBatch]
    var pass_timings: List[AaaGpuPassTiming]
    var total_gpu_ms: Float64
    var unaliased_transient_bytes: Int
    var aliased_peak_bytes: Int
    var aliased_buf_peak_bytes: Int
    var aliased_img_peak_bytes: Int
    var buffer_memory_type_bits: UInt32
    var image_memory_type_bits: UInt32
    var async_compute_pass_count: Int
    var max_compute_pass_count: Int
    var max_handoff_count: Int
    var async_compute_handoff_count: Int
    var barriers_emitted_last_frame: Int
    var buffer_barriers_emitted_last_frame: Int
    var image_barriers_emitted_last_frame: Int
    var batched_barrier_calls_last_frame: Int
    var aliasing_barriers_compiled: Int
    var passes_executed_last_frame: Int
    var last_executed_batches: Int
    var last_overlap_batches_submitted: Int
    var last_callbacks_invoked: Int
    var compiled_pass_order: List[Int]
    var ssa_edges: List[RgSsaEdge]
    var merge_groups: List[RgDynamicRenderingMergeGroup]
    var culled_pass_count: Int
    var qfot_release_barriers_compiled: Int
    var qfot_acquire_barriers_compiled: Int

    def __init__(out self):
        self.resources = List[RgResourceDesc]()
        self.passes = List[RgPassNode]()
        self.barriers = List[RgBarrierRecord]()
        self.command_batches = List[RgCommandBatch]()
        self.pass_timings = List[AaaGpuPassTiming]()
        self.total_gpu_ms = 0.0
        self.unaliased_transient_bytes = 0
        self.aliased_peak_bytes = 0
        self.aliased_buf_peak_bytes = 0
        self.aliased_img_peak_bytes = 0
        self.buffer_memory_type_bits = 0xFFFFFFFF
        self.image_memory_type_bits = 0xFFFFFFFF
        self.async_compute_pass_count = 0
        self.max_compute_pass_count = 0
        self.max_handoff_count = 0
        self.async_compute_handoff_count = 0
        self.barriers_emitted_last_frame = 0
        self.buffer_barriers_emitted_last_frame = 0
        self.image_barriers_emitted_last_frame = 0
        self.batched_barrier_calls_last_frame = 0
        self.aliasing_barriers_compiled = 0
        self.passes_executed_last_frame = 0
        self.last_executed_batches = 0
        self.last_overlap_batches_submitted = 0
        self.last_callbacks_invoked = 0
        self.compiled_pass_order = List[Int]()
        self.ssa_edges = List[RgSsaEdge]()
        self.merge_groups = List[RgDynamicRenderingMergeGroup]()
        self.culled_pass_count = 0
        self.qfot_release_barriers_compiled = 0
        self.qfot_acquire_barriers_compiled = 0

    def begin_frame(mut self):
        self.barriers_emitted_last_frame = 0
        self.buffer_barriers_emitted_last_frame = 0
        self.image_barriers_emitted_last_frame = 0
        self.batched_barrier_calls_last_frame = 0
        self.passes_executed_last_frame = 0
        self.last_executed_batches = 0
        self.last_overlap_batches_submitted = 0
        self.last_callbacks_invoked = 0

    def add_resource(
        mut self,
        name: String,
        size_bytes: Int,
        transient: Bool = True,
        is_image: Bool = False,
        alignment_bytes: Int = RG_UNIT_BYTES,
        memory_type_bits: UInt32 = 0xFFFFFFFF,
        exported: Bool = False,
    ) -> Int:
        var id = len(self.resources)
        self.resources.append(
            RgResourceDesc(name, size_bytes, transient, is_image, alignment_bytes, memory_type_bits, exported)
        )
        return id

    def mark_exported(mut self, rid: Int):
        """Marks resource `rid` as an external/present sink for SSA dead-pass culling."""
        if rid >= 0 and rid < len(self.resources):
            self.resources[rid].exported = True

    def ssa_initial_version(self, rid: Int) -> ResourceVersion:
        return ResourceVersion(rid, 0)

    def ssa_read(self, ver: ResourceVersion, usage: Int) -> RgResourceAccess:
        """Creates an explicit SSA read access consuming `ver` (`(resource_id, version)`)."""
        return RgResourceAccess(ver.resource_id, usage, read_version=ver.version, write_version=-1)

    def ssa_write(mut self, rid: Int, usage: Int) -> Tuple[RgResourceAccess, ResourceVersion]:
        """Advances SSA version of `rid` and returns `(write_access, new_version)`."""
        if rid < 0 or rid >= len(self.resources):
            return (RgResourceAccess(rid, usage, -1, -1), ResourceVersion(rid, 0))
        var prev_v = self.resources[rid].current_version
        var next_v = prev_v + 1
        self.resources[rid].current_version = next_v
        return (
            RgResourceAccess(rid, usage, read_version=prev_v, write_version=next_v),
            ResourceVersion(rid, next_v),
        )

    def set_resource_requirements(mut self, rid: Int, req: VkMemReq):
        if rid < 0 or rid >= len(self.resources):
            return
        self.resources[rid].size_bytes = max(RG_UNIT_BYTES, req.size)
        self.resources[rid].alignment_bytes = max(1, req.alignment)
        if req.memory_type_bits != 0:
            self.resources[rid].memory_type_bits = req.memory_type_bits

    def bind_resource_buffer(mut self, rid: Int, vk_buffer: Int, offset: Int = 0, size: Int = 0, concurrent: Bool = False):
        if rid < 0 or rid >= len(self.resources):
            return
        self.resources[rid].concurrent_sharing = concurrent
        self.resources[rid].vk_buffer = vk_buffer
        self.resources[rid].bind_offset = offset
        self.resources[rid].bind_size = size if size > 0 else self.resources[rid].size_bytes

    def bind_resource_image(mut self, rid: Int, img: VulkanImage, concurrent: Bool = False):
        if rid < 0 or rid >= len(self.resources):
            return
        self.resources[rid].concurrent_sharing = concurrent
        self.resources[rid].vk_image = img.image
        self.resources[rid].image_aspect = ASPECT_DEPTH if img.format == FORMAT_D32_SFLOAT else ASPECT_COLOR
        self.resources[rid].image_mip_levels = UInt32(max(1, img.mip_levels))
        self.resources[rid].image_layers = UInt32(max(1, img.layers))
        self.resources[rid].image_layout = img.layout

    def sync_resource_image_layout(mut self, rid: Int, layout: UInt32):
        """Synchronizes tracked `VkImageLayout` for `rid` from an external `VulkanImage`."""
        if rid >= 0 and rid < len(self.resources):
            self.resources[rid].image_layout = layout

    def get_resource_image_layout(self, rid: Int) -> UInt32:
        """Returns the current tracked `VkImageLayout` for `rid`."""
        if rid >= 0 and rid < len(self.resources):
            return self.resources[rid].image_layout
        return LAYOUT_UNDEFINED

    def add_pass(
        mut self,
        name: String,
        accesses: List[RgResourceAccess],
        queue_kind: Int = RG_QUEUE_GRAPHICS,
        side_effect: Bool = False,
        can_merge_dynamic_rendering: Bool = False,
    ) -> Int:
        var pid = len(self.passes)
        var node = RgPassNode(name, queue_kind, side_effect, can_merge_dynamic_rendering)
        node.accesses = accesses.copy()
        self.passes.append(node^)
        return pid

    def add_pass_ssa(
        mut self,
        name: String,
        accesses: List[RgResourceAccess],
        queue_kind: Int = RG_QUEUE_GRAPHICS,
        side_effect: Bool = False,
        can_merge_dynamic_rendering: Bool = False,
    ) -> Int:
        return self.add_pass(name, accesses, queue_kind, side_effect, can_merge_dynamic_rendering)

    def add_max_compute_pass(mut self, name: String, accesses: List[RgResourceAccess]) -> Int:
        """Schedule a MAX GPU Tensor-Core compute pass (`RG_QUEUE_MAX_COMPUTE`) synchronized via `SharedGpuTimeline`."""
        return self.add_pass(name, accesses, RG_QUEUE_MAX_COMPUTE)

    def find_pass_id(self, pass_name: String) -> Int:
        for i in range(len(self.passes)):
            if self.passes[i].name == pass_name:
                return i
        return -1

    def register_pass_callback_by_id(mut self, pass_id: Int, cb: RgPassFn) -> Bool:
        if pass_id < 0 or pass_id >= len(self.passes):
            return False
        self.passes[pass_id].callback = cb
        self.passes[pass_id].has_callback = True
        return True

    def register_pass_callback(mut self, pass_name: String, cb: RgPassFn) -> Bool:
        var pid = self.find_pass_id(pass_name)
        return self.register_pass_callback_by_id(pid, cb)

    def invoke_pass(
        mut self, pass_id: Int, ctx_addr: Int, cmd_slot: Int, batch_idx: Int, mut rec: CommandRecorder
    ) -> Bool:
        """Invokes the registered `RgPassFn` callback for `pass_id` if live and registered,
        passing the worker/frame `CommandRecorder` directly (#001)."""
        if pass_id < 0 or pass_id >= len(self.passes):
            return False
        if self.passes[pass_id].culled or not self.passes[pass_id].has_callback:
            return False
        var fn_ptr = self.passes[pass_id].callback
        var ran = fn_ptr(ctx_addr, pass_id, cmd_slot, batch_idx, rec)
        self.last_callbacks_invoked += 1
        self.passes_executed_last_frame += 1
        return ran

    def execute_compiled_batches_rec(
        mut self, ctx_addr: Int, cmd_slot: Int, mut rec: CommandRecorder
    ) -> Int:
        """Iterates `self.command_batches` and `self.compiled_pass_order`, invoking registered `RgPassFn`
        callbacks with `mut rec: CommandRecorder` (#001)."""
        var executed = 0
        for bi in range(len(self.command_batches)):
            var first_p = self.command_batches[bi].first_pass
            var last_p = self.command_batches[bi].last_pass
            var is_ov = self.command_batches[bi].overlap_capable
            for r_i in range(first_p, last_p + 1):
                if r_i >= 0 and r_i < len(self.compiled_pass_order):
                    var pid = self.compiled_pass_order[r_i]
                    if self.invoke_pass(pid, ctx_addr, cmd_slot, bi, rec):
                        executed += 1
            self.last_executed_batches += 1
            if is_ov:
                self.last_overlap_batches_submitted += 1
        return executed

    def execute_compiled_batches(mut self, ctx_addr: Int, cmd_slot: Int = 0) -> Int:
        """Convenience wrapper creating a scratch `CommandRecorder` and executing all compiled pass callbacks."""
        var rec = CommandRecorder()
        return self.execute_compiled_batches_rec(ctx_addr, cmd_slot, rec)

    def has_max_compute_handoff(self, pass_index: Int) -> Bool:
        """Returns True if `pass_index` requires a cross-API Vulkan <-> MAX GPU `SharedGpuTimeline` handoff."""
        for b in self.barriers:
            if b.pass_index == pass_index and b.cross_queue_handoff:
                return True
        return False

    def ssa_current_version(self, rid: Int) -> ResourceVersion:
        if rid < 0 or rid >= len(self.resources):
            return ResourceVersion(rid, 0)
        return ResourceVersion(rid, self.resources[rid].current_version)

    def add_opt_in_neural_lighting_passes(
        mut self,
        enable_restir_di: Bool,
        enable_restir_gi: Bool,
        enable_neural_nrc: Bool,
        hdr_rid: Int,
        surfcache_rid: Int,
        clusters_rid: Int,
        nrc_queries_rid: Int,
        nrc_radiance_rid: Int,
        nrc_train_rid: Int,
        restir_di_rid: Int,
        restir_gi_rid: Int,
    ) -> Tuple[Int, Int, Int]:
        """Register opt-in Spatio-Temporal ReSTIR DI/GI & MAX GPU TC-NRC passes into `AaaRenderGraph`
        using explicit SSA `ResourceVersion` reads/writes so `compile(cull_dead_passes=True)` preserves them.

        Strictly no-op (returns `(-1, -1, -1)`) when all three opt-in flags are False so baseline
        golden renders incur zero extra passes or barriers.
        """
        var p_di = -1
        var p_gi = -1
        var p_nrc = -1
        if enable_restir_di and restir_di_rid >= 0 and clusters_rid >= 0:
            var acc_di = List[RgResourceAccess]()
            acc_di.append(self.ssa_read(self.ssa_current_version(clusters_rid), RG_USAGE_COMPUTE_READ))
            var w_di = self.ssa_write(restir_di_rid, RG_USAGE_COMPUTE_WRITE)
            acc_di.append(w_di[0].copy())
            if hdr_rid >= 0:
                var w_h = self.ssa_write(hdr_rid, RG_USAGE_COMPUTE_WRITE)
                acc_di.append(w_h[0].copy())
            p_di = self.add_pass_ssa("ReSTIR_DI_SpatioTemporal", acc_di, RG_QUEUE_GRAPHICS)

        if (enable_restir_gi or enable_neural_nrc) and nrc_queries_rid >= 0:
            var acc_gen = List[RgResourceAccess]()
            if surfcache_rid >= 0:
                acc_gen.append(self.ssa_read(self.ssa_current_version(surfcache_rid), RG_USAGE_COMPUTE_READ))
            if hdr_rid >= 0:
                acc_gen.append(self.ssa_read(self.ssa_current_version(hdr_rid), RG_USAGE_COMPUTE_READ))
            var w_nq = self.ssa_write(nrc_queries_rid, RG_USAGE_COMPUTE_WRITE)
            acc_gen.append(w_nq[0].copy())
            if nrc_train_rid >= 0:
                var w_nt = self.ssa_write(nrc_train_rid, RG_USAGE_COMPUTE_WRITE)
                acc_gen.append(w_nt[0].copy())
            if restir_gi_rid >= 0:
                var w_rgi = self.ssa_write(restir_gi_rid, RG_USAGE_COMPUTE_WRITE)
                acc_gen.append(w_rgi[0].copy())
            p_gi = self.add_pass_ssa("ReSTIR_GI_And_NRC_Export", acc_gen, RG_QUEUE_GRAPHICS)

        if enable_neural_nrc and nrc_queries_rid >= 0 and nrc_radiance_rid >= 0:
            var acc_max = List[RgResourceAccess]()
            acc_max.append(self.ssa_read(self.ssa_current_version(nrc_queries_rid), RG_USAGE_MAX_READ))
            if nrc_train_rid >= 0:
                acc_max.append(self.ssa_read(self.ssa_current_version(nrc_train_rid), RG_USAGE_MAX_READ))
            var w_nr = self.ssa_write(nrc_radiance_rid, RG_USAGE_MAX_WRITE)
            acc_max.append(w_nr[0].copy())
            p_nrc = self.add_max_compute_pass("MAX_TC_NRC_OnlineTrainAndInfer", acc_max)

        if (enable_restir_gi or enable_neural_nrc) and hdr_rid >= 0:
            var acc_merge = List[RgResourceAccess]()
            if enable_neural_nrc and nrc_radiance_rid >= 0:
                acc_merge.append(self.ssa_read(self.ssa_current_version(nrc_radiance_rid), RG_USAGE_COMPUTE_READ))
            if restir_gi_rid >= 0:
                acc_merge.append(self.ssa_read(self.ssa_current_version(restir_gi_rid), RG_USAGE_COMPUTE_READ))
                var w_rgm = self.ssa_write(restir_gi_rid, RG_USAGE_COMPUTE_WRITE)
                acc_merge.append(w_rgm[0].copy())
            var w_hm = self.ssa_write(hdr_rid, RG_USAGE_COMPUTE_WRITE)
            acc_merge.append(w_hm[0].copy())
            _ = self.add_pass_ssa("ReSTIR_GI_NRC_Merge", acc_merge, RG_QUEUE_GRAPHICS)

        return (p_di, p_gi, p_nrc)

    def compile(
        mut self,
        heap_capacity_bytes: Int = 256 * 1024 * 1024,
        cull_dead_passes: Bool = False,
    ) -> Bool:
        """SSA-versioned DAG compiler: topological sort, dead-pass culling, dynamic-rendering
        pass merging hints, `OffsetAllocator` transient aliasing (with `LAYOUT_UNDEFINED` image
        transitions), batched Sync2 hazard synthesis, and multi-queue timeline batch splits."""
        self.barriers.clear()
        self.command_batches.clear()
        self.compiled_pass_order.clear()
        self.ssa_edges.clear()
        self.merge_groups.clear()
        self.culled_pass_count = 0
        self.unaliased_transient_bytes = 0
        self.aliased_peak_bytes = 0
        self.aliased_buf_peak_bytes = 0
        self.aliased_img_peak_bytes = 0
        self.buffer_memory_type_bits = 0xFFFFFFFF
        self.image_memory_type_bits = 0xFFFFFFFF
        self.async_compute_pass_count = 0
        self.max_compute_pass_count = 0
        self.max_handoff_count = 0
        self.async_compute_handoff_count = 0
        self.aliasing_barriers_compiled = 0
        self.qfot_release_barriers_compiled = 0
        self.qfot_acquire_barriers_compiled = 0

        var n_res = len(self.resources)
        var n_passes = len(self.passes)
        for r in range(n_res):
            self.resources[r].first_pass = 999999
            self.resources[r].last_pass = -1
            self.resources[r].aliased_offset_bytes = 0
        for p in range(n_passes):
            self.passes[p].culled = False
            self.passes[p].topo_rank = -1
            self.passes[p].merged_group_id = -1

        # 0. Validate accesses and detect explicit SSA versioned edges
        var has_explicit_ssa = False
        for p_idx in range(n_passes):
            for acc in self.passes[p_idx].accesses:
                var rid = acc.resource_id
                if rid < 0 or rid >= n_res:
                    return False
                if acc.read_version >= 0 or acc.write_version >= 0:
                    has_explicit_ssa = True

        # Build SSA dependency DAG
        var indegree = List[Int](length=n_passes, fill=0)
        var adj = List[List[Int]](capacity=n_passes)
        for _ in range(n_passes):
            adj.append(List[Int]())

        if has_explicit_ssa:
            # Map each (rid, version) produced by a write pass
            # Find max version referenced
            var max_ver = 1
            for p_idx in range(n_passes):
                for acc in self.passes[p_idx].accesses:
                    if acc.write_version > max_ver:
                        max_ver = acc.write_version
                    if acc.read_version > max_ver:
                        max_ver = acc.read_version
            var stride = max_ver + 1
            var ver_writer = List[Int](length=max(1, n_res * stride), fill=-1)
            for p_idx in range(n_passes):
                for acc in self.passes[p_idx].accesses:
                    var sa = _usage_to_vk_stage_access(acc.usage)
                    if sa[2] and acc.write_version >= 0:
                        ver_writer[acc.resource_id * stride + acc.write_version] = p_idx
            # Connect explicit RAW, WAW, and WAR edges
            for p_idx in range(n_passes):
                for acc in self.passes[p_idx].accesses:
                    var rid = acc.resource_id
                    var sa = _usage_to_vk_stage_access(acc.usage)
                    var is_wr = sa[2]
                    if (not is_wr) and acc.read_version > 0:
                        var prod = ver_writer[rid * stride + acc.read_version]
                        if prod >= 0 and prod != p_idx:
                            var dup = False
                            for e in adj[prod]:
                                if e == p_idx:
                                    dup = True
                                    break
                            if not dup:
                                adj[prod].append(p_idx)
                                indegree[p_idx] += 1
                            self.ssa_edges.append(RgSsaEdge(prod, p_idx, rid, acc.read_version, False))
                    elif is_wr and acc.write_version > 1:
                        var prev_v = acc.write_version - 1
                        var prev_prod = ver_writer[rid * stride + prev_v]
                        if prev_prod >= 0 and prev_prod != p_idx:
                            var dup = False
                            for e in adj[prev_prod]:
                                if e == p_idx:
                                    dup = True
                                    break
                            if not dup:
                                adj[prev_prod].append(p_idx)
                                indegree[p_idx] += 1
                            self.ssa_edges.append(RgSsaEdge(prev_prod, p_idx, rid, prev_v, False))
                        # Anti-dep (WAR): any reader of prev_v must execute before writer of prev_v + 1
                        for r_idx in range(n_passes):
                            if r_idx == p_idx:
                                continue
                            for racc in self.passes[r_idx].accesses:
                                var rsa = _usage_to_vk_stage_access(racc.usage)
                                if (not rsa[2]) and racc.resource_id == rid and racc.read_version == prev_v:
                                    var dup2 = False
                                    for e in adj[r_idx]:
                                        if e == p_idx:
                                            dup2 = True
                                            break
                                    if not dup2:
                                        adj[r_idx].append(p_idx)
                                        indegree[p_idx] += 1
                                    self.ssa_edges.append(RgSsaEdge(r_idx, p_idx, rid, prev_v, True))
        else:
            # Implicit SSA sequential dependency inference (preserves legacy declaration order)
            var last_writer = List[Int](length=n_res, fill=-1)
            var cur_ver = List[Int](length=n_res, fill=0)
            var last_readers = List[List[Int]](capacity=n_res)
            for _ in range(n_res):
                last_readers.append(List[Int]())
            for p_idx in range(n_passes):
                for acc in self.passes[p_idx].accesses:
                    var rid = acc.resource_id
                    var sa = _usage_to_vk_stage_access(acc.usage)
                    var is_wr = sa[2]
                    if is_wr:
                        if len(last_readers[rid]) > 0:
                            for r_p in last_readers[rid]:
                                if r_p != p_idx:
                                    var dup = False
                                    for e in adj[r_p]:
                                        if e == p_idx:
                                            dup = True
                                            break
                                    if not dup:
                                        adj[r_p].append(p_idx)
                                        indegree[p_idx] += 1
                                    self.ssa_edges.append(RgSsaEdge(r_p, p_idx, rid, cur_ver[rid], True))
                            last_readers[rid].clear()
                        elif last_writer[rid] >= 0 and last_writer[rid] != p_idx:
                            var w_p = last_writer[rid]
                            var dup = False
                            for e in adj[w_p]:
                                if e == p_idx:
                                    dup = True
                                    break
                            if not dup:
                                adj[w_p].append(p_idx)
                                indegree[p_idx] += 1
                            self.ssa_edges.append(RgSsaEdge(w_p, p_idx, rid, cur_ver[rid], False))
                        cur_ver[rid] += 1
                        last_writer[rid] = p_idx
                    else:
                        if last_writer[rid] >= 0 and last_writer[rid] != p_idx:
                            var w_p = last_writer[rid]
                            var dup = False
                            for e in adj[w_p]:
                                if e == p_idx:
                                    dup = True
                                    break
                            if not dup:
                                adj[w_p].append(p_idx)
                                indegree[p_idx] += 1
                            self.ssa_edges.append(RgSsaEdge(w_p, p_idx, rid, cur_ver[rid], False))
                        last_readers[rid].append(p_idx)

        # Stable Kahn's topological sort: prioritize independent zero-indegree `RG_QUEUE_ASYNC_COMPUTE`
        # passes (`SotaAtmosphere`, `CloudShadowMap`, `DynamicBlasRefitAsync`) into the earliest
        # `overlap_capable` batch before graphics passes launch (#001).
        var initial_indegree = indegree.copy()
        var topo_order = List[Int](capacity=n_passes)
        var visited = List[Bool](length=n_passes, fill=False)
        for _ in range(n_passes):
            var chosen = -1
            for p_idx in range(n_passes):
                if (
                    (not visited[p_idx])
                    and indegree[p_idx] == 0
                    and initial_indegree[p_idx] == 0
                    and self.passes[p_idx].queue_kind == RG_QUEUE_ASYNC_COMPUTE
                ):
                    chosen = p_idx
                    break
            if chosen < 0:
                for p_idx in range(n_passes):
                    if (not visited[p_idx]) and indegree[p_idx] == 0:
                        chosen = p_idx
                        break
            if chosen < 0:
                return False  # Cycle in render graph DAG!
            visited[chosen] = True
            topo_order.append(chosen)
            for nxt in adj[chosen]:
                indegree[nxt] -= 1

        # 0.5 Dead-pass culling (when any resource is marked exported or cull_dead_passes=True)
        var do_cull = cull_dead_passes
        if not do_cull:
            for r in range(n_res):
                if self.resources[r].exported:
                    do_cull = True
                    break

        var live_pass = List[Bool](length=n_passes, fill=True)
        if do_cull and n_passes > 0:
            for p in range(n_passes):
                live_pass[p] = False
            var queue = List[Int]()
            for p_idx in range(n_passes):
                var is_sink = self.passes[p_idx].side_effect
                if not is_sink:
                    for acc in self.passes[p_idx].accesses:
                        var sa = _usage_to_vk_stage_access(acc.usage)
                        if sa[2] and self.resources[acc.resource_id].exported:
                            is_sink = True
                            break
                if is_sink:
                    live_pass[p_idx] = True
                    queue.append(p_idx)
            var head = 0
            while head < len(queue):
                var cur_p = queue[head]
                head += 1
                for e in self.ssa_edges:
                    if e.consumer_pass == cur_p and (not e.is_anti_dep):
                        var prod = e.producer_pass
                        if prod >= 0 and prod < n_passes and not live_pass[prod]:
                            live_pass[prod] = True
                            queue.append(prod)
            for p_idx in range(n_passes):
                if not live_pass[p_idx]:
                    self.passes[p_idx].culled = True
                    self.culled_pass_count += 1

        for p_idx in topo_order:
            if live_pass[p_idx]:
                self.passes[p_idx].topo_rank = len(self.compiled_pass_order)
                self.compiled_pass_order.append(p_idx)

        var n_live = len(self.compiled_pass_order)
        for rank in range(n_live):
            var p_idx = self.compiled_pass_order[rank]
            if self.passes[p_idx].queue_kind == RG_QUEUE_ASYNC_COMPUTE:
                self.async_compute_pass_count += 1
            elif self.passes[p_idx].queue_kind == RG_QUEUE_MAX_COMPUTE:
                self.max_compute_pass_count += 1
            for acc in self.passes[p_idx].accesses:
                var rid = acc.resource_id
                if rank < self.resources[rid].first_pass:
                    self.resources[rid].first_pass = rank
                if rank > self.resources[rid].last_pass:
                    self.resources[rid].last_pass = rank

        # 0.75 Dynamic-rendering pass merging hints
        var rank_i = 0
        while rank_i < n_live:
            var p0 = self.compiled_pass_order[rank_i]
            if self.passes[p0].queue_kind != RG_QUEUE_GRAPHICS:
                rank_i += 1
                continue
            var p0_colors = List[Int]()
            var p0_depth = -1
            for acc in self.passes[p0].accesses:
                if acc.usage == RG_USAGE_COLOR_ATT_WRITE:
                    p0_colors.append(acc.resource_id)
                elif acc.usage == RG_USAGE_DEPTH_ATT_WRITE:
                    p0_depth = acc.resource_id
            if len(p0_colors) == 0 and p0_depth < 0:
                rank_i += 1
                continue
            var grp = RgDynamicRenderingMergeGroup(len(self.merge_groups))
            grp.pass_indices.append(p0)
            for c in p0_colors:
                grp.shared_color_rids.append(c)
            grp.shared_depth_rid = p0_depth
            var rank_j = rank_i + 1
            while rank_j < n_live:
                var pj = self.compiled_pass_order[rank_j]
                if self.passes[pj].queue_kind != RG_QUEUE_GRAPHICS:
                    break
                var shares_att = False
                var reads_att_as_sampled = False
                for acc in self.passes[pj].accesses:
                    if acc.usage == RG_USAGE_COLOR_ATT_WRITE:
                        for c in p0_colors:
                            if c == acc.resource_id:
                                shares_att = True
                    elif acc.usage == RG_USAGE_DEPTH_ATT_WRITE and p0_depth >= 0 and acc.resource_id == p0_depth:
                        shares_att = True
                    elif acc.usage == RG_USAGE_FRAGMENT_READ or acc.usage == RG_USAGE_COMPUTE_READ:
                        for c in p0_colors:
                            if c == acc.resource_id:
                                reads_att_as_sampled = True
                        if p0_depth >= 0 and acc.resource_id == p0_depth:
                            reads_att_as_sampled = True
                if shares_att and not reads_att_as_sampled:
                    grp.pass_indices.append(pj)
                    rank_j += 1
                else:
                    break
            if len(grp.pass_indices) >= 2:
                var gid = grp.group_id
                for mp in grp.pass_indices:
                    self.passes[mp].merged_group_id = gid
                    self.passes[mp].can_merge_dynamic_rendering = True
                self.merge_groups.append(grp^)
            rank_i = rank_j

        # 1. Transient VRAM aliasing via separate Buffer & Image OffsetAllocators
        var has_active_transient = False
        var unaliased_total = 0
        for r in range(n_res):
            if self.resources[r].transient and self.resources[r].last_pass >= 0:
                var sz_b = self.resources[r].size_bytes
                var al_b = self.resources[r].alignment_bytes
                if sz_b <= 0 or al_b <= 0:
                    return False
                var align_b = _rg_lcm_unit(al_b)
                if align_b <= 0 or sz_b > Int.MAX - align_b:
                    return False
                var aligned = ((sz_b + align_b - 1) // align_b) * align_b
                if aligned > Int.MAX - unaliased_total:
                    return False
                unaliased_total += aligned
                has_active_transient = True
                if self.resources[r].is_image:
                    self.image_memory_type_bits &= self.resources[r].memory_type_bits
                else:
                    self.buffer_memory_type_bits &= self.resources[r].memory_type_bits

        if heap_capacity_bytes <= 0:
            if has_active_transient:
                return False
        var heap_units_i = 1
        if heap_capacity_bytes > 0:
            if heap_capacity_bytes > Int.MAX - (RG_UNIT_BYTES - 1):
                return False
            heap_units_i = max(1, (heap_capacity_bytes + RG_UNIT_BYTES - 1) // RG_UNIT_BYTES)
            if heap_units_i > 0xFFFFFFFF:
                return False
        var heap_units = UInt32(heap_units_i)
        var oa_buf = OffsetAllocator(heap_units, max_allocations=1024)
        var oa_img = OffsetAllocator(heap_units, max_allocations=1024)
        var max_buf_end_bytes = 0
        var max_img_end_bytes = 0
        var live_allocs = List[OffsetAllocation](length=n_res, fill=OffsetAllocation())
        var freed_starts = List[Int]()
        var freed_ends = List[Int]()
        var freed_is_img = List[Bool]()
        var aliased_img_init = List[Bool](length=n_res, fill=False)

        for rank in range(n_live):
            var p_idx = self.compiled_pass_order[rank]
            var cur_q = self.passes[p_idx].queue_kind
            # Allocate resources whose lifetime starts on `rank`
            for r in range(n_res):
                if self.resources[r].transient and self.resources[r].first_pass == rank:
                    var is_img_r = self.resources[r].is_image
                    var sz_b = self.resources[r].size_bytes
                    var al_b = self.resources[r].alignment_bytes
                    if sz_b <= 0 or al_b <= 0:
                        return False
                    var align_b = _rg_lcm_unit(al_b)
                    if align_b <= 0:
                        return False
                    var max_pad = align_b - RG_UNIT_BYTES
                    if sz_b > Int.MAX - RG_UNIT_BYTES or max_pad > Int.MAX - sz_b - RG_UNIT_BYTES:
                        return False
                    var units_i = (sz_b + max_pad + RG_UNIT_BYTES - 1) // RG_UNIT_BYTES
                    if units_i <= 0 or units_i > 0xFFFFFFFF or units_i > heap_units_i:
                        return False
                    var units = UInt32(units_i)
                    var al = oa_img.allocate(units) if is_img_r else oa_buf.allocate(units)
                    if not al.ok():
                        return False
                    live_allocs[r] = al
                    var base_bytes = Int(al.offset) * RG_UNIT_BYTES
                    if base_bytes > Int.MAX - align_b:
                        return False
                    var off_bytes = ((base_bytes + align_b - 1) // align_b) * align_b
                    self.resources[r].aliased_offset_bytes = off_bytes
                    var aligned_sz = ((self.resources[r].size_bytes + align_b - 1) // align_b) * align_b
                    if off_bytes > Int.MAX - aligned_sz:
                        return False
                    var end_bytes = off_bytes + self.resources[r].size_bytes
                    var end_aligned = off_bytes + aligned_sz
                    if is_img_r:
                        if end_aligned > max_img_end_bytes:
                            max_img_end_bytes = end_aligned
                    else:
                        if end_aligned > max_buf_end_bytes:
                            max_buf_end_bytes = end_aligned
                    var aliased_overlap = False
                    for fi in range(len(freed_starts)):
                        if freed_is_img[fi] == is_img_r and off_bytes < freed_ends[fi] and freed_starts[fi] < end_bytes:
                            aliased_overlap = True
                            break
                    if aliased_overlap:
                        var dst_st = PIPELINE_COMPUTE | PIPELINE_FRAGMENT_SHADER | PIPELINE_TRANSFER
                        var dst_ac = Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE | ACCESS_TRANSFER_WRITE)
                        var dst_layout = LAYOUT_UNDEFINED
                        for acc in self.passes[p_idx].accesses:
                            if acc.resource_id == r:
                                var sa = _usage_to_vk_stage_access(acc.usage)
                                dst_st = sa[0]
                                dst_ac = sa[1]
                                if is_img_r:
                                    dst_layout = _usage_to_vk_layout(acc.usage)
                                break
                        # Aliased transient images MUST emit a LAYOUT_UNDEFINED -> target layout image barrier
                        if is_img_r:
                            aliased_img_init[r] = True
                        var alias_src_st = (
                            PIPELINE_COMPUTE
                            | PIPELINE_COLOR_ATTACHMENT_OUTPUT
                            | PIPELINE_LATE_FRAGMENT_TESTS
                            | PIPELINE_TRANSFER
                        )
                        var alias_src_ac = Int(
                            ACCESS_SHADER_WRITE
                            | ACCESS_COLOR_ATTACHMENT_WRITE
                            | ACCESS_DEPTH_ATTACHMENT_WRITE
                            | ACCESS_TRANSFER_WRITE
                        )
                        self.barriers.append(
                            RgBarrierRecord(
                                p_idx,
                                r,
                                alias_src_st,
                                alias_src_ac,
                                dst_st,
                                dst_ac,
                                False,
                                is_img_r,
                                LAYOUT_UNDEFINED,
                                dst_layout,
                                True,
                                0,
                                0,
                                0,
                                cur_q,
                                cur_q,
                            )
                        )
                        self.aliasing_barriers_compiled += 1

            # Free resources whose lifetime ends on `rank` so downstream passes alias the exact same VRAM!
            for r in range(n_res):
                if self.resources[r].transient and self.resources[r].last_pass == rank:
                    if self.resources[r].is_image:
                        oa_img.free(live_allocs[r])
                    else:
                        oa_buf.free(live_allocs[r])
                    live_allocs[r] = OffsetAllocation()
                    freed_starts.append(self.resources[r].aliased_offset_bytes)
                    freed_ends.append(self.resources[r].aliased_offset_bytes + self.resources[r].size_bytes)
                    freed_is_img.append(self.resources[r].is_image)

        self.unaliased_transient_bytes = unaliased_total
        self.aliased_buf_peak_bytes = max(Int(oa_buf.peak_used) * RG_UNIT_BYTES, max_buf_end_bytes)
        self.aliased_img_peak_bytes = max(Int(oa_img.peak_used) * RG_UNIT_BYTES, max_img_end_bytes)
        self.aliased_peak_bytes = self.aliased_buf_peak_bytes + self.aliased_img_peak_bytes

        # 2. Automatic `VK_KHR_synchronization2` RAW / WAR / WAW hazard barrier synthesis
        #    with paired producer-release + consumer-acquire QFOT `RgBarrierRecord` entries (#002)
        var last_write_stage = List[Int](length=n_res, fill=0)
        var last_write_access = List[Int](length=n_res, fill=0)
        var last_write_queue = List[Int](length=n_res, fill=RG_QUEUE_GRAPHICS)
        var last_write_pass = List[Int](length=n_res, fill=-1)
        var synced_stages_q0 = List[Int](length=n_res, fill=0)
        var synced_stages_q1 = List[Int](length=n_res, fill=0)
        var synced_stages_q2 = List[Int](length=n_res, fill=0)
        var read_stages_q0 = List[Int](length=n_res, fill=0)
        var read_stages_q1 = List[Int](length=n_res, fill=0)
        var read_stages_q2 = List[Int](length=n_res, fill=0)
        var last_read_pass_q0 = List[Int](length=n_res, fill=-1)
        var last_read_pass_q1 = List[Int](length=n_res, fill=-1)
        var last_read_pass_q2 = List[Int](length=n_res, fill=-1)
        var last_layout = List[UInt32](length=n_res, fill=LAYOUT_SHADER_READ_ONLY)
        for r in range(n_res):
            if self.resources[r].is_image and self.resources[r].transient:
                last_layout[r] = LAYOUT_UNDEFINED

        for rank in range(n_live):
            var p_idx = self.compiled_pass_order[rank]
            var cur_q = self.passes[p_idx].queue_kind
            for acc in self.passes[p_idx].accesses:
                var rid = acc.resource_id
                var sa = _usage_to_vk_stage_access(acc.usage)
                var dst_st = sa[0]
                var dst_ac = sa[1]
                var is_wr = sa[2]
                var is_img = self.resources[rid].is_image
                var tgt_layout = _usage_to_vk_layout(acc.usage) if is_img else LAYOUT_UNDEFINED
                var prev_layout = last_layout[rid] if is_img else LAYOUT_UNDEFINED
                var r_vk_buf = self.resources[rid].vk_buffer if not is_img else 0
                var r_b_off = self.resources[rid].bind_offset if not is_img else 0
                var r_b_sz = (self.resources[rid].bind_size if self.resources[rid].bind_size > 0 else self.resources[rid].size_bytes) if not is_img else 0

                if is_wr:
                    if read_stages_q0[rid] != 0 or read_stages_q1[rid] != 0 or read_stages_q2[rid] != 0:
                        if read_stages_q0[rid] != 0:
                            var xq0 = RG_QUEUE_GRAPHICS != cur_q
                            if xq0:
                                if cur_q == RG_QUEUE_MAX_COMPUTE:
                                    self.max_handoff_count += 1
                                elif cur_q == RG_QUEUE_ASYNC_COMPUTE:
                                    self.async_compute_handoff_count += 1
                                if last_read_pass_q0[rid] >= 0:
                                    self.barriers.append(
                                        RgBarrierRecord(
                                            last_read_pass_q0[rid],
                                            rid,
                                            read_stages_q0[rid],
                                            0,
                                            PIPELINE_BOTTOM,
                                            0,
                                            True,
                                            is_img,
                                            prev_layout,
                                            tgt_layout,
                                            False,
                                            r_vk_buf,
                                            r_b_off,
                                            r_b_sz,
                                            RG_QUEUE_GRAPHICS,
                                            cur_q,
                                            RG_QFOT_RELEASE,
                                        )
                                    )
                                    self.qfot_release_barriers_compiled += 1
                                self.qfot_acquire_barriers_compiled += 1
                            self.barriers.append(
                                RgBarrierRecord(
                                    p_idx,
                                    rid,
                                    read_stages_q0[rid],
                                    0,
                                    dst_st,
                                    dst_ac,
                                    xq0,
                                    is_img,
                                    prev_layout,
                                    tgt_layout,
                                    False,
                                    r_vk_buf,
                                    r_b_off,
                                    r_b_sz,
                                    RG_QUEUE_GRAPHICS,
                                    cur_q,
                                    RG_QFOT_ACQUIRE if xq0 else RG_QFOT_NONE,
                                )
                            )
                        if read_stages_q1[rid] != 0:
                            var xq1 = RG_QUEUE_ASYNC_COMPUTE != cur_q
                            if xq1:
                                if cur_q == RG_QUEUE_MAX_COMPUTE:
                                    self.max_handoff_count += 1
                                else:
                                    self.async_compute_handoff_count += 1
                                if last_read_pass_q1[rid] >= 0:
                                    self.barriers.append(
                                        RgBarrierRecord(
                                            last_read_pass_q1[rid],
                                            rid,
                                            read_stages_q1[rid],
                                            0,
                                            PIPELINE_BOTTOM,
                                            0,
                                            True,
                                            is_img,
                                            prev_layout,
                                            tgt_layout,
                                            False,
                                            r_vk_buf,
                                            r_b_off,
                                            r_b_sz,
                                            RG_QUEUE_ASYNC_COMPUTE,
                                            cur_q,
                                            RG_QFOT_RELEASE,
                                        )
                                    )
                                    self.qfot_release_barriers_compiled += 1
                                self.qfot_acquire_barriers_compiled += 1
                            self.barriers.append(
                                RgBarrierRecord(
                                    p_idx,
                                    rid,
                                    read_stages_q1[rid],
                                    0,
                                    dst_st,
                                    dst_ac,
                                    xq1,
                                    is_img,
                                    prev_layout,
                                    tgt_layout,
                                    False,
                                    r_vk_buf,
                                    r_b_off,
                                    r_b_sz,
                                    RG_QUEUE_ASYNC_COMPUTE,
                                    cur_q,
                                    RG_QFOT_ACQUIRE if xq1 else RG_QFOT_NONE,
                                )
                            )
                        if read_stages_q2[rid] != 0:
                            var xq2 = RG_QUEUE_MAX_COMPUTE != cur_q
                            if xq2:
                                self.max_handoff_count += 1
                                if last_read_pass_q2[rid] >= 0:
                                    self.barriers.append(
                                        RgBarrierRecord(
                                            last_read_pass_q2[rid],
                                            rid,
                                            read_stages_q2[rid],
                                            0,
                                            PIPELINE_BOTTOM,
                                            0,
                                            True,
                                            is_img,
                                            prev_layout,
                                            tgt_layout,
                                            False,
                                            r_vk_buf,
                                            r_b_off,
                                            r_b_sz,
                                            RG_QUEUE_MAX_COMPUTE,
                                            cur_q,
                                            RG_QFOT_RELEASE,
                                        )
                                    )
                                    self.qfot_release_barriers_compiled += 1
                                self.qfot_acquire_barriers_compiled += 1
                            self.barriers.append(
                                RgBarrierRecord(
                                    p_idx,
                                    rid,
                                    read_stages_q2[rid],
                                    0,
                                    dst_st,
                                    dst_ac,
                                    xq2,
                                    is_img,
                                    prev_layout,
                                    tgt_layout,
                                    False,
                                    r_vk_buf,
                                    r_b_off,
                                    r_b_sz,
                                    RG_QUEUE_MAX_COMPUTE,
                                    cur_q,
                                    RG_QFOT_ACQUIRE if xq2 else RG_QFOT_NONE,
                                )
                            )
                    elif last_write_stage[rid] != 0:
                        var src_q = last_write_queue[rid]
                        var xqw = src_q != cur_q
                        if xqw:
                            if src_q == RG_QUEUE_MAX_COMPUTE or cur_q == RG_QUEUE_MAX_COMPUTE:
                                self.max_handoff_count += 1
                            else:
                                self.async_compute_handoff_count += 1
                            if last_write_pass[rid] >= 0:
                                self.barriers.append(
                                    RgBarrierRecord(
                                        last_write_pass[rid],
                                        rid,
                                        last_write_stage[rid],
                                        last_write_access[rid],
                                        PIPELINE_BOTTOM,
                                        0,
                                        True,
                                        is_img,
                                        prev_layout,
                                        tgt_layout,
                                        False,
                                        r_vk_buf,
                                        r_b_off,
                                        r_b_sz,
                                        src_q,
                                        cur_q,
                                        RG_QFOT_RELEASE,
                                    )
                                )
                                self.qfot_release_barriers_compiled += 1
                            self.qfot_acquire_barriers_compiled += 1
                        self.barriers.append(
                            RgBarrierRecord(
                                p_idx,
                                rid,
                                last_write_stage[rid],
                                last_write_access[rid],
                                dst_st,
                                dst_ac,
                                xqw,
                                is_img,
                                prev_layout,
                                tgt_layout,
                                False,
                                r_vk_buf,
                                r_b_off,
                                r_b_sz,
                                src_q,
                                cur_q,
                                RG_QFOT_ACQUIRE if xqw else RG_QFOT_NONE,
                            )
                        )
                    elif is_img and prev_layout != tgt_layout and not aliased_img_init[rid]:
                        self.barriers.append(
                            RgBarrierRecord(
                                p_idx,
                                rid,
                                PIPELINE_TOP if prev_layout == LAYOUT_UNDEFINED else PIPELINE_COMPUTE,
                                0 if prev_layout == LAYOUT_UNDEFINED else Int(ACCESS_SHADER_READ),
                                dst_st,
                                dst_ac,
                                False,
                                True,
                                prev_layout,
                                tgt_layout,
                                False,
                                0,
                                0,
                                0,
                                cur_q,
                                cur_q,
                            )
                        )
                    aliased_img_init[rid] = False
                    last_write_stage[rid] = dst_st
                    last_write_access[rid] = dst_ac
                    last_write_queue[rid] = cur_q
                    last_write_pass[rid] = p_idx
                    if is_img:
                        last_layout[rid] = tgt_layout
                    synced_stages_q0[rid] = 0
                    synced_stages_q1[rid] = 0
                    synced_stages_q2[rid] = 0
                    read_stages_q0[rid] = 0
                    read_stages_q1[rid] = 0
                    read_stages_q2[rid] = 0
                    last_read_pass_q0[rid] = -1
                    last_read_pass_q1[rid] = -1
                    last_read_pass_q2[rid] = -1
                else:
                    if last_write_stage[rid] != 0:
                        var need_barrier = False
                        if cur_q == RG_QUEUE_GRAPHICS:
                            if (synced_stages_q0[rid] & dst_st) != dst_st:
                                need_barrier = True
                                synced_stages_q0[rid] |= dst_st
                        elif cur_q == RG_QUEUE_ASYNC_COMPUTE:
                            if (synced_stages_q1[rid] & dst_st) != dst_st:
                                need_barrier = True
                                synced_stages_q1[rid] |= dst_st
                        else:
                            if (synced_stages_q2[rid] & dst_st) != dst_st:
                                need_barrier = True
                                synced_stages_q2[rid] |= dst_st
                        if need_barrier:
                            var src_q = last_write_queue[rid]
                            var xqr = src_q != cur_q
                            if xqr:
                                if src_q == RG_QUEUE_MAX_COMPUTE or cur_q == RG_QUEUE_MAX_COMPUTE:
                                    self.max_handoff_count += 1
                                else:
                                    self.async_compute_handoff_count += 1
                                if last_write_pass[rid] >= 0:
                                    self.barriers.append(
                                        RgBarrierRecord(
                                            last_write_pass[rid],
                                            rid,
                                            last_write_stage[rid],
                                            last_write_access[rid],
                                            PIPELINE_BOTTOM,
                                            0,
                                            True,
                                            is_img,
                                            prev_layout,
                                            tgt_layout,
                                            False,
                                            r_vk_buf,
                                            r_b_off,
                                            r_b_sz,
                                            src_q,
                                            cur_q,
                                            RG_QFOT_RELEASE,
                                        )
                                    )
                                    self.qfot_release_barriers_compiled += 1
                                self.qfot_acquire_barriers_compiled += 1
                            self.barriers.append(
                                RgBarrierRecord(
                                    p_idx,
                                    rid,
                                    last_write_stage[rid],
                                    last_write_access[rid],
                                    dst_st,
                                    dst_ac,
                                    xqr,
                                    is_img,
                                    prev_layout,
                                    tgt_layout,
                                    False,
                                    r_vk_buf,
                                    r_b_off,
                                    r_b_sz,
                                    src_q,
                                    cur_q,
                                    RG_QFOT_ACQUIRE if xqr else RG_QFOT_NONE,
                                )
                            )
                    elif is_img and not self.resources[rid].transient:
                        # Persistent image read before any write in this frame (e.g. TSR4 ping-pong history/lock):
                        # emit an initial layout-sync record so `build_pass_barrier_batch` transitions from
                        # its live `image_layout` (`LAYOUT_GENERAL` or `LAYOUT_UNDEFINED`) to `tgt_layout`!
                        self.barriers.append(
                            RgBarrierRecord(
                                p_idx,
                                rid,
                                PIPELINE_COMPUTE,
                                Int(ACCESS_SHADER_WRITE),
                                dst_st,
                                dst_ac,
                                False,
                                True,
                                LAYOUT_UNDEFINED,
                                tgt_layout,
                                False,
                                0,
                                0,
                                0,
                                cur_q,
                                cur_q,
                            )
                        )
                    if is_img:
                        last_layout[rid] = tgt_layout
                    if cur_q == RG_QUEUE_GRAPHICS:
                        read_stages_q0[rid] |= dst_st
                        last_read_pass_q0[rid] = p_idx
                    elif cur_q == RG_QUEUE_ASYNC_COMPUTE:
                        read_stages_q1[rid] |= dst_st
                        last_read_pass_q1[rid] = p_idx
                    else:
                        read_stages_q2[rid] |= dst_st
                        last_read_pass_q2[rid] = p_idx

        # 3. Multi-queue `RgCommandBatch` splits across Graphics, Async Compute & MAX GPU timeline semaphores,
        #    with exact `ssa_edges`-derived `wait_batch_mask` / `signal_batch_mask` for cross-queue overlap!
        if n_live > 0:
            var cur_batch_q = self.passes[self.compiled_pass_order[0]].queue_kind
            var cur_batch_indep_async = (
                cur_batch_q == RG_QUEUE_ASYNC_COMPUTE and initial_indegree[self.compiled_pass_order[0]] == 0
            )
            var batch_start = 0
            for rank in range(1, n_live):
                var pid_r = self.compiled_pass_order[rank]
                var pq = self.passes[pid_r].queue_kind
                var is_indep_async = pq == RG_QUEUE_ASYNC_COMPUTE and initial_indegree[pid_r] == 0
                if pq != cur_batch_q or is_indep_async != cur_batch_indep_async:
                    var b_idx = len(self.command_batches)
                    self.command_batches.append(
                        RgCommandBatch(b_idx, cur_batch_q, batch_start, rank - 1, 0, 0, 0, 0, False)
                    )
                    cur_batch_q = pq
                    cur_batch_indep_async = is_indep_async
                    batch_start = rank
            var last_idx = len(self.command_batches)
            self.command_batches.append(
                RgCommandBatch(last_idx, cur_batch_q, batch_start, n_live - 1, 0, 0, 0, 0, False)
            )

            var n_batches = len(self.command_batches)
            var pass_to_batch = List[Int](length=n_passes, fill=-1)
            for bi in range(n_batches):
                for r_i in range(self.command_batches[bi].first_pass, self.command_batches[bi].last_pass + 1):
                    pass_to_batch[self.compiled_pass_order[r_i]] = bi

            # Derive wait/signal bitmasks directly from live SSA dependency edges
            for e in self.ssa_edges:
                var bp = pass_to_batch[e.producer_pass] if (e.producer_pass >= 0 and e.producer_pass < n_passes) else -1
                var bc = pass_to_batch[e.consumer_pass] if (e.consumer_pass >= 0 and e.consumer_pass < n_passes) else -1
                if bp >= 0 and bc >= 0 and bp < bc:
                    if bp < 64:
                        self.command_batches[bc].wait_batch_mask |= UInt64(1) << UInt64(bp)
                    if bc < 64:
                        self.command_batches[bp].signal_batch_mask |= UInt64(1) << UInt64(bc)

            # Assign timeline semaphore steps strictly from cross-queue SSA edges (enabling overlap when independent!)
            var next_tl_step = 0
            for bi in range(n_batches):
                var q_i = self.command_batches[bi].queue_kind
                var sig_m = self.command_batches[bi].signal_batch_mask
                var needs_xqueue_signal = False
                for bj in range(bi + 1, min(64, n_batches)):
                    if ((sig_m >> UInt64(bj)) & UInt64(1)) != 0 and self.command_batches[bj].queue_kind != q_i:
                        needs_xqueue_signal = True
                        break
                if needs_xqueue_signal:
                    next_tl_step += 1
                    self.command_batches[bi].signal_timeline_step = next_tl_step

            for bi in range(n_batches):
                var q_i = self.command_batches[bi].queue_kind
                var wait_m = self.command_batches[bi].wait_batch_mask
                var max_wait_step = 0
                for bp in range(min(64, bi)):
                    if ((wait_m >> UInt64(bp)) & UInt64(1)) != 0 and self.command_batches[bp].queue_kind != q_i:
                        var s_step = self.command_batches[bp].signal_timeline_step
                        if s_step > max_wait_step:
                            max_wait_step = s_step
                self.command_batches[bi].wait_timeline_step = max_wait_step
                # Overlap-capable when an early independent async-compute batch has zero waits (`wait_m == 0`),
                # or when an immediately preceding different-queue batch has no SSA dependency into `bi`.
                if q_i == RG_QUEUE_ASYNC_COMPUTE and wait_m == UInt64(0):
                    self.command_batches[bi].overlap_capable = True
                elif bi > 0 and self.command_batches[bi - 1].queue_kind != q_i:
                    var prev_bit = (wait_m >> UInt64(bi - 1)) & UInt64(1) if (bi - 1) < 64 else UInt64(0)
                    self.command_batches[bi].overlap_capable = prev_bit == 0

        return True

    def find_compiled_pass(self, name: String) -> Int:
        """Returns the live pass index in `compiled_pass_order` matching `name`, or `-1` if culled/absent."""
        for p_idx in self.compiled_pass_order:
            if self.passes[p_idx].name == name:
                return p_idx
        return -1

    def is_pass_live(self, pass_idx: Int) -> Bool:
        """Returns True iff `pass_idx` survived dead-pass culling and is scheduled in `compiled_pass_order`."""
        if pass_idx < 0 or pass_idx >= len(self.passes):
            return False
        return (not self.passes[pass_idx].culled) and self.passes[pass_idx].topo_rank >= 0

    def passes_share_merge_group(self, pass_a: Int, pass_b: Int) -> Bool:
        """Returns True iff `pass_a` and `pass_b` are compiled into the same `VK_KHR_dynamic_rendering` merge group."""
        if not self.is_pass_live(pass_a) or not self.is_pass_live(pass_b):
            return False
        var ga = self.passes[pass_a].merged_group_id
        return ga >= 0 and ga == self.passes[pass_b].merged_group_id

    def _queue_family_for_kind(self, kind: Int, graphics_family: UInt32, compute_family: UInt32) -> UInt32:
        if kind == RG_QUEUE_ASYNC_COMPUTE:
            return compute_family
        if kind == RG_QUEUE_GRAPHICS:
            return graphics_family
        return VK_QUEUE_FAMILY_IGNORED

    def build_pass_barrier_batch(
        self,
        pass_index: Int,
        graphics_family: UInt32 = 0,
        compute_family: UInt32 = 0,
        include_images: Bool = True,
    ) -> VkBarrierBatch:
        """Builds a single coalesced `VkBarrierBatch` (`VkDependencyInfo`) for all pre-pass barriers
        (including cross-queue consumer-acquire QFOT barriers, skipping producer-release barriers) before `pass_index`."""
        var batch = VkBarrierBatch()
        for b in self.barriers:
            if b.pass_index != pass_index or b.qfot_role == RG_QFOT_RELEASE:
                continue
            var sq = VK_QUEUE_FAMILY_IGNORED
            var dq = VK_QUEUE_FAMILY_IGNORED
            if b.cross_queue_handoff and b.src_queue_kind != b.dst_queue_kind and not self.resources[b.resource_id].concurrent_sharing:
                sq = self._queue_family_for_kind(b.src_queue_kind, graphics_family, compute_family)
                dq = self._queue_family_for_kind(b.dst_queue_kind, graphics_family, compute_family)
                if sq == VK_QUEUE_FAMILY_IGNORED or dq == VK_QUEUE_FAMILY_IGNORED or sq == dq:
                    sq = VK_QUEUE_FAMILY_IGNORED
                    dq = VK_QUEUE_FAMILY_IGNORED
            var is_distinct_qfot_acq = (b.qfot_role == RG_QFOT_ACQUIRE) and (sq != dq)
            var b_src_st = PIPELINE_TOP if is_distinct_qfot_acq else b.src_stage
            var b_src_ac = 0 if is_distinct_qfot_acq else b.src_access
            if b.is_image_barrier:
                if not include_images:
                    continue
                ref res = self.resources[b.resource_id]
                if res.vk_image != 0:
                    var old_l = LAYOUT_UNDEFINED if b.is_aliasing_barrier else res.image_layout
                    if old_l != b.new_layout or b.is_aliasing_barrier or sq != dq:
                        var eff_src_stage = PIPELINE_TOP if old_l == LAYOUT_UNDEFINED else b_src_st
                        var eff_src_access = 0 if old_l == LAYOUT_UNDEFINED else b_src_ac
                        batch.add_image(
                            res.vk_image,
                            old_l,
                            b.new_layout,
                            eff_src_stage,
                            eff_src_access,
                            b.dst_stage,
                            b.dst_access,
                            res.image_aspect,
                            0,
                            res.image_mip_levels,
                            0,
                            res.image_layers,
                            sq,
                            dq,
                        )
                    elif b.old_layout != LAYOUT_UNDEFINED:
                        batch.add_memory(b_src_st, b_src_ac, b.dst_stage, b.dst_access)
                else:
                    batch.add_memory(b_src_st, b_src_ac, b.dst_stage, b.dst_access)
            elif b.is_aliasing_barrier:
                batch.add_memory(b_src_st, b_src_ac, b.dst_stage, b.dst_access)
            else:
                var rid = b.resource_id
                var buf_h = b.buffer_handle if b.buffer_handle != 0 else self.resources[rid].vk_buffer
                if buf_h != 0:
                    var b_off = b.buffer_offset if b.buffer_handle != 0 else self.resources[rid].bind_offset
                    var b_sz = b.buffer_size if b.buffer_handle != 0 else (
                        self.resources[rid].bind_size if self.resources[rid].bind_size > 0 else self.resources[rid].size_bytes
                    )
                    batch.add_buffer(buf_h, b_off, b_sz, b_src_st, b_src_ac, b.dst_stage, b.dst_access, sq, dq)
                else:
                    batch.add_memory(b_src_st, b_src_ac, b.dst_stage, b.dst_access)
        return batch^

    def build_pass_release_barrier_batch(
        self,
        pass_index: Int,
        graphics_family: UInt32 = 0,
        compute_family: UInt32 = 0,
        include_images: Bool = True,
    ) -> VkBarrierBatch:
        """Builds a coalesced `VkBarrierBatch` for all post-pass cross-queue producer-release QFOT barriers
        emitted after `pass_index` when `graphics_family != compute_family` (#002)."""
        var batch = VkBarrierBatch()
        for b in self.barriers:
            if b.pass_index != pass_index or b.qfot_role != RG_QFOT_RELEASE or self.resources[b.resource_id].concurrent_sharing:
                continue
            var sq = self._queue_family_for_kind(b.src_queue_kind, graphics_family, compute_family)
            var dq = self._queue_family_for_kind(b.dst_queue_kind, graphics_family, compute_family)
            if sq == VK_QUEUE_FAMILY_IGNORED or dq == VK_QUEUE_FAMILY_IGNORED or sq == dq:
                continue
            if b.is_image_barrier:
                if not include_images:
                    continue
                ref res = self.resources[b.resource_id]
                if res.vk_image != 0:
                    batch.add_image(
                        res.vk_image,
                        res.image_layout,
                        b.new_layout,
                        b.src_stage,
                        b.src_access,
                        PIPELINE_BOTTOM,
                        0,
                        res.image_aspect,
                        0,
                        res.image_mip_levels,
                        0,
                        res.image_layers,
                        sq,
                        dq,
                    )
            else:
                var rid = b.resource_id
                var buf_h = b.buffer_handle if b.buffer_handle != 0 else self.resources[rid].vk_buffer
                if buf_h != 0:
                    var b_off = b.buffer_offset if b.buffer_handle != 0 else self.resources[rid].bind_offset
                    var b_sz = b.buffer_size if b.buffer_handle != 0 else (
                        self.resources[rid].bind_size if self.resources[rid].bind_size > 0 else self.resources[rid].size_bytes
                    )
                    batch.add_buffer(buf_h, b_off, b_sz, b.src_stage, b.src_access, PIPELINE_BOTTOM, 0, sq, dq)
        return batch^

    def _advance_pass_image_layouts(mut self, pass_index: Int):
        """Updates tracked `RgResourceDesc.image_layout` after emitting `include_images=True` barriers."""
        for i in range(len(self.barriers)):
            if (
                self.barriers[i].pass_index == pass_index
                and self.barriers[i].qfot_role != RG_QFOT_RELEASE
                and self.barriers[i].is_image_barrier
            ):
                var rid = self.barriers[i].resource_id
                if rid >= 0 and rid < len(self.resources) and self.resources[rid].vk_image != 0:
                    self.resources[rid].image_layout = self.barriers[i].new_layout

    def emit_pass_barriers(
        mut self, mut vk: VulkanGpu, cmd_slot: Int, pass_index: Int, include_images: Bool = True
    ):
        """Coalesces all Sync2 memory, buffer, and image barriers before `pass_index` into ONE `vkCmdPipelineBarrier2` call."""
        self.passes_executed_last_frame += 1
        var gfx_fam = vk.family
        var cmp_fam = vk.side_family if vk.has_side_queue() else vk.family
        var batch = self.build_pass_barrier_batch(pass_index, gfx_fam, cmp_fam, include_images=include_images)
        var total = batch.total_count()
        if total > 0:
            self.buffer_barriers_emitted_last_frame += len(batch.buffer_barriers)
            self.image_barriers_emitted_last_frame += len(batch.image_barriers)
            _ = vk.cmd_pipeline_barrier2_batch(cmd_slot, batch)
            self.barriers_emitted_last_frame += total
            self.batched_barrier_calls_last_frame += 1
        if include_images:
            self._advance_pass_image_layouts(pass_index)

    def emit_pass_barriers_to_recorder(
        mut self,
        mut rec: CommandRecorder,
        pass_index: Int,
        graphics_family: UInt32 = 0,
        compute_family: UInt32 = 0,
        include_images: Bool = True,
    ) -> Int:
        """Emits a pass's coalesced `VkDependencyInfo` barrier batch into a per-thread `CommandRecorder`."""
        self.passes_executed_last_frame += 1
        var batch = self.build_pass_barrier_batch(pass_index, graphics_family, compute_family, include_images)
        var n = rec.cmd_pipeline_barrier2_batch(batch)
        if n > 0:
            self.barriers_emitted_last_frame += n
            self.buffer_barriers_emitted_last_frame += len(batch.buffer_barriers)
            self.image_barriers_emitted_last_frame += len(batch.image_barriers)
            self.batched_barrier_calls_last_frame += 1
        if include_images:
            self._advance_pass_image_layouts(pass_index)
        return n

    def emit_pass_image_transition(
        mut self,
        mut vk: VulkanGpu,
        cmd_slot: Int,
        pass_index: Int,
        resource_id: Int,
        mut img: VulkanImage,
    ) -> Bool:
        """Emits all compiled image layout transition / aliasing barriers for `resource_id` before `pass_index`."""
        var any_emitted = False
        var gfx_fam = vk.family
        var cmp_fam = vk.side_family if vk.has_side_queue() else vk.family
        var batch = VkBarrierBatch()
        var final_layout = img.layout
        var aspect = ASPECT_DEPTH if img.format == FORMAT_D32_SFLOAT else ASPECT_COLOR
        for b in self.barriers:
            if b.pass_index == pass_index and b.resource_id == resource_id and b.is_image_barrier and b.qfot_role != RG_QFOT_RELEASE:
                var sq = VK_QUEUE_FAMILY_IGNORED
                var dq = VK_QUEUE_FAMILY_IGNORED
                if b.cross_queue_handoff and b.src_queue_kind != b.dst_queue_kind and not self.resources[b.resource_id].concurrent_sharing:
                    sq = self._queue_family_for_kind(b.src_queue_kind, gfx_fam, cmp_fam)
                    dq = self._queue_family_for_kind(b.dst_queue_kind, gfx_fam, cmp_fam)
                var old_l = LAYOUT_UNDEFINED if b.is_aliasing_barrier else final_layout
                if old_l != b.new_layout or b.is_aliasing_barrier or sq != dq:
                    batch.add_image(
                        img.image,
                        old_l,
                        b.new_layout,
                        b.src_stage,
                        b.src_access,
                        b.dst_stage,
                        b.dst_access,
                        aspect,
                        0,
                        UInt32(max(1, img.mip_levels)),
                        0,
                        UInt32(max(1, img.layers)),
                        sq,
                        dq,
                    )
                    final_layout = b.new_layout
                else:
                    batch.add_memory(b.src_stage, b.src_access, b.dst_stage, b.dst_access)
                any_emitted = True
        if any_emitted:
            var n = vk.cmd_pipeline_barrier2_batch(cmd_slot, batch)
            img.layout = final_layout
            self.barriers_emitted_last_frame += n
            self.batched_barrier_calls_last_frame += 1
        return any_emitted

    def aliasing_metrics(self) -> RgAliasingMetrics:
        """Returns a structured snapshot of transient VRAM aliasing savings and compiled barrier counts."""
        var transient_cnt = 0
        for r in range(len(self.resources)):
            if self.resources[r].transient and self.resources[r].last_pass >= 0:
                transient_cnt += 1
        var saved = max(0, self.unaliased_transient_bytes - self.aliased_peak_bytes)
        return RgAliasingMetrics(
            self.unaliased_transient_bytes,
            self.aliased_peak_bytes,
            saved,
            self.aliasing_savings_ratio(),
            transient_cnt,
            len(self.barriers),
        )

    def aliasing_savings_ratio(self) -> Float32:
        if self.unaliased_transient_bytes <= 0:
            return Float32(0.0)
        return Float32(1.0) - Float32(self.aliased_peak_bytes) / Float32(self.unaliased_transient_bytes)

    def format_gpu_profile_summary(self) -> String:
        """Formats per-pass `VkQueryPool` GPU milliseconds & `OffsetAllocator` VRAM watermarks."""
        var out = String("AaaRenderGraph GPU Profile (total=") + String(Int(self.total_gpu_ms * 1000.0)) + " us, aliased=" + String(self.aliased_peak_bytes // 1024) + " KiB / " + String(self.unaliased_transient_bytes // 1024) + " KiB): "
        for i in range(len(self.pass_timings)):
            if i > 0:
                out += ", "
            out += self.pass_timings[i].pass_name + "=" + String(Int(self.pass_timings[i].gpu_ns // 1000)) + "us"
        return out


@fieldwise_init
struct ResidencyUploadItem(Copyable, ImplicitlyCopyable, Movable):
    """Queued byte-budgeted GPU mip or meshlet LOD upload request."""
    var target_id: Int
    var sub_level: Int
    var byte_size: Int
    var priority: Int
    var is_mesh_lod: Bool


def bc_format_mip_bytes(width: Int, height: Int, mip_level: Int, vk_format: UInt32) -> Tuple[Int, Int, Int]:
    """Computes `(mip_w, mip_h, byte_size)` for a single mip level of a Vulkan texture format."""
    var mw = max(1, width >> max(0, mip_level))
    var mh = max(1, height >> max(0, mip_level))
    if (
        vk_format == FORMAT_BC7_SRGB
        or vk_format == FORMAT_BC7_UNORM
        or vk_format == FORMAT_BC5_UNORM
        or vk_format == FORMAT_BC6H_UFLOAT
    ):
        var bx = (mw + 3) // 4
        var by = (mh + 3) // 4
        return (mw, mh, bx * by * 16)
    if vk_format == FORMAT_R8_UNORM:
        return (mw, mh, mw * mh)
    if vk_format == FORMAT_R16G16B16A16_SFLOAT:
        return (mw, mh, mw * mh * 8)
    return (mw, mh, mw * mh * 4)


struct AaaResidencyStreamer(Movable):
    """Zero-hitch GPU Mip-Tail & Meshlet Residency Feedback Streamer (non-blocking `LinearStagingRing` + timeline)."""
    var resident_min_mip: List[Int]     # Current resident finest mip per bindless texture
    var requested_min_mip: List[Int]    # GPU feedback requested finest mip
    var streamed_bytes_total: Int
    var streamed_chunks_last_tick: Int
    var upload_queue: List[ResidencyUploadItem]
    var drained_bytes_last_tick: Int
    var slot_images: List[VulkanImage]
    var slot_vram_bytes: List[Int]
    var slot_mip_mask: List[UInt32]
    var slot_layouts_init: List[Bool]
    var slot_bindless_idx: List[Int]
    var vram_live_bytes: Int
    var vk_ptr: Int
    var initial_tail_mip: Int
    var staging_ring: LinearStagingRing
    var staging_tracker: AsyncStagingRingTracker
    var ring_initialized: Bool
    var ring_cursor: Int
    var cmd_base: Int
    var cmd_count: Int
    var slot_fence_values: List[UInt64]
    var retired_uploads_total: Int

    def __init__(out self, max_textures: Int = 256, initial_tail_mip: Int = 4):
        self.resident_min_mip = List[Int](length=max_textures, fill=initial_tail_mip)
        self.requested_min_mip = List[Int](length=max_textures, fill=initial_tail_mip)
        self.streamed_bytes_total = 0
        self.streamed_chunks_last_tick = 0
        self.upload_queue = List[ResidencyUploadItem]()
        self.drained_bytes_last_tick = 0
        self.slot_images = List[VulkanImage](capacity=max_textures)
        for _ in range(max_textures):
            self.slot_images.append(VulkanImage())
        self.slot_vram_bytes = List[Int](length=max_textures, fill=0)
        self.slot_mip_mask = List[UInt32](length=max_textures, fill=0)
        self.slot_layouts_init = List[Bool](length=max_textures, fill=False)
        self.slot_bindless_idx = List[Int](length=max_textures, fill=-1)
        self.vram_live_bytes = 0
        self.vk_ptr = 0
        self.initial_tail_mip = initial_tail_mip
        self.staging_ring = LinearStagingRing()
        self.staging_tracker = AsyncStagingRingTracker()
        self.ring_initialized = False
        self.ring_cursor = 0
        self.cmd_base = -1
        self.cmd_count = 0
        self.slot_fence_values = List[UInt64](length=FRAMES_IN_FLIGHT, fill=UInt64(0))
        self.retired_uploads_total = 0

    def _ensure_slot(mut self, slot: Int):
        if slot < 0:
            return
        while len(self.resident_min_mip) <= slot:
            self.resident_min_mip.append(self.initial_tail_mip)
            self.requested_min_mip.append(self.initial_tail_mip)
        while len(self.slot_images) <= slot:
            self.slot_images.append(VulkanImage())
            self.slot_vram_bytes.append(0)
            self.slot_mip_mask.append(0)
            self.slot_layouts_init.append(False)
            self.slot_bindless_idx.append(-1)

    def attach_vulkan(mut self, mut vk: VulkanGpu):
        self.vk_ptr = Int(Pointer(to=vk))
        if vk.device != 0 and len(vk.command_buffers) == 0:
            _ = vk.allocate_command_buffers(1)

    def retire_completed_uploads(mut self) -> Int:
        """Non-blocking timeline poll: retires finished staging ring slices with zero CPU stalls."""
        if self.vk_ptr == 0 or not self.ring_initialized:
            return 0
        ref vk = Pointer[VulkanGpu, MutAnyOrigin](unsafe_from_address=self.vk_ptr)[unsafe_offset=0]
        if vk.device == 0:
            return 0
        var done = vk.timeline_value()
        var retired = self.staging_tracker.retire_up_to(done)
        for rs in range(len(self.slot_fence_values)):
            if self.slot_fence_values[rs] != 0 and done >= self.slot_fence_values[rs]:
                self.staging_ring.reset_slot(vk, rs)
                self.slot_fence_values[rs] = 0
        self.retired_uploads_total += retired
        return retired

    def detach_vulkan(mut self):
        if self.vk_ptr != 0 and self.ring_initialized:
            ref vk = Pointer[VulkanGpu, MutAnyOrigin](unsafe_from_address=self.vk_ptr)[unsafe_offset=0]
            if vk.device != 0:
                for rs in range(len(self.slot_fence_values)):
                    if self.slot_fence_values[rs] != 0 and not vk.is_device_lost():
                        _ = vk.wait(self.slot_fence_values[rs])
                    self.slot_fence_values[rs] = 0
                self.staging_ring.shutdown(vk)
        self.ring_initialized = False
        self.cmd_base = -1
        self.cmd_count = 0
        for i in range(len(self.slot_images)):
            if self.slot_images[i].image != 0:
                self.slot_images[i] = VulkanImage()
            self.slot_vram_bytes[i] = 0
            self.slot_mip_mask[i] = 0
            self.slot_layouts_init[i] = False
            self.slot_bindless_idx[i] = -1
        self.vram_live_bytes = 0
        self.vk_ptr = 0

    def upload_mip_to_slot(
        mut self,
        slot: Int,
        mip_level: Int,
        width: Int,
        height: Int,
        mip_count: Int,
        vk_format: UInt32,
        data_ptr: Int,
        data_bytes: Int,
    ) -> Int:
        """Uploads a single mip through `LinearStagingRing` with non-blocking timeline retirement (no `vk.wait(f)`)."""
        if slot < 0 or self.vk_ptr == 0:
            return 0
        ref vk = Pointer[VulkanGpu, MutAnyOrigin](unsafe_from_address=self.vk_ptr)[unsafe_offset=0]
        if vk.device == 0:
            return 0
        if not self.ring_initialized:
            if not self.staging_ring.init(vk, 2 * 1024 * 1024):
                return 0
            var base = vk.allocate_extra_command_buffers(FRAMES_IN_FLIGHT)
            if base >= 0:
                self.cmd_base = base
                self.cmd_count = FRAMES_IN_FLIGHT
            else:
                if len(vk.command_buffers) == 0:
                    if not vk.allocate_command_buffers(1):
                        return 0
                self.cmd_base = 0
                self.cmd_count = 1
            self.ring_initialized = True

        _ = self.retire_completed_uploads()
        self._ensure_slot(slot)
        var eff_w = max(1, width)
        var eff_h = max(1, height)
        var eff_mips = max(1, min(16, mip_count))
        var eff_mip = max(0, min(eff_mips - 1, mip_level))

        if self.slot_images[slot].image != 0 and (
            self.slot_images[slot].width != eff_w
            or self.slot_images[slot].height != eff_h
            or self.slot_images[slot].format != vk_format
            or self.slot_images[slot].mip_levels != eff_mips
        ):
            _ = self.evict_slot_gpu(slot)

        if self.slot_images[slot].image == 0:
            var img = vk.create_image_2d(
                eff_w,
                eff_h,
                vk_format,
                IMAGE_USAGE_TRANSFER_TARGET | IMAGE_USAGE_SAMPLED,
                mip_levels=eff_mips,
            )
            if img.image == 0:
                return 0
            self.slot_images[slot] = img^
            self.slot_layouts_init[slot] = False

        var mip_info = bc_format_mip_bytes(eff_w, eff_h, eff_mip, vk_format)
        var mip_w = mip_info[0]
        var mip_h = mip_info[1]
        var expected_bytes = mip_info[2]
        var stage_bytes = max(16, max(expected_bytes, data_bytes))

        # Pick a free `LinearStagingRing` slot; only reclaim oldest slot if all ring slots are still in flight
        var rs = self.ring_cursor % FRAMES_IN_FLIGHT
        if self.slot_fence_values[rs] != 0:
            var alt = (rs + 1) % FRAMES_IN_FLIGHT
            if self.slot_fence_values[alt] == 0:
                rs = alt
            else:
                # Both slots in flight: wait only on the oldest fence (never on the new submit)
                var oldest = rs if self.slot_fence_values[rs] <= self.slot_fence_values[alt] else alt
                if not vk.is_device_lost():
                    _ = vk.wait(self.slot_fence_values[oldest])
                _ = self.retire_completed_uploads()
                if self.slot_fence_values[oldest] != 0:
                    self.staging_ring.reset_slot(vk, oldest)
                    self.slot_fence_values[oldest] = 0
                rs = oldest

        var sl = self.staging_ring.alloc(vk, rs, stage_bytes, align=256)
        if sl.cpu_address == 0 or sl.size < stage_bytes:
            return 0

        if data_ptr != 0 and data_bytes > 0:
            var copy_len = min(stage_bytes, data_bytes)
            _ = external_call["memcpy", Int](sl.cpu_address, data_ptr, copy_len)
            if copy_len < stage_bytes:
                _ = external_call["memset", Int](sl.cpu_address + copy_len, Int32(0), stage_bytes - copy_len)
        else:
            _ = external_call["memset", Int](sl.cpu_address, Int32(0x7F), stage_bytes)

        var cmd_slot = self.cmd_base + (rs % max(1, self.cmd_count))
        if not vk.begin_commands(cmd_slot):
            return 0

        if not self.slot_layouts_init[slot]:
            vk.transition_image_mip_range(
                cmd_slot,
                self.slot_images[slot],
                0,
                eff_mips,
                LAYOUT_UNDEFINED,
                LAYOUT_SHADER_READ_ONLY,
                PIPELINE_TOP,
                0,
                PIPELINE_COMPUTE,
                ACCESS_SHADER_READ,
            )
            self.slot_layouts_init[slot] = True
            self.slot_images[slot].layout = LAYOUT_SHADER_READ_ONLY

        vk.transition_image_mip_range(
            cmd_slot,
            self.slot_images[slot],
            eff_mip,
            1,
            LAYOUT_SHADER_READ_ONLY,
            LAYOUT_TRANSFER_TARGET,
            PIPELINE_COMPUTE | PIPELINE_FRAGMENT_SHADER,
            ACCESS_SHADER_READ,
            PIPELINE_TRANSFER,
            ACCESS_TRANSFER_WRITE,
        )
        self.staging_ring.upload_to_image_mip(
            vk, cmd_slot, rs, sl, self.slot_images[slot], eff_mip, mip_w, mip_h
        )
        vk.transition_image_mip_range(
            cmd_slot,
            self.slot_images[slot],
            eff_mip,
            1,
            LAYOUT_TRANSFER_TARGET,
            LAYOUT_SHADER_READ_ONLY,
            PIPELINE_TRANSFER,
            ACCESS_TRANSFER_WRITE,
            PIPELINE_COMPUTE | PIPELINE_FRAGMENT_SHADER,
            ACCESS_SHADER_READ,
        )
        var f = vk.submit(cmd_slot)
        if f == 0:
            return 0
        self.slot_fence_values[rs] = f
        self.staging_tracker.enqueue(rs, f, stage_bytes)
        self.ring_cursor = (rs + 1) % FRAMES_IN_FLIGHT

        self.slot_mip_mask[slot] |= UInt32(1) << UInt32(eff_mip)
        if eff_mip < self.resident_min_mip[slot]:
            self.resident_min_mip[slot] = eff_mip

        var prev_vram = self.slot_vram_bytes[slot]
        var vram_sz = max(stage_bytes, self.slot_images[slot].memory_bytes)
        self.slot_vram_bytes[slot] = vram_sz
        self.vram_live_bytes = max(0, self.vram_live_bytes - prev_vram + vram_sz)
        return vram_sz

    def evict_slot_gpu(mut self, slot: Int) -> Int:
        if slot < 0 or slot >= len(self.slot_images):
            return 0
        var freed = self.slot_vram_bytes[slot]
        if self.slot_images[slot].image != 0:
            if self.vk_ptr != 0:
                ref vk = Pointer[VulkanGpu, MutAnyOrigin](unsafe_from_address=self.vk_ptr)[unsafe_offset=0]
                if vk.device != 0:
                    vk.destroy_image(self.slot_images[slot])
                else:
                    self.slot_images[slot] = VulkanImage()
            else:
                self.slot_images[slot] = VulkanImage()
        self.slot_mip_mask[slot] = 0
        self.slot_layouts_init[slot] = False
        self.slot_bindless_idx[slot] = -1
        self.vram_live_bytes = max(0, self.vram_live_bytes - freed)
        self.slot_vram_bytes[slot] = 0
        if slot < len(self.resident_min_mip):
            self.resident_min_mip[slot] = self.initial_tail_mip
            self.requested_min_mip[slot] = self.initial_tail_mip
        return freed

    def record_gpu_feedback(mut self, tex_id: Int, needed_mip: Int):
        if tex_id >= 0 and tex_id < len(self.requested_min_mip):
            var clamped = max(0, needed_mip)
            if clamped < self.requested_min_mip[tex_id]:
                self.requested_min_mip[tex_id] = clamped

    def record_feedback(mut self, tex_id: Int, needed_mip: Int):
        self.record_gpu_feedback(tex_id, needed_mip)

    def enqueue_mip_upload(
        mut self,
        tex_id: Int,
        mip_level: Int,
        byte_size: Int,
        priority: Int = 0,
        is_mesh_lod: Bool = False,
    ):
        """Enqueues a byte-budgeted mip or LOD upload ordered by `(priority DESC, coarse mip_level DESC)`."""
        var clamped_bytes = max(1, byte_size)
        var lvl = max(0, mip_level)
        if (not is_mesh_lod) and tex_id >= 0 and tex_id < len(self.requested_min_mip):
            if lvl < self.requested_min_mip[tex_id]:
                self.requested_min_mip[tex_id] = lvl

        for i in range(len(self.upload_queue)):
            ref q = self.upload_queue[i]
            if q.target_id == tex_id and q.sub_level == lvl and q.is_mesh_lod == is_mesh_lod:
                if priority > q.priority:
                    q.priority = priority
                return

        var item = ResidencyUploadItem(tex_id, lvl, clamped_bytes, priority, is_mesh_lod)
        var ins = len(self.upload_queue)
        for i in range(len(self.upload_queue)):
            ref cur = self.upload_queue[i]
            if item.priority > cur.priority or (item.priority == cur.priority and item.sub_level > cur.sub_level):
                ins = i
                break
        self.upload_queue.insert(ins, item)

    def drain_uploads_within_budget(mut self, max_bytes_per_tick: Int) -> List[ResidencyUploadItem]:
        """Drains queued mip/LOD uploads in coarse-to-fine priority order within `max_bytes_per_tick`."""
        var drained = List[ResidencyUploadItem]()
        if max_bytes_per_tick <= 0 or len(self.upload_queue) == 0:
            self.drained_bytes_last_tick = 0
            return drained^

        var used_bytes = 0
        var idx = 0
        while idx < len(self.upload_queue):
            var cand = self.upload_queue[idx]
            if used_bytes + cand.byte_size <= max_bytes_per_tick or (used_bytes == 0 and len(drained) == 0):
                _ = self.upload_queue.pop(idx)
                used_bytes += cand.byte_size
                if (not cand.is_mesh_lod) and cand.target_id >= 0 and cand.target_id < len(self.resident_min_mip):
                    if cand.sub_level < self.resident_min_mip[cand.target_id]:
                        self.resident_min_mip[cand.target_id] = cand.sub_level
                drained.append(cand)
                if used_bytes >= max_bytes_per_tick:
                    break
            else:
                idx += 1

        self.drained_bytes_last_tick = used_bytes
        self.streamed_bytes_total += used_bytes
        self.streamed_chunks_last_tick = len(drained)
        return drained^

    def tick_streaming_budget(mut self, base_tex_dim: Int = 1024, byte_budget: Int = 512 * 1024) -> Int:
        """Streams missing high-res BC7 mip levels within `byte_budget` so frame time never hitches!"""
        if len(self.upload_queue) > 0:
            var q_drained = self.drain_uploads_within_budget(byte_budget)
            if len(q_drained) > 0:
                return len(q_drained)
        var used_bytes = 0
        var chunks = 0
        for tid in range(len(self.resident_min_mip)):
            while self.resident_min_mip[tid] > self.requested_min_mip[tid]:
                var next_mip = self.resident_min_mip[tid] - 1
                var mip_dim = max(4, base_tex_dim >> next_mip)
                var bc7_bytes = ((mip_dim + 3) // 4) * ((mip_dim + 3) // 4) * 16
                if used_bytes + bc7_bytes > byte_budget and chunks > 0:
                    self.streamed_chunks_last_tick = chunks
                    self.streamed_bytes_total += used_bytes
                    return chunks
                self.resident_min_mip[tid] = next_mip
                used_bytes += bc7_bytes
                chunks += 1
        self.streamed_chunks_last_tick = chunks
        self.streamed_bytes_total += used_bytes
        return chunks

    def tick_streaming(mut self, base_tex_dim: Int = 1024, byte_budget: Int = 512 * 1024) -> Int:
        return self.tick_streaming_budget(base_tex_dim, byte_budget)
