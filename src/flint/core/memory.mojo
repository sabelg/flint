"""Memory: tags, charges, arenas, budgets and the report (package 0.11).

Every large allocation the engine makes is charged to a *tag* (terrain, level,
meshes, assets, physics, entities, particles, journal, frame, render, audio,
and five GPU tags for the buffers the amdgpu and Vulkan backends create). Per
tag the tracker keeps the live bytes, the peak, the live allocation count, the
allocations ever made, a budget and how often the budget was crossed.

The counters live in one fixed-address mapping, `MEMORY_BASE`, like the safety
anchor (core/anchor.mojo): Mojo has no globals, and allocation sites (the brick
pool, the GPU backend, the renderer's model table) have no shared object to
reach. They are atomics, so jobs on any thread can charge. The mapping is made
by the first `MemCharge` or `Arena` a process creates (`memory_install`, safe to
repeat and to race); anything that charges holds one, so a charge never touches
an unmapped address. If the address is taken by something else the charges
turn themselves off (tag -1) and the engine runs untracked.

Two ways to charge:

- `MemCharge`: one owner's bytes under one tag. `set(bytes)` moves the tag by
  the difference; destroying the charge gives the bytes back, and copying it
  charges again (a copied list is a second allocation). Owners whose size
  changes often (the edit journal, CPU framebuffers) are re-measured once per
  frame instead of on every append.
- `Arena`: a bump allocator over one block, charged at its capacity. `reset`
  frees everything in it at once. The level arena (VoxelWorld) lives as long as
  a layer; the frame arenas (`FrameArenas`, one per GPU frame set) are reset
  when that frame set's fence has signalled, so memory written for a frame stays
  valid until the GPU is finished with it.

Fixed pools (bricks, bodies, particles, entity tables) are charged at their
capacity; their live and peak counts are read from the owners (see
gameplay/memory_report.mojo), so counting costs nothing on the hot path.

Budgets come from the `mem.budget.<tag>` console variables, in MiB (0 = none).
`memory_check_budgets` runs once per frame on the main thread, outside ticks:
memory is presentation and never changes the simulation.
"""
from std.collections import Dict, List
from std.ffi import external_call, _Global
from std.atomic import Atomic, Ordering
from std.sys import size_of
from std.sys.info import CompilationTarget
from flint.core.offset_allocator import (
    OA_NO_SPACE,
    OA_UNUSED,
    OffsetAllocation,
    OffsetAllocator,
)
from flint.platform.os import os_tls_get, os_tls_set, os_virtual_alloc, os_virtual_free, os_yield_thread

comptime _MEM_IS_WINDOWS: Bool = (not CompilationTarget.is_linux()) and (not CompilationTarget.is_macos())

comptime MEMORY_BYTES: Int = 16384
comptime MEMORY_MAGIC: Int = 0x314D454D4453  # "SDMEM1"
comptime _MEMORY_CTRL_KEY: StaticString = "FLINT_MEMORY_CTRL"

# Tags. CPU tags first, then the GPU ones from MEM_FIRST_GPU.
comptime MEM_TERRAIN: Int = 0     # brick pool: mixed 8^3 bricks
comptime MEM_LEVEL: Int = 1       # the level arena: chunk brick tables
comptime MEM_MESH: Int = 2        # CPU copies of the voxel chunk meshes
comptime MEM_ASSETS: Int = 3      # models, textures and clips from glb files
comptime MEM_PHYSICS: Int = 4     # the voxel-body pool
comptime MEM_ENTITIES: Int = 5    # the world's entity tables
comptime MEM_PARTICLES: Int = 6   # the particle pool
comptime MEM_JOURNAL: Int = 7     # the voxel edit journal
comptime MEM_FRAME: Int = 8       # frame arenas
comptime MEM_RENDER: Int = 9      # CPU framebuffers, HUD and vertex caches
comptime MEM_AUDIO: Int = 10      # decoded sound clips
comptime MEM_GPU_TARGETS: Int = 11   # colour, HUD, backdrop images
comptime MEM_GPU_FRAMES: Int = 12    # per-frame-set buffers: records, lists, tiles, shown image
comptime MEM_GPU_TERRAIN: Int = 13   # the voxel shadow volume
comptime MEM_GPU_TEXTURES: Int = 14  # the texture atlas
comptime MEM_GPU_SHADERS: Int = 15   # shader code, bloom cells, fault gate
comptime MEM_GPU_MESHES: Int = 16    # the chunk-mesh heap (package 1.6)
comptime MEM_TAGS: Int = 17
comptime MEM_FIRST_GPU: Int = 11
# Not tags: where GPU bytes live, charged beside the GPU tag of each buffer.
comptime MEM_DOMAIN_VRAM: Int = MEM_TAGS
comptime MEM_DOMAIN_GTT: Int = MEM_TAGS + 1

comptime MIB: Int = 1 << 20

# Word offsets in the mapping.
comptime W_MAGIC: Int = 0
comptime W_CPU_LIVE: Int = 64
comptime W_CPU_PEAK: Int = 72
comptime W_GPU_LIVE: Int = 80
comptime W_GPU_PEAK: Int = 88
comptime W_VRAM_LIVE: Int = 96
comptime W_VRAM_PEAK: Int = 104
comptime W_GTT_LIVE: Int = 112
comptime W_GTT_PEAK: Int = 120
comptime W_BREACHES: Int = 128  # budget crossings, all tags
comptime W_TAGS: Int = 256
comptime TAG_STRIDE: Int = 64
comptime T_LIVE: Int = 0
comptime T_PEAK: Int = 8
comptime T_COUNT: Int = 16
comptime T_ALLOCS: Int = 24
comptime T_BUDGET: Int = 32
comptime T_OVER: Int = 40
comptime T_BREACHES: Int = 48


def mem_tag_key(tag: Int) -> String:
    """The tag's short name: the JSON key and the end of its budget variable."""
    var keys = [
        "terrain", "level", "mesh", "assets", "physics", "entities", "particles",
        "journal", "frame", "render", "audio",
        "gpu.targets", "gpu.frames", "gpu.terrain", "gpu.textures", "gpu.shaders", "gpu.meshes",
    ]
    return String(keys[tag]) if tag >= 0 and tag < MEM_TAGS else String("unknown")


def mem_tag_gpu(tag: Int) -> Bool:
    return tag >= MEM_FIRST_GPU and tag < MEM_TAGS


def default_budget_mib(tag: Int) -> Float32:
    """Default budgets in MiB (0 = none), from the peaks measured on rog: the
    profiled `destruction` replay at 3440x1440 on amdgpu and every layer in the
    soak (docs/RESEARCH.md, 0.11). Pools and arenas of fixed size get their
    size with room; what grows with resolution (render, gpu.targets,
    gpu.frames) gets about twice the 3440x1440 figure, enough for 4K."""
    var budgets: List[Float32] = [
        8,     # terrain: the brick pool; 1.5 MiB measured, a 5 x 2 x 5 layer reserves 4.7
        1,     # level: chunk tables, 8 KiB for the largest layer today
        64,    # mesh: 26 MiB for Glenwood's chunk meshes
        384,   # assets: 244 MiB of models, textures and clips
        4,     # physics: the 300-body pool (2.8: LOOSE_BODY_CAP), its grids and samples, 3.1 MiB
        1,     # entities: the tables, 26 KiB
        1,     # particles: the 240-particle pool, 11 KiB
        16,    # journal: 64 KiB after the destruction run; grows with digging
        4,     # frame: three 1 MiB frame arenas
        192,   # render: 97 MiB at 3440x1440 (the CPU framebuffer and HUD images)
        8,     # audio: under 1 MiB of clips and music
        256,   # gpu.targets: 114 MiB at 3440x1440
        2048,  # gpu.frames: 986 MiB, mostly three 224 MiB triangle-record buffers
        192,   # gpu.terrain: the 128 MiB shadow volume and 34 MiB of GPU meshing (1.3)
        2304,  # gpu.textures: the atlas reserves 2 GiB (21 MiB of it in use)
        8,     # gpu.shaders: 2 MiB
        64,    # gpu.meshes: the 32 MiB chunk-mesh heap (package 1.6), 16 MiB of skinning heaps and 8 more once a mesh has morph targets (3.4)
    ]
    return budgets[tag] if tag >= 0 and tag < MEM_TAGS else Float32(0)


# ---------------------------------------------------------------------------
# The mapping (dynamic OS allocation via lock-free global control block)
# ---------------------------------------------------------------------------

# Control block layout (64B aligned, process-immortal so worker threads and late
# destructors can never hit a use-after-free during shutdown or process teardown):
#   slot 0 (offset 0): active_base (0 = shut down, 1 = installing, >1 = published base)
#   slot 1 (offset 8): backing_blk (16 KiB counter block, allocated once and retained)

def _init_memory_ctrl() -> Int:
    var ctrl = external_call["aligned_alloc", Int](Int(64), Int(64))
    if ctrl == 0:
        return 0
    var p = Pointer[Int64, origin=MutAnyOrigin](unsafe_from_address=ctrl)
    for i in range(8):
        p[unsafe_offset=i] = 0
    return ctrl


comptime _MEMORY_GLOBAL = _Global["FLINT_MEMORY_CTRL", _init_memory_ctrl]


@always_inline
def _memory_ctrl_addr() -> Int:
    var slot = external_call["KGEN_CompilerRT_GetGlobalOrNull", Int](
        Int(_MEMORY_CTRL_KEY.unsafe_ptr()), _MEMORY_CTRL_KEY.byte_length()
    )
    if slot == 0:
        return 0
    return Pointer[Int, origin=MutAnyOrigin](unsafe_from_address=slot)[unsafe_offset=0]


@always_inline
def _memory_ctrl_addr_or_create() -> Int:
    try:
        return _MEMORY_GLOBAL.get_or_create_ptr()[unsafe_offset=0]
    except:
        return 0


@always_inline
def memory_base() -> Int:
    """Base address of the process memory tracker, or 0 if not installed."""
    var ctrl = _memory_ctrl_addr()
    if ctrl == 0:
        return 0
    var v = Int(
        Pointer[Atomic[Int64], origin=MutAnyOrigin](unsafe_from_address=ctrl)[
            unsafe_offset=0
        ].load[ordering=Ordering.ACQUIRE]()
    )
    return v if v > 1 else 0


@always_inline
def _mem_word_at(base: Int, offset: Int) -> Pointer[Atomic[Int64], origin=MutAnyOrigin]:
    return Pointer[Atomic[Int64], origin=MutAnyOrigin](unsafe_from_address=base + offset)


@always_inline
def _tag_word_at(base: Int, tag: Int, field: Int) -> Pointer[Atomic[Int64], origin=MutAnyOrigin]:
    return _mem_word_at(base, W_TAGS + tag * TAG_STRIDE + field)


@always_inline
def mem_word(offset: Int) -> Pointer[Atomic[Int64], origin=MutAnyOrigin]:
    return Pointer[Atomic[Int64], origin=MutAnyOrigin](unsafe_from_address=memory_base() + offset)


@always_inline
def tag_word(tag: Int, field: Int) -> Pointer[Atomic[Int64], origin=MutAnyOrigin]:
    return mem_word(W_TAGS + tag * TAG_STRIDE + field)


def memory_ready() -> Bool:
    """True when this process has the tracker allocated (zero-alloc if uninstalled)."""
    var base = memory_base()
    if base == 0:
        return False
    var magic = Int(_mem_word_at(base, W_MAGIC)[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]())
    return magic == MEMORY_MAGIC or magic == 0


def memory_install() -> Bool:
    """Allocate the tracker once per process. Safe to repeat and to race."""
    var ctrl = _memory_ctrl_addr_or_create()
    if ctrl == 0:
        return False
    var active_ptr = Pointer[Atomic[Int64], origin=MutAnyOrigin](unsafe_from_address=ctrl)
    var backing_ptr = Pointer[Atomic[Int64], origin=MutAnyOrigin](unsafe_from_address=ctrl + 8)
    while True:
        var cur = Int(active_ptr[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]())
        if cur > 1:
            var magic = Int(_mem_word_at(cur, W_MAGIC)[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]())
            return magic == MEMORY_MAGIC or magic == 0
        if cur == 1:
            continue
        var expected = Int64(0)
        if active_ptr[unsafe_offset=0].compare_exchange[
            failure_ordering=Ordering.RELAXED, success_ordering=Ordering.SEQUENTIAL
        ](expected, Int64(1)):
            var blk = Int(backing_ptr[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]())
            if blk == 0:
                blk = external_call["aligned_alloc", Int](Int(64), Int(MEMORY_BYTES))
                if blk == 0:
                    active_ptr[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int64(0))
                    return False
                backing_ptr[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int64(blk))
            var p = Pointer[Int64, origin=MutAnyOrigin](unsafe_from_address=blk)
            for i in range(MEMORY_BYTES // 8):
                p[unsafe_offset=i] = 0
            _mem_word_at(blk, W_MAGIC)[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int64(MEMORY_MAGIC))
            active_ptr[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int64(blk))
            return True


def memory_shutdown():
    """Disables the process memory tracker without freeing the immortal control/counter blocks,
    so concurrent worker threads and late destructors never suffer a use-after-free."""
    var ctrl = _memory_ctrl_addr()
    if ctrl == 0:
        return
    var active_ptr = Pointer[Atomic[Int64], origin=MutAnyOrigin](unsafe_from_address=ctrl)
    while True:
        var cur = active_ptr[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]()
        if cur == 0:
            return
        if cur == 1:
            continue
        var expected = cur
        if active_ptr[unsafe_offset=0].compare_exchange[
            failure_ordering=Ordering.RELAXED, success_ordering=Ordering.SEQUENTIAL
        ](expected, Int64(0)):
            return


@always_inline
def _raise_peak_at(base_addr: Int, offset: Int, value: Int):
    """peak = max(peak, value), from any thread."""
    var w = Pointer[Atomic[Int64], origin=MutAnyOrigin](unsafe_from_address=base_addr + offset)
    while True:
        var peak = w[unsafe_offset=0].load()
        if Int64(value) <= peak:
            return
        if w[unsafe_offset=0].compare_exchange(peak, Int64(value)):
            return


@always_inline
def raise_peak(offset: Int, value: Int):
    """peak = max(peak, value), from any thread."""
    var base_addr = memory_base()
    if base_addr != 0:
        _raise_peak_at(base_addr, offset, value)


def mem_add(tag: Int, delta: Int, count_delta: Int = 0):
    """Move a tag by `delta` bytes and `count_delta` live allocations. Any thread."""
    if tag == MEM_DOMAIN_VRAM or tag == MEM_DOMAIN_GTT:
        mem_add_domain(tag == MEM_DOMAIN_VRAM, delta)
        return
    if tag < 0 or tag >= MEM_TAGS:
        return
    var base_addr = memory_base()
    if base_addr == 0:
        return
    var base = W_TAGS + tag * TAG_STRIDE
    if delta != 0:
        var live = Int(Pointer[Atomic[Int64], origin=MutAnyOrigin](unsafe_from_address=base_addr + base + T_LIVE)[unsafe_offset=0].fetch_add(Int64(delta))) + delta
        if delta > 0:
            _raise_peak_at(base_addr, base + T_PEAK, live)
        var total = W_GPU_LIVE if mem_tag_gpu(tag) else W_CPU_LIVE
        var sum = Int(Pointer[Atomic[Int64], origin=MutAnyOrigin](unsafe_from_address=base_addr + total)[unsafe_offset=0].fetch_add(Int64(delta))) + delta
        if delta > 0:
            _raise_peak_at(base_addr, total + 8, sum)
    if count_delta != 0:
        _ = Pointer[Atomic[Int64], origin=MutAnyOrigin](unsafe_from_address=base_addr + base + T_COUNT)[unsafe_offset=0].fetch_add(Int64(count_delta))
        if count_delta > 0:
            _ = Pointer[Atomic[Int64], origin=MutAnyOrigin](unsafe_from_address=base_addr + base + T_ALLOCS)[unsafe_offset=0].fetch_add(Int64(count_delta))


def mem_add_domain(vram: Bool, delta: Int):
    """GPU bytes by where they live: VRAM, or GTT (system memory the GPU maps)."""
    var base_addr = memory_base()
    if base_addr == 0:
        return
    var live = W_VRAM_LIVE if vram else W_GTT_LIVE
    var now = Int(Pointer[Atomic[Int64], origin=MutAnyOrigin](unsafe_from_address=base_addr + live)[unsafe_offset=0].fetch_add(Int64(delta))) + delta
    if delta > 0:
        _raise_peak_at(base_addr, live + 8, now)


def mem_get(tag: Int, field: Int) -> Int:
    if tag < 0 or tag >= MEM_TAGS:
        return 0
    var base = memory_base()
    if base == 0:
        return 0
    return Int(_tag_word_at(base, tag, field)[unsafe_offset=0].load())


def mem_live(tag: Int) -> Int:
    return mem_get(tag, T_LIVE)


def mem_peak(tag: Int) -> Int:
    return mem_get(tag, T_PEAK)


def mem_count(tag: Int) -> Int:
    return mem_get(tag, T_COUNT)


def mem_total(offset: Int) -> Int:
    """W_CPU_LIVE, W_CPU_PEAK, W_GPU_LIVE, ... or 0 untracked."""
    var base = memory_base()
    if base == 0:
        return 0
    return Int(_mem_word_at(base, offset)[unsafe_offset=0].load())


def mem_reset_peaks():
    """Every peak back to what is live now: the start of a measured stretch."""
    var base = memory_base()
    if base == 0:
        return
    for tag in range(MEM_TAGS):
        _tag_word_at(base, tag, T_PEAK)[unsafe_offset=0].store(_tag_word_at(base, tag, T_LIVE)[unsafe_offset=0].load())
    for offset in [W_CPU_LIVE, W_GPU_LIVE, W_VRAM_LIVE, W_GTT_LIVE]:
        _mem_word_at(base, offset + 8)[unsafe_offset=0].store(_mem_word_at(base, offset)[unsafe_offset=0].load())


# ---------------------------------------------------------------------------
# Budgets
# ---------------------------------------------------------------------------

def mem_set_budget(tag: Int, bytes: Int):
    if tag >= 0 and tag < MEM_TAGS and memory_install():
        var base = memory_base()
        if base != 0:
            _tag_word_at(base, tag, T_BUDGET)[unsafe_offset=0].store(Int64(max(0, bytes)))


def mem_budget(tag: Int) -> Int:
    return mem_get(tag, T_BUDGET)


def mem_over_budget(tag: Int) -> Bool:
    var budget = mem_budget(tag)
    return budget > 0 and mem_live(tag) > budget


def memory_check_budgets() -> List[Int]:
    """Tags that went over their budget since the last check (each crossing is
    reported once, until the tag is back under). Main thread, once per frame."""
    var crossed = List[Int]()
    var base = memory_base()
    if base == 0:
        return crossed^
    for tag in range(MEM_TAGS):
        var budget = Int(_tag_word_at(base, tag, T_BUDGET)[unsafe_offset=0].load())
        var live = Int(_tag_word_at(base, tag, T_LIVE)[unsafe_offset=0].load())
        var over = budget > 0 and live > budget
        var was = _tag_word_at(base, tag, T_OVER)[unsafe_offset=0].load() != 0
        if over and not was:
            _tag_word_at(base, tag, T_OVER)[unsafe_offset=0].store(1)
            _ = _tag_word_at(base, tag, T_BREACHES)[unsafe_offset=0].fetch_add(1)
            _ = _mem_word_at(base, W_BREACHES)[unsafe_offset=0].fetch_add(1)
            crossed.append(tag)
        elif not over and was:
            _tag_word_at(base, tag, T_OVER)[unsafe_offset=0].store(0)
    return crossed^


def memory_breaches() -> Int:
    return mem_total(W_BREACHES)


def describe_crossing(tag: Int) -> String:
    return ("memory tag " + mem_tag_key(tag) + " is over its budget: " + mib_text(mem_live(tag))
        + " of " + mib_text(mem_budget(tag)) + " MiB (mem.budget." + mem_tag_key(tag) + ")")


# ---------------------------------------------------------------------------
# Charges
# ---------------------------------------------------------------------------

struct MemCharge(Movable):
    """One owner's bytes under one tag, given back when the charge dies."""
    var tag: Int    # -1: untracked
    var bytes: Int
    var count: Int  # live allocations this charge stands for

    def __init__(out self):
        self.tag = -1
        self.bytes = 0
        self.count = 0

    def __init__(out self, tag: Int, bytes: Int = 0, count: Int = 1):
        if tag >= 0 and tag <= MEM_DOMAIN_GTT and memory_install():
            self.tag = tag
            self.bytes = bytes
            self.count = count
            mem_add(tag, bytes, count)
        else:
            self.tag = -1
            self.bytes = 0
            self.count = 0

    def __init__(out self, *, deinit move: Self):
        self.tag = move.tag
        self.bytes = move.bytes
        self.count = move.count

    def release(mut self):
        """Idempotently release this charge early."""
        if self.tag >= 0:
            mem_add(self.tag, -self.bytes, -self.count)
            self.tag = -1
            self.bytes = 0
            self.count = 0

    def __deinit__(deinit self):
        if self.tag >= 0:
            mem_add(self.tag, -self.bytes, -self.count)

    @always_inline
    def set(mut self, bytes: Int):
        if self.tag >= 0 and bytes != self.bytes:
            mem_add(self.tag, bytes - self.bytes)
            self.bytes = bytes

    def add(mut self, bytes: Int, count: Int = 0):
        if self.tag >= 0:
            mem_add(self.tag, bytes, count)
            self.bytes += bytes
            self.count += count


# ---------------------------------------------------------------------------
# Arenas
# ---------------------------------------------------------------------------

struct Arena(Movable):
    """A bump allocator backed by Pure-Mojo `ScratchArena` `mmap` pages (zero libc `aligned_alloc`),
    charged at its requested capacity. Allocation is for one thread (the owner's); `reset` frees
    everything at once. A request that does not fit returns 0 and counts as an overflow."""
    var tag: Int
    var base: Int
    var capacity: Int
    var used: Int
    var peak: Int
    var allocations: Int  # since the last reset
    var overflows: Int
    var resets: Int
    var charge: MemCharge
    var _backing: ScratchArena

    def __init__(out self, tag: Int, capacity: Int):
        self.tag = tag
        self.capacity = (max(0, capacity) + 63) & ~63
        self._backing = ScratchArena(self.capacity, tag, track_mem=False)
        self.base = (self._backing.head_blk + _SCRATCH_BLK_HDR_BYTES) if (self.capacity > 0 and self._backing.head_blk != 0) else 0
        if self.base == 0:
            self.capacity = 0
        self.used = 0
        self.peak = 0
        self.allocations = 0
        self.overflows = 0
        self.resets = 0
        self.charge = MemCharge(tag, self.capacity)

    def __init__(out self, *, deinit move: Self):
        self.tag = move.tag
        self.base = move.base
        self.capacity = move.capacity
        self.used = move.used
        self.peak = move.peak
        self.allocations = move.allocations
        self.overflows = move.overflows
        self.resets = move.resets
        self.charge = move.charge^
        self._backing = move._backing^

    def release(mut self):
        """Idempotently unmap the backing `ScratchArena` and release its `MemCharge`."""
        self._backing.release()
        self.base = 0
        self.capacity = 0
        self.used = 0
        self.charge.release()

    def __deinit__(deinit self):
        self._backing.release()

    @always_inline
    def alloc(mut self, bytes: Int, align: Int = 16) -> Int:
        """The address of `bytes` bytes aligned to `align` (a power of two), or 0."""
        if bytes < 0 or self.base == 0:
            self.overflows += 1
            return 0
        var a = align if align > 1 else 1
        var aligned_addr = (self.base + self.used + a - 1) & ~(a - 1)
        var start = aligned_addr - self.base
        if start + bytes > self.capacity:
            self.overflows += 1
            return 0
        self.used = start + bytes
        if self.used > self.peak:
            self.peak = self.used
        self.allocations += 1
        return aligned_addr

    def reset(mut self):
        self._backing.reset()
        self.used = 0
        self.allocations = 0
        self.resets += 1

    def owns(self, address: Int) -> Bool:
        return self.base != 0 and address >= self.base and address < self.base + self.capacity


comptime FRAME_ARENA_BYTES: Int = 1 << 20


struct FrameArenas(Movable):
    """One arena per frame in flight. `begin(slot)` is called once the frame
    that last used the slot is finished on the GPU (GpuRaster.begin has waited
    for its fence), or at once on the CPU renderer; it resets that arena and
    makes it the one `alloc` uses until the next frame."""
    var arenas: List[Arena]
    var current: Int
    var frames: Int
    var frame_peak: Int  # most bytes one frame used

    def __init__(out self, slots: Int, capacity: Int = FRAME_ARENA_BYTES):
        self.arenas = List[Arena]()
        for _ in range(max(1, slots)):
            self.arenas.append(Arena(MEM_FRAME, capacity))
        self.current = 0
        self.frames = 0
        self.frame_peak = 0

    def __init__(out self, *, deinit move: Self):
        self.arenas = move.arenas^
        self.current = move.current
        self.frames = move.frames
        self.frame_peak = move.frame_peak

    def release(mut self):
        """Idempotently release all frame arenas and their memory charges."""
        self.arenas.clear()
        self.current = 0
        self.frames = 0
        self.frame_peak = 0

    def __deinit__(deinit self):
        self.arenas.clear()

    def begin(mut self, slot: Int):
        if len(self.arenas) == 0:
            return
        var index = slot % len(self.arenas) if slot >= 0 else 0
        var used = self.arenas[self.current].used
        if used > self.frame_peak:
            self.frame_peak = used
        self.current = index
        self.arenas[index].reset()
        self.frames += 1

    def next_slot(self) -> Int:
        if len(self.arenas) == 0:
            return 0
        return (self.current + 1) % len(self.arenas)

    @always_inline
    def alloc(mut self, bytes: Int, align: Int = 16) -> Int:
        if len(self.arenas) == 0:
            return 0
        return self.arenas[self.current].alloc(bytes, align)

    def used(self) -> Int:
        if len(self.arenas) == 0:
            return 0
        return self.arenas[self.current].used

    def peak(self) -> Int:
        if len(self.arenas) == 0:
            return self.frame_peak
        return max(self.frame_peak, self.arenas[self.current].used)

    def capacity(self) -> Int:
        var total = 0
        for i in range(len(self.arenas)):
            total += self.arenas[i].capacity
        return total

    def overflows(self) -> Int:
        var total = 0
        for i in range(len(self.arenas)):
            total += self.arenas[i].overflows
        return total


# ---------------------------------------------------------------------------
# The report: tags, pools, arenas, as a table and as JSON
# ---------------------------------------------------------------------------

@fieldwise_init
struct PoolStat(Copyable, Movable):
    """A fixed pool as its owner sees it."""
    var name: String
    var live: Int
    var peak: Int
    var capacity: Int
    var item_bytes: Int


@fieldwise_init
struct ArenaStat(Copyable, Movable):
    var name: String
    var used: Int
    var peak: Int
    var capacity: Int
    var overflows: Int


@fieldwise_init
struct TagStat(Copyable, Movable):
    var tag: Int
    var live: Int
    var peak: Int
    var count: Int
    var allocations: Int
    var budget: Int
    var breaches: Int

    def over(self) -> Bool:
        return self.budget > 0 and self.live > self.budget


def memory_tags() -> List[TagStat]:
    var out = List[TagStat]()
    for tag in range(MEM_TAGS):
        out.append(TagStat(tag, mem_live(tag), mem_peak(tag), mem_count(tag), mem_get(tag, T_ALLOCS), mem_budget(tag), mem_get(tag, T_BREACHES)))
    return out^


def mib_text(bytes: Int) -> String:
    """MiB with two decimals."""
    var hundredths = (bytes * 100 + MIB // 2) // MIB
    var fraction = hundredths % 100
    return String(hundredths // 100) + "." + ("0" if fraction < 10 else "") + String(fraction)


def json_name(text: String) -> String:
    return "\"" + text + "\""


def memory_json(pools: List[PoolStat], arenas: List[ArenaStat], rss_bytes: Int, peak_rss_bytes: Int, stamp: String) -> String:
    """Everything the overlay shows, for tools and for diffing two runs."""
    var out = String("{\n  \"build\": ") + json_name(stamp) + ",\n"
    out += "  \"process\": {\"rss_bytes\": " + String(rss_bytes) + ", \"peak_rss_bytes\": " + String(peak_rss_bytes) + "},\n"
    out += "  \"cpu\": {\"live_bytes\": " + String(mem_total(W_CPU_LIVE)) + ", \"peak_bytes\": " + String(mem_total(W_CPU_PEAK))
    out += ", \"untracked_bytes\": " + String(max(0, rss_bytes - mem_total(W_CPU_LIVE))) + "},\n"
    out += "  \"gpu\": {\"live_bytes\": " + String(mem_total(W_GPU_LIVE)) + ", \"peak_bytes\": " + String(mem_total(W_GPU_PEAK))
    out += ", \"vram_bytes\": " + String(mem_total(W_VRAM_LIVE)) + ", \"vram_peak_bytes\": " + String(mem_total(W_VRAM_PEAK))
    out += ", \"gtt_bytes\": " + String(mem_total(W_GTT_LIVE)) + ", \"gtt_peak_bytes\": " + String(mem_total(W_GTT_PEAK)) + "},\n"
    out += "  \"budget_breaches\": " + String(memory_breaches()) + ",\n"
    out += "  \"tags\": {\n"
    var tags = memory_tags()
    for index in range(len(tags)):
        ref t = tags[index]
        out += "    " + json_name(mem_tag_key(t.tag)) + ": {\"live_bytes\": " + String(t.live) + ", \"peak_bytes\": " + String(t.peak)
        out += ", \"count\": " + String(t.count) + ", \"allocations\": " + String(t.allocations)
        out += ", \"budget_bytes\": " + String(t.budget) + ", \"over\": " + ("true" if t.over() else "false")
        out += ", \"breaches\": " + String(t.breaches) + "}" + ("," if index + 1 < len(tags) else "") + "\n"
    out += "  },\n  \"pools\": {\n"
    for index in range(len(pools)):
        ref p = pools[index]
        out += "    " + json_name(p.name) + ": {\"live\": " + String(p.live) + ", \"peak\": " + String(p.peak)
        out += ", \"capacity\": " + String(p.capacity) + ", \"item_bytes\": " + String(p.item_bytes) + "}"
        out += ("," if index + 1 < len(pools) else "") + "\n"
    out += "  },\n  \"arenas\": {\n"
    for index in range(len(arenas)):
        ref a = arenas[index]
        out += "    " + json_name(a.name) + ": {\"used_bytes\": " + String(a.used) + ", \"peak_bytes\": " + String(a.peak)
        out += ", \"capacity_bytes\": " + String(a.capacity) + ", \"overflows\": " + String(a.overflows) + "}"
        out += ("," if index + 1 < len(arenas) else "") + "\n"
    out += "  }\n}\n"
    return out^


def memory_summary(most: Int) -> List[String]:
    """Totals, then the `most` largest tags, largest first: the console's `mem`."""
    var lines = List[String]()
    if not memory_ready():
        lines.append("memory is not tracked in this process")
        return lines^
    lines.append("cpu " + mib_text(mem_total(W_CPU_LIVE)) + " MiB (peak " + mib_text(mem_total(W_CPU_PEAK))
        + ")  gpu " + mib_text(mem_total(W_GPU_LIVE)) + " MiB (vram " + mib_text(mem_total(W_VRAM_LIVE))
        + ", gtt " + mib_text(mem_total(W_GTT_LIVE)) + ")  over budget " + String(memory_breaches()))
    var tags = memory_tags()
    var shown = List[Bool](length=len(tags), fill=False)
    for _ in range(min(most, len(tags))):
        var best = -1
        for index in range(len(tags)):
            if not shown[index] and (best < 0 or tags[index].live > tags[best].live):
                best = index
        if best < 0 or tags[best].live == 0:
            break
        shown[best] = True
        ref t = tags[best]
        lines.append(mem_tag_key(t.tag) + " " + mib_text(t.live) + " MiB, peak " + mib_text(t.peak) + ", "
            + String(t.count) + " live" + (", budget " + mib_text(t.budget) if t.budget > 0 else String("")) + (" OVER" if t.over() else String("")))
    return lines^


# ---------------------------------------------------------------------------
# Flint v6 Pure-Mojo SlabPageAllocator & Growable TLS ScratchArena Runtime
# ---------------------------------------------------------------------------

comptime _MMAP_PROT_RW: Int32 = 3        # PROT_READ | PROT_WRITE
comptime _MMAP_PRIV_ANON: Int32 = 0x22   # MAP_PRIVATE | MAP_ANONYMOUS
comptime _OS_PAGE_BYTES: Int = 4096

comptime SLAB_CLASS_COUNT: Int = 8       # Small classes: 32, 64, 128, 256, 512, 1024, 2048, 4096 bytes
comptime SLAB_MED_CLASS_COUNT: Int = 6   # Medium classes: 8K, 16K, 32K, 64K, 128K, 256K bytes
comptime SLAB_TOTAL_CLASS_COUNT: Int = SLAB_CLASS_COUNT + SLAB_MED_CLASS_COUNT
comptime SLAB_MIN_SHIFT: Int = 5         # 1 << 5 = 32 bytes
comptime SLAB_MAX_CLASS_BYTES: Int = 4096
comptime SLAB_MED_MAX_BYTES: Int = 262144
comptime SLAB_PAGE_BYTES: Int = 65536    # 64 KiB OS-mapped small slab pages
comptime SLAB_MED_PAGE_BYTES: Int = 1048576  # 1 MiB OS-mapped medium slab pages
comptime _SLAB_SLOT_HDR_BYTES: Int = 16
comptime _SLAB_PAGE_HDR_BYTES: Int = 32
comptime _SLAB_MAGIC_MASK: UInt64 = 0xFFFFFFFFFFFFFF00
comptime _SLAB_MAGIC_LIVE: UInt64 = 0x534C414256360100   # "SLABV6\x01\0"
comptime _SLAB_MAGIC_FREE: UInt64 = 0x534C414256360000
comptime _SLAB_MAGIC_LARGE: UInt64 = 0x534C41424C524700  # direct mmap oversized allocation (>256 KiB)

# Control-block layout for SlabPageAllocator (18 cache lines = 1152 bytes, inside 4096B page):
#   Lines 0..13: per-class state (lock, freelist_head, live_slots, total_allocs, pages_mapped, free_slots, 0, 0)
#   Line 16:     meta (lock, page_list_head, total_pages, total_mapped_bytes, large_live_bytes, large_live_cnt, tag, alloc_id)
#   Line 17:     stats (tcache_hits, tcache_flushes, med_allocs, 0, 0, 0, 0, 0)
comptime _SLAB_CTRL_BYTES: Int = 4096
comptime _SLAB_LINE_WORDS: Int = 8
comptime _SLAB_CL_LOCK: Int = 0
comptime _SLAB_CL_HEAD: Int = 1
comptime _SLAB_CL_LIVE: Int = 2
comptime _SLAB_CL_TOTAL: Int = 3
comptime _SLAB_CL_PAGES: Int = 4
comptime _SLAB_CL_FREE: Int = 5
comptime _SLAB_META_LINE: Int = 16
comptime _SLAB_META_LOCK: Int = 0
comptime _SLAB_META_PAGE_HEAD: Int = 1
comptime _SLAB_META_PAGE_COUNT: Int = 2
comptime _SLAB_META_MAPPED_BYTES: Int = 3
comptime _SLAB_META_LARGE_BYTES: Int = 4
comptime _SLAB_META_LARGE_COUNT: Int = 5
comptime _SLAB_META_TAG: Int = 6
comptime _SLAB_META_ALLOC_ID: Int = 7
comptime _SLAB_STAT_LINE: Int = 17
comptime _SLAB_STAT_TCACHE_HITS: Int = 0
comptime _SLAB_STAT_TCACHE_FLUSHES: Int = 1
comptime _SLAB_STAT_MED_ALLOCS: Int = 2
comptime _SLAB_STAT_TCACHE_REFILLS: Int = 3

# Lock-free per-worker TLS tcache magazine constants (stored inside _WORKER_TLS_KEY_GLOBAL page)
comptime _TCACHE_SMALL_BATCH: Int = 8
comptime _TCACHE_SMALL_CAP: Int = 32
comptime _TCACHE_MED_BATCH: Int = 2
comptime _TCACHE_MED_CAP: Int = 6
comptime _SLAB_LIVE_TABLE_SLOTS: Int = 256  # word 0 = monotonic id counter, words 1..256 = active alloc_id table


def _init_slab_live_table() -> Int:
    var mem = _mmap_anon(_OS_PAGE_BYTES)
    if mem != 0:
        Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=mem)[unsafe_offset=0].store[
            ordering=Ordering.RELEASE
        ](Int64(1))
    return mem


comptime _SLAB_LIVE_TABLE_GLOBAL = _Global["FLINT_SLAB_LIVE_TABLE_V6", _init_slab_live_table]


@always_inline
def _slab_live_table_base() -> Int:
    try:
        return _SLAB_LIVE_TABLE_GLOBAL.get_or_create_ptr()[unsafe_offset=0]
    except:
        return 0


@always_inline
def _slab_register_alloc_id() -> Int64:
    var base = _slab_live_table_base()
    if base == 0:
        return 0
    var aid = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=base)[unsafe_offset=0].fetch_add(1)
    if aid <= 0:
        aid = 1
    var slot = Int(aid & Int64(_SLAB_LIVE_TABLE_SLOTS - 1))
    Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=base + (1 + slot) * 8)[unsafe_offset=0].store[
        ordering=Ordering.RELEASE
    ](aid)
    return aid


@always_inline
def _slab_unregister_alloc_id(aid: Int64):
    if aid <= 0:
        return
    var base = _slab_live_table_base()
    if base == 0:
        return
    var slot = Int(aid & Int64(_SLAB_LIVE_TABLE_SLOTS - 1))
    var expected = aid
    _ = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=base + (1 + slot) * 8)[
        unsafe_offset=0
    ].compare_exchange[failure_ordering=Ordering.RELAXED, success_ordering=Ordering.RELEASE](expected, Int64(0))


@always_inline
def _slab_alloc_id_is_live(aid: Int64) -> Bool:
    if aid <= 0:
        return False
    var base = _slab_live_table_base()
    if base == 0:
        return False
    var slot = Int(aid & Int64(_SLAB_LIVE_TABLE_SLOTS - 1))
    return (
        Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=base + (1 + slot) * 8)[
            unsafe_offset=0
        ].load[ordering=Ordering.ACQUIRE]()
        == aid
    )


@always_inline
def _round_up_page(bytes: Int) -> Int:
    var b = max(_OS_PAGE_BYTES, bytes)
    return (b + (_OS_PAGE_BYTES - 1)) & ~(_OS_PAGE_BYTES - 1)


@always_inline
def _mmap_anon(bytes: Int) -> Int:
    """Cross-OS anonymous virtual memory allocation routed through `flint.platform.os.os_virtual_alloc`."""
    return os_virtual_alloc(_round_up_page(bytes))


@always_inline
def _munmap_anon(addr: Int, bytes: Int):
    """Cross-OS anonymous virtual memory release routed through `flint.platform.os.os_virtual_free`."""
    if addr != 0 and bytes > 0:
        _ = os_virtual_free(addr, _round_up_page(bytes))


@always_inline
def _slab_class_for(bytes: Int) -> Int:
    if bytes <= 32:
        return 0
    if bytes <= 64:
        return 1
    if bytes <= 128:
        return 2
    if bytes <= 256:
        return 3
    if bytes <= 512:
        return 4
    if bytes <= 1024:
        return 5
    if bytes <= 2048:
        return 6
    if bytes <= 4096:
        return 7
    if bytes <= 8192:
        return 8
    if bytes <= 16384:
        return 9
    if bytes <= 32768:
        return 10
    if bytes <= 65536:
        return 11
    if bytes <= 131072:
        return 12
    if bytes <= 262144:
        return 13
    return -1


@always_inline
def _slab_class_payload(cls: Int) -> Int:
    return 1 << (SLAB_MIN_SHIFT + cls)


@always_inline
def _slab_class_page_bytes(cls: Int) -> Int:
    if cls < SLAB_CLASS_COUNT:
        return SLAB_PAGE_BYTES
    var payload = _slab_class_payload(cls)
    var min_sz = _SLAB_PAGE_HDR_BYTES + 4 * (_SLAB_SLOT_HDR_BYTES + payload)
    return _round_up_page(max(SLAB_MED_PAGE_BYTES, min_sz))


@always_inline
def _tcache_cap_for(cls: Int) -> Int:
    return _TCACHE_SMALL_CAP if cls < SLAB_CLASS_COUNT else _TCACHE_MED_CAP


@always_inline
def _tcache_batch_for(cls: Int) -> Int:
    return _TCACHE_SMALL_BATCH if cls < SLAB_CLASS_COUNT else _TCACHE_MED_BATCH


@always_inline
def _spin_lock_word(word_ptr: Pointer[Atomic[Int64], MutAnyOrigin]):
    while True:
        var expected = Int64(0)
        if word_ptr[unsafe_offset=0].compare_exchange[
            failure_ordering=Ordering.RELAXED, success_ordering=Ordering.ACQUIRE
        ](expected, Int64(1)):
            return
        os_yield_thread()


@always_inline
def _spin_unlock_word(word_ptr: Pointer[Atomic[Int64], MutAnyOrigin]):
    word_ptr[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int64(0))


struct SlabAllocatorView(Copyable, Movable):
    """Non-owning, move-safe view over a `SlabPageAllocator` control block with lock-free per-worker
    TLS tcache magazines and small (32B..4KiB) + medium (8KiB..256KiB) slab tiers."""
    var ctrl_addr: Int
    var _pad_tag: Int

    @always_inline
    def __init__(out self, ctrl_addr: Int):
        self.ctrl_addr = ctrl_addr
        self._pad_tag = 0

    @always_inline
    def _class_word(self, cls: Int, field: Int) -> Pointer[Atomic[Int64], MutAnyOrigin]:
        return Pointer[Atomic[Int64], MutAnyOrigin](
            unsafe_from_address=self.ctrl_addr + (cls * _SLAB_LINE_WORDS + field) * 8
        )

    @always_inline
    def _meta_word(self, field: Int) -> Pointer[Atomic[Int64], MutAnyOrigin]:
        return Pointer[Atomic[Int64], MutAnyOrigin](
            unsafe_from_address=self.ctrl_addr + (_SLAB_META_LINE * _SLAB_LINE_WORDS + field) * 8
        )

    @always_inline
    def _stat_word(self, field: Int) -> Pointer[Atomic[Int64], MutAnyOrigin]:
        return Pointer[Atomic[Int64], MutAnyOrigin](
            unsafe_from_address=self.ctrl_addr + (_SLAB_STAT_LINE * _SLAB_LINE_WORDS + field) * 8
        )

    def _refill_class_locked(self, cls: Int) -> Bool:
        """Maps one slab page (64 KiB small or >=1 MiB medium) and threads slots into `cls` freelist."""
        var page_bytes = _slab_class_page_bytes(cls)
        var page = _mmap_anon(page_bytes)
        if page == 0:
            return False
        var tag = Int(self._meta_word(_SLAB_META_TAG)[unsafe_offset=0].load[ordering=Ordering.RELAXED]())
        mem_add(tag, page_bytes, 1)

        var mlock = self._meta_word(_SLAB_META_LOCK)
        _spin_lock_word(mlock)
        var old_page_head = self._meta_word(_SLAB_META_PAGE_HEAD)[unsafe_offset=0].load[ordering=Ordering.RELAXED]()
        var phdr = Pointer[Int64, MutAnyOrigin](unsafe_from_address=page)
        phdr[unsafe_offset=0] = old_page_head
        phdr[unsafe_offset=1] = Int64(page_bytes)
        phdr[unsafe_offset=2] = Int64(cls)
        phdr[unsafe_offset=3] = 0
        self._meta_word(_SLAB_META_PAGE_HEAD)[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int64(page))
        _ = self._meta_word(_SLAB_META_PAGE_COUNT)[unsafe_offset=0].fetch_add(1)
        _ = self._meta_word(_SLAB_META_MAPPED_BYTES)[unsafe_offset=0].fetch_add(Int64(page_bytes))
        _spin_unlock_word(mlock)

        var payload = _slab_class_payload(cls)
        var stride = _SLAB_SLOT_HDR_BYTES + payload
        var avail = page_bytes - _SLAB_PAGE_HDR_BYTES
        var count = avail // stride
        if count <= 0:
            return False

        var head = Int(self._class_word(cls, _SLAB_CL_HEAD)[unsafe_offset=0].load[ordering=Ordering.RELAXED]())
        var base = page + _SLAB_PAGE_HDR_BYTES
        for i in range(count - 1, -1, -1):
            var slot_addr = base + i * stride
            var shdr = Pointer[UInt64, MutAnyOrigin](unsafe_from_address=slot_addr)
            shdr[unsafe_offset=0] = _SLAB_MAGIC_FREE | UInt64(cls)
            shdr[unsafe_offset=1] = UInt64(payload)
            var user_ptr = slot_addr + _SLAB_SLOT_HDR_BYTES
            Pointer[Int64, MutAnyOrigin](unsafe_from_address=user_ptr)[unsafe_offset=0] = Int64(head)
            head = user_ptr
        self._class_word(cls, _SLAB_CL_HEAD)[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int64(head))
        _ = self._class_word(cls, _SLAB_CL_PAGES)[unsafe_offset=0].fetch_add(1)
        _ = self._class_word(cls, _SLAB_CL_FREE)[unsafe_offset=0].fetch_add(Int64(count))
        return True

    def _return_chain_to_central(self, cls: Int, chain_head: Int, chain_tail: Int, count: Int):
        if count <= 0 or chain_head == 0 or chain_tail == 0:
            return
        var lck = self._class_word(cls, _SLAB_CL_LOCK)
        _spin_lock_word(lck)
        var head = self._class_word(cls, _SLAB_CL_HEAD)[unsafe_offset=0].load[ordering=Ordering.RELAXED]()
        Pointer[Int64, MutAnyOrigin](unsafe_from_address=chain_tail)[unsafe_offset=0] = head
        self._class_word(cls, _SLAB_CL_HEAD)[unsafe_offset=0].store[ordering=Ordering.RELAXED](Int64(chain_head))
        _ = self._class_word(cls, _SLAB_CL_FREE)[unsafe_offset=0].fetch_add(Int64(count))
        _spin_unlock_word(lck)
        _ = self._stat_word(_SLAB_STAT_TCACHE_FLUSHES)[unsafe_offset=0].fetch_add(1)

    def alloc(self, bytes: Int) -> Int:
        """Lock-free TLS tcache fast-path + small/medium slab tiers + large mmap fallback."""
        if self.ctrl_addr == 0 or bytes <= 0:
            return 0
        var cls = _slab_class_for(bytes)
        if cls < 0:
            var total = _round_up_page(bytes + _SLAB_SLOT_HDR_BYTES)
            var raw = _mmap_anon(total)
            if raw == 0:
                return 0
            var shdr = Pointer[UInt64, MutAnyOrigin](unsafe_from_address=raw)
            shdr[unsafe_offset=0] = _SLAB_MAGIC_LARGE
            shdr[unsafe_offset=1] = UInt64(total)
            var tag = Int(self._meta_word(_SLAB_META_TAG)[unsafe_offset=0].load[ordering=Ordering.RELAXED]())
            mem_add(tag, total, 1)
            _ = self._meta_word(_SLAB_META_LARGE_BYTES)[unsafe_offset=0].fetch_add(Int64(total))
            _ = self._meta_word(_SLAB_META_LARGE_COUNT)[unsafe_offset=0].fetch_add(1)
            return raw + _SLAB_SLOT_HDR_BYTES

        var aid = self._meta_word(_SLAB_META_ALLOC_ID)[unsafe_offset=0].load[ordering=Ordering.RELAXED]()
        var rec = _get_or_create_worker_tls_record()
        if rec != 0 and aid > 0:
            var cached_ptr = _tls_tcache_try_pop(rec, self.ctrl_addr, aid, cls)
            if cached_ptr != 0:
                var shdr = Pointer[UInt64, MutAnyOrigin](unsafe_from_address=cached_ptr - _SLAB_SLOT_HDR_BYTES)
                shdr[unsafe_offset=0] = _SLAB_MAGIC_LIVE | UInt64(cls)
                _ = self._class_word(cls, _SLAB_CL_LIVE)[unsafe_offset=0].fetch_add(1)
                _ = self._class_word(cls, _SLAB_CL_TOTAL)[unsafe_offset=0].fetch_add(1)
                _ = self._stat_word(_SLAB_STAT_TCACHE_HITS)[unsafe_offset=0].fetch_add(1)
                if cls >= SLAB_CLASS_COUNT:
                    _ = self._stat_word(_SLAB_STAT_MED_ALLOCS)[unsafe_offset=0].fetch_add(1)
                return cached_ptr

        # TCache miss: lock class once and pop a batch into this thread's TLS magazine.
        var lck = self._class_word(cls, _SLAB_CL_LOCK)
        _spin_lock_word(lck)
        var head = Int(self._class_word(cls, _SLAB_CL_HEAD)[unsafe_offset=0].load[ordering=Ordering.RELAXED]())
        if head == 0:
            if not self._refill_class_locked(cls):
                _spin_unlock_word(lck)
                return 0
            head = Int(self._class_word(cls, _SLAB_CL_HEAD)[unsafe_offset=0].load[ordering=Ordering.RELAXED]())
        var result = head
        var nxt = Int(Pointer[Int64, MutAnyOrigin](unsafe_from_address=result)[unsafe_offset=0])
        var popped = 1
        var want_batch = _tcache_batch_for(cls)
        var stash_head = 0
        var stash_cnt = 0
        var tslot = _tls_tcache_bind_slot(rec, self.ctrl_addr, aid) if (rec != 0 and aid > 0) else -1
        if tslot >= 0:
            var cap = _tcache_cap_for(cls)
            var cur_cnt = _tls_tcache_count_slot(rec, tslot, cls)
            var room = max(0, min(want_batch - 1, cap - cur_cnt))
            while nxt != 0 and stash_cnt < room:
                var item = nxt
                nxt = Int(Pointer[Int64, MutAnyOrigin](unsafe_from_address=item)[unsafe_offset=0])
                Pointer[Int64, MutAnyOrigin](unsafe_from_address=item)[unsafe_offset=0] = Int64(stash_head)
                stash_head = item
                stash_cnt += 1
                popped += 1
        self._class_word(cls, _SLAB_CL_HEAD)[unsafe_offset=0].store[ordering=Ordering.RELAXED](Int64(nxt))
        var shdr = Pointer[UInt64, MutAnyOrigin](unsafe_from_address=result - _SLAB_SLOT_HDR_BYTES)
        shdr[unsafe_offset=0] = _SLAB_MAGIC_LIVE | UInt64(cls)
        _ = self._class_word(cls, _SLAB_CL_LIVE)[unsafe_offset=0].fetch_add(1)
        _ = self._class_word(cls, _SLAB_CL_TOTAL)[unsafe_offset=0].fetch_add(1)
        _ = self._class_word(cls, _SLAB_CL_FREE)[unsafe_offset=0].fetch_sub(Int64(popped))
        _spin_unlock_word(lck)

        if cls >= SLAB_CLASS_COUNT:
            _ = self._stat_word(_SLAB_STAT_MED_ALLOCS)[unsafe_offset=0].fetch_add(1)
        if stash_cnt > 0 and tslot >= 0:
            _tls_tcache_prepend_chain_slot(rec, tslot, self.ctrl_addr, aid, cls, stash_head, stash_cnt)
            _ = self._stat_word(_SLAB_STAT_TCACHE_REFILLS)[unsafe_offset=0].fetch_add(1)
        return result

    def tls_refill_class(self, cls: Int, max_batch: Int = 0) -> Int:
        """Refills the calling thread's TLS tcache magazine for `cls` in a single central lock
        acquisition (#020). Returns the number of slots moved into TLS."""
        if self.ctrl_addr == 0 or cls < 0 or cls >= SLAB_TOTAL_CLASS_COUNT:
            return 0
        var aid = self._meta_word(_SLAB_META_ALLOC_ID)[unsafe_offset=0].load[ordering=Ordering.RELAXED]()
        var rec = _get_or_create_worker_tls_record()
        if rec == 0 or aid <= 0:
            return 0
        var tslot = _tls_tcache_bind_slot(rec, self.ctrl_addr, aid)
        if tslot < 0:
            return 0
        var cap = _tcache_cap_for(cls)
        var cur_cnt = _tls_tcache_count_slot(rec, tslot, cls)
        var want = max_batch if max_batch > 0 else _tcache_batch_for(cls)
        var room = max(0, min(want, cap - cur_cnt))
        if room <= 0:
            return 0

        var lck = self._class_word(cls, _SLAB_CL_LOCK)
        _spin_lock_word(lck)
        var head = Int(self._class_word(cls, _SLAB_CL_HEAD)[unsafe_offset=0].load[ordering=Ordering.RELAXED]())
        if head == 0:
            if not self._refill_class_locked(cls):
                _spin_unlock_word(lck)
                return 0
            head = Int(self._class_word(cls, _SLAB_CL_HEAD)[unsafe_offset=0].load[ordering=Ordering.RELAXED]())
        var stash_head = 0
        var stash_cnt = 0
        var cur = head
        while cur != 0 and stash_cnt < room:
            var item = cur
            cur = Int(Pointer[Int64, MutAnyOrigin](unsafe_from_address=item)[unsafe_offset=0])
            Pointer[Int64, MutAnyOrigin](unsafe_from_address=item)[unsafe_offset=0] = Int64(stash_head)
            stash_head = item
            stash_cnt += 1
        self._class_word(cls, _SLAB_CL_HEAD)[unsafe_offset=0].store[ordering=Ordering.RELAXED](Int64(cur))
        if stash_cnt > 0:
            _ = self._class_word(cls, _SLAB_CL_FREE)[unsafe_offset=0].fetch_sub(Int64(stash_cnt))
        _spin_unlock_word(lck)

        if stash_cnt > 0:
            _tls_tcache_prepend_chain_slot(rec, tslot, self.ctrl_addr, aid, cls, stash_head, stash_cnt)
            _ = self._stat_word(_SLAB_STAT_TCACHE_REFILLS)[unsafe_offset=0].fetch_add(1)
        return stash_cnt

    def alloc_batch(self, bytes: Int, count: Int, mut out: List[Int]) -> Int:
        """Allocates up to `count` slots of `bytes` using batched TLS tcache refills and a single
        batched atomic live/total update per call (#020). Appends pointers to `out`."""
        if self.ctrl_addr == 0 or bytes <= 0 or count <= 0:
            return 0
        var cls = _slab_class_for(bytes)
        if cls < 0:
            var got = 0
            for _ in range(count):
                var p = self.alloc(bytes)
                if p == 0:
                    break
                out.append(p)
                got += 1
            return got

        var aid = self._meta_word(_SLAB_META_ALLOC_ID)[unsafe_offset=0].load[ordering=Ordering.RELAXED]()
        var rec = _get_or_create_worker_tls_record()
        if rec == 0 or aid <= 0:
            var got = 0
            for _ in range(count):
                var p = self.alloc(bytes)
                if p == 0:
                    break
                out.append(p)
                got += 1
            return got

        var tslot = _tls_tcache_bind_slot(rec, self.ctrl_addr, aid)
        if tslot < 0:
            var got = 0
            for _ in range(count):
                var p = self.alloc(bytes)
                if p == 0:
                    break
                out.append(p)
                got += 1
            return got

        var got = 0
        var hits = 0
        var cap = _tcache_cap_for(cls)
        var batch_sz = max(_tcache_batch_for(cls), min(cap, count))
        while got < count:
            var cur_cnt = _tls_tcache_count_slot(rec, tslot, cls)
            if cur_cnt == 0:
                var refilled = self.tls_refill_class(cls, min(cap, max(batch_sz, count - got)))
                if refilled <= 0:
                    break
            var take = min(count - got, _tls_tcache_count_slot(rec, tslot, cls))
            for _ in range(take):
                var ptr = _tls_tcache_try_pop(rec, self.ctrl_addr, aid, cls)
                if ptr == 0:
                    break
                var shdr = Pointer[UInt64, MutAnyOrigin](unsafe_from_address=ptr - _SLAB_SLOT_HDR_BYTES)
                shdr[unsafe_offset=0] = _SLAB_MAGIC_LIVE | UInt64(cls)
                out.append(ptr)
                got += 1
                hits += 1
        if got > 0:
            _ = self._class_word(cls, _SLAB_CL_LIVE)[unsafe_offset=0].fetch_add(Int64(got))
            _ = self._class_word(cls, _SLAB_CL_TOTAL)[unsafe_offset=0].fetch_add(Int64(got))
            if hits > 0:
                _ = self._stat_word(_SLAB_STAT_TCACHE_HITS)[unsafe_offset=0].fetch_add(Int64(hits))
            if cls >= SLAB_CLASS_COUNT:
                _ = self._stat_word(_SLAB_STAT_MED_ALLOCS)[unsafe_offset=0].fetch_add(Int64(got))
        return got

    def free(self, ptr: Int) -> Bool:
        """Returns `ptr` to the calling thread's lock-free TLS tcache magazine (or central/munmap)."""
        if self.ctrl_addr == 0 or ptr == 0:
            return False
        var raw = ptr - _SLAB_SLOT_HDR_BYTES
        var shdr = Pointer[UInt64, MutAnyOrigin](unsafe_from_address=raw)
        var tag_word_val = shdr[unsafe_offset=0]
        if tag_word_val == _SLAB_MAGIC_LARGE:
            var total = Int(shdr[unsafe_offset=1])
            shdr[unsafe_offset=0] = 0
            var tag = Int(self._meta_word(_SLAB_META_TAG)[unsafe_offset=0].load[ordering=Ordering.RELAXED]())
            mem_add(tag, -total, -1)
            _ = self._meta_word(_SLAB_META_LARGE_BYTES)[unsafe_offset=0].fetch_sub(Int64(total))
            _ = self._meta_word(_SLAB_META_LARGE_COUNT)[unsafe_offset=0].fetch_sub(1)
            _munmap_anon(raw, total)
            return True
        if (tag_word_val & _SLAB_MAGIC_MASK) != _SLAB_MAGIC_LIVE:
            return False
        var cls = Int(tag_word_val & 0xFF)
        if cls < 0 or cls >= SLAB_TOTAL_CLASS_COUNT:
            return False

        # Atomic state transition LIVE -> FREE prevents concurrent double-free without locking.
        var tag_atom = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=raw)
        var expected = Int64(tag_word_val)
        var freed_tag = Int64(_SLAB_MAGIC_FREE | UInt64(cls))
        if not tag_atom[unsafe_offset=0].compare_exchange[
            failure_ordering=Ordering.RELAXED, success_ordering=Ordering.SEQUENTIAL
        ](expected, freed_tag):
            return False
        _ = self._class_word(cls, _SLAB_CL_LIVE)[unsafe_offset=0].fetch_sub(1)

        var aid = self._meta_word(_SLAB_META_ALLOC_ID)[unsafe_offset=0].load[ordering=Ordering.RELAXED]()
        var rec = _get_or_create_worker_tls_record()
        var tslot = _tls_tcache_bind_slot(rec, self.ctrl_addr, aid) if (rec != 0 and aid > 0) else -1
        if tslot >= 0:
            var cap = _tcache_cap_for(cls)
            if _tls_tcache_count_slot(rec, tslot, cls) < cap:
                _tls_tcache_push_slot(rec, tslot, self.ctrl_addr, aid, cls, ptr)
                return True
            # Magazine full: flush half of magazine + ptr back to central freelist in one lock.
            var half = max(1, cap // 2)
            var flushed = _tls_tcache_pop_chain_slot(rec, tslot, cls, half)
            if flushed[0] != 0 and flushed[1] != 0:
                Pointer[Int64, MutAnyOrigin](unsafe_from_address=ptr)[unsafe_offset=0] = Int64(flushed[0])
                self._return_chain_to_central(cls, ptr, flushed[1], flushed[2] + 1)
                return True

        var lck = self._class_word(cls, _SLAB_CL_LOCK)
        _spin_lock_word(lck)
        var head = self._class_word(cls, _SLAB_CL_HEAD)[unsafe_offset=0].load[ordering=Ordering.RELAXED]()
        Pointer[Int64, MutAnyOrigin](unsafe_from_address=ptr)[unsafe_offset=0] = head
        self._class_word(cls, _SLAB_CL_HEAD)[unsafe_offset=0].store[ordering=Ordering.RELAXED](Int64(ptr))
        _ = self._class_word(cls, _SLAB_CL_FREE)[unsafe_offset=0].fetch_add(1)
        _spin_unlock_word(lck)
        return True


struct SlabPageAllocator(Movable):
    """Pure-Mojo `mmap`-backed slab allocator with lock-free per-worker TLS tcache magazines,
    small (32 B..4 KiB) + medium (8 KiB..256 KiB) slab tiers, and oversized direct `mmap` fallback."""
    var ctrl_addr: Int
    var tag: Int

    def __init__(out self, tag: Int = MEM_FRAME):
        self.tag = tag
        _ = memory_install()
        var ctrl = _mmap_anon(_SLAB_CTRL_BYTES)
        self.ctrl_addr = ctrl
        if ctrl != 0:
            var aid = _slab_register_alloc_id()
            self._meta_word(_SLAB_META_TAG)[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int64(tag))
            self._meta_word(_SLAB_META_ALLOC_ID)[unsafe_offset=0].store[ordering=Ordering.RELEASE](aid)

    def __init__(out self, *, deinit move: Self):
        self.ctrl_addr = move.ctrl_addr
        self.tag = move.tag

    def __deinit__(deinit self):
        if self.ctrl_addr != 0:
            self._release_ctrl()

    @always_inline
    def view(self) -> SlabAllocatorView:
        return SlabAllocatorView(self.ctrl_addr)

    @always_inline
    def _class_word(self, cls: Int, field: Int) -> Pointer[Atomic[Int64], MutAnyOrigin]:
        return Pointer[Atomic[Int64], MutAnyOrigin](
            unsafe_from_address=self.ctrl_addr + (cls * _SLAB_LINE_WORDS + field) * 8
        )

    @always_inline
    def _meta_word(self, field: Int) -> Pointer[Atomic[Int64], MutAnyOrigin]:
        return Pointer[Atomic[Int64], MutAnyOrigin](
            unsafe_from_address=self.ctrl_addr + (_SLAB_META_LINE * _SLAB_LINE_WORDS + field) * 8
        )

    @always_inline
    def _stat_word(self, field: Int) -> Pointer[Atomic[Int64], MutAnyOrigin]:
        return Pointer[Atomic[Int64], MutAnyOrigin](
            unsafe_from_address=self.ctrl_addr + (_SLAB_STAT_LINE * _SLAB_LINE_WORDS + field) * 8
        )

    def _release_ctrl(mut self):
        var ctrl = self.ctrl_addr
        if ctrl == 0:
            return
        var aid = self._meta_word(_SLAB_META_ALLOC_ID)[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]()
        _slab_unregister_alloc_id(aid)
        _tls_tcache_discard_for_alloc_id(aid)
        var tag = Int(self._meta_word(_SLAB_META_TAG)[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]())
        var page = Int(self._meta_word(_SLAB_META_PAGE_HEAD)[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]())
        while page != 0:
            var hdr = Pointer[Int64, MutAnyOrigin](unsafe_from_address=page)
            var nxt = Int(hdr[unsafe_offset=0])
            var psz = Int(hdr[unsafe_offset=1])
            mem_add(tag, -psz, -1)
            _munmap_anon(page, psz)
            page = nxt
        self.ctrl_addr = 0
        _munmap_anon(ctrl, _SLAB_CTRL_BYTES)

    def release(mut self):
        """Idempotently unmaps all slab pages and releases memory charges."""
        self._release_ctrl()

    @always_inline
    def alloc(self, bytes: Int) -> Int:
        """Thread-safe Pure-Mojo slab allocation via `SlabAllocatorView` (zero duplicated logic)."""
        return self.view().alloc(bytes)

    @always_inline
    def free(self, ptr: Int) -> Bool:
        """Returns `ptr` to its TLS tcache / slab class freelist (or unmaps >256 KiB blocks)."""
        return self.view().free(ptr)

    def live_allocations(self) -> Int:
        if self.ctrl_addr == 0:
            return 0
        var total = Int(self._meta_word(_SLAB_META_LARGE_COUNT)[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]())
        for c in range(SLAB_TOTAL_CLASS_COUNT):
            total += Int(self._class_word(c, _SLAB_CL_LIVE)[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]())
        return total

    def total_allocations(self) -> Int:
        if self.ctrl_addr == 0:
            return 0
        var total = 0
        for c in range(SLAB_TOTAL_CLASS_COUNT):
            total += Int(self._class_word(c, _SLAB_CL_TOTAL)[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]())
        return total

    def mapped_pages(self) -> Int:
        if self.ctrl_addr == 0:
            return 0
        return Int(self._meta_word(_SLAB_META_PAGE_COUNT)[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]())

    def mapped_bytes(self) -> Int:
        if self.ctrl_addr == 0:
            return 0
        return Int(self._meta_word(_SLAB_META_MAPPED_BYTES)[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]())

    def tcache_hits(self) -> Int:
        if self.ctrl_addr == 0:
            return 0
        return Int(self._stat_word(_SLAB_STAT_TCACHE_HITS)[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]())

    def tcache_refills(self) -> Int:
        if self.ctrl_addr == 0:
            return 0
        return Int(self._stat_word(_SLAB_STAT_TCACHE_REFILLS)[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]())

    def refill_tls_class(self, bytes: Int, max_batch: Int = 0) -> Int:
        var cls = _slab_class_for(bytes)
        if cls < 0:
            return 0
        return self.view().tls_refill_class(cls, max_batch)

    def alloc_batch(self, bytes: Int, count: Int, mut out: List[Int]) -> Int:
        return self.view().alloc_batch(bytes, count, out)

    def medium_allocations(self) -> Int:
        if self.ctrl_addr == 0:
            return 0
        return Int(self._stat_word(_SLAB_STAT_MED_ALLOCS)[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]())


# ---------------------------------------------------------------------------
# Growable mmap-backed ScratchArena + POSIX TLS Worker Context
# ---------------------------------------------------------------------------

comptime SCRATCH_DEFAULT_BYTES: Int = 65536
comptime _SCRATCH_BLK_HDR_BYTES: Int = 64  # [next_blk, capacity_bytes, used_bytes, reserved...]


struct ScratchArena(Movable):
    """Growable, `mmap`-backed bump arena that never fails on overflow and retains warm blocks across resets."""
    var tag: Int
    var head_blk: Int
    var cur_blk: Int
    var block_count: Int
    var total_capacity: Int
    var used_bytes: Int
    var peak_bytes: Int
    var allocations: Int
    var resets: Int
    var track_mem: Bool

    def __init__(out self, initial_bytes: Int = SCRATCH_DEFAULT_BYTES, tag: Int = MEM_FRAME, track_mem: Bool = True):
        self.tag = tag
        self.head_blk = 0
        self.cur_blk = 0
        self.block_count = 0
        self.total_capacity = 0
        self.used_bytes = 0
        self.peak_bytes = 0
        self.allocations = 0
        self.resets = 0
        self.track_mem = track_mem
        _ = memory_install()
        if initial_bytes > 0:
            var blk = self._map_block(initial_bytes)
            self.head_blk = blk
            self.cur_blk = blk

    def __init__(out self, *, deinit move: Self):
        self.tag = move.tag
        self.head_blk = move.head_blk
        self.cur_blk = move.cur_blk
        self.block_count = move.block_count
        self.total_capacity = move.total_capacity
        self.used_bytes = move.used_bytes
        self.peak_bytes = move.peak_bytes
        self.allocations = move.allocations
        self.resets = move.resets
        self.track_mem = move.track_mem

    def __deinit__(deinit self):
        self._unmap_all()

    def _map_block(mut self, min_payload: Int) -> Int:
        var sz = _round_up_page(min_payload + _SCRATCH_BLK_HDR_BYTES)
        var blk = _mmap_anon(sz)
        if blk == 0:
            return 0
        var hdr = Pointer[Int64, MutAnyOrigin](unsafe_from_address=blk)
        hdr[unsafe_offset=0] = 0                       # next_blk
        hdr[unsafe_offset=1] = Int64(sz)               # total mapped bytes
        hdr[unsafe_offset=2] = Int64(_SCRATCH_BLK_HDR_BYTES)  # used cursor
        hdr[unsafe_offset=3] = 0
        self.block_count += 1
        self.total_capacity += sz - _SCRATCH_BLK_HDR_BYTES
        if self.track_mem:
            mem_add(self.tag, sz, 1)
        return blk

    def _unmap_all(mut self):
        var cur = self.head_blk
        while cur != 0:
            var hdr = Pointer[Int64, MutAnyOrigin](unsafe_from_address=cur)
            var nxt = Int(hdr[unsafe_offset=0])
            var sz = Int(hdr[unsafe_offset=1])
            if self.track_mem:
                mem_add(self.tag, -sz, -1)
            _munmap_anon(cur, sz)
            cur = nxt
        self.head_blk = 0
        self.cur_blk = 0
        self.block_count = 0
        self.total_capacity = 0
        self.used_bytes = 0

    def release(mut self):
        self._unmap_all()

    @always_inline
    def alloc(mut self, bytes: Int, align: Int = 16) -> Int:
        """Allocates `bytes` aligned to `align`, automatically chaining a new `mmap` block on overflow."""
        if bytes <= 0:
            return 0
        var a = align if align > 1 else 1
        if self.cur_blk == 0:
            var blk = self._map_block(max(SCRATCH_DEFAULT_BYTES, bytes + a))
            if blk == 0:
                return 0
            self.head_blk = blk
            self.cur_blk = blk

        while True:
            var hdr = Pointer[Int64, MutAnyOrigin](unsafe_from_address=self.cur_blk)
            var cap = Int(hdr[unsafe_offset=1])
            var cur_used = Int(hdr[unsafe_offset=2])
            var aligned_addr = (self.cur_blk + cur_used + a - 1) & ~(a - 1)
            var next_used = (aligned_addr - self.cur_blk) + bytes
            if next_used <= cap:
                hdr[unsafe_offset=2] = Int64(next_used)
                self.used_bytes += next_used - cur_used
                if self.used_bytes > self.peak_bytes:
                    self.peak_bytes = self.used_bytes
                self.allocations += 1
                return aligned_addr
            var nxt = Int(hdr[unsafe_offset=0])
            if nxt != 0:
                self.cur_blk = nxt
                continue
            var grow_payload = max(cap * 2, bytes + a + _SCRATCH_BLK_HDR_BYTES)
            var new_blk = self._map_block(grow_payload)
            if new_blk == 0:
                return 0
            hdr[unsafe_offset=0] = Int64(new_blk)
            self.cur_blk = new_blk

    def reset(mut self):
        """Rewinds all blocks to empty while keeping mapped pages warm for the next frame."""
        var cur = self.head_blk
        while cur != 0:
            var hdr = Pointer[Int64, MutAnyOrigin](unsafe_from_address=cur)
            hdr[unsafe_offset=2] = Int64(_SCRATCH_BLK_HDR_BYTES)
            cur = Int(hdr[unsafe_offset=0])
        self.cur_blk = self.head_blk
        self.used_bytes = 0
        self.allocations = 0
        self.resets += 1

    def trim(mut self):
        """Unmaps all overflow blocks beyond the primary head block."""
        if self.head_blk == 0:
            return
        var head_hdr = Pointer[Int64, MutAnyOrigin](unsafe_from_address=self.head_blk)
        var cur = Int(head_hdr[unsafe_offset=0])
        head_hdr[unsafe_offset=0] = 0
        head_hdr[unsafe_offset=2] = Int64(_SCRATCH_BLK_HDR_BYTES)
        while cur != 0:
            var hdr = Pointer[Int64, MutAnyOrigin](unsafe_from_address=cur)
            var nxt = Int(hdr[unsafe_offset=0])
            var sz = Int(hdr[unsafe_offset=1])
            if self.track_mem:
                mem_add(self.tag, -sz, -1)
            self.block_count -= 1
            self.total_capacity -= sz - _SCRATCH_BLK_HDR_BYTES
            _munmap_anon(cur, sz)
            cur = nxt
        self.cur_blk = self.head_blk
        self.used_bytes = 0


# ---- POSIX TLS Worker Context (O(1) worker slot + per-thread growable ScratchArena + Multi-Tag TCache) ----

comptime _TLS_REC_POOL_OFF: Int = 0
comptime _TLS_REC_SLOT_OFF: Int = 8
comptime _TLS_REC_PROF_ADDR_OFF: Int = 16
comptime _TLS_REC_PROF_RING_OFF: Int = 24
comptime _TLS_REC_SCRATCH_EPOCH_OFF: Int = 32
comptime _TLS_REC_ARENA_OFF: Int = 64  # inline ScratchArena stored here (~80 bytes)
# Multi-tag lock-free per-worker TLS tcache magazines stored at byte offset 256 in the 4096B TLS page:
#   8 independent slots (240 bytes each = 1920 bytes total, ending at byte 2176 <= 4096):
#   Per slot (30 Int64 words):
#     word 0: bound ctrl_addr
#     word 1: bound alloc_id
#     words 2 .. 2 + 2 * SLAB_TOTAL_CLASS_COUNT - 1: pairs of (head_ptr, count) per class
comptime _TLS_REC_TCACHE_OFF: Int = 256
comptime _TCACHE_SLOTS: Int = 8
comptime _TCACHE_W_CTRL: Int = 0
comptime _TCACHE_W_AID: Int = 1
comptime _TCACHE_W_BINS: Int = 2
comptime _TCACHE_SLOT_WORDS: Int = _TCACHE_W_BINS + SLAB_TOTAL_CLASS_COUNT * 2


@always_inline
def _tls_tcache_slot_words(rec: Int, slot: Int) -> Pointer[Int64, MutAnyOrigin]:
    return Pointer[Int64, MutAnyOrigin](
        unsafe_from_address=rec + _TLS_REC_TCACHE_OFF + slot * _TCACHE_SLOT_WORDS * 8
    )


def _tls_tcache_flush_slot(rec: Int, slot: Int):
    var tw = _tls_tcache_slot_words(rec, slot)
    var old_ctrl = Int(tw[unsafe_offset=_TCACHE_W_CTRL])
    var old_aid = tw[unsafe_offset=_TCACHE_W_AID]
    if old_ctrl != 0 and old_aid > 0 and _slab_alloc_id_is_live(old_aid):
        var view = SlabAllocatorView(old_ctrl)
        for c in range(SLAB_TOTAL_CLASS_COUNT):
            var cnt = Int(tw[unsafe_offset=_TCACHE_W_BINS + c * 2 + 1])
            var head = Int(tw[unsafe_offset=_TCACHE_W_BINS + c * 2])
            if cnt > 0 and head != 0:
                var tail = head
                var cur = head
                var seen = 0
                while cur != 0 and seen < cnt:
                    tail = cur
                    cur = Int(Pointer[Int64, MutAnyOrigin](unsafe_from_address=cur)[unsafe_offset=0])
                    seen += 1
                view._return_chain_to_central(c, head, tail, seen)
    tw[unsafe_offset=_TCACHE_W_CTRL] = 0
    tw[unsafe_offset=_TCACHE_W_AID] = 0
    for c in range(SLAB_TOTAL_CLASS_COUNT):
        tw[unsafe_offset=_TCACHE_W_BINS + c * 2] = 0
        tw[unsafe_offset=_TCACHE_W_BINS + c * 2 + 1] = 0


def _tls_tcache_flush_rec(rec: Int):
    """Flushes all cached slab slots across all multi-tag TLS tcache slots in `rec`."""
    if rec == 0:
        return
    for slot in range(_TCACHE_SLOTS):
        _tls_tcache_flush_slot(rec, slot)


def _tls_tcache_discard_for_alloc_id(aid: Int64):
    """Discards any calling-thread TLS tcache slot bound to `aid` (called during allocator teardown)."""
    if aid <= 0:
        return
    var key = _get_worker_tls_key()
    if key < 0:
        return
    var rec = _os_tls_get(key)
    if rec == 0:
        return
    for slot in range(_TCACHE_SLOTS):
        var tw = _tls_tcache_slot_words(rec, slot)
        if tw[unsafe_offset=_TCACHE_W_AID] == aid:
            tw[unsafe_offset=_TCACHE_W_CTRL] = 0
            tw[unsafe_offset=_TCACHE_W_AID] = 0
            for c in range(SLAB_TOTAL_CLASS_COUNT):
                tw[unsafe_offset=_TCACHE_W_BINS + c * 2] = 0
                tw[unsafe_offset=_TCACHE_W_BINS + c * 2 + 1] = 0


@always_inline
def _tls_tcache_find_slot(rec: Int, ctrl_addr: Int, aid: Int64) -> Int:
    for slot in range(_TCACHE_SLOTS):
        var tw = _tls_tcache_slot_words(rec, slot)
        if tw[unsafe_offset=_TCACHE_W_AID] == aid and Int(tw[unsafe_offset=_TCACHE_W_CTRL]) == ctrl_addr:
            return slot
    return -1


@always_inline
def _tls_tcache_bind_slot(rec: Int, ctrl_addr: Int, aid: Int64) -> Int:
    """Finds or binds a multi-tag TLS tcache slot for `(ctrl_addr, aid)` (up to `_TCACHE_SLOTS=8` live allocators)."""
    var free_slot = -1
    var dead_slot = -1
    for slot in range(_TCACHE_SLOTS):
        var tw = _tls_tcache_slot_words(rec, slot)
        var cur_aid = tw[unsafe_offset=_TCACHE_W_AID]
        if cur_aid == aid and Int(tw[unsafe_offset=_TCACHE_W_CTRL]) == ctrl_addr:
            return slot
        if cur_aid == 0 and free_slot < 0:
            free_slot = slot
        elif cur_aid != 0 and dead_slot < 0 and not _slab_alloc_id_is_live(cur_aid):
            dead_slot = slot
    var chosen = free_slot if free_slot >= 0 else dead_slot
    if chosen >= 0:
        var tw = _tls_tcache_slot_words(rec, chosen)
        if chosen == dead_slot:
            for c in range(SLAB_TOTAL_CLASS_COUNT):
                tw[unsafe_offset=_TCACHE_W_BINS + c * 2] = 0
                tw[unsafe_offset=_TCACHE_W_BINS + c * 2 + 1] = 0
        tw[unsafe_offset=_TCACHE_W_CTRL] = Int64(ctrl_addr)
        tw[unsafe_offset=_TCACHE_W_AID] = aid
        return chosen
    # All 8 live slots occupied: flush & reclaim victim slot by hash of aid.
    var victim = Int(aid & Int64(_TCACHE_SLOTS - 1))
    _tls_tcache_flush_slot(rec, victim)
    var vtw = _tls_tcache_slot_words(rec, victim)
    vtw[unsafe_offset=_TCACHE_W_CTRL] = Int64(ctrl_addr)
    vtw[unsafe_offset=_TCACHE_W_AID] = aid
    return victim


@always_inline
def _tls_tcache_count_slot(rec: Int, slot: Int, cls: Int) -> Int:
    var tw = _tls_tcache_slot_words(rec, slot)
    return Int(tw[unsafe_offset=_TCACHE_W_BINS + cls * 2 + 1])


@always_inline
def _tls_tcache_try_pop(rec: Int, ctrl_addr: Int, aid: Int64, cls: Int) -> Int:
    var slot = _tls_tcache_find_slot(rec, ctrl_addr, aid)
    if slot < 0:
        return 0
    var tw = _tls_tcache_slot_words(rec, slot)
    var cnt = Int(tw[unsafe_offset=_TCACHE_W_BINS + cls * 2 + 1])
    if cnt <= 0:
        return 0
    var head = Int(tw[unsafe_offset=_TCACHE_W_BINS + cls * 2])
    if head == 0:
        tw[unsafe_offset=_TCACHE_W_BINS + cls * 2 + 1] = 0
        return 0
    var nxt = Int(Pointer[Int64, MutAnyOrigin](unsafe_from_address=head)[unsafe_offset=0])
    tw[unsafe_offset=_TCACHE_W_BINS + cls * 2] = Int64(nxt)
    tw[unsafe_offset=_TCACHE_W_BINS + cls * 2 + 1] = Int64(cnt - 1)
    return head


@always_inline
def _tls_tcache_push_slot(rec: Int, slot: Int, ctrl_addr: Int, aid: Int64, cls: Int, ptr: Int):
    var tw = _tls_tcache_slot_words(rec, slot)
    tw[unsafe_offset=_TCACHE_W_CTRL] = Int64(ctrl_addr)
    tw[unsafe_offset=_TCACHE_W_AID] = aid
    var head = tw[unsafe_offset=_TCACHE_W_BINS + cls * 2]
    Pointer[Int64, MutAnyOrigin](unsafe_from_address=ptr)[unsafe_offset=0] = head
    tw[unsafe_offset=_TCACHE_W_BINS + cls * 2] = Int64(ptr)
    tw[unsafe_offset=_TCACHE_W_BINS + cls * 2 + 1] += 1


@always_inline
def _tls_tcache_prepend_chain_slot(rec: Int, slot: Int, ctrl_addr: Int, aid: Int64, cls: Int, chain_head: Int, count: Int):
    if count <= 0 or chain_head == 0:
        return
    var tw = _tls_tcache_slot_words(rec, slot)
    tw[unsafe_offset=_TCACHE_W_CTRL] = Int64(ctrl_addr)
    tw[unsafe_offset=_TCACHE_W_AID] = aid
    var old_head = tw[unsafe_offset=_TCACHE_W_BINS + cls * 2]
    var cur = chain_head
    var tail = chain_head
    var seen = 0
    while cur != 0 and seen < count:
        tail = cur
        cur = Int(Pointer[Int64, MutAnyOrigin](unsafe_from_address=cur)[unsafe_offset=0])
        seen += 1
    Pointer[Int64, MutAnyOrigin](unsafe_from_address=tail)[unsafe_offset=0] = old_head
    tw[unsafe_offset=_TCACHE_W_BINS + cls * 2] = Int64(chain_head)
    tw[unsafe_offset=_TCACHE_W_BINS + cls * 2 + 1] += Int64(seen)


def _tls_tcache_pop_chain_slot(rec: Int, slot: Int, cls: Int, max_n: Int) -> Tuple[Int, Int, Int]:
    var tw = _tls_tcache_slot_words(rec, slot)
    var cnt = Int(tw[unsafe_offset=_TCACHE_W_BINS + cls * 2 + 1])
    var take = min(cnt, max_n)
    if take <= 0:
        return (0, 0, 0)
    var head = Int(tw[unsafe_offset=_TCACHE_W_BINS + cls * 2])
    if head == 0:
        tw[unsafe_offset=_TCACHE_W_BINS + cls * 2 + 1] = 0
        return (0, 0, 0)
    var cur = head
    var tail = head
    var taken = 0
    while cur != 0 and taken < take:
        tail = cur
        cur = Int(Pointer[Int64, MutAnyOrigin](unsafe_from_address=cur)[unsafe_offset=0])
        taken += 1
    tw[unsafe_offset=_TCACHE_W_BINS + cls * 2] = Int64(cur)
    tw[unsafe_offset=_TCACHE_W_BINS + cls * 2 + 1] = Int64(cnt - taken)
    return (head, tail, taken)


@always_inline
def _os_tls_get(key: Int) -> Int:
    """Cross-OS thread-local value lookup (`FlsGetValue` on Win32 vs `pthread_getspecific` on POSIX)."""
    comptime if _MEM_IS_WINDOWS:
        return external_call["FlsGetValue", Int](UInt32(key))
    else:
        return os_tls_get(UInt64(key))


@always_inline
def _os_tls_set(key: Int, val: Int):
    """Cross-OS thread-local value store (`FlsSetValue` on Win32 vs `pthread_setspecific` on POSIX)."""
    comptime if _MEM_IS_WINDOWS:
        _ = external_call["FlsSetValue", Int32](UInt32(key), val)
    else:
        _ = os_tls_set(UInt64(key), val)


def tls_tcache_flush():
    """Explicitly flushes this thread's slab tcache magazine back to its central freelist."""
    var key = _get_worker_tls_key()
    if key < 0:
        return
    var rec = _os_tls_get(key)
    if rec != 0:
        _tls_tcache_flush_rec(rec)


def _destroy_worker_tls_record(rec_addr: Int) abi("C"):
    if rec_addr == 0:
        return
    _tls_tcache_flush_rec(rec_addr)
    var arena_ptr = Pointer[ScratchArena, MutAnyOrigin](unsafe_from_address=rec_addr + _TLS_REC_ARENA_OFF)
    arena_ptr[unsafe_offset=0].release()
    _munmap_anon(rec_addr, _OS_PAGE_BYTES)


def _init_worker_tls_key() -> Int:
    comptime if _MEM_IS_WINDOWS:
        var idx = external_call["FlsAlloc", UInt32](_destroy_worker_tls_record)
        if idx == UInt32(0xFFFFFFFF):
            return -1
        return Int(idx)
    elif CompilationTarget.is_macos():
        # Darwin writes an unsigned long pthread_key_t into the supplied slot.
        var key = UInt64(0)
        var rc = external_call["pthread_key_create", Int32](Pointer(to=key), _destroy_worker_tls_record)
        return Int(key) if rc == 0 else -1
    else:
        var key = UInt32(0)
        var rc = external_call["pthread_key_create", Int32](Pointer(to=key), _destroy_worker_tls_record)
        return Int(key) if rc == 0 else -1


comptime _WORKER_TLS_KEY_GLOBAL = _Global["FLINT_WORKER_TLS_KEY_V6", _init_worker_tls_key]


@always_inline
def _get_worker_tls_key() -> Int:
    try:
        return _WORKER_TLS_KEY_GLOBAL.get_or_create_ptr()[unsafe_offset=0]
    except:
        return -1


@always_inline
def _get_or_create_worker_tls_record() -> Int:
    var key = _get_worker_tls_key()
    if key < 0:
        return 0
    var rec = _os_tls_get(key)
    if rec != 0:
        return rec
    rec = _mmap_anon(_OS_PAGE_BYTES)
    if rec == 0:
        return 0
    var words = Pointer[Int64, MutAnyOrigin](unsafe_from_address=rec)
    words[unsafe_offset=0] = 0    # pool_addr
    words[unsafe_offset=1] = -1   # worker_slot
    words[unsafe_offset=2] = 0    # profiler_addr
    words[unsafe_offset=3] = -1   # profiler_ring_slot
    words[unsafe_offset=4] = 0    # scratch_epoch
    var arena_ptr = Pointer[ScratchArena, MutAnyOrigin](unsafe_from_address=rec + _TLS_REC_ARENA_OFF)
    __get_address_as_uninit_lvalue(arena_ptr._mlir_value) = ScratchArena(SCRATCH_DEFAULT_BYTES, MEM_FRAME)
    _os_tls_set(key, rec)
    return rec


@always_inline
def tls_bind_worker_slot(pool_addr: Int, worker_slot: Int):
    """Binds this OS thread's `JobPool` address and worker slot in POSIX TLS for O(1) lookup."""
    var rec = _get_or_create_worker_tls_record()
    if rec == 0:
        return
    var words = Pointer[Int64, MutAnyOrigin](unsafe_from_address=rec)
    words[unsafe_offset=0] = Int64(pool_addr)
    words[unsafe_offset=1] = Int64(worker_slot)


@always_inline
def tls_get_worker_slot(pool_addr: Int) -> Int:
    """O(1) POSIX TLS lookup of this thread's worker slot for `pool_addr`, or `-1` if unbound."""
    var key = _get_worker_tls_key()
    if key < 0:
        return -1
    var rec = _os_tls_get(key)
    if rec == 0:
        return -1
    var words = Pointer[Int64, MutAnyOrigin](unsafe_from_address=rec)
    if Int(words[unsafe_offset=0]) == pool_addr:
        return Int(words[unsafe_offset=1])
    return -1


@always_inline
def tls_bind_profiler_ring(profiler_addr: Int, ring_slot: Int):
    """Binds this thread's lock-free SPSC trace ring slot in POSIX TLS."""
    var rec = _get_or_create_worker_tls_record()
    if rec == 0:
        return
    var words = Pointer[Int64, MutAnyOrigin](unsafe_from_address=rec)
    words[unsafe_offset=2] = Int64(profiler_addr)
    words[unsafe_offset=3] = Int64(ring_slot)


@always_inline
def tls_get_profiler_ring(profiler_addr: Int) -> Int:
    """O(1) POSIX TLS lookup of this thread's profiler ring slot, or `-1` if unbound."""
    var key = _get_worker_tls_key()
    if key < 0:
        return -1
    var rec = _os_tls_get(key)
    if rec == 0:
        return -1
    var words = Pointer[Int64, MutAnyOrigin](unsafe_from_address=rec)
    if Int(words[unsafe_offset=2]) == profiler_addr:
        return Int(words[unsafe_offset=3])
    return -1


@always_inline
def tls_scratch_arena() -> Pointer[ScratchArena, MutAnyOrigin]:
    """Returns a pointer to the calling thread's dedicated growable `ScratchArena`."""
    var rec = _get_or_create_worker_tls_record()
    return Pointer[ScratchArena, MutAnyOrigin](unsafe_from_address=rec + _TLS_REC_ARENA_OFF)


@always_inline
def tls_scratch_alloc(bytes: Int, align: Int = 16) -> Int:
    """Zero-contention per-thread growable scratch allocation."""
    var rec = _get_or_create_worker_tls_record()
    if rec == 0:
        return 0
    return Pointer[ScratchArena, MutAnyOrigin](unsafe_from_address=rec + _TLS_REC_ARENA_OFF)[
        unsafe_offset=0
    ].alloc(bytes, align)


@always_inline
def tls_scratch_reset():
    """Resets the calling thread's TLS `ScratchArena`."""
    var key = _get_worker_tls_key()
    if key < 0:
        return
    var rec = _os_tls_get(key)
    if rec != 0:
        Pointer[ScratchArena, MutAnyOrigin](unsafe_from_address=rec + _TLS_REC_ARENA_OFF)[
            unsafe_offset=0
        ].reset()


@always_inline
def tls_scratch_save() -> Tuple[Int, Int, Int]:
    """Saves the calling thread's TLS `ScratchArena` cursor `(cur_blk, cur_used, used_bytes)`."""
    var rec = _get_or_create_worker_tls_record()
    if rec == 0:
        return (0, 0, 0)
    ref arena = Pointer[ScratchArena, MutAnyOrigin](unsafe_from_address=rec + _TLS_REC_ARENA_OFF)[
        unsafe_offset=0
    ]
    var cur = arena.cur_blk
    var cur_used = (
        Int(Pointer[Int64, ImmutAnyOrigin](unsafe_from_address=cur)[unsafe_offset=2])
        if cur != 0
        else _SCRATCH_BLK_HDR_BYTES
    )
    return (cur, cur_used, arena.used_bytes)


@always_inline
def tls_scratch_restore(mark: Tuple[Int, Int, Int]):
    """Restores the calling thread's TLS `ScratchArena` cursor to a prior `tls_scratch_save()` mark."""
    var key = _get_worker_tls_key()
    if key < 0:
        return
    var rec = _os_tls_get(key)
    if rec == 0:
        return
    ref arena = Pointer[ScratchArena, MutAnyOrigin](unsafe_from_address=rec + _TLS_REC_ARENA_OFF)[
        unsafe_offset=0
    ]
    var saved_blk = mark[0]
    if saved_blk == 0:
        arena.reset()
        return
    arena.cur_blk = saved_blk
    var hdr = Pointer[Int64, MutAnyOrigin](unsafe_from_address=saved_blk)
    hdr[unsafe_offset=2] = Int64(mark[1])
    var nxt = Int(hdr[unsafe_offset=0])
    while nxt != 0:
        var nhdr = Pointer[Int64, MutAnyOrigin](unsafe_from_address=nxt)
        nhdr[unsafe_offset=2] = Int64(_SCRATCH_BLK_HDR_BYTES)
        nxt = Int(nhdr[unsafe_offset=0])
    arena.used_bytes = mark[2]


@always_inline
def tls_scratch_sync_epoch(epoch: Int64) -> Bool:
    """If `epoch` differs from this thread's last observed `JobPool` barrier epoch, resets its TLS
    `ScratchArena` and returns `True`."""
    var key = _get_worker_tls_key()
    if key < 0:
        return False
    var rec = _os_tls_get(key)
    if rec == 0:
        return False
    var words = Pointer[Int64, MutAnyOrigin](unsafe_from_address=rec)
    if words[unsafe_offset=4] != epoch:
        words[unsafe_offset=4] = epoch
        Pointer[ScratchArena, MutAnyOrigin](unsafe_from_address=rec + _TLS_REC_ARENA_OFF)[
            unsafe_offset=0
        ].reset()
        return True
    return False


def tls_scratch_resets() -> Int:
    var key = _get_worker_tls_key()
    if key < 0:
        return 0
    var rec = _os_tls_get(key)
    if rec == 0:
        return 0
    return Pointer[ScratchArena, MutAnyOrigin](unsafe_from_address=rec + _TLS_REC_ARENA_OFF)[
        unsafe_offset=0
    ].resets


def tls_scratch_used() -> Int:
    var key = _get_worker_tls_key()
    if key < 0:
        return 0
    var rec = _os_tls_get(key)
    if rec == 0:
        return 0
    return Pointer[ScratchArena, MutAnyOrigin](unsafe_from_address=rec + _TLS_REC_ARENA_OFF)[
        unsafe_offset=0
    ].used_bytes


def tls_scratch_capacity() -> Int:
    var key = _get_worker_tls_key()
    if key < 0:
        return 0
    var rec = _os_tls_get(key)
    if rec == 0:
        return 0
    return Pointer[ScratchArena, MutAnyOrigin](unsafe_from_address=rec + _TLS_REC_ARENA_OFF)[
        unsafe_offset=0
    ].total_capacity


def tls_scratch_blocks() -> Int:
    var key = _get_worker_tls_key()
    if key < 0:
        return 0
    var rec = _os_tls_get(key)
    if rec == 0:
        return 0
    return Pointer[ScratchArena, MutAnyOrigin](unsafe_from_address=rec + _TLS_REC_ARENA_OFF)[
        unsafe_offset=0
    ].block_count


# ---------------------------------------------------------------------------
# Tagged FlintHeap Façade (<=256 KiB Slabs, 256 KiB..16 MiB OffsetAllocator, >16 MiB MemCharge mmap)
# ---------------------------------------------------------------------------

comptime FLINT_HEAP_SLAB_MAX: Int = 262144            # 256 KiB -> SlabPageAllocator
comptime FLINT_HEAP_MEDIUM_MAX: Int = 16 * 1024 * 1024  # 16 MiB -> mmap-backed OffsetAllocator
comptime FLINT_HEAP_DEFAULT_MEDIUM_ARENA: Int = 64 * 1024 * 1024  # 64 MiB virtual arena

comptime FLINT_HEAP_TIER_NONE: Int = 0
comptime FLINT_HEAP_TIER_SLAB: Int = 1
comptime FLINT_HEAP_TIER_OFFSET: Int = 2
comptime FLINT_HEAP_TIER_LARGE: Int = 3

# 16-byte aligned inline header stored immediately before Tier 2 & Tier 3 user pointers:
#   word 0 (ptr - 16): [magic:32="FHP2" | tier:8 | tag_plus_1:8 | reserved:16]
#   word 1 (ptr -  8):
#     - Tier 2 (OffsetAllocator, <=16 MiB): [total_bytes:32 | oa_metadata:32]
#     - Tier 3 (Direct mmap, >16 MiB):      [page_sz:64]
comptime _FLINT_HEAP_HDR_BYTES: Int = 16
comptime _FLINT_HEAP_HDR_MAGIC: UInt64 = 0x4648503200000000  # "FHP2\0\0\0\0"
comptime _FLINT_HEAP_HDR_MASK: UInt64 = 0xFFFFFFFF00000000


@always_inline
def _flint_heap_pack_hdr0(tier: Int, tag: Int) -> UInt64:
    var tag_byte = UInt64(tag + 1) & 0xFF if (tag >= 0 and tag <= MEM_DOMAIN_GTT) else UInt64(0)
    return _FLINT_HEAP_HDR_MAGIC | (UInt64(tier & 0xFF) << 24) | (tag_byte << 16)


@always_inline
def _flint_heap_unpack_tag(hdr0: UInt64) -> Int:
    var tag_byte = Int((hdr0 >> 16) & 0xFF)
    return tag_byte - 1 if tag_byte > 0 else -1


@fieldwise_init
struct FlintHeapAlloc(Copyable, ImplicitlyCopyable, Movable):
    """Handle describing one tagged allocation returned by `FlintHeap`."""
    var ptr: Int
    var bytes: Int
    var tag: Int
    var tier: Int
    var oa_offset: UInt32
    var oa_metadata: UInt32

    @always_inline
    def ok(self) -> Bool:
        return self.ptr != 0


@fieldwise_init
struct _LargeHeapBlock(Copyable, ImplicitlyCopyable, Movable):
    """Tracks unfreed Tier 3 `mmap` allocations for deterministic cleanup in `FlintHeap.__deinit__`
    without duplicating `MemCharge` accounting (single-charged via `mem_add`)."""
    var raw_ptr: Int
    var page_bytes: Int
    var tag: Int


# 4 KiB OS-mapped lock-free atomic accounting page for FlintHeap (#020):
#   offset   0: Tier-2/Tier-3 spinlock word (never acquired on Tier-1 fast path!)
#   offset  64: live_bytes (Atomic[Int64])
#   offset  72: peak_bytes (Atomic[Int64])
#   offset  80: slab_allocs (Atomic[Int64])
#   offset  88: offset_allocs (Atomic[Int64])
#   offset  96: large_allocs (Atomic[Int64])
#   offset 128 + tag * 32: per-tag Tier-1 [live, peak, allocs, count] (Atomic[Int64] x 4)
comptime _FH_ATOMICS_PAGE_BYTES: Int = 4096
comptime _FH_LOCK_OFF: Int = 0
comptime _FH_LIVE_BYTES_OFF: Int = 64
comptime _FH_PEAK_BYTES_OFF: Int = 72
comptime _FH_SLAB_ALLOCS_OFF: Int = 80
comptime _FH_OFFSET_ALLOCS_OFF: Int = 88
comptime _FH_LARGE_ALLOCS_OFF: Int = 96
comptime _FH_T1_TAG_BASE: Int = 128
comptime _FH_T1_TAG_STRIDE: Int = 32
comptime _FH_T1_LIVE_OFF: Int = 0
comptime _FH_T1_PEAK_OFF: Int = 8
comptime _FH_T1_ALLOCS_OFF: Int = 16
comptime _FH_T1_COUNT_OFF: Int = 24


@always_inline
def _fh_atomic_word(base: Int, offset: Int) -> Pointer[Atomic[Int64], MutAnyOrigin]:
    return Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=base + offset)


struct _FlintHeapState(Movable):
    """Out-of-line mutable state for `FlintHeap`.

    Stored behind a stable heap pointer rather than inline inside `FlintHeap` so
    concurrent `alloc`/`free` calls across worker threads never alias a `mut self`
    (`noalias`) parameter in LLVM IR. Tier-1 per-tag and `live_bytes`/`peak_bytes`
    counters live in lock-free `Atomic[Int64]` slots inside `lock_addr` (#020).
    """
    var medium_arena_bytes: Int
    var medium_base: Int
    var medium_oa: OffsetAllocator
    var lock_addr: Int
    var large_blocks: List[_LargeHeapBlock]
    var tier2_tag_live: Array[Int, MEM_TAGS]
    var tier2_tag_peak: Array[Int, MEM_TAGS]
    var tier2_tag_allocs: Array[Int, MEM_TAGS]
    var tier2_tag_count: Array[Int, MEM_TAGS]

    def __init__(out self, arena_sz: Int):
        self.medium_arena_bytes = arena_sz
        self.medium_base = 0
        self.medium_oa = OffsetAllocator(UInt32(arena_sz), max_allocations=4096)
        self.lock_addr = _mmap_anon(_FH_ATOMICS_PAGE_BYTES)
        self.large_blocks = List[_LargeHeapBlock]()
        self.tier2_tag_live = Array[Int, MEM_TAGS](fill=0)
        self.tier2_tag_peak = Array[Int, MEM_TAGS](fill=0)
        self.tier2_tag_allocs = Array[Int, MEM_TAGS](fill=0)
        self.tier2_tag_count = Array[Int, MEM_TAGS](fill=0)

    def __deinit__(deinit self):
        for tag in range(MEM_TAGS):
            if self.lock_addr != 0:
                var t1_off = _FH_T1_TAG_BASE + tag * _FH_T1_TAG_STRIDE
                var t1_live = Int(_fh_atomic_word(self.lock_addr, t1_off + _FH_T1_LIVE_OFF)[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]())
                var t1_cnt = Int(_fh_atomic_word(self.lock_addr, t1_off + _FH_T1_COUNT_OFF)[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]())
                if t1_live > 0 or t1_cnt > 0:
                    mem_add(tag, -max(0, t1_live), -max(0, t1_cnt))
            if self.tier2_tag_live[tag] > 0 or self.tier2_tag_count[tag] > 0:
                mem_add(tag, -self.tier2_tag_live[tag], -self.tier2_tag_count[tag])
        for i in range(len(self.large_blocks)):
            var blk = self.large_blocks[i]
            if blk.raw_ptr != 0:
                if blk.tag >= 0 and blk.tag <= MEM_DOMAIN_GTT:
                    mem_add(blk.tag, -blk.page_bytes, -1)
                _munmap_anon(blk.raw_ptr, blk.page_bytes)
        if self.medium_base != 0:
            _munmap_anon(self.medium_base, self.medium_arena_bytes)
        if self.lock_addr != 0:
            _munmap_anon(self.lock_addr, _FH_ATOMICS_PAGE_BYTES)


struct FlintHeap(Movable):
    """Thread-safe, single-charged 3-tier tagged engine heap façade:
    - `<= 256 KiB`: Pure-Mojo `SlabPageAllocator` (lock-free TLS tcache + lock-free atomic tag/live accounting).
    - `256 KiB < bytes <= 16 MiB`: `os_virtual_alloc`-backed `OffsetAllocator` with 16-byte inline header.
    - `> 16 MiB`: Single-charged direct `_mmap_anon` / `_munmap_anon` with 16-byte inline header.

    Eliminates per-allocation `Dict` tracking, double `mem_add` accounting, and global spinlock
    contention on Tier-1 fast paths; Tier-2/3 mutable structures live in out-of-line `_FlintHeapState`.
    """
    var default_tag: Int
    var slab: SlabPageAllocator
    var _state_owner: List[_FlintHeapState]
    var _state_addr: Int
    var _lock_addr: Int

    def __init__(
        out self,
        default_tag: Int = MEM_ASSETS,
        medium_arena_bytes: Int = FLINT_HEAP_DEFAULT_MEDIUM_ARENA,
    ):
        var arena_sz = _round_up_page(max(FLINT_HEAP_MEDIUM_MAX + 65536, medium_arena_bytes))
        self.default_tag = default_tag
        # Backing slab pages use tag=-1 so Tier-1 per-allocation tag billing is exact & single-charged (#020).
        self.slab = SlabPageAllocator(-1)
        self._state_owner = List[_FlintHeapState](capacity=1)
        self._state_owner.append(_FlintHeapState(arena_sz))
        self._state_addr = Int(self._state_owner.unsafe_ptr())
        self._lock_addr = self._state_owner[0].lock_addr

    @always_inline
    def _lock(self):
        if self._lock_addr != 0:
            _spin_lock_word(_fh_atomic_word(self._lock_addr, _FH_LOCK_OFF))

    @always_inline
    def _unlock(self):
        if self._lock_addr != 0:
            _spin_unlock_word(_fh_atomic_word(self._lock_addr, _FH_LOCK_OFF))

    @always_inline
    def _state_ptr(self) -> Pointer[_FlintHeapState, MutAnyOrigin]:
        return Pointer[_FlintHeapState, MutAnyOrigin](unsafe_from_address=self._state_addr)

    @always_inline
    def _atomic_add_live(self, delta: Int):
        if self._lock_addr == 0 or delta == 0:
            return
        var w = _fh_atomic_word(self._lock_addr, _FH_LIVE_BYTES_OFF)
        if delta > 0:
            var new_live = Int(w[unsafe_offset=0].fetch_add(Int64(delta))) + delta
            _raise_peak_at(self._lock_addr, _FH_PEAK_BYTES_OFF, new_live)
        else:
            _ = w[unsafe_offset=0].fetch_sub(Int64(-delta))

    def live_bytes(self) -> Int:
        if self._lock_addr == 0:
            return 0
        return max(0, Int(_fh_atomic_word(self._lock_addr, _FH_LIVE_BYTES_OFF)[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]()))

    def peak_bytes(self) -> Int:
        if self._lock_addr == 0:
            return 0
        return max(0, Int(_fh_atomic_word(self._lock_addr, _FH_PEAK_BYTES_OFF)[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]()))

    def slab_allocs(self) -> Int:
        if self._lock_addr == 0:
            return 0
        return Int(_fh_atomic_word(self._lock_addr, _FH_SLAB_ALLOCS_OFF)[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]())

    def offset_allocs(self) -> Int:
        if self._lock_addr == 0:
            return 0
        return Int(_fh_atomic_word(self._lock_addr, _FH_OFFSET_ALLOCS_OFF)[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]())

    def large_allocs(self) -> Int:
        if self._lock_addr == 0:
            return 0
        return Int(_fh_atomic_word(self._lock_addr, _FH_LARGE_ALLOCS_OFF)[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]())

    def tier1_live_bytes(self, tag: Int) -> Int:
        """Lock-free live Tier-1 (`SlabPageAllocator`) bytes currently allocated under `tag` (#020)."""
        if self._lock_addr == 0 or tag < 0 or tag >= MEM_TAGS:
            return 0
        var off = _FH_T1_TAG_BASE + tag * _FH_T1_TAG_STRIDE + _FH_T1_LIVE_OFF
        return max(0, Int(_fh_atomic_word(self._lock_addr, off)[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]()))

    def tier1_peak_bytes(self, tag: Int) -> Int:
        """Lock-free peak Tier-1 (`SlabPageAllocator`) bytes observed under `tag` (#020)."""
        if self._lock_addr == 0 or tag < 0 or tag >= MEM_TAGS:
            return 0
        var off = _FH_T1_TAG_BASE + tag * _FH_T1_TAG_STRIDE + _FH_T1_PEAK_OFF
        return max(0, Int(_fh_atomic_word(self._lock_addr, off)[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]()))

    def tier1_allocs(self, tag: Int) -> Int:
        """Lock-free cumulative Tier-1 (`SlabPageAllocator`) allocation count under `tag` (#020)."""
        if self._lock_addr == 0 or tag < 0 or tag >= MEM_TAGS:
            return 0
        var off = _FH_T1_TAG_BASE + tag * _FH_T1_TAG_STRIDE + _FH_T1_ALLOCS_OFF
        return Int(_fh_atomic_word(self._lock_addr, off)[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]())

    def tier1_live_count(self, tag: Int) -> Int:
        """Lock-free live Tier-1 (`SlabPageAllocator`) allocation count under `tag` (#020)."""
        if self._lock_addr == 0 or tag < 0 or tag >= MEM_TAGS:
            return 0
        var off = _FH_T1_TAG_BASE + tag * _FH_T1_TAG_STRIDE + _FH_T1_COUNT_OFF
        return max(0, Int(_fh_atomic_word(self._lock_addr, off)[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]()))

    def tag_live_bytes(self, tag: Int) -> Int:
        """Live bytes allocated under `tag` across ALL 3 tiers (Tier-1 Slab + Tier-2 Offset + Tier-3 Large) (#020)."""
        if self._state_addr == 0 or tag < 0 or tag >= MEM_TAGS:
            return 0
        var t1 = self.tier1_live_bytes(tag)
        self._lock()
        ref st = self._state_ptr()[unsafe_offset=0]
        var total = t1 + st.tier2_tag_live[tag]
        for i in range(len(st.large_blocks)):
            if st.large_blocks[i].tag == tag:
                total += st.large_blocks[i].page_bytes
        self._unlock()
        return total

    def tier2_live_bytes(self, tag: Int) -> Int:
        """Live Tier-2 (`OffsetAllocator`) bytes currently allocated under `tag` (#020)."""
        if self._state_addr == 0 or tag < 0 or tag >= MEM_TAGS:
            return 0
        self._lock()
        var v = self._state_ptr()[unsafe_offset=0].tier2_tag_live[tag]
        self._unlock()
        return v

    def tier2_peak_bytes(self, tag: Int) -> Int:
        """Peak Tier-2 (`OffsetAllocator`) bytes observed under `tag` (#020)."""
        if self._state_addr == 0 or tag < 0 or tag >= MEM_TAGS:
            return 0
        self._lock()
        var v = self._state_ptr()[unsafe_offset=0].tier2_tag_peak[tag]
        self._unlock()
        return v

    def tier2_allocs(self, tag: Int) -> Int:
        """Cumulative Tier-2 (`OffsetAllocator`) allocation count under `tag` (#020)."""
        if self._state_addr == 0 or tag < 0 or tag >= MEM_TAGS:
            return 0
        self._lock()
        var v = self._state_ptr()[unsafe_offset=0].tier2_tag_allocs[tag]
        self._unlock()
        return v

    def tier2_live_count(self, tag: Int) -> Int:
        """Live Tier-2 (`OffsetAllocator`) allocation count under `tag` (#020)."""
        if self._state_addr == 0 or tag < 0 or tag >= MEM_TAGS:
            return 0
        self._lock()
        var v = self._state_ptr()[unsafe_offset=0].tier2_tag_count[tag]
        self._unlock()
        return v

    def alloc_tagged(self, bytes: Int, tag: Int = -1) -> FlintHeapAlloc:
        """Thread-safely allocates `bytes` from the appropriate tier with single-charged tag accounting."""
        if bytes <= 0 or self._state_addr == 0:
            return FlintHeapAlloc(0, 0, tag, FLINT_HEAP_TIER_NONE, OA_NO_SPACE, OA_UNUSED)
        var use_tag = tag if tag >= 0 else self.default_tag

        # Tier 1: <= 256 KiB via lock-free TLS-cached SlabPageAllocator + lock-free atomic tag accounting (#020)
        if bytes <= FLINT_HEAP_SLAB_MAX:
            var ptr = self.slab.alloc(bytes)
            if ptr == 0:
                return FlintHeapAlloc(0, 0, use_tag, FLINT_HEAP_TIER_NONE, OA_NO_SPACE, OA_UNUSED)
            var shdr = Pointer[UInt64, MutAnyOrigin](unsafe_from_address=ptr - _SLAB_SLOT_HDR_BYTES)
            var slot_payload = Int(shdr[unsafe_offset=1] & UInt64(0xFFFFFFFF))
            var tag_byte = (
                UInt64(use_tag + 1) & UInt64(0xFF)
                if (use_tag >= 0 and use_tag <= MEM_DOMAIN_GTT)
                else UInt64(0)
            )
            shdr[unsafe_offset=1] = (tag_byte << 32) | UInt64(slot_payload)
            if use_tag >= 0 and use_tag <= MEM_DOMAIN_GTT and memory_install():
                mem_add(use_tag, slot_payload, 1)
            if self._lock_addr != 0:
                if use_tag >= 0 and use_tag < MEM_TAGS:
                    var t1_off = _FH_T1_TAG_BASE + use_tag * _FH_T1_TAG_STRIDE
                    var new_t1 = Int(
                        _fh_atomic_word(self._lock_addr, t1_off + _FH_T1_LIVE_OFF)[unsafe_offset=0].fetch_add(
                            Int64(slot_payload)
                        )
                    ) + slot_payload
                    _raise_peak_at(self._lock_addr, t1_off + _FH_T1_PEAK_OFF, new_t1)
                    _ = _fh_atomic_word(self._lock_addr, t1_off + _FH_T1_ALLOCS_OFF)[unsafe_offset=0].fetch_add(Int64(1))
                    _ = _fh_atomic_word(self._lock_addr, t1_off + _FH_T1_COUNT_OFF)[unsafe_offset=0].fetch_add(Int64(1))
                _ = _fh_atomic_word(self._lock_addr, _FH_SLAB_ALLOCS_OFF)[unsafe_offset=0].fetch_add(Int64(1))
                self._atomic_add_live(slot_payload)
            return FlintHeapAlloc(ptr, slot_payload, use_tag, FLINT_HEAP_TIER_SLAB, OA_NO_SPACE, OA_UNUSED)

        # Tier 2: 256 KiB .. 16 MiB via mmap-backed OffsetAllocator with 16-byte inline header
        if bytes <= FLINT_HEAP_MEDIUM_MAX:
            self._lock()
            ref st = self._state_ptr()[unsafe_offset=0]
            if st.medium_base == 0:
                st.medium_base = _mmap_anon(st.medium_arena_bytes)
            if st.medium_base != 0:
                var total_bytes = ((bytes + _FLINT_HEAP_HDR_BYTES) + 63) & ~63
                var oa = st.medium_oa.allocate(UInt32(total_bytes))
                if oa.ok():
                    var raw_ptr = st.medium_base + Int(oa.offset)
                    var hdr = Pointer[UInt64, MutAnyOrigin](unsafe_from_address=raw_ptr)
                    hdr[unsafe_offset=0] = _flint_heap_pack_hdr0(FLINT_HEAP_TIER_OFFSET, use_tag)
                    hdr[unsafe_offset=1] = (UInt64(total_bytes) << 32) | UInt64(oa.metadata)
                    var user_ptr = raw_ptr + _FLINT_HEAP_HDR_BYTES
                    if use_tag >= 0 and use_tag <= MEM_DOMAIN_GTT and memory_install():
                        mem_add(use_tag, total_bytes, 1)
                    if use_tag >= 0 and use_tag < MEM_TAGS:
                        st.tier2_tag_live[use_tag] += total_bytes
                        if st.tier2_tag_live[use_tag] > st.tier2_tag_peak[use_tag]:
                            st.tier2_tag_peak[use_tag] = st.tier2_tag_live[use_tag]
                        st.tier2_tag_allocs[use_tag] += 1
                        st.tier2_tag_count[use_tag] += 1
                    self._unlock()
                    if self._lock_addr != 0:
                        _ = _fh_atomic_word(self._lock_addr, _FH_OFFSET_ALLOCS_OFF)[unsafe_offset=0].fetch_add(Int64(1))
                        self._atomic_add_live(total_bytes)
                    return FlintHeapAlloc(
                        user_ptr, total_bytes, use_tag, FLINT_HEAP_TIER_OFFSET, oa.offset, oa.metadata
                    )
            self._unlock()

        # Tier 3: > 16 MiB (or medium-arena overflow) via single-charged direct _mmap_anon + 16-byte header
        var page_sz = _round_up_page(bytes + _FLINT_HEAP_HDR_BYTES)
        var raw_ptr = _mmap_anon(page_sz)
        if raw_ptr == 0:
            return FlintHeapAlloc(0, 0, use_tag, FLINT_HEAP_TIER_NONE, OA_NO_SPACE, OA_UNUSED)
        var hdr = Pointer[UInt64, MutAnyOrigin](unsafe_from_address=raw_ptr)
        hdr[unsafe_offset=0] = _flint_heap_pack_hdr0(FLINT_HEAP_TIER_LARGE, use_tag)
        hdr[unsafe_offset=1] = UInt64(page_sz)
        var user_ptr = raw_ptr + _FLINT_HEAP_HDR_BYTES
        if use_tag >= 0 and use_tag <= MEM_DOMAIN_GTT and memory_install():
            mem_add(use_tag, page_sz, 1)
        self._lock()
        ref st = self._state_ptr()[unsafe_offset=0]
        st.large_blocks.append(_LargeHeapBlock(raw_ptr, page_sz, use_tag))
        self._unlock()
        if self._lock_addr != 0:
            _ = _fh_atomic_word(self._lock_addr, _FH_LARGE_ALLOCS_OFF)[unsafe_offset=0].fetch_add(Int64(1))
            self._atomic_add_live(page_sz)
        return FlintHeapAlloc(user_ptr, page_sz, use_tag, FLINT_HEAP_TIER_LARGE, OA_NO_SPACE, OA_UNUSED)

    def alloc(self, bytes: Int, tag: Int = -1) -> Int:
        """Allocates `bytes` under `tag` and returns its 16-byte aligned base address (or 0 on OOM)."""
        return self.alloc_tagged(bytes, tag).ptr

    def tcache_hits(self) -> Int:
        return self.slab.tcache_hits()

    def tcache_refills(self) -> Int:
        return self.slab.tcache_refills()

    def refill_tls_slab(self, bytes: Int, batch: Int = 0) -> Int:
        """Pre-populates the calling thread's lock-free TLS slab magazine for `bytes`'s size class
        in a single central lock acquisition (#020)."""
        if bytes <= 0 or bytes > FLINT_HEAP_SLAB_MAX or self._state_addr == 0:
            return 0
        return self.slab.refill_tls_class(bytes, batch)

    def alloc_batch(self, bytes: Int, count: Int, mut out: List[Int], tag: Int = -1) -> Int:
        """Batched TLS slab allocation for `count` objects of `bytes` under `tag` (#020).

        For Tier-1 slab allocations (`<= FLINT_HEAP_SLAB_MAX`), refills the calling thread's TLS
        tcache magazine in batches and amortizes tag/live atomic accounting to O(1) per batch.
        """
        if bytes <= 0 or count <= 0 or self._state_addr == 0:
            return 0
        var use_tag = tag if tag >= 0 else self.default_tag
        if bytes > FLINT_HEAP_SLAB_MAX:
            var got = 0
            for _ in range(count):
                var p = self.alloc(bytes, use_tag)
                if p == 0:
                    break
                out.append(p)
                got += 1
            return got

        var start_len = len(out)
        var got = self.slab.alloc_batch(bytes, count, out)
        if got <= 0:
            return 0
        var tag_byte = (
            UInt64(use_tag + 1) & UInt64(0xFF)
            if (use_tag >= 0 and use_tag <= MEM_DOMAIN_GTT)
            else UInt64(0)
        )
        var total_payload = 0
        for i in range(got):
            var ptr = out[start_len + i]
            var shdr = Pointer[UInt64, MutAnyOrigin](unsafe_from_address=ptr - _SLAB_SLOT_HDR_BYTES)
            var slot_payload = Int(shdr[unsafe_offset=1] & UInt64(0xFFFFFFFF))
            shdr[unsafe_offset=1] = (tag_byte << 32) | UInt64(slot_payload)
            total_payload += slot_payload
        if use_tag >= 0 and use_tag <= MEM_DOMAIN_GTT and memory_install():
            mem_add(use_tag, total_payload, got)
        if self._lock_addr != 0:
            if use_tag >= 0 and use_tag < MEM_TAGS:
                var t1_off = _FH_T1_TAG_BASE + use_tag * _FH_T1_TAG_STRIDE
                var new_t1 = Int(
                    _fh_atomic_word(self._lock_addr, t1_off + _FH_T1_LIVE_OFF)[unsafe_offset=0].fetch_add(
                        Int64(total_payload)
                    )
                ) + total_payload
                _raise_peak_at(self._lock_addr, t1_off + _FH_T1_PEAK_OFF, new_t1)
                _ = _fh_atomic_word(self._lock_addr, t1_off + _FH_T1_ALLOCS_OFF)[unsafe_offset=0].fetch_add(Int64(got))
                _ = _fh_atomic_word(self._lock_addr, t1_off + _FH_T1_COUNT_OFF)[unsafe_offset=0].fetch_add(Int64(got))
            _ = _fh_atomic_word(self._lock_addr, _FH_SLAB_ALLOCS_OFF)[unsafe_offset=0].fetch_add(Int64(got))
            self._atomic_add_live(total_payload)
        return got

    def free_batch(self, ptrs: List[Int]) -> Int:
        """Frees a batch of `FlintHeap` pointers, returning the number of successfully freed blocks."""
        var freed = 0
        for i in range(len(ptrs)):
            if self.free(ptrs[i]):
                freed += 1
        return freed

    def tier_of(self, ptr: Int) -> Int:
        """Identifies the tier of `ptr` directly from its 16-byte inline header (zero hash lookup)."""
        if ptr <= _FLINT_HEAP_HDR_BYTES:
            return FLINT_HEAP_TIER_NONE
        var hdr0 = Pointer[UInt64, ImmutAnyOrigin](unsafe_from_address=ptr - _FLINT_HEAP_HDR_BYTES)[unsafe_offset=0]
        if (hdr0 & _SLAB_MAGIC_MASK) == _SLAB_MAGIC_LIVE:
            return FLINT_HEAP_TIER_SLAB
        if (hdr0 & _FLINT_HEAP_HDR_MASK) == _FLINT_HEAP_HDR_MAGIC:
            var t = Int((hdr0 >> 24) & 0xFF)
            if t == FLINT_HEAP_TIER_OFFSET or t == FLINT_HEAP_TIER_LARGE:
                return t
        return FLINT_HEAP_TIER_NONE

    def free(self, ptr: Int) -> Bool:
        """Thread-safely frees an allocation using its 16-byte inline header (single-charged)."""
        if ptr <= _FLINT_HEAP_HDR_BYTES or self._state_addr == 0:
            return False
        var raw_ptr = ptr - _FLINT_HEAP_HDR_BYTES
        var hdr = Pointer[UInt64, MutAnyOrigin](unsafe_from_address=raw_ptr)
        var hdr0 = hdr[unsafe_offset=0]

        # Tier 1: SlabPageAllocator slot with lock-free atomic per-tag & live_bytes accounting (#020)
        if (hdr0 & _SLAB_MAGIC_MASK) == _SLAB_MAGIC_LIVE:
            var hdr1 = hdr[unsafe_offset=1]
            var slot_payload = Int(hdr1 & UInt64(0xFFFFFFFF))
            var tag_byte = Int((hdr1 >> 32) & UInt64(0xFF))
            var slot_tag = tag_byte - 1 if tag_byte > 0 else -1
            if not self.slab.free(ptr):
                return False
            if slot_tag >= 0 and slot_tag <= MEM_DOMAIN_GTT:
                mem_add(slot_tag, -slot_payload, -1)
            if self._lock_addr != 0:
                if slot_tag >= 0 and slot_tag < MEM_TAGS:
                    var t1_off = _FH_T1_TAG_BASE + slot_tag * _FH_T1_TAG_STRIDE
                    _ = _fh_atomic_word(self._lock_addr, t1_off + _FH_T1_LIVE_OFF)[unsafe_offset=0].fetch_sub(
                        Int64(slot_payload)
                    )
                    _ = _fh_atomic_word(self._lock_addr, t1_off + _FH_T1_COUNT_OFF)[unsafe_offset=0].fetch_sub(Int64(1))
                self._atomic_add_live(-slot_payload)
            return True

        # Tier 2 / Tier 3: 16-byte inline FlintHeap header
        if (hdr0 & _FLINT_HEAP_HDR_MASK) != _FLINT_HEAP_HDR_MAGIC:
            return False
        var tier = Int((hdr0 >> 24) & 0xFF)
        var tag = _flint_heap_unpack_tag(hdr0)

        if tier == FLINT_HEAP_TIER_OFFSET:
            self._lock()
            # Re-verify magic under lock to guard against concurrent double-free
            if (hdr[unsafe_offset=0] & _FLINT_HEAP_HDR_MASK) != _FLINT_HEAP_HDR_MAGIC:
                self._unlock()
                return False
            ref st = self._state_ptr()[unsafe_offset=0]
            var hdr1 = hdr[unsafe_offset=1]
            var total_bytes = Int(hdr1 >> 32)
            var oa_meta = UInt32(hdr1 & 0xFFFFFFFF)
            var oa_off = UInt32(raw_ptr - st.medium_base)
            hdr[unsafe_offset=0] = 0
            st.medium_oa.free(OffsetAllocation(oa_off, oa_meta))
            if tag >= 0 and tag <= MEM_DOMAIN_GTT:
                mem_add(tag, -total_bytes, -1)
            if tag >= 0 and tag < MEM_TAGS:
                st.tier2_tag_live[tag] = max(0, st.tier2_tag_live[tag] - total_bytes)
                st.tier2_tag_count[tag] = max(0, st.tier2_tag_count[tag] - 1)
            self._unlock()
            self._atomic_add_live(-total_bytes)
            return True

        if tier == FLINT_HEAP_TIER_LARGE:
            self._lock()
            if (hdr[unsafe_offset=0] & _FLINT_HEAP_HDR_MASK) != _FLINT_HEAP_HDR_MAGIC:
                self._unlock()
                return False
            ref st = self._state_ptr()[unsafe_offset=0]
            var page_sz = Int(hdr[unsafe_offset=1])
            hdr[unsafe_offset=0] = 0
            for i in range(len(st.large_blocks)):
                if st.large_blocks[i].raw_ptr == raw_ptr:
                    var last = len(st.large_blocks) - 1
                    if i != last:
                        st.large_blocks.swap_elements(i, last)
                    _ = st.large_blocks.pop()
                    break
            if tag >= 0 and tag <= MEM_DOMAIN_GTT:
                mem_add(tag, -page_sz, -1)
            self._unlock()
            self._atomic_add_live(-page_sz)
            _munmap_anon(raw_ptr, page_sz)
            return True

        return False

    def free_alloc(self, alloc: FlintHeapAlloc) -> Bool:
        return self.free(alloc.ptr)

    def alloc_aligned(self, bytes: Int, align: Int = 64, tag: Int = -1) -> Int:
        """Allocates `bytes` aligned to power-of-two `align` bytes (default 64) on `FlintHeap` (#020)."""
        if bytes <= 0:
            return 0
        var a = align if align >= 16 else 16
        # Ensure power of two
        if (a & (a - 1)) != 0:
            var p2 = 16
            while p2 < a and p2 < (1 << 20):
                p2 <<= 1
            a = p2
        var raw = self.alloc(bytes + a + 8, tag)
        if raw == 0:
            return 0
        var aligned = (raw + 8 + a - 1) & ~(a - 1)
        Pointer[Int, MutAnyOrigin](unsafe_from_address=aligned - 8)[unsafe_offset=0] = raw
        return aligned

    def free_aligned(self, ptr: Int) -> Bool:
        """Frees an allocation previously returned by `alloc_aligned` (#020)."""
        if ptr <= 8:
            return False
        var back = Pointer[Int, MutAnyOrigin](unsafe_from_address=ptr - 8)
        var raw = back[unsafe_offset=0]
        if raw == 0:
            return False
        back[unsafe_offset=0] = 0
        return self.free(raw)


comptime _FLINT_GLOBAL_HEAP_KEY: StaticString = "FLINT_GLOBAL_HEAP_PTR"


def _init_global_flint_heap() -> Int:
    var sz = _round_up_page(size_of[FlintHeap]())
    var mem = _mmap_anon(sz)
    if mem == 0:
        return 0
    var p = Pointer[FlintHeap, MutAnyOrigin](unsafe_from_address=mem)
    __get_address_as_uninit_lvalue(p._mlir_value) = FlintHeap(MEM_ASSETS)
    return mem


comptime _FLINT_GLOBAL_HEAP = _Global[_FLINT_GLOBAL_HEAP_KEY, _init_global_flint_heap]


def global_flint_heap_addr() -> Int:
    """Returns the raw address of the process-wide thread-safe `FlintHeap` singleton (`0` on failure) (#020)."""
    try:
        return _FLINT_GLOBAL_HEAP.get_or_create_ptr()[unsafe_offset=0]
    except:
        return 0


def global_flint_heap() -> Optional[Pointer[FlintHeap, MutAnyOrigin]]:
    """Returns the process-wide thread-safe `FlintHeap` singleton (`_Global`-backed, zero libc) (#020)."""
    var addr = global_flint_heap_addr()
    if addr == 0:
        return None
    return Pointer[FlintHeap, MutAnyOrigin](unsafe_from_address=addr)


def flint_heap_alloc(bytes: Int, tag: Int = MEM_ASSETS) -> Int:
    """Allocates `bytes` from the process-wide `FlintHeap` under `tag` (#020)."""
    var addr = global_flint_heap_addr()
    if addr == 0:
        return 0
    return Pointer[FlintHeap, MutAnyOrigin](unsafe_from_address=addr)[unsafe_offset=0].alloc(bytes, tag)


def flint_heap_free(ptr: Int) -> Bool:
    """Frees `ptr` back to the process-wide `FlintHeap` (#020)."""
    if ptr == 0:
        return False
    var addr = global_flint_heap_addr()
    if addr == 0:
        return False
    return Pointer[FlintHeap, MutAnyOrigin](unsafe_from_address=addr)[unsafe_offset=0].free(ptr)


def flint_heap_alloc_aligned(bytes: Int, align: Int = 64, tag: Int = MEM_ASSETS) -> Int:
    """Allocates `bytes` aligned to `align` from the process-wide `FlintHeap` under `tag` (#020)."""
    var addr = global_flint_heap_addr()
    if addr == 0:
        return 0
    return Pointer[FlintHeap, MutAnyOrigin](unsafe_from_address=addr)[unsafe_offset=0].alloc_aligned(bytes, align, tag)


def flint_heap_free_aligned(ptr: Int) -> Bool:
    """Frees an aligned allocation back to the process-wide `FlintHeap` (#020)."""
    if ptr == 0:
        return False
    var addr = global_flint_heap_addr()
    if addr == 0:
        return False
    return Pointer[FlintHeap, MutAnyOrigin](unsafe_from_address=addr)[unsafe_offset=0].free_aligned(ptr)
