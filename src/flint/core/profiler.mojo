"""A per-frame timeline: scoped CPU timers, GPU timestamps, a trace file.

Any thread can time a stretch of code through a `Profiler`, which is a small
copyable handle:

    with profiler.zone(ZONE_SYNC):
        renderer.sync(game, 2)

A handle with no block behind it (the default) reads no clock and records
nothing, so an unprofiled run pays one branch per zone. `FLINT_PROFILE=1` makes
`NativeRuntime` start a `ProfileTimeline`, which owns the block.

A zone is written once, when it ends, into one shared ring of fixed cells:
claim a cell with a compare-and-swap, fill it, then publish it by storing its
zone word. Nothing allocates, so a zone can sit on a path used a few thousand
times a frame, though not on one used per vertex. The ring is sized to hold a
whole frame; past that, events are counted as dropped and never overwrite.

`ProfileTimeline` runs on the main thread. `end_frame` takes every published
cell in order, stopping at the first one still being written, and adds each to
the per-zone history, the trace file, and the overlay's held frame. Times are
raw `rdtsc` ticks until then. The TSC on every CPU this runs on is invariant
and shared between cores, so ticks from different threads compare directly.

GPU spans arrive the same way, a few frames after the frame that submitted
them, with their times already mapped onto the CPU's clock by the backend. They
carry that frame's number, so a late span lands in the right place.

The file is the Trace Event format (Perfetto and chrome://tracing open it):
one `X` event per zone on a thread per lane, and `args.frame` on each frame and
each GPU pass. Lanes are named by `M` metadata events.
"""
from std.atomic import Atomic, Ordering, fence
from std.ffi import external_call
from std.math import abs, isfinite, isinf, isnan
from std.sys.info import CompilationTarget
from std.sys.intrinsics import llvm_intrinsic
from std.time import monotonic
from flint.core.memory import (
    FLINT_HEAP_MEDIUM_MAX,
    FlintHeap,
    MEM_FRAME,
    _mmap_anon,
    _munmap_anon,
    tls_bind_profiler_ring,
    tls_get_profiler_ring,
    tls_scratch_alloc,
    tls_scratch_restore,
    tls_scratch_save,
)
from flint.platform.os import (
    close_fd,
    open_path_fd,
    os_current_thread_id,
    os_join_thread,
    os_sleep_ms,
    os_spawn_thread,
    os_wait_on_address,
    os_wake_address_single,
    os_yield_thread,
    process_rss_bytes,
    read_bytes,
)


comptime _PROF_IS_WINDOWS: Bool = (not CompilationTarget.is_linux()) and (not CompilationTarget.is_macos())


@always_inline
def _prof_yield_thread():
    """Cross-OS thread yield routed through `flint.platform.os.os_yield_thread`."""
    os_yield_thread()


@always_inline
def _prof_current_tid() -> UInt64:
    """Cross-OS current thread ID routed through `flint.platform.os.os_current_thread_id`."""
    return os_current_thread_id()


@always_inline
def _prof_write_fd(fd: Int, addr: Int, count: Int) -> Int:
    """Cross-OS raw fd write (`_write` on Windows CRT vs `write` on POSIX)."""
    comptime if _PROF_IS_WINDOWS:
        return Int(external_call["_write", Int32](Int32(fd), addr, UInt32(count)))
    else:
        return Int(
            external_call["write", Int64](
                Int32(fd),
                Pointer[UInt8, origin=MutAnyOrigin](unsafe_from_address=addr),
                Int64(count),
            )
        )


def read_proc_statm_rss_mb() -> Float64:
    """Samples process resident set size (MiB) from `/proc/self/statm` on Linux,
    falling back to `flint.platform.os.process_rss_bytes()` on other platforms."""
    comptime if CompilationTarget.is_linux():
        var raw = read_bytes("/proc/self/statm")
        if len(raw) > 0:
            # Format: `<size_pages> <rss_pages> <shared> ...`
            var text = String(unsafe_from_utf8=raw)
            var parts = text.split(" ")
            if len(parts) >= 2:
                try:
                    var rss_pages = Int(String(parts[1]).strip())
                    if rss_pages > 0:
                        var page_sz = Int(external_call["sysconf", Int64](Int32(30)))  # _SC_PAGESIZE
                        if page_sz <= 0:
                            page_sz = 4096
                        return Float64(rss_pages * page_sz) / 1048576.0
                except:
                    pass
    var rss_bytes = process_rss_bytes()
    return Float64(rss_bytes) / 1048576.0

comptime ZONE_NONE: Int = -1
# Whole frame, on the main thread.
comptime ZONE_FRAME: Int = 0
comptime ZONE_PACE: Int = 1
comptime ZONE_INPUT: Int = 2
comptime ZONE_SIM: Int = 3
comptime ZONE_SYNC: Int = 4
comptime ZONE_UPLOAD: Int = 5
comptime ZONE_SCENE: Int = 6
comptime ZONE_POST: Int = 7
comptime ZONE_HUD: Int = 8
comptime ZONE_OVERLAY: Int = 9
comptime ZONE_PRESENT: Int = 10
comptime ZONE_GPU_SETUP: Int = 11
comptime ZONE_HUD_LAYER: Int = 12
comptime ZONE_GPU_BIN: Int = 13
comptime ZONE_GPU_SUBMIT: Int = 14
comptime ZONE_GPU_WAIT: Int = 15
comptime ZONE_READBACK: Int = 16
comptime ZONE_AUDIO_JOIN: Int = 17
comptime ZONE_PROFILER: Int = 18
# Inside a tick.
comptime ZONE_TICK: Int = 19
comptime ZONE_PLAYER: Int = 20
comptime ZONE_ENEMIES: Int = 21
comptime ZONE_BODIES: Int = 22
comptime ZONE_PROJECTILES: Int = 23
# Jobs, recorded per thread by the pool.
comptime ZONE_MESH: Int = 24
comptime ZONE_SKIN: Int = 25
comptime ZONE_TRIANGLES: Int = 26
comptime ZONE_AUDIO: Int = 27
# On the GPU's own lane. A frame is one span around its passes.
comptime ZONE_GPU_FRAME: Int = 28
comptime ZONE_GPU_RASTER: Int = 29
comptime ZONE_GPU_BLOOM: Int = 30
comptime ZONE_GPU_SMOOTH: Int = 31
comptime ZONE_GPU_BACKDROP: Int = 32
comptime ZONE_GPU_COMPOSE: Int = 33
# Back on the main thread, numbered last so no other zone moves.
comptime ZONE_DEBUG_DRAW: Int = 34
comptime ZONE_DETACH: Int = 35  # the detached-piece flood fill jobs (package 2.1)
comptime ZONE_BROADPHASE: Int = 36  # the body pair jobs (package 2.11)
comptime ZONE_SOLVER: Int = 37  # the solver tasks, one per worker (package 2.2)
comptime ZONE_GPU_PARTICLES: Int = 38  # the GPU particle passes, on the GPU's lane (package 2.7)
comptime ZONE_GROUND: Int = 39  # the granular settle jobs and the support pass (package 2.8)
comptime ZONE_FIELDS: Int = 40  # the field step, reactions and element states (package 2.9)
comptime ZONE_COUNT: Int = 41

comptime HEAD_WORD: Int = 0
comptime TAIL_WORD: Int = 8
comptime DROPPED_WORD: Int = 16
comptime GPU_FRAMES_WORD: Int = 24
comptime GPU_MISSING_WORD: Int = 25
comptime FRAME_WORD: Int = 32
comptime TICK_RATE_WORD: Int = 33
comptime ACTIVE_RINGS_WORD: Int = 40
comptime GPU_RING_LOCK_WORD: Int = 48
comptime OVERFLOW_RING_LOCK_WORD: Int = 56
comptime RINGS_BASE_WORD: Int = 64

comptime EVENT_WORDS: Int = 4
comptime EVENT_START: Int = 0
comptime EVENT_END: Int = 1
comptime EVENT_THREAD: Int = 2
comptime EVENT_ZONE: Int = 3  # published last, as zone + 1; zero means not ready

# Per-thread lock-free SPSC trace rings (zero cross-thread HEAD_WORD CAS contention!)
comptime MAX_RING_SLOTS: Int = 40
comptime MAIN_RING_SLOT: Int = 0
comptime GPU_RING_SLOT: Int = 1
comptime FIRST_WORKER_RING_SLOT: Int = 2
comptime OVERFLOW_RING_SLOT: Int = MAX_RING_SLOTS - 1
comptime PER_THREAD_RING_CAP: Int = 4096
comptime PER_THREAD_RING_MASK: Int = PER_THREAD_RING_CAP - 1
comptime RING_HDR_WORDS: Int = 16  # 2 cache lines: [head, tid, ...] + [tail, ...]
comptime RING_HEAD_OFF: Int = 0
comptime RING_TID_OFF: Int = 1
comptime RING_TAIL_OFF: Int = 8
comptime RING_STRIDE_WORDS: Int = RING_HDR_WORDS + PER_THREAD_RING_CAP * EVENT_WORDS

comptime EVENT_CAPACITY: Int = MAX_RING_SLOTS * PER_THREAD_RING_CAP
comptime EVENTS_WORD: Int = RINGS_BASE_WORD
comptime BLOCK_WORDS: Int = RINGS_BASE_WORD + MAX_RING_SLOTS * RING_STRIDE_WORDS
comptime BLOCK_BYTES: Int = BLOCK_WORDS * 8

# Asynchronous Chrome Trace JSON writer ring (8 x 256 KiB buffers + Linux futex wake)
comptime _PROF_SYS_FUTEX: Int = 202 if CompilationTarget.is_x86() else 98
comptime _PROF_FUTEX_WAIT_PRIVATE: Int = 128
comptime _PROF_FUTEX_WAKE_PRIVATE: Int = 129
comptime _ASYNC_RING_SLOTS: Int = 8
comptime _ASYNC_SLOT_CAP: Int = 262144  # 256 KiB per async flush chunk
comptime _ASYNC_META_WORDS: Int = 16
comptime _ASYNC_W_HEAD: Int = 0
comptime _ASYNC_W_TAIL: Int = 1
comptime _ASYNC_W_STOP: Int = 2
comptime _ASYNC_W_FD: Int = 3
comptime _ASYNC_W_FLUSHED_CHUNKS: Int = 4
comptime _ASYNC_W_WRITTEN_BYTES: Int = 5
comptime _ASYNC_W_FAILED: Int = 6
comptime _ASYNC_W_EPOCH: Int = 8
comptime _ASYNC_SLOT_LEN_WORDS: Int = _ASYNC_RING_SLOTS
comptime _ASYNC_DATA_OFF_BYTES: Int = (_ASYNC_META_WORDS + _ASYNC_SLOT_LEN_WORDS) * 8
comptime _ASYNC_STATE_BYTES: Int = _ASYNC_DATA_OFF_BYTES + _ASYNC_RING_SLOTS * _ASYNC_SLOT_CAP

# A pthread_t is a user-space address, so it never has this bit.
comptime GPU_THREAD_TAG: UInt64 = 1 << 62
comptime GPU_FRAME_MASK: UInt64 = (1 << 62) - 1
comptime COUNTER_THREAD_TAG: UInt64 = 1 << 61

comptime MAIN_LANE: Int = 0
comptime GPU_LANE: Int = 1
comptime FIRST_WORKER_LANE: Int = 2
comptime MAX_LANES: Int = 40

comptime HISTORY_FRAMES: Int = 4096
comptime RECENT_FRAMES: Int = 60
comptime HOLD_FRAMES: Int = 30  # the overlay holds the slowest frame of this many
comptime MAX_DISPLAY_EVENTS: Int = 4096
comptime MAX_DEPTH: Int = 8
comptime START_RING_FRAMES: Int = 64
comptime GPU_SPANS_PER_FRAME: Int = 8

comptime FILE_BUFFER_BYTES: Int = 1 << 20
comptime EVENT_TEXT_BYTES: Int = 256
comptime MAX_ZONE_NAME_BYTES: Int = 96
comptime MAX_FILE_BYTES: Int = 1 << 31
comptime CALIBRATION_MICROSECONDS: UInt32 = 20000
comptime BUDGET_MS: Float64 = 1000.0 / 60.0


def _sanitize_zone_name(name: String, max_bytes: Int = MAX_ZONE_NAME_BYTES) -> String:
    """Caps a zone name to at most `max_bytes` UTF-8 bytes and strips ASCII control chars."""
    var raw = name.as_bytes()
    var n = len(raw)
    var out = List[UInt8](capacity=min(n, max_bytes))
    var i = 0
    while i < n and len(out) < max_bytes:
        var b = raw[i]
        var seq_len: Int
        if (b & 0x80) == 0:
            seq_len = 1
        elif (b & 0xE0) == 0xC0 and i + 1 < n:
            seq_len = 2
        elif (b & 0xF0) == 0xE0 and i + 2 < n:
            seq_len = 3
        elif (b & 0xF8) == 0xF0 and i + 3 < n:
            seq_len = 4
        else:
            # Invalid/truncated UTF-8 byte: replace with '_'
            out.append(UInt8(95))
            i += 1
            continue
        if len(out) + seq_len > max_bytes:
            break
        if seq_len == 1:
            if b < 0x20 or b == 0x7F:
                out.append(UInt8(95))
            else:
                out.append(b)
        else:
            for k in range(seq_len):
                out.append(raw[i + k])
        i += seq_len
    return String(unsafe_from_utf8=out)


def _json_escape_bounded(name: String, max_out_bytes: Int = MAX_ZONE_NAME_BYTES) -> String:
    """Returns a valid JSON string literal payload (without surrounding quotes) of <= `max_out_bytes`."""
    var raw = name.as_bytes()
    var n = len(raw)
    var out = List[UInt8](capacity=min(n, max_out_bytes))
    var i = 0
    while i < n and len(out) < max_out_bytes:
        var b = raw[i]
        if b == 34:  # '"'
            if len(out) + 2 > max_out_bytes:
                break
            out.append(UInt8(92))
            out.append(UInt8(34))
            i += 1
        elif b == 92:  # '\\'
            if len(out) + 2 > max_out_bytes:
                break
            out.append(UInt8(92))
            out.append(UInt8(92))
            i += 1
        elif b == 10:  # '\n'
            if len(out) + 2 > max_out_bytes:
                break
            out.append(UInt8(92))
            out.append(UInt8(110))
            i += 1
        elif b == 13:  # '\r'
            if len(out) + 2 > max_out_bytes:
                break
            out.append(UInt8(92))
            out.append(UInt8(114))
            i += 1
        elif b == 9:  # '\t'
            if len(out) + 2 > max_out_bytes:
                break
            out.append(UInt8(92))
            out.append(UInt8(116))
            i += 1
        elif b < 0x20 or b == 0x7F:
            if len(out) + 1 > max_out_bytes:
                break
            out.append(UInt8(95))
            i += 1
        elif (b & 0x80) == 0:
            out.append(b)
            i += 1
        else:
            var seq_len: Int
            if (b & 0xE0) == 0xC0 and i + 1 < n:
                seq_len = 2
            elif (b & 0xF0) == 0xE0 and i + 2 < n:
                seq_len = 3
            elif (b & 0xF8) == 0xF0 and i + 3 < n:
                seq_len = 4
            else:
                out.append(UInt8(95))
                i += 1
                continue
            if len(out) + seq_len > max_out_bytes:
                break
            for k in range(seq_len):
                out.append(raw[i + k])
            i += seq_len
    return String(unsafe_from_utf8=out)


def zone_name(zone: Int) -> String:
    var names = [
        "frame", "pace", "input", "sim", "sync", "upload", "scene", "post", "hud", "overlay",
        "present", "gpu_setup", "hud_layer", "gpu_bin", "gpu_submit", "gpu_wait", "readback", "audio_join", "profiler",
        "tick", "player", "enemies", "bodies", "projectiles",
        "mesh", "skin", "triangles", "audio",
        "gpu_frame", "gpu_raster", "gpu_bloom", "gpu_smooth", "gpu_backdrop", "gpu_compose",
        "debug_draw", "detach", "broadphase", "solver", "gpu_particles", "ground", "fields",
    ]
    if zone < 0 or zone >= len(names):
        return "unknown"
    return String(names[zone])


def zone_color(zone: Int) -> Tuple[UInt8, UInt8, UInt8]:
    """Waiting is grey, so what is left on the timeline is work."""
    if zone == ZONE_PACE or zone == ZONE_GPU_WAIT or zone == ZONE_AUDIO_JOIN or zone == ZONE_SIM:
        return (UInt8(92), UInt8(98), UInt8(108))
    if zone == ZONE_DEBUG_DRAW:
        return (UInt8(120), UInt8(190), UInt8(246))
    if zone == ZONE_DETACH or zone == ZONE_BROADPHASE or zone == ZONE_SOLVER or zone == ZONE_GROUND or zone == ZONE_FIELDS:
        return (UInt8(150), UInt8(226), UInt8(150))
    if zone >= ZONE_GPU_FRAME:
        return (UInt8(238), UInt8(82), UInt8(112)) if zone % 2 == 0 else (UInt8(250), UInt8(150), UInt8(120))
    if zone == ZONE_AUDIO:
        return (UInt8(176), UInt8(120), UInt8(236))
    if zone >= ZONE_MESH:
        return (UInt8(246), UInt8(172), UInt8(62)) if zone % 2 == 0 else (UInt8(236), UInt8(208), UInt8(92))
    if zone >= ZONE_TICK:
        return (UInt8(92), UInt8(204), UInt8(120)) if zone % 2 == 0 else (UInt8(150), UInt8(226), UInt8(150))
    return (UInt8(80), UInt8(150), UInt8(236)) if zone % 2 == 0 else (UInt8(120), UInt8(190), UInt8(246))


@always_inline
def profile_ticks() -> UInt64:
    comptime if CompilationTarget.is_x86():
        return llvm_intrinsic["llvm.x86.rdtsc", UInt64]()
    else:
        return llvm_intrinsic["llvm.readcyclecounter", UInt64]()


struct ProfileScope(Movable):
    """Ends its zone when the `with` block is left, however it is left."""
    var address: Int
    var zone: Int
    var started: UInt64

    @always_inline
    def __init__(out self, address: Int, zone: Int):
        self.address = address
        self.zone = zone
        self.started = profile_ticks() if address != 0 else 0

    @always_inline
    def __enter__(self):
        pass

    @always_inline
    def __exit__(self):
        if self.address != 0:
            Profiler(self.address).record(self.zone, self.started, profile_ticks())


struct Profiler(Copyable, Movable):
    """Points at the shared block, or at nothing when profiling is off."""
    var address: Int

    @always_inline
    def __init__(out self, address: Int = 0):
        self.address = address

    @always_inline
    def enabled(self) -> Bool:
        return self.address != 0

    @always_inline
    def word(self, index: Int) -> Pointer[Atomic[Int64], origin=MutAnyOrigin]:
        return Pointer[Atomic[Int64], origin=MutAnyOrigin](unsafe_from_address=self.address + index * 8)

    @always_inline
    def ring_word(self, ring_slot: Int, field_off: Int) -> Pointer[Atomic[Int64], origin=MutAnyOrigin]:
        return Pointer[Atomic[Int64], origin=MutAnyOrigin](
            unsafe_from_address=self.address + (RINGS_BASE_WORD + ring_slot * RING_STRIDE_WORDS + field_off) * 8
        )

    @always_inline
    def ring_cell(self, ring_slot: Int, position: Int, field: Int) -> Pointer[UInt64, origin=MutAnyOrigin]:
        var base_word = (
            RINGS_BASE_WORD
            + ring_slot * RING_STRIDE_WORDS
            + RING_HDR_WORDS
            + (position & PER_THREAD_RING_MASK) * EVENT_WORDS
            + field
        )
        return Pointer[UInt64, origin=MutAnyOrigin](unsafe_from_address=self.address + base_word * 8)

    @always_inline
    def _resolve_ring_slot(self, thread: UInt64) -> Int:
        var cached = tls_get_profiler_ring(self.address)
        if cached >= 0 and cached < MAX_RING_SLOTS:
            return cached
        var active = self.word(ACTIVE_RINGS_WORD)
        var slot = Int(active[unsafe_offset=0].fetch_add(1))
        if slot >= OVERFLOW_RING_SLOT:
            # Overflow threads beyond dedicated SPSC worker slots share OVERFLOW_RING_SLOT under
            # OVERFLOW_RING_LOCK_WORD (MPSC-safe, never racing on SPSC head/tail or RING_TID_OFF).
            slot = OVERFLOW_RING_SLOT
            tls_bind_profiler_ring(self.address, slot)
            return slot
        self.ring_word(slot, RING_TID_OFF)[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int64(thread))
        tls_bind_profiler_ring(self.address, slot)
        return slot

    @always_inline
    def _publish_to_ring(self, ring_slot: Int, zone: Int, started: UInt64, ended: UInt64, thread: UInt64):
        """Wait-free single-producer ring append: zero CAS, zero cross-core contention."""
        var head_w = self.ring_word(ring_slot, RING_HEAD_OFF)
        var tail_w = self.ring_word(ring_slot, RING_TAIL_OFF)
        var pos = head_w[unsafe_offset=0].load[ordering=Ordering.RELAXED]()
        var tail = tail_w[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]()
        if Int(pos - tail) >= PER_THREAD_RING_CAP:
            _ = self.word(DROPPED_WORD)[unsafe_offset=0].fetch_add(1)
            return
        self.ring_cell(ring_slot, Int(pos), EVENT_START)[unsafe_offset=0] = started
        self.ring_cell(ring_slot, Int(pos), EVENT_END)[unsafe_offset=0] = ended
        self.ring_cell(ring_slot, Int(pos), EVENT_THREAD)[unsafe_offset=0] = thread
        Pointer[Atomic[Int64], origin=MutAnyOrigin](
            unsafe_from_address=Int(self.ring_cell(ring_slot, Int(pos), EVENT_ZONE))
        )[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int64(zone + 1))
        head_w[unsafe_offset=0].store[ordering=Ordering.RELEASE](pos + 1)

    @always_inline
    def _publish_locked_ring(
        self,
        lock_word_idx: Int,
        ring_slot: Int,
        zone: Int,
        started: UInt64,
        ended: UInt64,
        thread: UInt64,
    ):
        """MPSC-safe serialized append for shared GPU or overflow rings."""
        var lck = self.word(lock_word_idx)
        while True:
            var exp = Int64(0)
            if lck[unsafe_offset=0].compare_exchange[
                failure_ordering=Ordering.RELAXED, success_ordering=Ordering.ACQUIRE
            ](exp, Int64(1)):
                break
            _prof_yield_thread()
        self._publish_to_ring(ring_slot, zone, started, ended, thread)
        lck[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int64(0))

    @always_inline
    def _publish_cpu_ring(self, ring_slot: Int, zone: Int, started: UInt64, ended: UInt64, thread: UInt64):
        if ring_slot == OVERFLOW_RING_SLOT:
            self._publish_locked_ring(OVERFLOW_RING_LOCK_WORD, OVERFLOW_RING_SLOT, zone, started, ended, thread)
        else:
            self._publish_to_ring(ring_slot, zone, started, ended, thread)

    @always_inline
    def zone(self, zone: Int) -> ProfileScope:
        return ProfileScope(self.address, zone)

    @always_inline
    def now(self) -> UInt64:
        """A timestamp for `record`, or 0 when off, so that nothing reads the clock."""
        return profile_ticks() if self.address != 0 else 0

    @always_inline
    def record(self, zone: Int, started: UInt64, ended: UInt64):
        if self.address != 0:
            var tid = _prof_current_tid()
            var slot = self._resolve_ring_slot(tid)
            self._publish_cpu_ring(slot, zone, started, ended, tid)

    def publish(self, zone: Int, started: UInt64, ended: UInt64, thread: UInt64):
        """Publishes a span into the appropriate lock-free SPSC ring (or MPSC-locked GPU/overflow ring)."""
        if (thread & GPU_THREAD_TAG) != 0:
            self._publish_locked_ring(GPU_RING_LOCK_WORD, GPU_RING_SLOT, zone, started, ended, thread)
            return
        var slot = self._resolve_ring_slot(thread)
        self._publish_cpu_ring(slot, zone, started, ended, thread)

    def record_gpu(self, zone: Int, frame: Int, started: UInt64, ended: UInt64):
        """A GPU span for frame number `frame`, in CPU ticks."""
        if self.address != 0:
            self.publish(zone, started, ended, GPU_THREAD_TAG | UInt64(frame))

    def record_gpu_ns(
        self,
        zone: Int,
        frame: Int,
        start_ns: UInt64,
        end_ns: UInt64,
        cpu_ref_ticks: UInt64,
        cpu_ref_ns: UInt64,
    ):
        """Ingests raw Vulkan `VkQueryPool` nanosecond timestamps mapped onto the CPU tick clock."""
        if self.address == 0 or end_ns < start_ns:
            return
        var tps = self.ticks_per_second()
        if tps <= 0.0:
            return
        var ticks_per_ns = tps * 1.0e-9
        var d0 = Int64(start_ns) - Int64(cpu_ref_ns)
        var d1 = Int64(end_ns) - Int64(cpu_ref_ns)
        var t0 = UInt64(Int64(cpu_ref_ticks) + Int64(Float64(d0) * ticks_per_ns))
        var t1 = UInt64(Int64(cpu_ref_ticks) + Int64(Float64(d1) * ticks_per_ns))
        self.record_gpu(zone, frame, t0, t1)

    def record_counter(self, zone: Int, value: Int64):
        """Records a Chrome Trace `\"ph\":\"C\"` counter sample on this thread's lock-free ring."""
        if self.address != 0:
            var ts = profile_ticks()
            var tid = _prof_current_tid()
            var slot = self._resolve_ring_slot(tid)
            self._publish_cpu_ring(slot, zone, ts, UInt64(value), COUNTER_THREAD_TAG)

    def ticks_per_second(self) -> Float64:
        return Float64(Int(self.word(TICK_RATE_WORD)[unsafe_offset=0].load())) if self.address != 0 else 0

    def frame(self) -> Int:
        """The number of the frame in progress; a backend tags its GPU work with it."""
        return Int(self.word(FRAME_WORD)[unsafe_offset=0].load()) if self.address != 0 else 0

    def note_gpu_frame(self, complete: Bool):
        """Every frame the backend timed reports here once, so a test can count them."""
        if self.address != 0:
            _ = self.word(GPU_FRAMES_WORD if complete else GPU_MISSING_WORD)[unsafe_offset=0].fetch_add(1)

    def dropped(self) -> Int:
        return Int(self.word(DROPPED_WORD)[unsafe_offset=0].load()) if self.address != 0 else 0

    def gpu_frames(self) -> Int:
        return Int(self.word(GPU_FRAMES_WORD)[unsafe_offset=0].load()) if self.address != 0 else 0

    def gpu_missing(self) -> Int:
        return Int(self.word(GPU_MISSING_WORD)[unsafe_offset=0].load()) if self.address != 0 else 0


@fieldwise_init
struct ProfileEvent(Copyable, Movable):
    """One zone of the frame being taken apart."""
    var zone: Int
    var lane: Int
    var started: UInt64
    var ended: UInt64


@fieldwise_init
struct DisplayEvent(Copyable, Movable):
    """One zone of the frame on screen: milliseconds from that frame's start."""
    var zone: Int
    var lane: Int
    var depth: Int
    var start_ms: Float32
    var end_ms: Float32


@fieldwise_init
struct ZoneRow(Copyable, Movable):
    """A zone's cost per frame over the last second, for the overlay's table."""
    var zone: Int
    var average_ms: Float32
    var worst_ms: Float32


def report_ms(value: Float32) -> String:
    """Milliseconds to the microsecond: enough, and always plain digits."""
    if isnan(value):
        return "nan"
    if isinf(value):
        return "-inf" if value < Float32(0.0) else "inf"
    var neg = value < Float32(0.0)
    var a = abs(Float64(value))
    if a >= 1.0e15:
        return ("-" if neg else "") + String(Float32(a))
    var scaled = Int(a * 1000.0 + 0.5)
    if scaled == 0:
        return "0.000"
    var fraction = String(scaled % 1000)
    return ("-" if neg else "") + String(scaled // 1000) + "." + "0" * (3 - fraction.byte_length()) + fraction


def percentile_of(mut values: List[Float32], fraction: Float64) -> Float32:
    """`values` must be sorted."""
    if len(values) == 0:
        return 0
    if not isfinite(fraction):
        return values[0]
    var f = max(0.0, min(1.0, fraction))
    var idx = max(0, min(len(values) - 1, Int(f * Float64(len(values) - 1))))
    return values[idx]


def _async_trace_writer_thread(state_addr: Int) abi("C") -> Int:
    """Background Chrome Trace JSON writer thread: drains lock-free chunks & sleeps on Linux futex."""
    var words = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=state_addr)
    var slot_lens = Pointer[Int64, MutAnyOrigin](unsafe_from_address=state_addr + _ASYNC_META_WORDS * 8)
    var data_base = state_addr + _ASYNC_DATA_OFF_BYTES
    while True:
        var tail = words[unsafe_offset=_ASYNC_W_TAIL].load[ordering=Ordering.RELAXED]()
        var head = words[unsafe_offset=_ASYNC_W_HEAD].load[ordering=Ordering.ACQUIRE]()
        if tail < head:
            var slot = Int(tail) & (_ASYNC_RING_SLOTS - 1)
            var nbytes = Int(slot_lens[unsafe_offset=slot])
            var fd = Int(words[unsafe_offset=_ASYNC_W_FD].load[ordering=Ordering.ACQUIRE]())
            var src = data_base + slot * _ASYNC_SLOT_CAP
            var off = 0
            while off < nbytes and fd >= 0:
                var rc = _prof_write_fd(fd, src + off, nbytes - off)
                if rc <= 0:
                    words[unsafe_offset=_ASYNC_W_FAILED].store[ordering=Ordering.RELEASE](1)
                    break
                off += rc
            _ = words[unsafe_offset=_ASYNC_W_WRITTEN_BYTES].fetch_add(Int64(off))
            _ = words[unsafe_offset=_ASYNC_W_FLUSHED_CHUNKS].fetch_add(1)
            words[unsafe_offset=_ASYNC_W_TAIL].store[ordering=Ordering.RELEASE](tail + 1)
            continue
        if words[unsafe_offset=_ASYNC_W_STOP].load[ordering=Ordering.ACQUIRE]() != 0:
            if (
                words[unsafe_offset=_ASYNC_W_TAIL].load[ordering=Ordering.RELAXED]()
                >= words[unsafe_offset=_ASYNC_W_HEAD].load[ordering=Ordering.ACQUIRE]()
            ):
                return 0
            continue
        var epoch = Int(words[unsafe_offset=_ASYNC_W_EPOCH].load[ordering=Ordering.ACQUIRE]())
        if (
            words[unsafe_offset=_ASYNC_W_TAIL].load[ordering=Ordering.RELAXED]()
            == words[unsafe_offset=_ASYNC_W_HEAD].load[ordering=Ordering.ACQUIRE]()
            and words[unsafe_offset=_ASYNC_W_STOP].load[ordering=Ordering.ACQUIRE]() == 0
        ):
            _ = os_wait_on_address(state_addr + _ASYNC_W_EPOCH * 8, UInt32(epoch & 0xFFFFFFFF))


struct ProfileTimeline(Movable):
    """The main thread's side: drains per-thread lock-free SPSC rings into history, async trace JSON & held frame."""
    var handle: Profiler
    var raw_block: Int
    var active: Bool
    var overlay_visible: Bool
    var frame: Int
    var frame_started: UInt64
    var origin: UInt64
    var nanoseconds_per_tick: Float64
    var events_total: Int
    # Lanes: a thread's lane is its index here; the first two are fixed.
    var lane_threads: List[UInt64]
    var lane_cursor: Int
    # Per-zone milliseconds per frame, a ring of HISTORY_FRAMES for each zone.
    var zone_ticks: List[UInt64]
    var history: List[Float32]
    var frame_events: List[ProfileEvent]
    # The held frame on screen, and the slowest of the frames since it was chosen.
    var display: List[DisplayEvent]
    var candidate: List[DisplayEvent]
    var candidate_ms: Float32
    var candidate_frame: Int
    var display_ms: Float32
    var display_frame: Int
    var display_rows: List[ZoneRow]
    var recent_frames_ms: List[Float32]
    var display_history: List[Float32]  # newest first, as of the last change on screen
    var display_events_in_frame: Int
    var frame_starts: List[UInt64]
    var gpu_spans: List[DisplayEvent]
    var gpu_span_frames: List[Int]
    var gpu_span_counts: List[Int]
    # The file & asynchronous Chrome Trace JSON background writer.
    var path: String
    var fd: Int
    var buffer: Int
    var buffer_used: Int
    var file_bytes: Int
    var file_full: Bool
    var first_event: Bool
    var zone_text: List[String]
    var custom_zone_names: List[String]
    var async_flush: Bool
    var _async_state: Int
    var _async_thread: UInt64
    var _async_flushes_done: Int
    var gpu_spans_ingested: Int
    var counters_ingested: Int
    var _heap: FlintHeap

    def __init__(out self):
        self.handle = Profiler()
        self.raw_block = 0
        self.active = False
        self.overlay_visible = False
        self.frame = 0
        self.frame_started = 0
        self.origin = 0
        self.nanoseconds_per_tick = 0
        self.events_total = 0
        self.lane_threads = List[UInt64]()
        self.lane_cursor = 0
        self.zone_ticks = List[UInt64]()
        self.history = List[Float32]()
        self.frame_events = List[ProfileEvent]()
        self.display = List[DisplayEvent]()
        self.candidate = List[DisplayEvent]()
        self.candidate_ms = 0
        self.candidate_frame = -1
        self.display_ms = 0
        self.display_frame = -1
        self.display_rows = List[ZoneRow]()
        self.recent_frames_ms = List[Float32]()
        self.display_history = List[Float32]()
        self.display_events_in_frame = 0
        self.frame_starts = List[UInt64]()
        self.gpu_spans = List[DisplayEvent]()
        self.gpu_span_frames = List[Int]()
        self.gpu_span_counts = List[Int]()
        self.path = String()
        self.fd = -1
        self.buffer = 0
        self.buffer_used = 0
        self.file_bytes = 0
        self.file_full = False
        self.first_event = True
        self.zone_text = List[String]()
        self.custom_zone_names = List[String]()
        self.async_flush = True
        self._async_state = 0
        self._async_thread = 0
        self._async_flushes_done = 0
        self.gpu_spans_ingested = 0
        self.counters_ingested = 0
        self._heap = FlintHeap(default_tag=MEM_FRAME, medium_arena_bytes=FLINT_HEAP_MEDIUM_MAX)

    def _stop_async_writer(mut self):
        if self._async_state != 0:
            var words = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=self._async_state)
            words[unsafe_offset=_ASYNC_W_STOP].store[ordering=Ordering.RELEASE](1)
            _ = words[unsafe_offset=_ASYNC_W_EPOCH].fetch_add(1)
            _ = os_wake_address_single(self._async_state + _ASYNC_W_EPOCH * 8)
            if self._async_thread != 0:
                _ = os_join_thread(self._async_thread)
                self._async_thread = 0
            self._async_flushes_done = Int(
                words[unsafe_offset=_ASYNC_W_FLUSHED_CHUNKS].load[ordering=Ordering.ACQUIRE]()
            )
            _munmap_anon(self._async_state, _ASYNC_STATE_BYTES)
            self._async_state = 0

    def __deinit__(deinit self):
        self._stop_async_writer()
        if self.fd >= 0:
            close_fd(self.fd)
        if self.buffer != 0:
            _ = self._heap.free(self.buffer)
        if self.raw_block != 0:
            _munmap_anon(self.raw_block, BLOCK_BYTES)

    def async_flushes_completed(self) -> Int:
        if self._async_state != 0:
            var words = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=self._async_state)
            return Int(words[unsafe_offset=_ASYNC_W_FLUSHED_CHUNKS].load[ordering=Ordering.ACQUIRE]())
        return self._async_flushes_done

    def zone_count(self) -> Int:
        return ZONE_COUNT + len(self.custom_zone_names)

    def zone_label(self, zone: Int) -> String:
        if zone < 0:
            return "?"
        if zone < ZONE_COUNT:
            return zone_name(zone)
        var cidx = zone - ZONE_COUNT
        if cidx < len(self.custom_zone_names):
            return self.custom_zone_names[cidx]
        return "?"

    def register_zone(mut self, name: String) -> Int:
        """Dynamically registers a custom profiler zone name and returns its dense zone ID.
        Idempotent: returns the existing ID if `name` matches a built-in or previously registered zone."""
        var clean_name = _sanitize_zone_name(name, MAX_ZONE_NAME_BYTES)
        for z in range(ZONE_COUNT):
            if zone_name(z) == clean_name:
                return z
        for i in range(len(self.custom_zone_names)):
            if self.custom_zone_names[i] == clean_name:
                return ZONE_COUNT + i
        var zid = ZONE_COUNT + len(self.custom_zone_names)
        self.custom_zone_names.append(clean_name)
        if self.active:
            self.zone_ticks.append(UInt64(0))
            for _ in range(HISTORY_FRAMES):
                self.history.append(Float32(0))
            if len(self.zone_text) > 0:
                self.zone_text.append("\"name\":\"" + _json_escape_bounded(clean_name, MAX_ZONE_NAME_BYTES) + "\"")
        return zid

    def start(mut self, path: String, overlay: Bool = True, async_flush: Bool = True) -> Bool:
        """Allocate per-thread SPSC ring block, measure the clock, open the file.

        An empty path, or one that cannot be opened, still profiles: the
        overlay and the summary work with no file.
        """
        if self.active:
            return True
        self.async_flush = async_flush
        if self.raw_block == 0:
            var memory = _mmap_anon(BLOCK_BYTES)
            if memory == 0:
                return False
            self.raw_block = memory
            self.handle = Profiler(memory)
        var main_tid = _prof_current_tid()
        self.handle.word(ACTIVE_RINGS_WORD)[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int64(FIRST_WORKER_RING_SLOT))
        self.handle.ring_word(MAIN_RING_SLOT, RING_TID_OFF)[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int64(main_tid))
        self.handle.ring_word(GPU_RING_SLOT, RING_TID_OFF)[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int64(GPU_THREAD_TAG))
        tls_bind_profiler_ring(self.handle.address, MAIN_RING_SLOT)
        self.overlay_visible = overlay
        self.lane_threads = List[UInt64](capacity=MAX_LANES)
        self.lane_threads.append(main_tid)
        self.lane_threads.append(GPU_THREAD_TAG)
        self.lane_cursor = MAIN_LANE
        var zcount = self.zone_count()
        self.zone_ticks = List[UInt64](length=zcount, fill=0)
        self.history = List[Float32](length=zcount * HISTORY_FRAMES, fill=0)
        self.frame_events = List[ProfileEvent](capacity=EVENT_CAPACITY)
        self.display = List[DisplayEvent](capacity=MAX_DISPLAY_EVENTS)
        self.candidate = List[DisplayEvent](capacity=MAX_DISPLAY_EVENTS)
        self.display_rows = List[ZoneRow](capacity=zcount)
        self.recent_frames_ms = List[Float32](length=RECENT_FRAMES * 2, fill=0)
        self.display_history = List[Float32](length=RECENT_FRAMES * 2, fill=0)
        self.frame_starts = List[UInt64](length=START_RING_FRAMES, fill=0)
        self.gpu_spans = List[DisplayEvent](length=START_RING_FRAMES * GPU_SPANS_PER_FRAME, fill=DisplayEvent(0, 0, 0, 0, 0))
        self.gpu_span_frames = List[Int](length=START_RING_FRAMES, fill=-1)
        self.gpu_span_counts = List[Int](length=START_RING_FRAMES, fill=0)
        self.measure_clock()
        self.origin = profile_ticks()
        self.active = True
        self.open_file(path)
        return True

    def measure_clock(mut self):
        var wall = monotonic()
        var ticks = profile_ticks()
        # Non-blocking calibration over ~50 us window without synchronous usleep(20000)
        while monotonic() - wall < 50000:
            pass
        var spent_wall = monotonic() - wall
        var spent_ticks = profile_ticks() - ticks
        if spent_ticks > 100 and spent_wall > 0:
            self.nanoseconds_per_tick = Float64(spent_wall) / Float64(spent_ticks)
        else:
            self.nanoseconds_per_tick = 0.5
        self.handle.word(TICK_RATE_WORD)[unsafe_offset=0].store(Int64(Int(self.ticks_per_second())))

    def ticks_per_second(self) -> Float64:
        return 1000000000.0 / self.nanoseconds_per_tick

    def to_ms(self, ticks: UInt64) -> Float32:
        return Float32(Float64(ticks) * self.nanoseconds_per_tick * 0.000001)

    # ---- frames ----

    def begin_frame(mut self):
        if not self.active:
            return
        self.frame_started = profile_ticks()
        self.frame_starts[self.frame % START_RING_FRAMES] = self.frame_started
        self.handle.word(FRAME_WORD)[unsafe_offset=0].store(Int64(self.frame))

    def end_frame(mut self):
        """Close the frame. Every job of the frame must be finished."""
        if not self.active:
            return
        var ended = profile_ticks()
        # Empty the ring first: a frame that overflowed it still gets its frame event.
        self.take_events(self.frame)
        self.handle.record(ZONE_FRAME, self.frame_started, ended)
        self.take_events(self.frame)
        var frame_ticks = (ended - self.frame_started) if Int64(ended - self.frame_started) >= 0 else UInt64(0)
        var total_ms = self.to_ms(frame_ticks)
        var zcount = min(self.zone_count(), len(self.zone_ticks))
        for zone in range(zcount):
            self.history[zone * HISTORY_FRAMES + self.frame % HISTORY_FRAMES] = self.to_ms(self.zone_ticks[zone])
            self.zone_ticks[zone] = 0
        self.recent_frames_ms[self.frame % len(self.recent_frames_ms)] = total_ms
        if self.overlay_visible and (self.candidate_frame < 0 or total_ms > self.candidate_ms):
            self.hold_frame(self.frame, total_ms)
        if self.overlay_visible and self.frame % HOLD_FRAMES == HOLD_FRAMES - 1:
            self.show_held_frame()
        self.frame_events.clear()
        self.frame += 1
        self.handle.record(ZONE_PROFILER, ended, profile_ticks())

    def take_events(mut self, frame: Int):
        """Drains all active per-thread lock-free SPSC trace rings without global CAS contention."""
        var profiler = self.handle.copy()
        var active_rings = min(
            MAX_RING_SLOTS,
            Int(profiler.word(ACTIVE_RINGS_WORD)[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]()),
        )
        for ring_slot in range(active_rings):
            var tail_w = profiler.ring_word(ring_slot, RING_TAIL_OFF)
            var head_w = profiler.ring_word(ring_slot, RING_HEAD_OFF)
            var tail = Int(tail_w[unsafe_offset=0].load[ordering=Ordering.RELAXED]())
            var head = Int(head_w[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]())
            while tail < head:
                var published = Pointer[Atomic[Int64], origin=MutAnyOrigin](
                    unsafe_from_address=Int(profiler.ring_cell(ring_slot, tail, EVENT_ZONE))
                )
                var zone = Int(published[unsafe_offset=0].load[ordering=Ordering.ACQUIRE]()) - 1
                if zone < 0:
                    break
                var started = profiler.ring_cell(ring_slot, tail, EVENT_START)[unsafe_offset=0]
                var ended = profiler.ring_cell(ring_slot, tail, EVENT_END)[unsafe_offset=0]
                var thread = profiler.ring_cell(ring_slot, tail, EVENT_THREAD)[unsafe_offset=0]
                published[unsafe_offset=0].store[ordering=Ordering.RELAXED](0)
                tail += 1
                self.take_event(zone, started, ended, thread, frame)
            tail_w[unsafe_offset=0].store[ordering=Ordering.RELEASE](Int64(tail))

    def take_event(mut self, zone: Int, started: UInt64, ended: UInt64, thread: UInt64, frame: Int):
        self.events_total += 1
        if (thread & COUNTER_THREAD_TAG) != 0:
            self.counters_ingested += 1
            if self.fd >= 0:
                self.write_counter(zone, started, Int64(ended))
            return
        var event_frame = frame
        var lane = GPU_LANE
        if (thread & GPU_THREAD_TAG) != 0:
            event_frame = Int(thread & GPU_FRAME_MASK)
            self.gpu_spans_ingested += 1
            self.keep_gpu_span(zone, event_frame, started, ended)
        else:
            lane = self.lane_of(thread)
            self.frame_events.append(ProfileEvent(zone, lane, started, ended))
        if zone >= 0 and zone < len(self.zone_ticks) and Int64(ended - started) >= 0:
            self.zone_ticks[zone] += ended - started
        if self.fd >= 0:
            self.write_event(zone, lane, started, ended, event_frame)

    def lane_of(mut self, thread: UInt64) -> Int:
        if self.lane_threads[self.lane_cursor] == thread:
            return self.lane_cursor
        for lane in range(len(self.lane_threads)):
            if self.lane_threads[lane] == thread:
                self.lane_cursor = lane
                return lane
        if len(self.lane_threads) >= MAX_LANES:
            return len(self.lane_threads) - 1  # more threads than any pool here has
        self.lane_threads.append(thread)
        self.lane_cursor = len(self.lane_threads) - 1
        self.write_lane_name(self.lane_cursor)
        return self.lane_cursor

    def keep_gpu_span(mut self, zone: Int, frame: Int, started: UInt64, ended: UInt64):
        """Spans outlive their frame by a few frames, so the held frame can find its own."""
        var row = frame % START_RING_FRAMES
        if self.gpu_span_frames[row] != frame:
            self.gpu_span_frames[row] = frame
            self.gpu_span_counts[row] = 0
        var count = self.gpu_span_counts[row]
        var opened = self.frame_starts[row]
        if count >= GPU_SPANS_PER_FRAME or Int64(started - opened) < 0 or Int64(ended - started) < 0:
            return
        self.gpu_spans[row * GPU_SPANS_PER_FRAME + count] = DisplayEvent(zone, GPU_LANE, 1 if zone != ZONE_GPU_FRAME else 0, self.to_ms(started - opened), self.to_ms(ended - opened))
        self.gpu_span_counts[row] = count + 1

    def hold_frame(mut self, frame: Int, total_ms: Float32):
        """Copy this frame for the overlay. Events are in the order they ended, so
        walking them backwards meets each zone before the ones nested in it."""
        self.candidate_frame = frame
        self.candidate_ms = total_ms
        self.candidate.clear()
        self.display_events_in_frame = len(self.frame_events)
        var mark = tls_scratch_save()
        var stacks_addr = tls_scratch_alloc(MAX_LANES * MAX_DEPTH * 8, 16)
        var depths_addr = tls_scratch_alloc(MAX_LANES * 8, 16)
        if stacks_addr == 0 or depths_addr == 0:
            tls_scratch_restore(mark)
            return
        var stacks = Pointer[UInt64, MutAnyOrigin](unsafe_from_address=stacks_addr)
        var depths = Pointer[Int64, MutAnyOrigin](unsafe_from_address=depths_addr)
        for i in range(MAX_LANES * MAX_DEPTH):
            stacks[unsafe_offset=i] = 0
        for i in range(MAX_LANES):
            depths[unsafe_offset=i] = 0
        var index = len(self.frame_events)
        while index > 0 and len(self.candidate) < MAX_DISPLAY_EVENTS:
            index -= 1
            ref event = self.frame_events[index]
            if Int64(event.ended - self.frame_started) < 0 or event.zone == ZONE_FRAME:
                continue
            var depth = Int(depths[unsafe_offset=event.lane])
            # Going backwards in time, a zone that starts after this one ends is
            # a sibling or a sibling's child, not a parent.
            while depth > 0 and Int64(stacks[unsafe_offset=event.lane * MAX_DEPTH + depth - 1] - event.ended) >= 0:
                depth -= 1
            var clamped_start = event.started if Int64(event.started - self.frame_started) >= 0 else self.frame_started
            var start_ms = self.to_ms(clamped_start - self.frame_started)
            self.candidate.append(DisplayEvent(event.zone, event.lane, depth, start_ms, self.to_ms(event.ended - self.frame_started)))
            if depth < MAX_DEPTH:
                stacks[unsafe_offset=event.lane * MAX_DEPTH + depth] = event.started
                depth += 1
            depths[unsafe_offset=event.lane] = Int64(depth)
        tls_scratch_restore(mark)

    def show_held_frame(mut self):
        swap(self.display, self.candidate)
        self.display_ms = self.candidate_ms
        self.display_frame = self.candidate_frame
        self.candidate.clear()
        self.candidate_frame = -1
        self.candidate_ms = 0
        self.display_rows.clear()
        for back in range(min(self.frame + 1, len(self.display_history))):
            self.display_history[back] = self.recent_frames_ms[(self.frame - back) % len(self.recent_frames_ms)]
        var frames = min(self.frame + 1, RECENT_FRAMES)
        var zcount = self.zone_count()
        for zone in range(1, zcount):
            var total = Float32(0)
            var worst = Float32(0)
            for back in range(frames):
                var value = self.history[zone * HISTORY_FRAMES + (self.frame - back) % HISTORY_FRAMES]
                total += value
                worst = max(worst, value)
            # Waiting for the display is not a cost, and it would top the table.
            if worst > 0 and zone != ZONE_PACE:
                self.display_rows.append(ZoneRow(zone, total / Float32(frames), worst))

    def held_gpu_span_count(self) -> Int:
        if self.display_frame < 0:
            return 0
        var row = self.display_frame % START_RING_FRAMES
        return self.gpu_span_counts[row] if self.gpu_span_frames[row] == self.display_frame else 0

    def held_end_ms(self) -> Float32:
        """How far the frame on screen reaches, its GPU work included."""
        var reach = self.display_ms
        for index in range(self.held_gpu_span_count()):
            reach = max(reach, self.held_gpu_span(index).end_ms)
        return reach

    def held_gpu_span(self, index: Int) -> DisplayEvent:
        return self.gpu_spans[self.display_frame % START_RING_FRAMES * GPU_SPANS_PER_FRAME + index].copy()

    def lane_count(self) -> Int:
        return len(self.lane_threads)

    def finish(mut self):
        """Take what is left, flush & join async trace writer, end the file."""
        if not self.active:
            return
        self.take_events(self.frame)
        self.frame_events.clear()
        self.active = False
        if self.fd >= 0:
            self.append_text("\n]\n")
            self.flush_file()
            self._stop_async_writer()
            close_fd(self.fd)
            self.fd = -1
        else:
            self._stop_async_writer()
        if self.buffer != 0:
            _ = self._heap.free(self.buffer)
            self.buffer = 0

    def report(mut self):
        """Print key=value lines: per-frame cost of every zone that ran plus `memory_rss_mb=`."""
        print("profile_frames=" + String(self.frame))
        print("profile_events=" + String(self.events_total))
        print("profile_dropped=" + String(self.handle.dropped()))
        print("profile_gpu_frames=" + String(self.handle.gpu_frames()))
        print("profile_gpu_missing=" + String(self.handle.gpu_missing()))
        print("profile_threads=" + String(len(self.lane_threads)))
        print("profile_ticks_per_second=" + String(Int(self.ticks_per_second())))
        print("memory_rss_mb=" + report_ms(Float32(read_proc_statm_rss_mb())))
        if self.path.byte_length() > 0:
            print("profile_file=" + self.path + " bytes=" + String(self.file_bytes) + (" FULL" if self.file_full else ""))
        var frames = min(self.frame, HISTORY_FRAMES)
        var zcount = self.zone_count()
        for zone in range(zcount):
            var values = List[Float32](capacity=frames)
            var worst = Float32(0)
            for index in range(frames):
                var value = self.history[zone * HISTORY_FRAMES + index]
                values.append(value)
                worst = max(worst, value)
            if worst <= 0:
                continue
            sort(values)
            print(
                "profile_zone_" + self.zone_label(zone)
                + " p50=" + report_ms(percentile_of(values, 0.50))
                + " p95=" + report_ms(percentile_of(values, 0.95))
                + " p99=" + report_ms(percentile_of(values, 0.99))
                + " max=" + report_ms(worst)
            )

    def format_flight_recorder(self, max_frames: Int = 30) -> String:
        """Formats the last `max_frames` (default 30) profiled frames and RSS memory for crash reports."""
        var n_frames = min(max(0, max_frames), min(self.frame, HISTORY_FRAMES))
        var out = String("flight_recorder_frames=") + String(n_frames)
        out += " total_frames=" + String(self.frame)
        out += " memory_rss_mb=" + report_ms(Float32(read_proc_statm_rss_mb())) + "\n"
        var zcount = self.zone_count()
        for k in range(n_frames):
            var fnum = self.frame - n_frames + k
            var slot = fnum % HISTORY_FRAMES
            var frame_ms = self.history[ZONE_FRAME * HISTORY_FRAMES + slot] if len(self.history) > ZONE_FRAME * HISTORY_FRAMES + slot else Float32(0.0)
            out += "  frame=" + String(fnum) + " total_ms=" + report_ms(frame_ms)
            for z in range(1, zcount):
                var idx = z * HISTORY_FRAMES + slot
                if idx < len(self.history):
                    var zm = self.history[idx]
                    if zm > Float32(0.0):
                        out += " " + self.zone_label(z) + "=" + report_ms(zm)
            out += "\n"
        return out^

    def export_remote_telemetry_json(self, max_frames: Int = 30) -> String:
        """Exports a remote JSON telemetry snapshot (frames, per-zone ms, RSS MB)
        for TCP/WebSocket profiler streamers."""
        var n_frames = min(max(0, max_frames), min(self.frame, HISTORY_FRAMES))
        var zcount = self.zone_count()
        var out = String('{"schema":"flint.profiler.telemetry.v1"')
        out += ',"total_frames":' + String(self.frame)
        out += ',"memory_rss_mb":' + report_ms(Float32(read_proc_statm_rss_mb()))
        out += ',"zones":['
        for z in range(zcount):
            if z > 0:
                out += ","
            out += '"' + _json_escape_bounded(self.zone_label(z), MAX_ZONE_NAME_BYTES) + '"'
        out += '],"frames":['
        for k in range(n_frames):
            if k > 0:
                out += ","
            var fnum = self.frame - n_frames + k
            var slot = fnum % HISTORY_FRAMES
            var frame_ms = (
                self.history[ZONE_FRAME * HISTORY_FRAMES + slot]
                if len(self.history) > ZONE_FRAME * HISTORY_FRAMES + slot
                else Float32(0.0)
            )
            out += '{"frame":' + String(fnum) + ',"total_ms":' + report_ms(frame_ms) + ',"zones":{'
            var first_z = True
            for z in range(1, zcount):
                var idx = z * HISTORY_FRAMES + slot
                if idx < len(self.history):
                    var zm = self.history[idx]
                    if zm > Float32(0.0):
                        if not first_z:
                            out += ","
                        out += '"' + _json_escape_bounded(self.zone_label(z), MAX_ZONE_NAME_BYTES) + '":' + report_ms(zm)
                        first_z = False
            out += "}}"
        out += "]}"
        return out^

    # ---- the file ----

    def open_file(mut self, path: String):
        self._stop_async_writer()
        if self.fd >= 0:
            close_fd(self.fd)
            self.fd = -1
        if self.buffer != 0:
            _ = self._heap.free(self.buffer)
            self.buffer = 0
        self.buffer_used = 0
        self.file_bytes = 0
        self.file_full = False
        self.first_event = True
        self.path = path
        if path.byte_length() == 0:
            return
        # Cross-OS O_WRONLY | O_CREAT | O_TRUNC via flint.platform.os.open_path_fd
        self.fd = open_path_fd(path, Int32(1 | 64 | 512), Int32(438))
        if self.fd < 0:
            print("PROFILE_FILE_FAILED " + path)
            self.path = String()
            return
        self.buffer = self._heap.alloc(FILE_BUFFER_BYTES, MEM_FRAME)
        if self.buffer == 0:
            print("PROFILE_FILE_FAILED " + path)
            close_fd(self.fd)
            self.fd = -1
            self.path = String()
            return
        if self.async_flush:
            var st = _mmap_anon(_ASYNC_STATE_BYTES)
            if st != 0:
                var words = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=st)
                words[unsafe_offset=_ASYNC_W_FD].store[ordering=Ordering.RELEASE](Int64(self.fd))
                comptime WriterFn = def(Int) thin abi("C") -> Int
                var wfn: WriterFn = _async_trace_writer_thread
                var entry_addr = Pointer(to=wfn).unsafe_bitcast[Int]()[unsafe_offset=0]
                var tid = os_spawn_thread(entry_addr, st)
                if tid != 0:
                    self._async_state = st
                    self._async_thread = tid
                else:
                    _munmap_anon(st, _ASYNC_STATE_BYTES)
        var zcount = self.zone_count()
        self.zone_text = List[String](capacity=zcount)
        for zone in range(zcount):
            self.zone_text.append("\"name\":\"" + _json_escape_bounded(self.zone_label(zone), MAX_ZONE_NAME_BYTES) + "\"")
        self.append_text("[")
        for lane in range(len(self.lane_threads)):
            self.write_lane_name(lane)

    def lane_name(self, lane: Int) -> String:
        if lane == MAIN_LANE:
            return "main"
        if lane == GPU_LANE:
            return "gpu"
        return "worker " + String(lane - FIRST_WORKER_LANE)

    @always_inline
    def _ensure_buffer_space(mut self, needed: Int) -> Bool:
        if self.fd < 0 or self.buffer == 0 or needed < 0 or needed > FILE_BUFFER_BYTES:
            return False
        if self.buffer_used + needed <= FILE_BUFFER_BYTES:
            return True
        self.flush_file()
        if self.fd < 0 or self.buffer == 0:
            return False
        return self.buffer_used + needed <= FILE_BUFFER_BYTES

    def _append_raw_bytes(mut self, src_ptr: Int, size: Int):
        if size <= 0 or self.fd < 0 or self.buffer == 0:
            return
        if size > FILE_BUFFER_BYTES:
            self.flush_file()
            if self.fd < 0 or self.buffer == 0:
                return
            var off = 0
            while off < size and self.fd >= 0:
                var chunk = min(size - off, FILE_BUFFER_BYTES)
                _ = external_call["memcpy", Int](self.buffer, src_ptr + off, chunk)
                self.buffer_used = chunk
                self.flush_file()
                off += chunk
            return
        if not self._ensure_buffer_space(size):
            return
        _ = external_call["memcpy", Int](self.buffer + self.buffer_used, src_ptr, size)
        self.buffer_used += size

    def write_lane_name(mut self, lane: Int):
        if self.fd < 0 or self.buffer == 0:
            return
        self.start_entry()
        self.append_text("{\"ph\":\"M\",\"pid\":1,\"tid\":")
        self.append_number(lane)
        self.append_text(",\"name\":\"thread_name\",\"args\":{\"name\":\"" + _json_escape_bounded(self.lane_name(lane), MAX_ZONE_NAME_BYTES) + "\"}}")

    def start_entry(mut self):
        if self.fd < 0 or self.buffer == 0:
            return
        if not self._ensure_buffer_space(EVENT_TEXT_BYTES):
            return
        if not self.first_event:
            self.append_byte(44)  # comma
        self.append_byte(10)  # newline
        self.first_event = False

    def write_event(mut self, zone: Int, lane: Int, started: UInt64, ended: UInt64, frame: Int):
        if self.fd < 0 or self.buffer == 0:
            return
        self.start_entry()
        if self.fd < 0 or self.buffer == 0:
            return
        self.append_text("{\"ph\":\"X\",\"pid\":1,\"tid\":")
        self.append_number(lane)
        self.append_byte(44)
        self.append_string(zone)
        self.append_text(",\"ts\":")
        var ts_ticks = (started - self.origin) if Int64(started - self.origin) >= 0 else UInt64(0)
        self.append_microseconds(ts_ticks)
        self.append_text(",\"dur\":")
        var dur_ticks = (ended - started) if Int64(ended - started) >= 0 else UInt64(0)
        self.append_microseconds(dur_ticks)
        if zone == ZONE_FRAME or lane == GPU_LANE:
            self.append_text(",\"args\":{\"frame\":")
            self.append_number(frame)
            self.append_byte(125)
        self.append_byte(125)

    def write_counter(mut self, zone: Int, ts: UInt64, value: Int64):
        if self.fd < 0 or self.buffer == 0:
            return
        self.start_entry()
        if self.fd < 0 or self.buffer == 0:
            return
        self.append_text("{\"ph\":\"C\",\"pid\":1,")
        self.append_string(zone)
        self.append_text(",\"ts\":")
        var ts_ticks = (ts - self.origin) if Int64(ts - self.origin) >= 0 else UInt64(0)
        self.append_microseconds(ts_ticks)
        self.append_text(",\"args\":{\"value\":")
        self.append_number(Int(value))
        self.append_text("}}")

    @always_inline
    def append_byte(mut self, value: UInt8):
        if not self._ensure_buffer_space(1):
            return
        Pointer[UInt8, origin=MutAnyOrigin](unsafe_from_address=self.buffer + self.buffer_used)[unsafe_offset=0] = value
        self.buffer_used += 1

    def append_text(mut self, text: String):
        var size = text.byte_length()
        if size <= 0:
            return
        self._append_raw_bytes(Int(text.as_bytes().unsafe_ptr()), size)

    def append_string(mut self, zone: Int):
        if zone < 0 or zone >= len(self.zone_text):
            self.append_text("\"name\":\"?\"")
            return
        ref text = self.zone_text[zone]
        var size = text.byte_length()
        if size <= 0:
            return
        self._append_raw_bytes(Int(text.as_bytes().unsafe_ptr()), size)

    def append_number(mut self, value: Int):
        if self.fd < 0 or self.buffer == 0:
            return
        var v = value
        if v < 0:
            self.append_byte(45)  # '-'
            if v == Int(-0x7FFFFFFFFFFFFFFF - 1):
                self.append_text("9223372036854775808")
                return
            v = -v
        var digits = 1
        var rest = v // 10
        while rest > 0:
            digits += 1
            rest //= 10
        if not self._ensure_buffer_space(digits):
            return
        var position = self.buffer + self.buffer_used + digits
        rest = v
        for _ in range(digits):
            position -= 1
            Pointer[UInt8, origin=MutAnyOrigin](unsafe_from_address=position)[unsafe_offset=0] = UInt8(48 + rest % 10)
            rest //= 10
        self.buffer_used += digits

    def append_microseconds(mut self, ticks: UInt64):
        """Trace timestamps are microseconds; three decimals keep the nanoseconds."""
        if self.fd < 0 or self.buffer == 0:
            return
        var ns_f = Float64(ticks) * self.nanoseconds_per_tick
        var nanoseconds: Int
        if not isfinite(ns_f) or ns_f <= 0.0:
            nanoseconds = 0
        elif ns_f >= 9.0e18:
            nanoseconds = 9_000_000_000_000_000_000
        else:
            nanoseconds = Int(ns_f)
        self.append_number(nanoseconds // 1000)
        var fraction = nanoseconds % 1000
        self.append_byte(46)
        self.append_byte(UInt8(48 + fraction // 100))
        self.append_byte(UInt8(48 + fraction // 10 % 10))
        self.append_byte(UInt8(48 + fraction % 10))

    def flush_file(mut self):
        if self.fd < 0 or self.buffer_used == 0:
            return
        if self.file_bytes + self.buffer_used > MAX_FILE_BYTES:
            # Stay valid JSON: the closing bracket still fits, and the rest is dropped.
            self.file_full = True
            print("PROFILE_FILE_FULL " + self.path)
            self._stop_async_writer()
            var closing = "\n]\n"
            _ = _prof_write_fd(self.fd, Int(closing.as_bytes().unsafe_ptr()), 3)
            close_fd(self.fd)
            self.fd = -1
            self.buffer_used = 0
            return
        if self._async_state != 0:
            var words = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=self._async_state)
            var slot_lens = Pointer[Int64, MutAnyOrigin](unsafe_from_address=self._async_state + _ASYNC_META_WORDS * 8)
            var data_base = self._async_state + _ASYNC_DATA_OFF_BYTES
            var off = 0
            while off < self.buffer_used:
                var chunk = min(self.buffer_used - off, _ASYNC_SLOT_CAP)
                var head = words[unsafe_offset=_ASYNC_W_HEAD].load[ordering=Ordering.RELAXED]()
                while Int(head - words[unsafe_offset=_ASYNC_W_TAIL].load[ordering=Ordering.ACQUIRE]()) >= _ASYNC_RING_SLOTS:
                    _prof_yield_thread()
                var slot = Int(head) & (_ASYNC_RING_SLOTS - 1)
                _ = external_call["memcpy", Int](data_base + slot * _ASYNC_SLOT_CAP, self.buffer + off, chunk)
                slot_lens[unsafe_offset=slot] = Int64(chunk)
                words[unsafe_offset=_ASYNC_W_HEAD].store[ordering=Ordering.RELEASE](head + 1)
                _ = words[unsafe_offset=_ASYNC_W_EPOCH].fetch_add(1)
                _ = os_wake_address_single(self._async_state + _ASYNC_W_EPOCH * 8)
                off += chunk
            self.file_bytes += self.buffer_used
            self.buffer_used = 0
            return
        var offset = 0
        while offset < self.buffer_used:
            var count = _prof_write_fd(self.fd, self.buffer + offset, self.buffer_used - offset)
            if count <= 0:
                print("PROFILE_FILE_FAILED " + self.path)
                close_fd(self.fd)
                self.fd = -1
                break
            offset += count
        self.file_bytes += offset
        self.buffer_used = 0


def format_remote_telemetry_tcp_frame(json_payload: String) -> List[UInt8]:
    """Frames a remote telemetry JSON snapshot with a 4-byte big-endian length prefix for TCP streaming."""
    var pb = json_payload.as_bytes()
    var n = len(pb)
    var out = List[UInt8](capacity=4 + n)
    out.append(UInt8((n >> 24) & 0xFF))
    out.append(UInt8((n >> 16) & 0xFF))
    out.append(UInt8((n >> 8) & 0xFF))
    out.append(UInt8(n & 0xFF))
    for i in range(n):
        out.append(pb[i])
    return out^
