"""Flint v5 Application Kernel, Type-Erased Resources, FixedTime & Parallel Conflict-DAG Schedule (`flint.app.engine_app`).

Provides:
- `trait Resource(Movable, Deinitable)` and `Resources` type-erased singleton registry
- `FixedTime` (fixed-dt accumulator + spiral-of-death clamp + `overstep_alpha` with harmonic snap)
- `FrameTime` (per-frame variable delta, elapsed wall time, frame counter)
- 8-stage `Schedule` (`STAGE_STARTUP .. STAGE_SHUTDOWN`) with `ComponentBitSet` read/write conflict DAG
  compiler and automatic `JobPool` `MAX_DEPENDENTS = 16` zero-chunk relay node splitting
- `trait EnginePlugin`, `AppConfig`, and `EngineApp` (`add_plugin`, `insert_resource`,
  `register_component`, `add_system`, `step_one_frame`, `run` supporting headless `max_frames`).
- `TimeControl` (pause / time scale / single-step honoured by the fixed and update stages) and
  `RngResource` (deterministic seeded `DetRng`, snapshot-friendly two-word state).

Scheduler safety rules:
- A system that declares no component reads/writes and no resource reads/writes is treated as
  `exclusive` (it may touch anything). Pass `parallel=True` to opt such a system into running
  concurrently with others (only when it really touches no shared state).
- Resource access is declared with `res_reads` / `res_writes` (lists of `Resource.RESOURCE_ID`) and
  participates in the conflict check exactly like component bits.
- Every system runs inside its own profiler zone (named after the system) when the app profiler is on.
"""
from std.collections import Dict, List
from std.ffi import external_call
from std.math import isfinite, min, max
from std.sys import size_of
from std.time import monotonic
from flint.app.mod_sandbox import (
    ModEventRecord,
    ModManifest,
    ModSandboxVm,
    ModUiLabelCmd,
    TRAP_NONE,
    WasmVal,
)
from flint.core.crash import install_crash_handler, update_crash_flight_recorder
from flint.core.detsort import MinHeap
from flint.core.jobs import JobPool, NO_JOB, default_worker_count, run_parallel_ctx
from flint.core.log import LOG_SIM, log_info
from flint.core.memory import (
    FrameArenas,
    MEM_ENTITIES,
    flint_heap_alloc_aligned,
    flint_heap_free_aligned,
    memory_check_budgets,
)
from flint.core.profiler import ProfileTimeline, Profiler, ZONE_NONE, profile_ticks, read_proc_statm_rss_mb
from flint.core.rng import DetRng
from flint.core.schema import PodComponentSchema, UnknownFieldBag
from flint.ecs.world import (
    World,
    Component,
    ComponentBitSet,
    Events,
    ParallelCommands,
    QueryCache,
    Resource,
    comp_hash64,
)

# 8-stage Engine Schedule
comptime STAGE_STARTUP: Int = 0
comptime STAGE_FIRST: Int = 1
comptime STAGE_PRE_UPDATE: Int = 2
comptime STAGE_FIXED_UPDATE: Int = 3
comptime STAGE_UPDATE: Int = 4
comptime STAGE_POST_UPDATE: Int = 5
comptime STAGE_LAST: Int = 6
comptime STAGE_SHUTDOWN: Int = 7
comptime NUM_SCHEDULE_STAGES: Int = 8


# ---------------------------------------------------------------------------
# Resources: Type-Erased Resource Registry (`trait Resource` re-exported from `flint.ecs.world`)
# ---------------------------------------------------------------------------


comptime _ResDropFn = def(Int) thin -> None


def _noop_res_drop(_addr: Int):
    pass


def _res_emplace[R: Movable](addr: Int, var val: R):
    var p = Pointer[R, MutAnyOrigin](unsafe_from_address=addr)
    __get_address_as_uninit_lvalue(p._mlir_value) = val^


def _res_drop[R: Movable & Deinitable](addr: Int):
    var p = Pointer[R, MutAnyOrigin](unsafe_from_address=addr)
    var owned = __get_address_as_owned_value(p._mlir_value)
    _ = owned^


@fieldwise_init
struct _ResourceSlot(Copyable, ImplicitlyCopyable, Movable):
    var resource_id: UInt64
    var ptr: Int
    var byte_size: Int
    var has_drop: Bool
    var is_pod: Bool
    var drop_fn: _ResDropFn

    @always_inline
    def drop_value(self):
        if self.ptr != 0 and self.byte_size > 0 and self.has_drop:
            var dfn = self.drop_fn
            dfn(self.ptr)


struct Resources(Movable):
    """Type-erased singleton resource container with stable 64-byte aligned pointers."""
    var slots: List[_ResourceSlot]
    var index_keys: List[UInt64]
    var index_vals: List[Int]
    var gameplay_load_active: Bool

    def __init__(out self):
        self.gameplay_load_active = False
        self.slots = List[_ResourceSlot]()
        self.index_keys = List[UInt64]()
        self.index_vals = List[Int]()

    def __deinit__(deinit self):
        for i in range(len(self.slots) - 1, -1, -1):
            self.slots[i].drop_value()
            if self.slots[i].ptr != 0:
                _ = flint_heap_free_aligned(self.slots[i].ptr)

    @always_inline
    def find_index(self, res_id: UInt64) -> Int:
        var cap = len(self.index_vals)
        if cap == 0:
            return -1
        var mask = cap - 1
        var slot = Int(res_id ^ (res_id >> 33)) & mask
        for _ in range(cap):
            var idx = self.index_vals[slot]
            if idx < 0:
                return -1
            if self.index_keys[slot] == res_id:
                return idx
            slot = (slot + 1) & mask
        return -1

    def _rebuild_index(mut self, min_cap: Int = 0):
        var cap = max(32, min_cap)
        var needed = len(self.slots) * 2
        while cap < needed:
            cap *= 2
        self.index_keys = List[UInt64](length=cap, fill=0)
        self.index_vals = List[Int](length=cap, fill=-1)
        var mask = cap - 1
        for i in range(len(self.slots)):
            var rid = self.slots[i].resource_id
            var slot = Int(rid ^ (rid >> 33)) & mask
            while self.index_vals[slot] >= 0:
                slot = (slot + 1) & mask
            self.index_keys[slot] = rid
            self.index_vals[slot] = i

    def _index_insert(mut self, res_id: UInt64, slot_idx: Int):
        var cap = len(self.index_vals)
        if cap == 0 or (len(self.slots) * 2) > cap:
            self._rebuild_index(cap * 2 if cap > 0 else 32)
            return
        var mask = cap - 1
        var slot = Int(res_id ^ (res_id >> 33)) & mask
        while self.index_vals[slot] >= 0 and self.index_keys[slot] != res_id:
            slot = (slot + 1) & mask
        self.index_keys[slot] = res_id
        self.index_vals[slot] = slot_idx

    def insert[R: Resource](mut self, var resource: R):
        comptime has_nontriv_drop = not R.__del__is_trivial
        comptime is_pod = R.__move_ctor_is_trivial and R.__del__is_trivial
        var dfn: _ResDropFn = _noop_res_drop
        if has_nontriv_drop:
            dfn = _res_drop[R]
        var bsz = size_of[R]()
        var alloc_bytes = max(64, (max(1, bsz) + 63) & ~63)
        var mem = flint_heap_alloc_aligned(alloc_bytes, 64, MEM_ENTITIES)
        if mem != 0:
            _ = external_call["memset", Int](mem, Int32(0), alloc_bytes)
            if bsz > 0:
                _res_emplace[R](mem, resource^)
            else:
                _ = resource^
        else:
            _ = resource^
        var idx = self.find_index(R.RESOURCE_ID)
        if idx >= 0:
            self.slots[idx].drop_value()
            if self.slots[idx].ptr != 0:
                _ = flint_heap_free_aligned(self.slots[idx].ptr)
            self.slots[idx].ptr = mem
            self.slots[idx].byte_size = bsz
            self.slots[idx].has_drop = has_nontriv_drop
            self.slots[idx].is_pod = is_pod
            self.slots[idx].drop_fn = dfn
            return
        var new_idx = len(self.slots)
        self.slots.append(_ResourceSlot(R.RESOURCE_ID, mem, bsz, has_nontriv_drop, is_pod, dfn))
        self._index_insert(R.RESOURCE_ID, new_idx)

    def insert_pod_raw(mut self, res_id: UInt64, byte_size: Int, src_ptr: Int) -> Int:
        """Inserts or overwrites a host-resident POD resource (reallocating cleanly across `.so` reloads)."""
        var safe_size = max(0, byte_size)
        var alloc_bytes = max(64, (max(1, safe_size) + 63) & ~63)
        var mem = flint_heap_alloc_aligned(alloc_bytes, 64, MEM_ENTITIES)
        if mem != 0:
            _ = external_call["memset", Int](mem, Int32(0), alloc_bytes)
            if safe_size > 0 and src_ptr != 0:
                _ = external_call["memcpy", Int](mem, src_ptr, safe_size)
        var idx = self.find_index(res_id)
        if idx >= 0:
            self.slots[idx].drop_value()
            if self.slots[idx].ptr != 0:
                _ = flint_heap_free_aligned(self.slots[idx].ptr)
            self.slots[idx].ptr = mem
            self.slots[idx].byte_size = safe_size
            self.slots[idx].has_drop = False
            self.slots[idx].is_pod = True
            self.slots[idx].drop_fn = _noop_res_drop
            return mem
        var new_idx = len(self.slots)
        self.slots.append(_ResourceSlot(res_id, mem, safe_size, False, True, _noop_res_drop))
        self._index_insert(res_id, new_idx)
        return mem

    def checkpoint_pods(self) raises -> Self:
        var out = Self()
        for slot in self.slots:
            if slot.is_pod:
                if out.insert_pod_raw(slot.resource_id, slot.byte_size, slot.ptr) == 0:
                    raise Error("could not allocate gameplay resource checkpoint")
        return out^

    def restore_pods(mut self, mut checkpoint: Self):
        for i in range(len(self.slots) - 1, -1, -1):
            var id = self.slots[i].resource_id
            if self.slots[i].is_pod and checkpoint.find_index(id) < 0:
                _ = self.remove_by_id(id)
        for i in range(len(checkpoint.slots)):
            ref before = checkpoint.slots[i]
            var idx = self.find_index(before.resource_id)
            if idx >= 0:
                ref now = self.slots[idx]
                if not now.is_pod or now.has_drop:
                    now.drop_value()
                    now.has_drop = False
                    now.is_pod = True
                    now.drop_fn = _noop_res_drop
                if (
                    now.byte_size == before.byte_size
                    and now.ptr != 0
                    and (before.byte_size == 0 or before.ptr != 0)
                ):
                    if before.byte_size > 0:
                        _ = external_call["memcpy", Int](now.ptr, before.ptr, before.byte_size)
                else:
                    # Reuse the owned checkpoint allocation even under memory pressure.
                    swap(now.ptr, before.ptr)
                    swap(now.byte_size, before.byte_size)
            else:
                # Re-insert a POD resource that was removed during the failed transition.
                var new_idx = len(self.slots)
                self.slots.append(
                    _ResourceSlot(
                        before.resource_id,
                        before.ptr,
                        before.byte_size,
                        False,
                        True,
                        _noop_res_drop,
                    )
                )
                before.ptr = 0
                before.byte_size = 0
                self._index_insert(before.resource_id, new_idx)

    def byte_size_of(self, res_id: UInt64) -> Int:
        var idx = self.find_index(res_id)
        return self.slots[idx].byte_size if idx >= 0 else 0

    def get_raw_ptr(self, res_id: UInt64) -> Int:
        var idx = self.find_index(res_id)
        return self.slots[idx].ptr if idx >= 0 else 0

    def has[R: Resource](self) -> Bool:
        return self.find_index(R.RESOURCE_ID) >= 0

    def get_ptr[R: Resource](self) -> Optional[Pointer[R, ImmutAnyOrigin]]:
        var addr = self.get_raw_ptr(R.RESOURCE_ID)
        if addr == 0:
            return None
        return Pointer[R, ImmutAnyOrigin](unsafe_from_address=addr)

    def get_ptr_mut[R: Resource](mut self) -> Optional[Pointer[R, MutAnyOrigin]]:
        var addr = self.get_raw_ptr(R.RESOURCE_ID)
        if addr == 0:
            return None
        return Pointer[R, MutAnyOrigin](unsafe_from_address=addr)

    def remove[R: Resource](mut self) -> Bool:
        return self.remove_by_id(R.RESOURCE_ID)

    def remove_by_id(mut self, res_id: UInt64) -> Bool:
        var idx = self.find_index(res_id)
        if idx < 0:
            return False
        self.slots[idx].drop_value()
        if self.slots[idx].ptr != 0:
            _ = flint_heap_free_aligned(self.slots[idx].ptr)
        var last = len(self.slots) - 1
        if idx < last:
            self.slots[idx] = self.slots[last]
        _ = self.slots.pop()
        self._rebuild_index()
        return True

    def count(self) -> Int:
        return len(self.slots)


# ---------------------------------------------------------------------------
# FixedTime & FrameTime Resources
# ---------------------------------------------------------------------------

@fieldwise_init
struct FixedTime(Resource, Copyable, ImplicitlyCopyable):
    """Fixed-timestep simulation clock with spiral-of-death clamp and `overstep_alpha`."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.app.FixedTime")
    var dt: Float32
    var dt_f64: Float64
    var accumulator: Float64
    var max_accumulator: Float64
    var max_steps_per_frame: Int
    var overstep_alpha: Float32
    var tick_count: UInt64
    var clamped_last_frame: Bool

    def __init__(out self, hz: Float32 = 60.0, max_steps_per_frame: Int = 8):
        var safe_hz = max(Float32(1.0), hz) if isfinite(hz) else Float32(60.0)
        var step64 = Float64(1.0) / Float64(safe_hz)
        var max_steps = max(1, max_steps_per_frame)
        self.dt = Float32(step64)
        self.dt_f64 = step64
        self.accumulator = 0.0
        self.max_accumulator = step64 * Float64(max_steps)
        self.max_steps_per_frame = max_steps
        self.overstep_alpha = 0.0
        self.tick_count = 0
        self.clamped_last_frame = False

    def advance_frame(mut self, frame_dt: Float32) -> Int:
        """Accumulates `frame_dt`, clamps spiral-of-death, returns due fixed steps, and updates `overstep_alpha`."""
        var safe_dt = frame_dt if isfinite(frame_dt) else Float32(0.0)
        var delta = max(Float64(0.0), Float64(safe_dt))
        self.accumulator += delta
        self.clamped_last_frame = False
        if self.accumulator > self.max_accumulator:
            self.accumulator = self.max_accumulator
            self.clamped_last_frame = True

        # Sub-microsecond snap tolerance (1e-5 * dt) ensures harmonic display rates
        # (30 Hz, 60 Hz, 120 Hz, 144 Hz, 240 Hz) produce identical 60 Hz tick counts.
        var eps = self.dt_f64 * 1.0e-5
        var steps = 0
        while steps < self.max_steps_per_frame and (self.accumulator + eps) >= self.dt_f64:
            self.accumulator -= self.dt_f64
            if self.accumulator < 0.0 or self.accumulator <= eps:
                self.accumulator = 0.0
            steps += 1

        var alpha = self.accumulator / self.dt_f64 if self.dt_f64 > 0.0 else 0.0
        if alpha < 0.0:
            alpha = 0.0
        elif alpha >= 1.0:
            alpha = 0.999999
        self.overstep_alpha = Float32(alpha)
        return steps


@fieldwise_init
struct FrameTime(Resource, Copyable, ImplicitlyCopyable):
    """Variable render/app frame timing resource."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.app.FrameTime")
    var delta_seconds: Float32
    var elapsed_seconds: Float64
    var frame_index: UInt64

    def __init__(out self):
        self.delta_seconds = 0.0
        self.elapsed_seconds = 0.0
        self.frame_index = 0


@fieldwise_init
struct WorldTickSyncResource(Resource, Copyable, ImplicitlyCopyable):
    """Tracks minimum `World.current_tick` observed prior to `STAGE_POST_UPDATE` so
    `TransformPlugin` detects rollbacks even when `STAGE_FIXED_UPDATE` advances ticks."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.app.WorldTickSyncResource")
    var min_tick_since_post_update: UInt32
    var has_observed: Bool

    def __init__(out self):
        self.min_tick_since_post_update = UInt32(0xFFFFFFFF)
        self.has_observed = False

    @always_inline
    def observe(mut self, tick: UInt32):
        if (not self.has_observed) or tick < self.min_tick_since_post_update:
            self.min_tick_since_post_update = tick
            self.has_observed = True

    @always_inline
    def reset(mut self):
        self.min_tick_since_post_update = UInt32(0xFFFFFFFF)
        self.has_observed = False


struct TimeControl(Resource, Copyable, ImplicitlyCopyable, Movable):
    """Game-time control honoured by `EngineApp.step_one_frame`.

    - `paused`: `STAGE_FIXED_UPDATE` gets no ticks, `STAGE_UPDATE` systems are skipped unless they
      were added with `run_when_paused=True` (set `pause_update_stage=False` to keep the whole update
      stage running), and `FrameTime.delta_seconds` is `0`. `STAGE_FIRST` (window/input),
      `STAGE_PRE_UPDATE`, `STAGE_POST_UPDATE` and `STAGE_LAST` (render/UI) keep running.
    - `time_scale`: multiplies the game delta fed to `FixedTime` and `FrameTime` (`0..64`).
    - `request_step(n)`: while paused, advances exactly one fixed tick per frame for `n` frames.
    - `real_delta_seconds` / `real_elapsed_seconds`: unscaled wall delta, for UI that must animate
      while paused."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.app.TimeControl")
    var paused: Bool
    var time_scale: Float32
    var pending_steps: Int
    var pause_update_stage: Bool
    var real_delta_seconds: Float32
    var real_elapsed_seconds: Float64
    var game_elapsed_seconds: Float64
    var stepping_this_frame: Bool

    def __init__(out self, paused: Bool = False, time_scale: Float32 = 1.0, pause_update_stage: Bool = True):
        self.paused = paused
        self.time_scale = Float32(1.0)
        self.pending_steps = 0
        self.pause_update_stage = pause_update_stage
        self.real_delta_seconds = 0.0
        self.real_elapsed_seconds = 0.0
        self.game_elapsed_seconds = 0.0
        self.stepping_this_frame = False
        self.set_time_scale(time_scale)

    def set_time_scale(mut self, scale: Float32):
        if not isfinite(scale):
            return
        self.time_scale = min(Float32(64.0), max(Float32(0.0), scale))

    def request_step(mut self, frames: Int = 1):
        self.pending_steps += max(0, frames)

    @always_inline
    def update_stage_paused(self) -> Bool:
        """True when this frame's `STAGE_UPDATE` should skip systems not marked `run_when_paused`."""
        return self.paused and self.pause_update_stage and not self.stepping_this_frame


struct RngResource(Resource, Copyable, ImplicitlyCopyable, Movable):
    """App-wide deterministic RNG. Snapshot `rng.state_words()` (or `rng.serialize`) with rollback state."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.app.RngResource")
    var rng: DetRng
    var seed: UInt64

    def __init__(out self, seed: UInt64 = 0x5EED5EED5EED5EED):
        self.seed = seed
        self.rng = DetRng(seed)

    def reseed(mut self, seed: UInt64):
        self.seed = seed
        self.rng = DetRng(seed)

    def fork(mut self, stream: UInt64) -> DetRng:
        return self.rng.fork(stream)


def _res_ids_intersect(a: List[UInt64], b: List[UInt64]) -> Bool:
    for i in range(len(a)):
        for j in range(len(b)):
            if a[i] == b[j]:
                return True
    return False


# ---------------------------------------------------------------------------
# 8-Stage Conflict-DAG Schedule with Automatic MAX_DEPENDENTS=16 Relay Splitting
# ---------------------------------------------------------------------------

comptime SystemFn = def(
    Pointer[World, MutAnyOrigin],
    Pointer[Resources, MutAnyOrigin],
    Pointer[JobPool, MutAnyOrigin],
    Pointer[ParallelCommands, MutAnyOrigin],
    Int,
) thin -> None


@fieldwise_init
struct SystemDescriptor(Copyable, Movable):
    var id: Int
    var name: String
    var fn_ptr: SystemFn
    var reads: ComponentBitSet
    var writes: ComponentBitSet
    var exclusive: Bool
    var user_ctx: Int
    var explicit_after: List[Int]
    var explicit_after_names: List[String]
    var explicit_before_names: List[String]
    var res_reads: List[UInt64]
    var res_writes: List[UInt64]
    var run_when_paused: Bool
    var profile_zone: Int
    var plugin_tag: String
    var uses_commands: Bool
    var cmd_lane: Int


struct _CompiledNode(Copyable, Movable):
    """Either a real 1-chunk system node (`sys_idx >= 0`) or a 0-chunk relay node (`sys_idx == -1`)."""
    var sys_idx: Int
    var dependents: List[Int]

    def __init__(out self, sys_idx: Int):
        self.sys_idx = sys_idx
        self.dependents = List[Int]()

    def __init__(out self, *, copy: Self):
        self.sys_idx = copy.sys_idx
        self.dependents = copy.dependents.copy()


@always_inline
def _bm_test(bm: List[UInt64], row: Int, col: Int, words: Int) -> Bool:
    return (bm[row * words + (col >> 6)] & (UInt64(1) << UInt64(col & 63))) != 0


@always_inline
def _bm_set(mut bm: List[UInt64], row: Int, col: Int, words: Int):
    bm[row * words + (col >> 6)] |= UInt64(1) << UInt64(col & 63)


@always_inline
def _bm_or_row(mut bm: List[UInt64], dst_row: Int, src_row: Int, words: Int):
    var d_off = dst_row * words
    var s_off = src_row * words
    for w in range(words):
        bm[d_off + w] |= bm[s_off + w]


def _kahn_topo_order(n: Int, adj: List[List[Int]], indeg_in: List[Int]) -> List[Int]:
    var indeg = indeg_in.copy()
    var heap = MinHeap[Int, Int](capacity=n)
    for i in range(n):
        if indeg[i] == 0:
            heap.push(i, i)
    var order = List[Int](capacity=n)
    while len(heap) > 0:
        var u = heap.pop().value
        order.append(u)
        for e in range(len(adj[u])):
            var v = adj[u][e]
            indeg[v] -= 1
            if indeg[v] == 0:
                heap.push(v, v)
    return order^


struct _StageGraph(Movable):
    var systems: List[SystemDescriptor]
    var compiled_nodes: List[_CompiledNode]
    var dirty: Bool
    var relay_count: Int
    var has_cycle: Bool
    var compile_error: String

    def __init__(out self):
        self.systems = List[SystemDescriptor]()
        self.compiled_nodes = List[_CompiledNode]()
        self.dirty = True
        self.relay_count = 0
        self.has_cycle = False
        self.compile_error = String()

    @staticmethod
    def _conflicts(a: SystemDescriptor, b: SystemDescriptor) -> Bool:
        if a.exclusive or b.exclusive:
            return True
        if a.writes.intersects(b.writes):
            return True
        if a.writes.intersects(b.reads):
            return True
        if a.reads.intersects(b.writes):
            return True
        if _res_ids_intersect(a.res_writes, b.res_writes):
            return True
        if _res_ids_intersect(a.res_writes, b.res_reads):
            return True
        if _res_ids_intersect(a.res_reads, b.res_writes):
            return True
        if a.uses_commands and b.uses_commands and a.cmd_lane >= 0 and a.cmd_lane == b.cmd_lane:
            return True
        return False

    def _record_cycle_error(mut self, order: List[Int]):
        var n = len(self.systems)
        var placed = List[Bool](length=n, fill=False)
        for i in range(len(order)):
            placed[order[i]] = True
        var msg = String("Schedule cycle detected involving systems: ")
        var first = True
        for i in range(n):
            if not placed[i]:
                if not first:
                    msg += ", "
                msg += self.systems[i].name
                first = False
        self.has_cycle = True
        self.compile_error = msg^
        self.compiled_nodes.clear()
        self.dirty = False
        print("[Flint Schedule] ERROR:", self.compile_error)

    def compile_checked(mut self) raises:
        self.compile()
        if self.has_cycle:
            raise Error(self.compile_error)

    def compile(mut self):
        if not self.dirty:
            return
        self.compiled_nodes.clear()
        self.relay_count = 0
        self.has_cycle = False
        self.compile_error = String()
        var n = len(self.systems)
        if n == 0:
            self.dirty = False
            return

        var words = (n + 63) >> 6
        var id_to_idx = Dict[Int, Int]()
        for i in range(n):
            id_to_idx[self.systems[i].id] = i

        # Step 1: Build explicit dependency graph and verify acyclicity via Kahn's algorithm.
        var exp_adj = List[List[Int]](capacity=n)
        var exp_indeg = List[Int](length=n, fill=0)
        var exp_edges = List[UInt64](length=n * words, fill=0)
        for i in range(n):
            exp_adj.append(List[Int]())
            self.compiled_nodes.append(_CompiledNode(i))

        for j in range(n):
            for k in range(len(self.systems[j].explicit_after)):
                var target_id = self.systems[j].explicit_after[k]
                var hit = id_to_idx.get(target_id)
                if not hit:
                    continue
                var i = hit.value()
                if i == j:
                    self._record_cycle_error(List[Int]())
                    return
                if not _bm_test(exp_edges, i, j, words):
                    _bm_set(exp_edges, i, j, words)
                    exp_adj[i].append(j)
                    exp_indeg[j] += 1
            for k in range(len(self.systems[j].explicit_after_names)):
                ref target_name = self.systems[j].explicit_after_names[k]
                for i in range(n):
                    if self.systems[i].name != target_name:
                        continue
                    if i == j:
                        self._record_cycle_error(List[Int]())
                        return
                    if not _bm_test(exp_edges, i, j, words):
                        _bm_set(exp_edges, i, j, words)
                        exp_adj[i].append(j)
                        exp_indeg[j] += 1
            for k in range(len(self.systems[j].explicit_before_names)):
                ref target_name = self.systems[j].explicit_before_names[k]
                for i in range(n):
                    if self.systems[i].name != target_name:
                        continue
                    if i == j:
                        self._record_cycle_error(List[Int]())
                        return
                    if not _bm_test(exp_edges, j, i, words):
                        _bm_set(exp_edges, j, i, words)
                        exp_adj[j].append(i)
                        exp_indeg[i] += 1

        var exp_order = _kahn_topo_order(n, exp_adj, exp_indeg)
        if len(exp_order) < n:
            self._record_cycle_error(exp_order)
            return

        # Step 2: Bit-parallel explicit reachability in reverse topological order (O(E * N/64)).
        var exp_desc = List[UInt64](length=n * words, fill=0)
        for idx in range(n - 1, -1, -1):
            var u = exp_order[idx]
            for e in range(len(exp_adj[u])):
                var v = exp_adj[u][e]
                _bm_set(exp_desc, u, v, words)
                _bm_or_row(exp_desc, u, v, words)

        # Step 3: Combine explicit edges with registration-order conflict edges (i < j) that do
        # not contradict explicit precedence, then sort via Kahn's algorithm.
        var comb_adj = List[List[Int]](capacity=n)
        var comb_indeg = exp_indeg.copy()
        for i in range(n):
            comb_adj.append(exp_adj[i].copy())
        for i in range(n):
            for j in range(i + 1, n):
                if Self._conflicts(self.systems[i], self.systems[j]):
                    if not _bm_test(exp_desc, j, i, words) and not _bm_test(exp_desc, i, j, words):
                        comb_adj[i].append(j)
                        comb_indeg[j] += 1

        var order = _kahn_topo_order(n, comb_adj, comb_indeg)
        if len(order) < n:
            # Rare diamond interaction between registration-order conflicts and explicit chains:
            # add conflict edges incrementally with bit-parallel reachability to break any
            # registration-order reversal cleanly while keeping all explicit edges intact.
            var dyn_adj = List[List[Int]](capacity=n)
            var dyn_indeg = exp_indeg.copy()
            for i in range(n):
                dyn_adj.append(exp_adj[i].copy())
            var desc = exp_desc.copy()
            var anc = List[UInt64](length=n * words, fill=0)
            for idx in range(n):
                var u = exp_order[idx]
                for e in range(len(exp_adj[u])):
                    var v = exp_adj[u][e]
                    _bm_set(anc, v, u, words)
                    _bm_or_row(anc, v, u, words)
            for i in range(n):
                for j in range(i + 1, n):
                    if Self._conflicts(self.systems[i], self.systems[j]):
                        if not _bm_test(desc, j, i, words) and not _bm_test(desc, i, j, words):
                            dyn_adj[i].append(j)
                            dyn_indeg[j] += 1
                            _bm_set(desc, i, j, words)
                            _bm_or_row(desc, i, j, words)
                            _bm_set(anc, j, i, words)
                            _bm_or_row(anc, j, i, words)
                            for u in range(n):
                                if _bm_test(anc, i, u, words):
                                    _bm_set(desc, u, j, words)
                                    _bm_or_row(desc, u, j, words)
                            for v in range(n):
                                if _bm_test(desc, j, v, words):
                                    _bm_set(anc, v, i, words)
                                    _bm_or_row(anc, v, i, words)
            order = _kahn_topo_order(n, dyn_adj, dyn_indeg)
            if len(order) < n:
                self._record_cycle_error(order)
                return

        # Step 4: Bit-parallel transitive reduction in topological order (`reach[oj]` holds all
        # ancestors of `oj` in topological coordinates). JobPool supports dynamic dependent
        # overflow blocks natively, so no synthetic relay nodes are needed.
        var reach = List[UInt64](length=n * words, fill=0)
        for oj in range(n):
            var j = order[oj]
            var oi = oj - 1
            while oi >= 0:
                var i = order[oi]
                var must_order = _bm_test(exp_edges, i, j, words) or Self._conflicts(
                    self.systems[i], self.systems[j]
                )
                if must_order and not _bm_test(reach, oj, oi, words):
                    self.compiled_nodes[i].dependents.append(j)
                    _bm_set(reach, oj, oi, words)
                    _bm_or_row(reach, oj, oi, words)
                oi -= 1

        # Assign deterministic per-system command lanes for any unpinned system strictly
        # AFTER skipping every pinned/occupied lane ID used in this stage so concurrent wave
        # workers never collide with a pinned lane.
        var next_auto_lane = 0
        for i in range(n):
            if self.systems[i].cmd_lane < 0:
                while True:
                    var used = False
                    for k in range(n):
                        if self.systems[k].cmd_lane == next_auto_lane:
                            used = True
                            break
                    if not used:
                        break
                    next_auto_lane += 1
                self.systems[i].cmd_lane = next_auto_lane
                next_auto_lane += 1

        self.dirty = False


@fieldwise_init
struct _SysJobCtx(Copyable, ImplicitlyCopyable, Movable):
    var world_addr: Int
    var res_addr: Int
    var pool_addr: Int
    var cmds_addr: Int
    var fn_ptr: SystemFn
    var user_ctx: Int
    var skip: Bool
    var profiler_addr: Int
    var profile_zone: Int
    var cmd_lane: Int


def _exec_system_job(ctx_addr: Int, _chunk: Int):
    var ctx = Pointer[_SysJobCtx, ImmutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    if ctx.skip:
        return
    var wptr = Pointer[World, MutAnyOrigin](unsafe_from_address=ctx.world_addr)
    var sfn = ctx.fn_ptr
    var timed = ctx.profiler_addr != 0 and ctx.profile_zone >= 0
    var started = profile_ticks() if timed else UInt64(0)
    sfn(
        wptr,
        Pointer[Resources, MutAnyOrigin](unsafe_from_address=ctx.res_addr),
        Pointer[JobPool, MutAnyOrigin](unsafe_from_address=ctx.pool_addr),
        Pointer[ParallelCommands, MutAnyOrigin](unsafe_from_address=ctx.cmds_addr),
        ctx.user_ctx,
    )
    if timed:
        Profiler(ctx.profiler_addr).record(ctx.profile_zone, started, profile_ticks())


@fieldwise_init
struct _StageParallelCtx(Copyable, ImplicitlyCopyable, Movable):
    var ctx_base: Int


def _exec_independent_stage_job(ctx_addr: Int, chunk: Int):
    var base = Pointer[_StageParallelCtx, ImmutAnyOrigin](unsafe_from_address=ctx_addr)[
        unsafe_offset=0
    ].ctx_base
    _exec_system_job(base + chunk * size_of[_SysJobCtx](), 0)


def _noop_relay_job(_ctx: Int, _chunk: Int):
    pass


struct Schedule(Movable):
    """8-stage parallel ECS schedule with conflict-DAG compilation and relay splitting."""
    var stages: List[_StageGraph]
    var next_system_id: Int

    def __init__(out self):
        self.stages = List[_StageGraph](capacity=NUM_SCHEDULE_STAGES)
        for _ in range(NUM_SCHEDULE_STAGES):
            self.stages.append(_StageGraph())
        self.next_system_id = 0

    def add_system(
        mut self,
        stage: Int,
        name: String,
        fn_ptr: SystemFn,
        reads: ComponentBitSet = ComponentBitSet(),
        writes: ComponentBitSet = ComponentBitSet(),
        exclusive: Bool = False,
        user_ctx: Int = 0,
        after_system_id: Int = -1,
        res_reads: List[UInt64] = List[UInt64](),
        res_writes: List[UInt64] = List[UInt64](),
        parallel: Bool = False,
        run_when_paused: Bool = False,
        profile_zone: Int = ZONE_NONE,
        plugin_tag: String = "",
        uses_commands: Bool = False,
        cmd_lane: Int = -1,
    ) -> Int:
        """Adds a system. A system declaring no component and no resource access is exclusive
        unless `parallel=True` explicitly opts it into concurrent execution."""
        if stage < 0 or stage >= NUM_SCHEDULE_STAGES:
            return -1
        var sid = self.next_system_id
        self.next_system_id += 1
        var after = List[Int]()
        if after_system_id >= 0:
            after.append(after_system_id)
        var undeclared = (
            reads.is_empty() and writes.is_empty() and len(res_reads) == 0 and len(res_writes) == 0
        )
        var is_exclusive = exclusive or (undeclared and not parallel)
        self.stages[stage].systems.append(
            SystemDescriptor(
                sid,
                name,
                fn_ptr,
                reads.copy(),
                writes.copy(),
                is_exclusive,
                user_ctx,
                after^,
                List[String](),
                List[String](),
                res_reads.copy(),
                res_writes.copy(),
                run_when_paused,
                profile_zone,
                plugin_tag,
                uses_commands,
                cmd_lane,
            )
        )
        self.stages[stage].dirty = True
        return sid

    def replace_system(
        mut self,
        stage: Int,
        name: String,
        fn_ptr: SystemFn,
        reads: ComponentBitSet = ComponentBitSet(),
        writes: ComponentBitSet = ComponentBitSet(),
        exclusive: Bool = False,
        user_ctx: Int = 0,
        res_reads: List[UInt64] = List[UInt64](),
        res_writes: List[UInt64] = List[UInt64](),
        parallel: Bool = False,
        run_when_paused: Bool = False,
        profile_zone: Int = ZONE_NONE,
        plugin_tag: String = "",
        preserve_access: Bool = False,
    ) -> Int:
        """Replaces an existing system in-place inside `stage`'s conflict DAG while preserving its
        system ID and explicit ordering edges. Returns the system ID, or `-1` if not found."""
        if stage < 0 or stage >= NUM_SCHEDULE_STAGES:
            return -1
        ref sys = self.stages[stage].systems
        for i in range(len(sys)):
            if sys[i].name == name:
                sys[i].fn_ptr = fn_ptr
                sys[i].user_ctx = user_ctx
                sys[i].run_when_paused = run_when_paused
                if not preserve_access:
                    var undeclared = (
                        reads.is_empty()
                        and writes.is_empty()
                        and len(res_reads) == 0
                        and len(res_writes) == 0
                    )
                    sys[i].reads = reads.copy()
                    sys[i].writes = writes.copy()
                    sys[i].res_reads = res_reads.copy()
                    sys[i].res_writes = res_writes.copy()
                    sys[i].exclusive = exclusive or (undeclared and not parallel)
                if profile_zone != ZONE_NONE:
                    sys[i].profile_zone = profile_zone
                if plugin_tag.byte_length() > 0:
                    sys[i].plugin_tag = plugin_tag
                self.stages[stage].dirty = True
                return sys[i].id
        return -1

    def remove_system(mut self, stage: Int, name: String) -> Bool:
        """Removes the first system matching `name` in `stage` and marks the DAG dirty."""
        if stage < 0 or stage >= NUM_SCHEDULE_STAGES:
            return False
        ref sys = self.stages[stage].systems
        for i in range(len(sys)):
            if sys[i].name == name:
                _ = sys.pop(i)
                self.stages[stage].dirty = True
                return True
        return False

    def remove_plugin_systems(mut self, plugin_tag: String) -> Int:
        """Removes all systems owned by `plugin_tag` across all stages and recompiles affected DAGs."""
        if plugin_tag.byte_length() == 0:
            return 0
        var removed = 0
        for s in range(NUM_SCHEDULE_STAGES):
            ref sys = self.stages[s].systems
            var i = len(sys) - 1
            var changed = False
            while i >= 0:
                if sys[i].plugin_tag == plugin_tag:
                    _ = sys.pop(i)
                    removed += 1
                    changed = True
                i -= 1
            if changed:
                self.stages[s].dirty = True
        return removed

    def system_count(self, stage: Int) -> Int:
        if stage < 0 or stage >= NUM_SCHEDULE_STAGES:
            return 0
        return len(self.stages[stage].systems)

    def add_dependency(mut self, stage: Int, system_id: Int, after_system_id: Int):
        if stage < 0 or stage >= NUM_SCHEDULE_STAGES:
            return
        for i in range(len(self.stages[stage].systems)):
            if self.stages[stage].systems[i].id == system_id:
                self.stages[stage].systems[i].explicit_after.append(after_system_id)
                self.stages[stage].dirty = True
                return

    def has_system(self, stage: Int, name: String) -> Bool:
        """Returns True if a system with `name` is registered in `stage`."""
        return self.find_system_id(stage, name) >= 0

    def find_system_id(self, stage: Int, name: String) -> Int:
        """Returns the ID of the first system matching `name` in `stage`, or `-1`."""
        if stage < 0 or stage >= NUM_SCHEDULE_STAGES:
            return -1
        ref sys = self.stages[stage].systems
        for i in range(len(sys)):
            if sys[i].name == name:
                return sys[i].id
        return -1

    def order_before_name(mut self, stage: Int, system_id: Int, target_name: String):
        """Declares that `system_id` must execute before any system named `target_name` in `stage`
        regardless of plugin or system registration order."""
        if stage < 0 or stage >= NUM_SCHEDULE_STAGES or target_name.byte_length() == 0:
            return
        for i in range(len(self.stages[stage].systems)):
            if self.stages[stage].systems[i].id == system_id:
                self.stages[stage].systems[i].explicit_before_names.append(target_name)
                self.stages[stage].dirty = True
                return

    def order_after_name(mut self, stage: Int, system_id: Int, target_name: String):
        """Declares that `system_id` must execute after any system named `target_name` in `stage`
        regardless of plugin or system registration order."""
        if stage < 0 or stage >= NUM_SCHEDULE_STAGES or target_name.byte_length() == 0:
            return
        for i in range(len(self.stages[stage].systems)):
            if self.stages[stage].systems[i].id == system_id:
                self.stages[stage].systems[i].explicit_after_names.append(target_name)
                self.stages[stage].dirty = True
                return

    def add_system_before_name(
        mut self,
        stage: Int,
        name: String,
        before_name: String,
        fn_ptr: SystemFn,
        reads: ComponentBitSet = ComponentBitSet(),
        writes: ComponentBitSet = ComponentBitSet(),
        exclusive: Bool = False,
        user_ctx: Int = 0,
        after_system_id: Int = -1,
        res_reads: List[UInt64] = List[UInt64](),
        res_writes: List[UInt64] = List[UInt64](),
        parallel: Bool = False,
        run_when_paused: Bool = False,
        profile_zone: Int = ZONE_NONE,
        plugin_tag: String = "",
    ) -> Int:
        """Adds a system ordered before any system named `before_name` in `stage`."""
        var sid = self.add_system(
            stage,
            name,
            fn_ptr,
            reads,
            writes,
            exclusive,
            user_ctx,
            after_system_id,
            res_reads,
            res_writes,
            parallel,
            run_when_paused,
            profile_zone,
            plugin_tag,
        )
        if sid >= 0 and before_name.byte_length() > 0:
            self.order_before_name(stage, sid, before_name)
        return sid

    def add_system_after_name(
        mut self,
        stage: Int,
        name: String,
        after_name: String,
        fn_ptr: SystemFn,
        reads: ComponentBitSet = ComponentBitSet(),
        writes: ComponentBitSet = ComponentBitSet(),
        exclusive: Bool = False,
        user_ctx: Int = 0,
        after_system_id: Int = -1,
        res_reads: List[UInt64] = List[UInt64](),
        res_writes: List[UInt64] = List[UInt64](),
        parallel: Bool = False,
        run_when_paused: Bool = False,
        profile_zone: Int = ZONE_NONE,
        plugin_tag: String = "",
    ) -> Int:
        """Adds a system ordered after any system named `after_name` in `stage`."""
        var sid = self.add_system(
            stage,
            name,
            fn_ptr,
            reads,
            writes,
            exclusive,
            user_ctx,
            after_system_id,
            res_reads,
            res_writes,
            parallel,
            run_when_paused,
            profile_zone,
            plugin_tag,
        )
        if sid >= 0 and after_name.byte_length() > 0:
            self.order_after_name(stage, sid, after_name)
        return sid

    def compile_all(mut self):
        for s in range(NUM_SCHEDULE_STAGES):
            self.stages[s].compile()

    def compile_all_checked(mut self) raises:
        for s in range(NUM_SCHEDULE_STAGES):
            self.stages[s].compile_checked()

    def stage_has_cycle(mut self, stage: Int) -> Bool:
        if stage < 0 or stage >= NUM_SCHEDULE_STAGES:
            return False
        self.stages[stage].compile()
        return self.stages[stage].has_cycle

    def stage_error(mut self, stage: Int) -> String:
        if stage < 0 or stage >= NUM_SCHEDULE_STAGES:
            return String()
        self.stages[stage].compile()
        return self.stages[stage].compile_error

    def compiled_relay_count(mut self, stage: Int) -> Int:
        if stage < 0 or stage >= NUM_SCHEDULE_STAGES:
            return 0
        self.stages[stage].compile()
        return self.stages[stage].relay_count

    def system_cmd_lane(mut self, stage: Int, system_id: Int) -> Int:
        """Returns the compiled command lane assigned to `system_id` in `stage` (or `-1`)."""
        if stage < 0 or stage >= NUM_SCHEDULE_STAGES:
            return -1
        self.stages[stage].compile()
        ref sys = self.stages[stage].systems
        for i in range(len(sys)):
            if sys[i].id == system_id:
                return sys[i].cmd_lane
        return -1

    def compiled_node_count(mut self, stage: Int) -> Int:
        if stage < 0 or stage >= NUM_SCHEDULE_STAGES:
            return 0
        self.stages[stage].compile()
        return len(self.stages[stage].compiled_nodes)

    def run_stage(
        mut self,
        stage: Int,
        mut world: World,
        mut resources: Resources,
        mut pool: JobPool,
        mut commands: ParallelCommands,
        profiler_addr: Int = 0,
        paused: Bool = False,
    ):
        """Runs one stage. `profiler_addr` (a `Profiler.address`, 0 = off) times each system in its
        zone; `paused=True` skips systems not added with `run_when_paused=True`."""
        if stage < 0 or stage >= NUM_SCHEDULE_STAGES:
            return
        self.stages[stage].compile()
        var total_nodes = len(self.stages[stage].compiled_nodes)
        if total_nodes == 0:
            return
        _ = pool.allocate()
        pool.rouse()

        var num_sys = len(self.stages[stage].systems)
        var max_needed_lane = num_sys
        for i in range(num_sys):
            var l = self.stages[stage].systems[i].cmd_lane
            if l + 1 > max_needed_lane:
                max_needed_lane = l + 1
        # Pre-grow ParallelCommands lanes before parallel dispatch so workers never resize concurrently.
        commands.ensure_lanes(max_needed_lane)
        var world_addr = Int(Pointer(to=world))
        var res_addr = Int(Pointer(to=resources))
        var pool_addr = Int(Pointer(to=pool))
        var cmds_addr = Int(Pointer(to=commands))

        var sys_ctxs = List[_SysJobCtx](capacity=max(1, num_sys))
        for i in range(num_sys):
            ref sd = self.stages[stage].systems[i]
            var lane_i = sd.cmd_lane if sd.cmd_lane >= 0 else i
            sys_ctxs.append(
                _SysJobCtx(
                    world_addr,
                    res_addr,
                    pool_addr,
                    cmds_addr,
                    sd.fn_ptr,
                    sd.user_ctx,
                    paused and not sd.run_when_paused,
                    profiler_addr,
                    sd.profile_zone,
                    lane_i,
                )
            )
        var ctx_base = Int(sys_ctxs.unsafe_ptr())

        # Fast path: when all compiled nodes are independent systems (zero DAG edges),
        # dispatch directly via `flint.core.ecs.run_parallel_ctx`.
        var has_edges = False
        for u in range(total_nodes):
            if (
                self.stages[stage].compiled_nodes[u].sys_idx < 0
                or len(self.stages[stage].compiled_nodes[u].dependents) > 0
            ):
                has_edges = True
                break

        if not has_edges:
            var stage_ctx = _StageParallelCtx(ctx_base)
            run_parallel_ctx(pool, num_sys, stage_ctx, _exec_independent_stage_job)
            world.keep_alive()
            var anchor_ind_ctxs = len(sys_ctxs)
            var anchor_ind_r = resources.count()
            var anchor_ind_c = commands.pending_count()
            _ = anchor_ind_ctxs
            _ = anchor_ind_r
            _ = anchor_ind_c
            return

        var handles = List[Int](length=total_nodes, fill=NO_JOB)
        var alloc_failed = False
        for u in range(total_nodes):
            var sidx = self.stages[stage].compiled_nodes[u].sys_idx
            var h: Int
            if sidx >= 0:
                h = pool.create(
                    _exec_system_job,
                    ctx_base + sidx * size_of[_SysJobCtx](),
                    chunks=1,
                )
            else:
                # Zero-chunk relay node: completes automatically in JobPool.release()
                h = pool.create(_noop_relay_job, 0, chunks=0)
            if h == NO_JOB:
                alloc_failed = True
                break
            handles[u] = h

        var sink = NO_JOB
        if not alloc_failed:
            sink = pool.create(_noop_relay_job, 0, chunks=0)
            if sink == NO_JOB:
                alloc_failed = True

        if alloc_failed:
            # Release any already-reserved unsubmitted slots back to STATE_FREE without
            # executing them, then run the compiled stage deterministically in topological order.
            for u in range(total_nodes):
                if handles[u] != NO_JOB:
                    pool.complete(handles[u])
            var fb_indeg = List[Int](length=total_nodes, fill=0)
            var fb_adj = List[List[Int]](capacity=total_nodes)
            for u in range(total_nodes):
                ref deps = self.stages[stage].compiled_nodes[u].dependents
                fb_adj.append(deps.copy())
                for d in range(len(deps)):
                    var v = deps[d]
                    if v >= 0 and v < total_nodes:
                        fb_indeg[v] += 1
            var topo = _kahn_topo_order(total_nodes, fb_adj, fb_indeg)
            for idx in range(len(topo)):
                var u = topo[idx]
                var sidx = self.stages[stage].compiled_nodes[u].sys_idx
                if sidx >= 0:
                    _exec_system_job(ctx_base + sidx * size_of[_SysJobCtx](), 0)
        else:
            for u in range(total_nodes):
                var deg = len(self.stages[stage].compiled_nodes[u].dependents)
                if deg == 0:
                    pool.depend(sink, handles[u])
                else:
                    for d in range(deg):
                        var v = self.stages[stage].compiled_nodes[u].dependents[d]
                        if v >= 0 and v < total_nodes:
                            pool.depend(handles[v], handles[u])

            for u in range(total_nodes):
                pool.submit(handles[u])
            pool.submit(sink)
            pool.wait(sink)

        # Lifetime anchors past the JobPool barrier
        world.keep_alive()
        var anchor_ctxs = len(sys_ctxs)
        var anchor_handles = len(handles)
        var anchor_r = resources.count()
        var anchor_c = commands.pending_count()
        _ = anchor_ctxs
        _ = anchor_handles
        _ = anchor_r
        _ = anchor_c


# ---------------------------------------------------------------------------
# Flint v6 Sandboxed Wasm32 Mod Registry & Schedule Integration
# ---------------------------------------------------------------------------

struct SandboxedModEntry(Copyable, Movable):
    var mod_id: String
    var stage: Int
    var system_name: String
    var plugin_tag: String
    var entry_export: String
    var vm: ModSandboxVm
    var exposed_comp_tids: List[Int]
    var active: Bool
    var steps_executed: Int
    var last_trap: Int
    var swap_count: Int

    def __init__(
        out self,
        mod_id: String,
        stage: Int,
        system_name: String,
        plugin_tag: String,
        entry_export: String,
        var vm: ModSandboxVm,
        exposed_comp_tids: List[Int],
    ):
        self.mod_id = mod_id
        self.stage = stage
        self.system_name = system_name
        self.plugin_tag = plugin_tag
        self.entry_export = entry_export
        self.vm = vm^
        self.exposed_comp_tids = exposed_comp_tids.copy()
        self.active = True
        self.steps_executed = 0
        self.last_trap = TRAP_NONE
        self.swap_count = 0

    def __init__(out self, *, copy: Self):
        self.mod_id = copy.mod_id
        self.stage = copy.stage
        self.system_name = copy.system_name
        self.plugin_tag = copy.plugin_tag
        self.entry_export = copy.entry_export
        self.vm = copy.vm.copy()
        self.exposed_comp_tids = copy.exposed_comp_tids.copy()
        self.active = copy.active
        self.steps_executed = copy.steps_executed
        self.last_trap = copy.last_trap
        self.swap_count = copy.swap_count


struct ModSandboxRegistryResource(Resource, Movable):
    """Engine resource hosting live sandboxed Wasm32 mod VMs scheduled inside `Schedule`.

    Drains per-tick `ui_labels`, `emitted_event_records`, and `log_messages` out of active VMs
    every tick so long-running mods never hit the 512-item `TRAP_BOUNDS` queue cap.
    """
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.app.ModSandboxRegistryResource")
    var entries: List[SandboxedModEntry]
    var drained_ui_labels: List[ModUiLabelCmd]
    var drained_event_records: List[ModEventRecord]
    var drained_log_messages: List[String]
    var total_ui_labels_drained: Int
    var total_events_drained: Int
    var total_logs_drained: Int

    def __init__(out self):
        self.entries = List[SandboxedModEntry]()
        self.drained_ui_labels = List[ModUiLabelCmd]()
        self.drained_event_records = List[ModEventRecord]()
        self.drained_log_messages = List[String]()
        self.total_ui_labels_drained = 0
        self.total_events_drained = 0
        self.total_logs_drained = 0

    def find_index(self, mod_id: String) -> Int:
        for i in range(len(self.entries)):
            if self.entries[i].mod_id == mod_id:
                return i
        return -1

    def drain_entry_outputs(mut self, mod_idx: Int):
        """Drains pending UI label, event, and log queues from `entries[mod_idx]` into bounded host sinks."""
        if mod_idx < 0 or mod_idx >= len(self.entries):
            return
        ref vm = self.entries[mod_idx].vm
        var n_ui = len(vm.ui_labels)
        if n_ui > 0:
            self.total_ui_labels_drained += n_ui
            if len(self.drained_ui_labels) + n_ui > 512:
                self.drained_ui_labels.clear()
            for i in range(n_ui):
                self.drained_ui_labels.append(vm.ui_labels[i].copy())
            vm.ui_labels.clear()
        var n_ev = len(vm.emitted_event_records)
        if n_ev > 0:
            self.total_events_drained += n_ev
            if len(self.drained_event_records) + n_ev > 1024:
                self.drained_event_records.clear()
            for i in range(n_ev):
                self.drained_event_records.append(vm.emitted_event_records[i])
            vm.emitted_event_records.clear()
            vm.emitted_events.clear()
        elif len(vm.emitted_events) > 0:
            vm.emitted_events.clear()
        var n_log = len(vm.log_messages)
        if n_log > 0:
            self.total_logs_drained += n_log
            if len(self.drained_log_messages) + n_log > 512:
                self.drained_log_messages.clear()
            for i in range(n_log):
                self.drained_log_messages.append(vm.log_messages[i])
            vm.log_messages.clear()

    def drain_all_outputs(mut self):
        """Drains output queues from every registered sandboxed mod VM."""
        for i in range(len(self.entries)):
            self.drain_entry_outputs(i)


struct PodSchemaRegistryResource(Resource, Movable):
    """Host-resident registry of POD component schemas registered by gameplay `.so` plugins and
    enforced by `ModSandboxVm` host field-type validation."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.app.PodSchemaRegistryResource")
    var schemas: List[PodComponentSchema]
    var unknown_bags: List[UnknownFieldBag]
    var epoch: UInt64
    var refusal_count: Int
    var last_refusal: String
    var migration_count: Int
    var last_migrated_entities: Int

    def __init__(out self):
        self.schemas = List[PodComponentSchema]()
        self.unknown_bags = List[UnknownFieldBag]()
        self.epoch = 0
        self.refusal_count = 0
        self.last_refusal = ""
        self.migration_count = 0
        self.last_migrated_entities = 0

    def _refuse(mut self, reason: String) -> Bool:
        self.refusal_count += 1
        self.last_refusal = reason
        return False

    def find_schema(self, name: String) -> Int:
        for i in range(len(self.schemas)):
            if self.schemas[i].name == name:
                return i
        return -1

    def migrate_schema_in_world(
        mut self, mut world: World, schema: PodComponentSchema
    ) -> Int:
        """Registers `schema` or live-migrates an existing POD schema by field name, kind, and size
        across all live entities in `world`. Returns the component `type_id`, or `-1` on refusal."""
        if not schema.validate():
            _ = self._refuse("invalid POD schema '" + schema.name + "'")
            return -1
        var idx = self.find_schema(schema.name)
        if idx >= 0:
            ref old = self.schemas[idx]
            if old.matches_layout(schema):
                return world.register_pod_component(
                    schema.component_hash, schema.byte_size, schema.alignment, schema.storage_mode
                )
            if old.storage_mode != schema.storage_mode:
                _ = self._refuse(
                    "POD schema '" + schema.name + "' changed storage mode (table <-> sparse)"
                )
                return -1
            var tid = world.find_component_by_hash(schema.component_hash)
            if tid < 0:
                tid = world.register_pod_component(
                    schema.component_hash, schema.byte_size, schema.alignment, schema.storage_mode
                )
                if tid < 0:
                    _ = self._refuse("failed to register migrated POD schema '" + schema.name + "'")
                    return -1
            else:
                var src_offs = List[Int]()
                var dst_offs = List[Int]()
                var f_sizes = List[Int]()
                for ni in range(len(schema.fields)):
                    ref nf = schema.fields[ni]
                    for oi in range(len(old.fields)):
                        ref of = old.fields[oi]
                        if of.name == nf.name and of.kind == nf.kind and of.size == nf.size:
                            src_offs.append(of.offset)
                            dst_offs.append(nf.offset)
                            f_sizes.append(nf.size)
                            break
                var moved = world.migrate_pod_component(
                    tid, schema.byte_size, schema.alignment, src_offs, dst_offs, f_sizes
                )
                if moved < 0:
                    _ = self._refuse("live POD migration failed for '" + schema.name + "'")
                    return -1
                self.migration_count += 1
                self.last_migrated_entities = moved
            self.schemas[idx] = schema.copy()
            self.epoch += 1
            return tid

        for i in range(len(self.schemas)):
            if (
                self.schemas[i].component_hash == schema.component_hash
                or self.schemas[i].schema_fourcc == schema.schema_fourcc
            ):
                _ = self._refuse(
                    "POD schema '" + schema.name + "' collides with '" + self.schemas[i].name + "'"
                )
                return -1
        var tid = world.register_pod_component(
            schema.component_hash, schema.byte_size, schema.alignment, schema.storage_mode
        )
        if tid < 0:
            _ = self._refuse("POD component '" + schema.name + "' conflicted with World component table")
            return -1
        self.schemas.append(schema.copy())
        self.unknown_bags.append(UnknownFieldBag())
        self.epoch += 1
        return tid

    def register_schema(mut self, schema: PodComponentSchema) -> Bool:
        """Registers `schema`; refusals bump `refusal_count` and set `last_refusal` so the hot-reload
        host can roll back a plugin whose schemas were refused."""
        if not schema.validate():
            return self._refuse("invalid POD schema '" + schema.name + "'")
        var idx = self.find_schema(schema.name)
        if idx >= 0:
            if self.schemas[idx].matches_layout(schema):
                return True
            return self._refuse(
                "POD schema '" + schema.name + "' changed layout (live components keep the old layout)"
            )
        for i in range(len(self.schemas)):
            if (
                self.schemas[i].component_hash == schema.component_hash
                or self.schemas[i].schema_fourcc == schema.schema_fourcc
            ):
                return self._refuse(
                    "POD schema '" + schema.name + "' collides with '" + self.schemas[i].name + "'"
                )
        self.schemas.append(schema.copy())
        self.unknown_bags.append(UnknownFieldBag())
        self.epoch += 1
        return True

    def set_unknown_bag(mut self, schema_name: String, bag: UnknownFieldBag):
        var idx = self.find_schema(schema_name)
        if idx >= 0:
            while len(self.unknown_bags) <= idx:
                self.unknown_bags.append(UnknownFieldBag())
            self.unknown_bags[idx] = bag.copy()


struct ModUiOverlayResource(Resource, Movable):
    """Per-frame UI overlay sink fed by `ModHostBridgePlugin` from sandboxed Wasm32 mods."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.app.ModUiOverlayResource")
    var labels: List[ModUiLabelCmd]
    var total_labels_received: Int
    var frame_epoch: UInt64

    def __init__(out self):
        self.labels = List[ModUiLabelCmd]()
        self.total_labels_received = 0
        self.frame_epoch = 0


struct ModEventsResource(Resource, Movable):
    """Double-buffered ECS `Events[ModEventRecord]` channel fed by `ModHostBridgePlugin`."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.app.ModEventsResource")
    var events: Events[ModEventRecord]

    def __init__(out self):
        self.events = Events[ModEventRecord]()


struct ModHostBridgeStateResource(Resource, Movable):
    """Tracks per-frame host bridge drain metrics and recent mod log messages."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.app.ModHostBridgeStateResource")
    var echo_to_logger: Bool
    var total_labels_forwarded: Int
    var total_events_forwarded: Int
    var total_logs_forwarded: Int
    var recent_logs: List[String]

    def __init__(out self, echo_to_logger: Bool = True):
        self.echo_to_logger = echo_to_logger
        self.total_labels_forwarded = 0
        self.total_events_forwarded = 0
        self.total_logs_forwarded = 0
        self.recent_logs = List[String]()


def _swap_mod_events_hook(res_ptr: Pointer[Resources, MutAnyOrigin]):
    var ev_opt = res_ptr[unsafe_offset=0].get_ptr_mut[ModEventsResource]()
    if ev_opt:
        ev_opt.value()[unsafe_offset=0].events.swap_buffers()


def _sys_mod_host_bridge_drain(
    _world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref resources = res_ptr[unsafe_offset=0]
    var reg_opt = resources.get_ptr_mut[ModSandboxRegistryResource]()
    if not reg_opt:
        return
    ref reg = reg_opt.value()[unsafe_offset=0]
    # Flush this frame's VM output queues into reg.drained_* first
    reg.drain_all_outputs()

    var ov_opt = resources.get_ptr_mut[ModUiOverlayResource]()
    var ev_opt = resources.get_ptr_mut[ModEventsResource]()
    var st_opt = resources.get_ptr_mut[ModHostBridgeStateResource]()

    if ov_opt:
        ref ov = ov_opt.value()[unsafe_offset=0]
        ov.labels.clear()
        ov.frame_epoch += 1
        var n_ui = len(reg.drained_ui_labels)
        for i in range(n_ui):
            ov.labels.append(reg.drained_ui_labels[i].copy())
        ov.total_labels_received += n_ui
        if st_opt:
            st_opt.value()[unsafe_offset=0].total_labels_forwarded += n_ui
        reg.drained_ui_labels.clear()

    if ev_opt:
        ref ev = ev_opt.value()[unsafe_offset=0]
        var n_ev = len(reg.drained_event_records)
        for i in range(n_ev):
            _ = ev.events.send(reg.drained_event_records[i])
        if st_opt:
            st_opt.value()[unsafe_offset=0].total_events_forwarded += n_ev
        reg.drained_event_records.clear()

    if st_opt:
        ref st = st_opt.value()[unsafe_offset=0]
        var n_log = len(reg.drained_log_messages)
        if n_log > 0:
            if len(st.recent_logs) + n_log > 512:
                st.recent_logs.clear()
            for i in range(n_log):
                var msg = reg.drained_log_messages[i]
                if st.echo_to_logger:
                    log_info(LOG_SIM, "[mod] " + msg)
                st.recent_logs.append(msg)
            st.total_logs_forwarded += n_log
            reg.drained_log_messages.clear()


struct ModHostBridgePlugin(EnginePlugin, Copyable, Movable):
    """Engine plugin that drains `ModSandboxRegistryResource` (`drained_ui_labels`,
    `drained_event_records`, `drained_log_messages`) into `ModUiOverlayResource`,
    `ModEventsResource` (`Events[ModEventRecord]`), and Flint's logger each frame."""
    var stage: Int
    var echo_to_logger: Bool

    def __init__(out self, stage: Int = STAGE_POST_UPDATE, echo_to_logger: Bool = True):
        self.stage = stage
        self.echo_to_logger = echo_to_logger

    def build(self, mut app: EngineApp):
        if not app.resources.has[ModSandboxRegistryResource]():
            app.resources.insert[ModSandboxRegistryResource](ModSandboxRegistryResource())
        if not app.resources.has[ModUiOverlayResource]():
            app.resources.insert[ModUiOverlayResource](ModUiOverlayResource())
        if not app.resources.has[ModEventsResource]():
            app.resources.insert[ModEventsResource](ModEventsResource())
        if not app.resources.has[ModHostBridgeStateResource]():
            app.resources.insert[ModHostBridgeStateResource](
                ModHostBridgeStateResource(self.echo_to_logger)
            )
        app.add_event_swap_hook(_swap_mod_events_hook)
        var res_w = List[UInt64]()
        res_w.append(ModSandboxRegistryResource.RESOURCE_ID)
        res_w.append(ModUiOverlayResource.RESOURCE_ID)
        res_w.append(ModEventsResource.RESOURCE_ID)
        res_w.append(ModHostBridgeStateResource.RESOURCE_ID)
        _ = app.add_system(
            self.stage,
            "mod.host_bridge.drain",
            _sys_mod_host_bridge_drain,
            res_writes=res_w,
            plugin_tag="mod:host_bridge",
        )


def _sys_run_sandboxed_mod(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    mod_idx: Int,
):
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var reg_opt = resources.get_ptr_mut[ModSandboxRegistryResource]()
    if not reg_opt:
        return
    ref reg = reg_opt.value()[unsafe_offset=0]
    if mod_idx < 0 or mod_idx >= len(reg.entries):
        return
    if not reg.entries[mod_idx].active or not reg.entries[mod_idx].vm.wasm_loaded:
        return
    # Drain previous tick's UI labels, events, and log lines before running this tick
    # so active mods never hit the 512-item TRAP_BOUNDS cap across long sessions.
    reg.drain_entry_outputs(mod_idx)
    ref entry = reg.entries[mod_idx]
    var ps_opt = resources.get_ptr[PodSchemaRegistryResource]()
    if ps_opt:
        entry.vm.sync_pod_schemas(ps_opt.value()[unsafe_offset=0].schemas)
    var ft_opt = resources.get_ptr[FrameTime]()
    if ft_opt:
        entry.vm.host_time_sec = ft_opt.value()[unsafe_offset=0].elapsed_seconds
    entry.last_trap = entry.vm.call_export_with_world(
        entry.entry_export, world, entry.exposed_comp_tids
    )
    entry.steps_executed += 1


# ---------------------------------------------------------------------------
# EnginePlugin, AppConfig, and EngineApp
# ---------------------------------------------------------------------------

comptime EventSwapFn = def(Pointer[Resources, MutAnyOrigin]) thin -> None


struct AppConfig(Copyable, Movable):
    var title: String
    var headless: Bool
    var worker_threads: Int
    var fixed_hz: Float32
    var max_fixed_steps_per_frame: Int
    var default_frame_dt: Float32
    var max_frame_dt: Float32
    var enable_profiler: Bool
    var profile_path: String
    var enable_crash_handler: Bool
    var rng_seed: UInt64

    def __init__(
        out self,
        title: String = "Flint v5 EngineApp",
        headless: Bool = True,
        worker_threads: Int = -1,
        fixed_hz: Float32 = 60.0,
        max_fixed_steps_per_frame: Int = 8,
        default_frame_dt: Float32 = Float32(1.0 / 60.0),
        max_frame_dt: Float32 = Float32(0.1),
        enable_profiler: Bool = False,
        profile_path: String = "",
        enable_crash_handler: Bool = False,
        rng_seed: UInt64 = 0x5EED5EED5EED5EED,
    ):
        self.title = title
        self.headless = headless
        self.worker_threads = default_worker_count() if worker_threads < 0 else worker_threads
        self.fixed_hz = max(Float32(1.0), fixed_hz) if isfinite(fixed_hz) else Float32(60.0)
        self.max_fixed_steps_per_frame = max_fixed_steps_per_frame
        self.default_frame_dt = (
            max(Float32(0.0), default_frame_dt) if isfinite(default_frame_dt) else Float32(1.0 / 60.0)
        )
        self.max_frame_dt = (
            max(Float32(0.001), max_frame_dt) if isfinite(max_frame_dt) else Float32(0.1)
        )
        self.enable_profiler = enable_profiler
        self.profile_path = profile_path
        self.enable_crash_handler = enable_crash_handler
        self.rng_seed = rng_seed


trait EnginePlugin:
    """Modular plugin installing components, resources, and scheduled systems into an `EngineApp`."""
    def build(self, mut app: EngineApp):
        ...


comptime _NET_CONFIG_RESOURCE_ID: UInt64 = comp_hash64("flint.net.NetConfigResource")
comptime _ROLLBACK_DRIVER_RESOURCE_ID: UInt64 = comp_hash64("flint.net.RollbackDriverResource")


struct _RollbackDriverHeaderLayout(Copyable, ImplicitlyCopyable, Movable):
    """ABI-compatible prefix view of `flint.net.plugin.RollbackDriverResource` (`enabled`,
    `auto_capture`, `stall_this_frame`) so `EngineApp.step_one_frame` clamps `due_steps = 0`
    on multi-step hitches while stalled without a circular import (`#092`)."""
    var enabled: Bool
    var auto_capture: Bool
    var stall_this_frame: Bool


struct _NetConfigClockLayout(Copyable, ImplicitlyCopyable, Movable):
    """Exact ABI-compatible layout view of `flint.net.plugin.NetConfigResource` so
    `EngineApp.step_one_frame` honours `clock_time_scale` & `clock_step_delta` without
    introducing a circular import with `flint.net.plugin`."""
    var mode: Int
    var max_entities: Int
    var max_clients: Int
    var world_bounds: Float32
    var chunk_size: Float32
    var tick_hz: Float64
    var snapshot_phase: Float64
    var snapshot_due: Bool
    var now_ms: Float64
    var local_peer_id: Int
    var last_server_tick: UInt16
    var packets_sent: UInt64
    var packets_received: UInt64
    var interp_delay_ms: Float64
    var input_redundancy: Int
    var predict_owned_entities: Bool
    var use_replication_graph: Bool
    var clock_time_scale: Float32
    var clock_step_delta: Int


struct EngineApp(Movable):
    """Unified Flint v5 Engine Application hosting `World`, `Resources`, `Schedule`, and `JobPool`."""
    var config: AppConfig
    var world: World
    var resources: Resources
    var schedule: Schedule
    var pool: JobPool
    var commands: ParallelCommands
    var event_swap_hooks: List[EventSwapFn]
    var profiler: ProfileTimeline
    var frame_arenas: FrameArenas
    var last_budget_breaches: List[Int]
    var last_stage_ms: Array[Float32, NUM_SCHEDULE_STAGES]
    var crash_handler_installed: Bool
    var started: Bool
    var shut_down: Bool
    var _zone_rss_mb: Int
    var _zone_frame_time: Int
    var _last_rss_sample_ns: UInt64
    var _flight_recorder_cadence: Int
    var _flight_recorder_updates: Int
    var _step_frame_counter: Int

    def __init__(out self, var config: AppConfig = AppConfig()):
        var fixed_hz = config.fixed_hz
        var max_steps = config.max_fixed_steps_per_frame
        var rng_seed = config.rng_seed
        self.config = config^
        self.world = World()
        self.resources = Resources()
        self.schedule = Schedule()
        self.pool = JobPool()
        self.commands = ParallelCommands()
        self.event_swap_hooks = List[EventSwapFn]()
        self.profiler = ProfileTimeline()
        self.frame_arenas = FrameArenas(2)
        self.last_budget_breaches = List[Int]()
        self.last_stage_ms = Array[Float32, NUM_SCHEDULE_STAGES](fill=Float32(0.0))
        self.crash_handler_installed = False
        self.started = False
        self.shut_down = False
        self._zone_rss_mb = ZONE_NONE
        self._zone_frame_time = ZONE_NONE
        self._last_rss_sample_ns = UInt64(0)
        self._flight_recorder_cadence = 30
        self._flight_recorder_updates = 0
        self._step_frame_counter = 0
        self.resources.insert[FixedTime](FixedTime(fixed_hz, max_steps))
        self.resources.insert[FrameTime](FrameTime())
        self.resources.insert[WorldTickSyncResource](WorldTickSyncResource())
        self.resources.insert[TimeControl](TimeControl())
        self.resources.insert[RngResource](RngResource(rng_seed))
        self.resources.insert[QueryCache](QueryCache())

    def __deinit__(deinit self):
        if self.profiler.active:
            self.profiler.finish()
        self.pool.stop()

    def add_plugin[P: EnginePlugin](mut self, plugin: P):
        plugin.build(self)

    def insert_resource[R: Resource](mut self, var resource: R):
        self.resources.insert[R](resource^)

    def register_component[C: Component](mut self) -> Int:
        return self.world.register_component[C]()

    def add_event_swap_hook(mut self, hook: EventSwapFn):
        """Registers an automatic per-frame `Events` buffer swap callback invoked after `STAGE_LAST`."""
        self.event_swap_hooks.append(hook)

    def register_profiler_zone(mut self, name: String) -> Int:
        """Dynamically registers a custom profiler zone on this app's `ProfileTimeline`."""
        return self.profiler.register_zone(name)

    def add_system(
        mut self,
        stage: Int,
        name: String,
        fn_ptr: SystemFn,
        reads: ComponentBitSet = ComponentBitSet(),
        writes: ComponentBitSet = ComponentBitSet(),
        exclusive: Bool = False,
        user_ctx: Int = 0,
        after_system_id: Int = -1,
        res_reads: List[UInt64] = List[UInt64](),
        res_writes: List[UInt64] = List[UInt64](),
        parallel: Bool = False,
        run_when_paused: Bool = False,
        plugin_tag: String = "",
    ) -> Int:
        """Adds a system (see `Schedule.add_system`); it gets a profiler zone named after it."""
        var zone = self.profiler.register_zone(name)
        return self.schedule.add_system(
            stage,
            name,
            fn_ptr,
            reads,
            writes,
            exclusive,
            user_ctx,
            after_system_id,
            res_reads,
            res_writes,
            parallel,
            run_when_paused,
            zone,
            plugin_tag,
        )

    def replace_system(
        mut self,
        stage: Int,
        name: String,
        fn_ptr: SystemFn,
        reads: ComponentBitSet = ComponentBitSet(),
        writes: ComponentBitSet = ComponentBitSet(),
        exclusive: Bool = False,
        user_ctx: Int = 0,
        res_reads: List[UInt64] = List[UInt64](),
        res_writes: List[UInt64] = List[UInt64](),
        parallel: Bool = False,
        run_when_paused: Bool = False,
        plugin_tag: String = "",
        preserve_access: Bool = False,
    ) -> Int:
        """Replaces an existing system in-place in `Schedule` without disrupting ordering edges."""
        var zone = self.profiler.register_zone(name)
        return self.schedule.replace_system(
            stage,
            name,
            fn_ptr,
            reads,
            writes,
            exclusive,
            user_ctx,
            res_reads,
            res_writes,
            parallel,
            run_when_paused,
            zone,
            plugin_tag,
            preserve_access,
        )

    def remove_system(mut self, stage: Int, name: String) -> Bool:
        return self.schedule.remove_system(stage, name)

    def remove_plugin_systems(mut self, plugin_tag: String) -> Int:
        return self.schedule.remove_plugin_systems(plugin_tag)

    def register_sandboxed_mod(
        mut self,
        mod_id: String,
        stage: Int,
        var manifest: ModManifest,
        wasm_bytes: List[UInt8],
        entry_export: String = "on_step",
        reads: ComponentBitSet = ComponentBitSet(),
        writes: ComponentBitSet = ComponentBitSet(),
        exposed_comp_tids: List[Int] = List[Int](),
        secret_key: String = "",
        exclusive: Bool = False,
        allow_unsigned: Bool = False,
        ed25519_public_key_hex: String = "",
    ) raises -> Int:
        """Loads a sandboxed Wasm32 mod and schedules it inside `Schedule`'s parallel conflict DAG."""
        if not self.resources.has[ModSandboxRegistryResource]():
            self.resources.insert[ModSandboxRegistryResource](ModSandboxRegistryResource())
        var vm = ModSandboxVm(manifest^)
        vm.load_wasm(
            wasm_bytes,
            secret_key,
            allow_unsigned=allow_unsigned,
            ed25519_public_key_hex=ed25519_public_key_hex,
        )
        ref reg = self.resources.get_ptr_mut[ModSandboxRegistryResource]().value()[unsafe_offset=0]
        var sys_name = "mod." + mod_id + "." + entry_export
        var ptag = "mod:" + mod_id
        var existing = reg.find_index(mod_id)
        var mod_idx: Int
        if existing >= 0:
            mod_idx = existing
            reg.entries[mod_idx].vm = vm^
            reg.entries[mod_idx].stage = stage
            reg.entries[mod_idx].system_name = sys_name
            reg.entries[mod_idx].entry_export = entry_export
            reg.entries[mod_idx].exposed_comp_tids = exposed_comp_tids.copy()
            reg.entries[mod_idx].active = True
            reg.entries[mod_idx].last_trap = TRAP_NONE
        else:
            mod_idx = len(reg.entries)
            reg.entries.append(
                SandboxedModEntry(
                    mod_id, stage, sys_name, ptag, entry_export, vm^, exposed_comp_tids
                )
            )
        var res_w = List[UInt64]()
        res_w.append(ModSandboxRegistryResource.RESOURCE_ID)
        var res_r = List[UInt64]()
        res_r.append(FrameTime.RESOURCE_ID)
        res_r.append(PodSchemaRegistryResource.RESOURCE_ID)
        if self.schedule.has_system(stage, sys_name):
            return self.replace_system(
                stage,
                sys_name,
                _sys_run_sandboxed_mod,
                reads=reads,
                writes=writes,
                exclusive=exclusive,
                user_ctx=mod_idx,
                res_reads=res_r,
                res_writes=res_w,
                plugin_tag=ptag,
            )
        return self.add_system(
            stage,
            sys_name,
            _sys_run_sandboxed_mod,
            reads=reads,
            writes=writes,
            exclusive=exclusive,
            user_ctx=mod_idx,
            res_reads=res_r,
            res_writes=res_w,
            plugin_tag=ptag,
        )

    def hot_swap_mod(
        mut self,
        mod_id: String,
        var manifest: ModManifest,
        wasm_bytes: List[UInt8],
        entry_export: String = "on_step",
        secret_key: String = "",
        allow_unsigned: Bool = False,
        ed25519_public_key_hex: String = "",
    ) raises -> Bool:
        """Atomically validates & hot-swaps a live sandboxed Wasm32 mod via `Schedule.replace_system`."""
        var reg_opt = self.resources.get_ptr_mut[ModSandboxRegistryResource]()
        if not reg_opt:
            return False
        ref reg = reg_opt.value()[unsafe_offset=0]
        var idx = reg.find_index(mod_id)
        if idx < 0:
            return False
        # Validate signature & Wasm32 module BEFORE mutating live registry/schedule.
        var next_vm = ModSandboxVm(manifest^)
        next_vm.load_wasm(
            wasm_bytes,
            secret_key,
            allow_unsigned=allow_unsigned,
            ed25519_public_key_hex=ed25519_public_key_hex,
        )
        var stage = reg.entries[idx].stage
        var sys_name = reg.entries[idx].system_name
        var ptag = reg.entries[idx].plugin_tag
        reg.entries[idx].vm = next_vm^
        reg.entries[idx].entry_export = entry_export
        reg.entries[idx].active = True
        reg.entries[idx].last_trap = TRAP_NONE
        reg.entries[idx].swap_count += 1
        var sid = self.replace_system(
            stage,
            sys_name,
            _sys_run_sandboxed_mod,
            user_ctx=idx,
            plugin_tag=ptag,
            preserve_access=True,
        )
        return sid >= 0

    def unload_sandboxed_mod(mut self, mod_id: String) -> Int:
        """Removes all scheduled systems for `mod_id` via `Schedule.remove_plugin_systems`."""
        var reg_opt = self.resources.get_ptr_mut[ModSandboxRegistryResource]()
        if reg_opt:
            ref reg = reg_opt.value()[unsafe_offset=0]
            var idx = reg.find_index(mod_id)
            if idx >= 0:
                reg.entries[idx].active = False
        return self.remove_plugin_systems("mod:" + mod_id)

    def get_sandboxed_mod_entry(self, mod_id: String) -> Optional[Pointer[SandboxedModEntry, ImmutAnyOrigin]]:
        var reg_opt = self.resources.get_ptr[ModSandboxRegistryResource]()
        if not reg_opt:
            return None
        ref reg = reg_opt.value()[unsafe_offset=0]
        var idx = reg.find_index(mod_id)
        if idx < 0:
            return None
        return Pointer[SandboxedModEntry, ImmutAnyOrigin](
            unsafe_from_address=Int(Pointer(to=reg.entries[idx]))
        )

    def has_system(self, stage: Int, name: String) -> Bool:
        """Returns True if a system named `name` is registered in `stage`."""
        return self.schedule.has_system(stage, name)

    def find_system_id(self, stage: Int, name: String) -> Int:
        """Returns the ID of the first system matching `name` in `stage`, or `-1`."""
        return self.schedule.find_system_id(stage, name)

    def order_before_name(mut self, stage: Int, system_id: Int, target_name: String):
        """Declares that `system_id` runs before any system named `target_name` in `stage`."""
        self.schedule.order_before_name(stage, system_id, target_name)

    def order_after_name(mut self, stage: Int, system_id: Int, target_name: String):
        """Declares that `system_id` runs after any system named `target_name` in `stage`."""
        self.schedule.order_after_name(stage, system_id, target_name)

    def add_system_before_name(
        mut self,
        stage: Int,
        name: String,
        before_name: String,
        fn_ptr: SystemFn,
        reads: ComponentBitSet = ComponentBitSet(),
        writes: ComponentBitSet = ComponentBitSet(),
        exclusive: Bool = False,
        user_ctx: Int = 0,
        after_system_id: Int = -1,
        res_reads: List[UInt64] = List[UInt64](),
        res_writes: List[UInt64] = List[UInt64](),
        parallel: Bool = False,
        run_when_paused: Bool = False,
    ) -> Int:
        """Adds a system ordered before any system named `before_name` in `stage`."""
        var zone = self.profiler.register_zone(name)
        return self.schedule.add_system_before_name(
            stage,
            name,
            before_name,
            fn_ptr,
            reads,
            writes,
            exclusive,
            user_ctx,
            after_system_id,
            res_reads,
            res_writes,
            parallel,
            run_when_paused,
            zone,
        )

    def add_system_after_name(
        mut self,
        stage: Int,
        name: String,
        after_name: String,
        fn_ptr: SystemFn,
        reads: ComponentBitSet = ComponentBitSet(),
        writes: ComponentBitSet = ComponentBitSet(),
        exclusive: Bool = False,
        user_ctx: Int = 0,
        after_system_id: Int = -1,
        res_reads: List[UInt64] = List[UInt64](),
        res_writes: List[UInt64] = List[UInt64](),
        parallel: Bool = False,
        run_when_paused: Bool = False,
    ) -> Int:
        """Adds a system ordered after any system named `after_name` in `stage`."""
        var zone = self.profiler.register_zone(name)
        return self.schedule.add_system_after_name(
            stage,
            name,
            after_name,
            fn_ptr,
            reads,
            writes,
            exclusive,
            user_ctx,
            after_system_id,
            res_reads,
            res_writes,
            parallel,
            run_when_paused,
            zone,
        )

    # ---- Pause / time scale ----

    def pause(mut self):
        var tc = self.resources.get_ptr_mut[TimeControl]()
        if tc:
            tc.value()[unsafe_offset=0].paused = True

    def resume(mut self):
        var tc = self.resources.get_ptr_mut[TimeControl]()
        if tc:
            tc.value()[unsafe_offset=0].paused = False
            tc.value()[unsafe_offset=0].pending_steps = 0

    def is_paused(self) -> Bool:
        var tc = self.resources.get_ptr[TimeControl]()
        return tc.value()[unsafe_offset=0].paused if tc else False

    def set_time_scale(mut self, scale: Float32):
        var tc = self.resources.get_ptr_mut[TimeControl]()
        if tc:
            tc.value()[unsafe_offset=0].set_time_scale(scale)

    def request_step(mut self, frames: Int = 1):
        """While paused, advance exactly one fixed tick (and run `STAGE_UPDATE`) per frame for `frames` frames."""
        var tc = self.resources.get_ptr_mut[TimeControl]()
        if tc:
            tc.value()[unsafe_offset=0].request_step(frames)

    @always_inline
    def _profiler_addr(self) -> Int:
        return self.profiler.handle.address if self.profiler.active else 0

    @always_inline
    def _net_config_clock_ptr_mut(mut self) -> Optional[Pointer[_NetConfigClockLayout, MutAnyOrigin]]:
        var idx = self.resources.find_index(_NET_CONFIG_RESOURCE_ID)
        if idx < 0:
            return None
        if self.resources.slots[idx].byte_size != size_of[_NetConfigClockLayout]() or self.resources.slots[idx].ptr == 0:
            return None
        return Pointer[_NetConfigClockLayout, MutAnyOrigin](unsafe_from_address=self.resources.slots[idx].ptr)

    @always_inline
    def _rollback_driver_stalled(self) -> Bool:
        var idx = self.resources.find_index(_ROLLBACK_DRIVER_RESOURCE_ID)
        if idx < 0:
            return False
        if (
            self.resources.slots[idx].byte_size < size_of[_RollbackDriverHeaderLayout]()
            or self.resources.slots[idx].ptr == 0
        ):
            return False
        ref hdr = Pointer[_RollbackDriverHeaderLayout, ImmutAnyOrigin](
            unsafe_from_address=self.resources.slots[idx].ptr
        )[unsafe_offset=0]
        return hdr.stall_this_frame

    def startup(mut self):
        if self.started:
            return
        if self.config.enable_crash_handler and not self.crash_handler_installed:
            self.crash_handler_installed = install_crash_handler(self.config.title)
        if self._zone_rss_mb == ZONE_NONE:
            self._zone_rss_mb = self.profiler.register_zone("RSS_MB")
        if self._zone_frame_time == ZONE_NONE:
            self._zone_frame_time = self.profiler.register_zone("FrameTime_us")
        if self.config.enable_profiler and not self.profiler.active:
            _ = self.profiler.start(self.config.profile_path, overlay=not self.config.headless)
        _ = self.pool.allocate()
        if self.config.worker_threads > 0:
            _ = self.pool.start(self.config.worker_threads)
        self.schedule.compile_all()
        var paddr = self._profiler_addr()
        self.schedule.run_stage(
            STAGE_STARTUP, self.world, self.resources, self.pool, self.commands, paddr
        )
        self.world.flush_commands(self.commands)
        self.started = True

    @always_inline
    def _observe_tick_sync(mut self):
        var sync_opt = self.resources.get_ptr_mut[WorldTickSyncResource]()
        if sync_opt:
            sync_opt.value()[unsafe_offset=0].observe(self.world.current_tick)

    def step_one_frame(mut self, frame_dt: Float32):
        if not self.started:
            self.startup()

        self._observe_tick_sync()

        # Rotate per-frame bump arena, reset worker TLS scratch arenas at frame barrier, & check memory budgets
        self.frame_arenas.begin(self.frame_arenas.next_slot())
        _ = self.pool.barrier_reset_scratch()
        self.last_budget_breaches = memory_check_budgets()
        for si in range(NUM_SCHEDULE_STAGES):
            self.last_stage_ms[si] = Float32(0.0)

        if self.profiler.active:
            self.profiler.begin_frame()
        var paddr = self._profiler_addr()

        var safe_frame_dt = frame_dt if isfinite(frame_dt) else Float32(0.0)
        var safe_max_dt = self.config.max_frame_dt if isfinite(self.config.max_frame_dt) else Float32(0.1)
        var clamped_dt = max(Float32(0.0), min(safe_max_dt, safe_frame_dt))

        # Game time: scaled by `TimeControl.time_scale`; zero while paused, except a requested
        # single step, which advances exactly one fixed tick.
        var game_dt = clamped_dt
        var update_paused = False
        var force_one_tick = False
        var tc_opt = self.resources.get_ptr_mut[TimeControl]()
        if tc_opt:
            ref tc = tc_opt.value()[unsafe_offset=0]
            tc.real_delta_seconds = clamped_dt
            tc.real_elapsed_seconds += Float64(clamped_dt)
            tc.stepping_this_frame = False
            if tc.paused:
                if tc.pending_steps > 0:
                    tc.pending_steps -= 1
                    tc.stepping_this_frame = True
                    force_one_tick = True
                game_dt = Float32(0.0)
            else:
                game_dt = clamped_dt * tc.time_scale
            update_paused = tc.update_stage_paused()

        if force_one_tick:
            var fix_ro = self.resources.get_ptr[FixedTime]()
            if fix_ro:
                game_dt = fix_ro.value()[unsafe_offset=0].dt
        if tc_opt:
            tc_opt.value()[unsafe_offset=0].game_elapsed_seconds += Float64(game_dt)

        var ft_opt = self.resources.get_ptr_mut[FrameTime]()
        if ft_opt:
            var ft_ptr = ft_opt.value()
            ft_ptr[unsafe_offset=0].delta_seconds = game_dt
            ft_ptr[unsafe_offset=0].elapsed_seconds += Float64(game_dt)
            ft_ptr[unsafe_offset=0].frame_index += 1

        var t_s0 = monotonic()
        self.schedule.run_stage(STAGE_FIRST, self.world, self.resources, self.pool, self.commands, paddr)
        self.world.flush_commands(self.commands)
        self._observe_tick_sync()
        var t_s1 = monotonic()
        self.last_stage_ms[STAGE_FIRST] = Float32(Float64(t_s1 - t_s0) * 1.0e-6)

        self.schedule.run_stage(STAGE_PRE_UPDATE, self.world, self.resources, self.pool, self.commands, paddr)
        self.world.flush_commands(self.commands)
        self._observe_tick_sync()
        var t_s2 = monotonic()
        self.last_stage_ms[STAGE_PRE_UPDATE] = Float32(Float64(t_s2 - t_s1) * 1.0e-6)

        var due_steps = 0
        var rb_stalled = self._rollback_driver_stalled()
        var fix_opt = self.resources.get_ptr_mut[FixedTime]()
        if fix_opt:
            if rb_stalled:
                # Force due_steps = 0 while RollbackDriverResource.stall_this_frame is active
                # so multi-step frame hitches never advance simulation while stalled (`#092`).
                var net_cfg_opt = self._net_config_clock_ptr_mut()
                if net_cfg_opt:
                    net_cfg_opt.value()[unsafe_offset=0].clock_step_delta = 0
                due_steps = 0
            elif force_one_tick:
                due_steps = 1
            else:
                var paced_dt = game_dt
                var net_step_delta = 0
                var net_cfg_opt = self._net_config_clock_ptr_mut()
                if net_cfg_opt:
                    ref ncfg = net_cfg_opt.value()[unsafe_offset=0]
                    if isfinite(ncfg.clock_time_scale) and ncfg.clock_time_scale > Float32(0.0):
                        var clamped_scale = max(Float32(0.25), min(Float32(4.0), ncfg.clock_time_scale))
                        paced_dt = paced_dt * clamped_scale
                    if ncfg.clock_step_delta != 0:
                        net_step_delta = max(-1, min(2, ncfg.clock_step_delta))
                        ncfg.clock_step_delta = 0
                due_steps = fix_opt.value()[unsafe_offset=0].advance_frame(paced_dt)
                if net_step_delta != 0 and game_dt > Float32(0.0):
                    var max_steps = max(1, fix_opt.value()[unsafe_offset=0].max_steps_per_frame)
                    due_steps = max(0, min(max_steps, due_steps + net_step_delta))

        for _ in range(due_steps):
            _ = self.world.advance_tick()
            self.schedule.run_stage(STAGE_FIXED_UPDATE, self.world, self.resources, self.pool, self.commands, paddr)
            self.world.flush_commands(self.commands)
            self._observe_tick_sync()
            var fp2 = self.resources.get_ptr_mut[FixedTime]()
            if fp2:
                fp2.value()[unsafe_offset=0].tick_count += 1
        var t_s3 = monotonic()
        self.last_stage_ms[STAGE_FIXED_UPDATE] = Float32(Float64(t_s3 - t_s2) * 1.0e-6)

        self.schedule.run_stage(
            STAGE_UPDATE, self.world, self.resources, self.pool, self.commands, paddr, update_paused
        )
        self.world.flush_commands(self.commands)
        self._observe_tick_sync()
        var t_s4 = monotonic()
        self.last_stage_ms[STAGE_UPDATE] = Float32(Float64(t_s4 - t_s3) * 1.0e-6)

        self.schedule.run_stage(STAGE_POST_UPDATE, self.world, self.resources, self.pool, self.commands, paddr)
        self.world.flush_commands(self.commands)
        var t_s5 = monotonic()
        self.last_stage_ms[STAGE_POST_UPDATE] = Float32(Float64(t_s5 - t_s4) * 1.0e-6)

        var post_update_tick = self.world.current_tick
        var sync_rst = self.resources.get_ptr_mut[WorldTickSyncResource]()
        if sync_rst:
            sync_rst.value()[unsafe_offset=0].reset()

        self.schedule.run_stage(STAGE_LAST, self.world, self.resources, self.pool, self.commands, paddr)
        self.world.flush_commands(self.commands)
        var t_s6 = monotonic()
        self.last_stage_ms[STAGE_LAST] = Float32(Float64(t_s6 - t_s5) * 1.0e-6)
        if self.world.current_tick < post_update_tick:
            self._observe_tick_sync()

        var res_ptr = Pointer[Resources, MutAnyOrigin](unsafe_from_address=Int(Pointer(to=self.resources)))
        for i in range(len(self.event_swap_hooks)):
            var hook = self.event_swap_hooks[i]
            hook(res_ptr)

        # Removed-component / despawn events stay readable for one frame after they happen.
        self.world.update_removal_events()
        _ = self.world.advance_tick()
        self._step_frame_counter += 1

        if self.profiler.active:
            var frame_us = Int64(Float64(clamped_dt) * 1_000_000.0 + 0.5)
            if self._zone_frame_time != ZONE_NONE:
                self.profiler.handle.record_counter(self._zone_frame_time, frame_us)
            var now_ns = UInt64(monotonic())
            if (
                self._zone_rss_mb != ZONE_NONE
                and (
                    self._last_rss_sample_ns == UInt64(0)
                    or (now_ns >= self._last_rss_sample_ns and (now_ns - self._last_rss_sample_ns) >= UInt64(1_000_000_000))
                )
            ):
                self._last_rss_sample_ns = now_ns
                var rss_mb = read_proc_statm_rss_mb()
                self.profiler.handle.record_counter(self._zone_rss_mb, Int64(rss_mb + 0.5))
            self.profiler.end_frame()
            var cad = max(1, self._flight_recorder_cadence)
            if self._step_frame_counter == 1 or (self._step_frame_counter % cad) == 0:
                update_crash_flight_recorder(self.profiler, 30)
                self._flight_recorder_updates += 1

    def shutdown(mut self):
        if self.shut_down:
            return
        if self.started:
            var paddr = self._profiler_addr()
            self.schedule.run_stage(
                STAGE_SHUTDOWN, self.world, self.resources, self.pool, self.commands, paddr
            )
            self.world.flush_commands(self.commands)
        if self.profiler.active:
            self.profiler.finish()
        self.pool.stop()
        self.shut_down = True

    def run(mut self, max_frames: Int = 0):
        """Runs startup, executes `max_frames` frames cleanly in headless/bounded mode, and shuts down."""
        self.startup()
        for _ in range(max(0, max_frames)):
            self.step_one_frame(self.config.default_frame_dt)
        self.shutdown()

    def run_realtime(mut self, max_frames: Int = 0, max_seconds: Float64 = 0.0):
        """Wall-clock `monotonic()` frame loop with automatic `max_frame_dt` clamping."""
        self.startup()
        var start_ns = monotonic()
        var last_ns = start_ns
        var frame = 0
        while True:
            if max_frames > 0 and frame >= max_frames:
                break
            var now_ns = monotonic()
            if max_seconds > 0.0 and Float64(now_ns - start_ns) * 1e-9 >= max_seconds:
                break
            var raw_dt = Float32(Float64(now_ns - last_ns) * 1e-9)
            last_ns = now_ns
            var safe_raw_dt = raw_dt if isfinite(raw_dt) else Float32(0.0)
            var safe_max_dt = self.config.max_frame_dt if isfinite(self.config.max_frame_dt) else Float32(0.1)
            var dt = min(safe_max_dt, max(Float32(0.0), safe_raw_dt))
            self.step_one_frame(dt)
            frame += 1
        self.shutdown()
