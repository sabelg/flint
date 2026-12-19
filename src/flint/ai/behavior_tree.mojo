"""Flat DFS Behavior Trees, Compensated Utility AI & SIMD8 Spatial Perception (`flint.ai.behavior_tree`, v5).

Implements:
1. `Blackboard`: zero-allocation typed simulation blackboard (`Float32`, `Int`, `Vec3`).
2. `UtilityAiScorer`: Dave Mark Infinite-Axis Utility System with response curves
   (`CURVE_LINEAR`, `CURVE_POLYNOMIAL`, `CURVE_LOGISTIC`, `CURVE_INVERSE`) and both
   geometric-mean (`(prod s_i)^(1/k)`) and `(1 - 1/k)` make-up score compensation.
3. Flat DFS pre-order `BehaviorTree` (`BtNode` with O(1) `subtree_skip` jumps,
   `Sequence`, `Selector`, `Parallel`, `Inverter`, `Cooldown`, `BlackboardCmp`,
   `UtilitySelect`, `Action`, and reactive `BT_ABORT_LOWER_PRIORITY` / `BT_ABORT_SELF`).
4. SoA 8-wide SIMD `SpatialPerception` combining `F8` vision-cone frustum culling,
   `PhysicsWorld.raycast` line-of-sight wall occlusion, and inverse-square acoustic hearing.
"""
from std.collections import List
from std.math import sqrt, abs, min, max, isfinite
from flint.ai.eqs import (
    CoverMap,
    CoverPoint,
    EQS_STATUS_DONE,
    EQS_STATUS_IDLE,
    EnvQuery,
    EnvQueryManager,
    EqsResult,
    EqsTest,
    find_best_cover,
    generate_cover_points,
)
from flint.app.engine_app import EngineApp, EnginePlugin, FrameTime, Resource, Resources, STAGE_UPDATE
from flint.assets.asset_ref import AssetRef
from flint.assets.json import JsonDocument, parse_json
from flint.assets.json_write import json_quote
from flint.core.jobs import JobPool
from flint.core.math import Quat, Vec3
from flint.core.detmath import det_atan2, det_cos, det_exp, det_pow
from flint.core.serial import BlobReader, BlobWriter, fourcc
from flint.ecs.world import ComponentBitSet, Entity, ParallelCommands, STORAGE_TABLE, World, comp_hash64
from flint.nav.navmesh import NavMesh
from flint.nav.pathfollow import (
    NAV_FOLLOW_ARRIVED,
    NAV_FOLLOW_FAILED,
    NAV_FOLLOW_OFFMESH_TRAVERSE,
    NavPathFollower,
)
from flint.nav.plugin import NavPluginStateResource
from flint.physics.filter import CollisionFilter, CAT_ALL
from flint.physics.solver_bodies import F8, LANES
from flint.physics.world import PhysicsWorld
from flint.scene.scene import ComponentRegistry
from flint.scene.transform_hierarchy import LocalTransform, Parent, SerializableComponent

comptime BT_SUCCESS: UInt8 = 0
comptime BT_FAILURE: UInt8 = 1
comptime BT_RUNNING: UInt8 = 2

comptime BT_NODE_SEQUENCE: UInt8 = 0
comptime BT_NODE_SELECTOR: UInt8 = 1
comptime BT_NODE_PARALLEL: UInt8 = 2
comptime BT_NODE_INVERTER: UInt8 = 3
comptime BT_NODE_COOLDOWN: UInt8 = 4
comptime BT_NODE_BLACKBOARD_CMP: UInt8 = 5
comptime BT_NODE_UTILITY_SELECT: UInt8 = 6
comptime BT_NODE_ACTION: UInt8 = 7
comptime BT_NODE_REPEAT: UInt8 = 8  # decorator: re-runs child `param_f32` times (0 = forever), one iteration per tick
comptime BT_NODE_TIMEOUT: UInt8 = 9  # decorator: fails a child that stays RUNNING longer than `param_f32` s
comptime BT_NODE_SUCCEEDER: UInt8 = 10  # decorator: SUCCESS unless child is RUNNING
comptime BT_NODE_FORCE_FAILURE: UInt8 = 11  # decorator: FAILURE unless child is RUNNING
comptime BT_NODE_WAIT: UInt8 = 12  # leaf: RUNNING for `param_f32` seconds, then SUCCESS
comptime BT_NODE_SUBTREE: UInt8 = 13  # pass-through root of an inlined subtree (`action_id` = subtree slot)
comptime BT_NODE_SERVICE: UInt8 = 14  # decorator: schedules service `action_id` every `param_f32` s while active
comptime BT_NODE_LAST: UInt8 = 14

comptime BT_ABORT_NONE: UInt8 = 0
comptime BT_ABORT_SELF: UInt8 = 1
comptime BT_ABORT_LOWER_PRIORITY: UInt8 = 2
comptime BT_ABORT_BOTH: UInt8 = 3

comptime BT_CMP_LT: UInt8 = 0
comptime BT_CMP_LE: UInt8 = 1
comptime BT_CMP_GT: UInt8 = 2
comptime BT_CMP_GE: UInt8 = 3
comptime BT_CMP_EQ: UInt8 = 4
comptime BT_CMP_NE: UInt8 = 5
comptime BT_CMP_IS_TRUE: UInt8 = 6  # Bool key
comptime BT_CMP_IS_FALSE: UInt8 = 7  # Bool key
comptime BT_CMP_ENTITY_SET: UInt8 = 8  # entity key != 0
comptime BT_CMP_ENTITY_UNSET: UInt8 = 9  # entity key == 0
comptime BT_CMP_LAST: UInt8 = 9

comptime CURVE_LINEAR: UInt8 = 0
comptime CURVE_POLYNOMIAL: UInt8 = 1
comptime CURVE_LOGISTIC: UInt8 = 2
comptime CURVE_INVERSE: UInt8 = 3

comptime _AI_DEG_TO_RAD: Float32 = 0.01745329252


# =========================================================================
# 1. Blackboard
# =========================================================================

struct Blackboard(Copyable, Movable):
    var names: List[String]
    var floats: List[Float32]
    var ints: List[Int]
    var vecs: List[Vec3]
    var entities: List[UInt64]  # entity bits (`Entity.to_bits()`), 0 = none
    var bools: List[Bool]

    def __init__(out self):
        self.names = List[String]()
        self.floats = List[Float32]()
        self.ints = List[Int]()
        self.vecs = List[Vec3]()
        self.entities = List[UInt64]()
        self.bools = List[Bool]()

    def def_key(mut self, name: String, initial_f32: Float32 = 0.0, initial_int: Int = 0, initial_vec: Vec3 = Vec3()) -> Int:
        for i in range(len(self.names)):
            if self.names[i] == name:
                return i
        var idx = len(self.names)
        self.names.append(name)
        self.floats.append(initial_f32)
        self.ints.append(initial_int)
        self.vecs.append(initial_vec)
        self._sync_ext()
        return idx

    def def_bool_key(mut self, name: String, initial: Bool = False) -> Int:
        var existed = self.find_key(name) >= 0
        var k = self.def_key(name)
        if not existed:
            self.set_bool(k, initial)
        return k

    def def_entity_key(mut self, name: String, initial: UInt64 = 0) -> Int:
        var existed = self.find_key(name) >= 0
        var k = self.def_key(name)
        if not existed:
            self.set_entity(k, initial)
        return k

    def _sync_ext(mut self):
        """Keeps `entities` / `bools` as long as `names` (codecs restore only the original columns)."""
        var n = len(self.names)
        if len(self.entities) < n:
            self.entities.resize(n, UInt64(0))
        if len(self.bools) < n:
            self.bools.resize(n, False)

    def set_entity(mut self, key: Int, val: UInt64):
        if key >= 0 and key < len(self.names):
            self._sync_ext()
            self.entities[key] = val

    def get_entity(self, key: Int) -> UInt64:
        if key >= 0 and key < len(self.entities):
            return self.entities[key]
        return UInt64(0)

    def set_bool(mut self, key: Int, val: Bool):
        if key >= 0 and key < len(self.names):
            self._sync_ext()
            self.bools[key] = val

    def get_bool(self, key: Int) -> Bool:
        if key >= 0 and key < len(self.bools):
            return self.bools[key]
        return False

    def find_key(self, name: String) -> Int:
        for i in range(len(self.names)):
            if self.names[i] == name:
                return i
        return -1

    @always_inline
    def set_float(mut self, key: Int, val: Float32):
        if key >= 0 and key < len(self.floats):
            self.floats[key] = val

    @always_inline
    def get_float(self, key: Int) -> Float32:
        if key >= 0 and key < len(self.floats):
            return self.floats[key]
        return Float32(0.0)

    @always_inline
    def set_int(mut self, key: Int, val: Int):
        if key >= 0 and key < len(self.ints):
            self.ints[key] = val

    @always_inline
    def get_int(self, key: Int) -> Int:
        if key >= 0 and key < len(self.ints):
            return self.ints[key]
        return 0

    @always_inline
    def set_vec3(mut self, key: Int, val: Vec3):
        if key >= 0 and key < len(self.vecs):
            self.vecs[key] = val

    @always_inline
    def get_vec3(self, key: Int) -> Vec3:
        if key >= 0 and key < len(self.vecs):
            return self.vecs[key]
        return Vec3()


# =========================================================================
# 2. Dave Mark Geometric-Mean / Make-Up Compensated Utility AI Scorer
# =========================================================================

struct UtilityConsideration(Copyable, ImplicitlyCopyable, Movable):
    var bb_key: Int
    var input_min: Float32
    var input_max: Float32
    var curve_kind: UInt8
    var exponent: Float32
    var invert: Bool

    def __init__(
        out self,
        bb_key: Int,
        input_min: Float32 = 0.0,
        input_max: Float32 = 1.0,
        curve_kind: UInt8 = CURVE_LINEAR,
        exponent: Float32 = 1.0,
        invert: Bool = False,
    ):
        self.bb_key = bb_key
        self.input_min = input_min
        self.input_max = input_max
        self.curve_kind = curve_kind
        self.exponent = exponent
        self.invert = invert

    def evaluate(self, bb: Blackboard) -> Float32:
        var raw = bb.get_float(self.bb_key)
        if not isfinite(raw):
            return Float32(0.0)
        if not (isfinite(self.input_min) and isfinite(self.input_max) and isfinite(self.exponent)):
            return Float32(0.0)
        var denom = self.input_max - self.input_min
        if not isfinite(denom) or abs(denom) <= Float32(1.0e-7):
            return Float32(0.0)
        var t_norm = (raw - self.input_min) / denom
        if not isfinite(t_norm):
            return Float32(0.0)
        var x = max(Float32(0.0), min(Float32(1.0), t_norm))
        var y: Float32
        if self.curve_kind == CURVE_POLYNOMIAL:
            y = det_pow(x, max(Float32(0.05), self.exponent))
        elif self.curve_kind == CURVE_LOGISTIC:
            var k = max(Float32(0.5), self.exponent * Float32(10.0))
            y = Float32(1.0) / (Float32(1.0) + det_exp(-k * (x - Float32(0.5))))
        elif self.curve_kind == CURVE_INVERSE:
            y = Float32(1.0) / (Float32(1.0) + max(Float32(0.1), self.exponent) * x)
        else:
            y = x
        if not isfinite(y):
            return Float32(0.0)
        y = max(Float32(0.0), min(Float32(1.0), y))
        return (Float32(1.0) - y) if self.invert else y


struct UtilityOption(Copyable, Movable):
    var option_id: Int
    var weight: Float32
    var considerations: List[UtilityConsideration]

    def __init__(out self, option_id: Int, weight: Float32 = 1.0):
        self.option_id = option_id
        self.weight = weight
        self.considerations = List[UtilityConsideration]()

    def add_consideration(mut self, c: UtilityConsideration):
        self.considerations.append(c)


@fieldwise_init
struct UtilityConsiderationBreakdown(Copyable, ImplicitlyCopyable, Movable):
    """Per-consideration evaluation breakdown for Utility AI debugging & inspector telemetry."""
    var bb_key: Int
    var raw_input: Float32
    var normalized_input: Float32
    var curve_score: Float32
    var curve_kind: UInt8


struct UtilityOptionBreakdown(Copyable, Movable):
    """Per-option Utility AI score breakdown with individual consideration scores."""
    var option_index: Int
    var option_id: Int
    var weight: Float32
    var raw_product: Float32
    var compensated_score: Float32
    var final_score: Float32
    var considerations: List[UtilityConsiderationBreakdown]

    def __init__(out self, option_index: Int = -1, option_id: Int = -1, weight: Float32 = 1.0):
        self.option_index = option_index
        self.option_id = option_id
        self.weight = weight
        self.raw_product = 0.0
        self.compensated_score = 0.0
        self.final_score = 0.0
        self.considerations = List[UtilityConsiderationBreakdown]()


struct UtilityAiScorer(Copyable, Movable):
    """Dave Mark Utility AI scorer supporting both exact geometric-mean compensation
    `(prod s_i)^(1/k)` and GDC `(1 - 1/k)` modification-factor compensation."""
    var options: List[UtilityOption]
    var use_geometric_mean: Bool

    def __init__(out self, use_geometric_mean: Bool = True):
        self.options = List[UtilityOption]()
        self.use_geometric_mean = use_geometric_mean

    def add_option(mut self, var opt: UtilityOption) -> Int:
        var idx = len(self.options)
        self.options.append(opt^)
        return idx

    @staticmethod
    def compensate_dave_mark(raw_product: Float32, num_considerations: Int) -> Float32:
        if not isfinite(raw_product) or raw_product <= Float32(0.0):
            return Float32(0.0)
        if num_considerations <= 1:
            return raw_product
        var mod_factor = Float32(1.0) - Float32(1.0) / Float32(num_considerations)
        var make_up = (Float32(1.0) - raw_product) * mod_factor
        var res = raw_product + make_up * raw_product
        return res if isfinite(res) else Float32(0.0)

    @staticmethod
    def compensate_geometric_mean(raw_product: Float32, num_considerations: Int) -> Float32:
        if not isfinite(raw_product) or raw_product <= Float32(0.0):
            return Float32(0.0)
        if num_considerations <= 1:
            return raw_product
        var res = det_pow(raw_product, Float32(1.0) / Float32(num_considerations))
        return res if isfinite(res) else Float32(0.0)

    def score_option(self, opt_index: Int, bb: Blackboard) -> Float32:
        if opt_index < 0 or opt_index >= len(self.options):
            return Float32(0.0)
        ref opt = self.options[opt_index]
        if not isfinite(opt.weight) or opt.weight <= Float32(0.0):
            return Float32(0.0)
        var k = len(opt.considerations)
        if k == 0:
            return opt.weight
        var prod = Float32(1.0)
        for i in range(k):
            var s = opt.considerations[i].evaluate(bb)
            if not isfinite(s) or s <= Float32(1.0e-7):
                return Float32(0.0)
            prod *= s
        var comp = Self.compensate_geometric_mean(prod, k) if self.use_geometric_mean else Self.compensate_dave_mark(prod, k)
        var total = comp * opt.weight
        return total if isfinite(total) else Float32(0.0)

    def score_option_breakdown(self, opt_index: Int, bb: Blackboard) -> UtilityOptionBreakdown:
        """Evaluates `opt_index` without short-circuiting and returns every consideration's raw, normalized, and curve score."""
        if opt_index < 0 or opt_index >= len(self.options):
            return UtilityOptionBreakdown()
        ref opt = self.options[opt_index]
        var bd = UtilityOptionBreakdown(opt_index, opt.option_id, opt.weight)
        var k = len(opt.considerations)
        bd.considerations = List[UtilityConsiderationBreakdown](capacity=k)
        if not isfinite(opt.weight) or opt.weight <= Float32(0.0):
            return bd^
        if k == 0:
            bd.raw_product = Float32(1.0)
            bd.compensated_score = Float32(1.0)
            bd.final_score = opt.weight
            return bd^
        var prod = Float32(1.0)
        var zeroed = False
        for i in range(k):
            ref c = opt.considerations[i]
            var raw = bb.get_float(c.bb_key)
            var denom = c.input_max - c.input_min
            var norm = Float32(0.0)
            if isfinite(raw) and isfinite(denom) and abs(denom) > Float32(1.0e-7):
                var t = (raw - c.input_min) / denom
                if isfinite(t):
                    norm = max(Float32(0.0), min(Float32(1.0), t))
            var s = c.evaluate(bb)
            bd.considerations.append(UtilityConsiderationBreakdown(c.bb_key, raw, norm, s, c.curve_kind))
            if not isfinite(s) or s <= Float32(1.0e-7):
                zeroed = True
            else:
                prod *= s
        if zeroed:
            bd.raw_product = Float32(0.0)
            bd.compensated_score = Float32(0.0)
            bd.final_score = Float32(0.0)
            return bd^
        bd.raw_product = prod
        var comp = Self.compensate_geometric_mean(prod, k) if self.use_geometric_mean else Self.compensate_dave_mark(prod, k)
        bd.compensated_score = comp
        var total = comp * opt.weight
        bd.final_score = total if isfinite(total) else Float32(0.0)
        return bd^

    def explain_all(self, bb: Blackboard) -> List[UtilityOptionBreakdown]:
        """Returns the full per-consideration score breakdown for every option."""
        var out = List[UtilityOptionBreakdown](capacity=len(self.options))
        for i in range(len(self.options)):
            out.append(self.score_option_breakdown(i, bb))
        return out^

    def select_best(self, bb: Blackboard) -> Tuple[Int, Float32]:
        """Returns `(best_option_id, best_score)`."""
        var best_id = -1
        var best_score = Float32(-1.0)
        for i in range(len(self.options)):
            var s = self.score_option(i, bb)
            if s > best_score:
                best_score = s
                best_id = self.options[i].option_id
        return (best_id, max(Float32(0.0), best_score))


# =========================================================================
# 3. Flat DFS Pre-Order BehaviorTree with O(1) subtree_skip & Reactive Aborts
# =========================================================================

@fieldwise_init
struct BtNode(Copyable, ImplicitlyCopyable, Movable):
    var kind: UInt8
    var abort_mode: UInt8
    var cmp_op: UInt8
    var subtree_skip: Int32
    var parent_idx: Int32
    var bb_key: Int32
    var action_id: Int32
    var param_f32: Float32

    def __init__(out self, kind: UInt8 = BT_NODE_ACTION):
        self.kind = kind
        self.abort_mode = BT_ABORT_NONE
        self.cmp_op = BT_CMP_EQ
        self.subtree_skip = 1
        self.parent_idx = -1
        self.bb_key = -1
        self.action_id = -1
        self.param_f32 = 0.0

    @always_inline
    def eval_condition(self, bb: Blackboard) -> Bool:
        if self.cmp_op == BT_CMP_IS_TRUE: return bb.get_bool(Int(self.bb_key))
        if self.cmp_op == BT_CMP_IS_FALSE: return not bb.get_bool(Int(self.bb_key))
        if self.cmp_op == BT_CMP_ENTITY_SET: return bb.get_entity(Int(self.bb_key)) != 0
        if self.cmp_op == BT_CMP_ENTITY_UNSET: return bb.get_entity(Int(self.bb_key)) == 0
        var v = bb.get_float(Int(self.bb_key))
        var t = self.param_f32
        if self.cmp_op == BT_CMP_LT: return v < t
        if self.cmp_op == BT_CMP_LE: return v <= t
        if self.cmp_op == BT_CMP_GT: return v > t
        if self.cmp_op == BT_CMP_GE: return v >= t
        if self.cmp_op == BT_CMP_EQ: return abs(v - t) <= Float32(1.0e-4)
        return abs(v - t) > Float32(1.0e-4)


@fieldwise_init
struct BtTraceEntry(Copyable, ImplicitlyCopyable, Movable):
    """Single node-evaluation trace record stored in `BtExecutionState`'s bounded ring buffer."""
    var tick: UInt32
    var time_s: Float32
    var node_idx: Int32
    var node_kind: UInt8
    var status: UInt8
    var action_id: Int32


struct BtExecutionState(Copyable, Movable):
    var time_s: Float32
    var running_node: Int
    var node_running: List[Bool]
    var active_action_id: Int
    var last_aborted_node: Int
    var last_aborted_action_id: Int
    var aborts_triggered: Int
    var cooldown_ready_at: List[Float32]
    var action_statuses: List[UInt8]
    var action_exec_counts: List[Int]
    var node_timer: List[Float32]  # per-node start time (Wait / Timeout), < 0 = inactive
    var node_counter: List[Int]  # per-node iteration counter (Repeat)
    var service_next: List[Float32]  # per-node next service time
    var pending_services: List[Int]  # service ids due this tick (drained by game / task library)
    # Bounded per-node execution trace ring buffer
    var tick_counter: UInt32
    var trace_enabled: Bool
    var trace_capacity: Int
    var trace_ring: List[BtTraceEntry]
    var trace_head: Int
    var trace_count: Int
    var trace_total_written: Int

    def __init__(out self, max_actions: Int = 32, trace_capacity: Int = 128):
        self.time_s = 0.0
        self.running_node = -1
        self.node_running = List[Bool]()
        self.active_action_id = -1
        self.last_aborted_node = -1
        self.last_aborted_action_id = -1
        self.aborts_triggered = 0
        self.cooldown_ready_at = List[Float32]()
        self.action_statuses = List[UInt8](length=max(8, max_actions), fill=BT_SUCCESS)
        self.action_exec_counts = List[Int](length=max(8, max_actions), fill=0)
        self.node_timer = List[Float32]()
        self.node_counter = List[Int]()
        self.service_next = List[Float32]()
        self.pending_services = List[Int]()
        self.tick_counter = 0
        self.trace_enabled = True
        self.trace_capacity = max(0, trace_capacity)
        self.trace_ring = List[BtTraceEntry](capacity=self.trace_capacity)
        self.trace_head = 0
        self.trace_count = 0
        self.trace_total_written = 0

    def record_trace(mut self, node_idx: Int, node_kind: UInt8, status: UInt8, action_id: Int = -1):
        """Appends a node evaluation event to the bounded trace ring buffer (O(1), overwrites oldest)."""
        if not self.trace_enabled or self.trace_capacity <= 0:
            return
        var entry = BtTraceEntry(
            self.tick_counter, self.time_s, Int32(node_idx), node_kind, status, Int32(action_id)
        )
        if len(self.trace_ring) < self.trace_capacity:
            self.trace_ring.append(entry)
            self.trace_head = len(self.trace_ring) % self.trace_capacity
            self.trace_count = len(self.trace_ring)
        else:
            self.trace_ring[self.trace_head] = entry
            self.trace_head = (self.trace_head + 1) % self.trace_capacity
            self.trace_count = self.trace_capacity
        self.trace_total_written += 1

    def clear_trace(mut self):
        self.trace_ring.clear()
        self.trace_head = 0
        self.trace_count = 0

    def get_trace(self) -> List[BtTraceEntry]:
        """Returns retained execution trace entries in chronological (oldest -> newest) order."""
        var out = List[BtTraceEntry](capacity=self.trace_count)
        if self.trace_count == 0 or len(self.trace_ring) == 0:
            return out^
        var n = len(self.trace_ring)
        var start = self.trace_head if self.trace_count == n else 0
        for i in range(self.trace_count):
            out.append(self.trace_ring[(start + i) % n])
        return out^

    def _ensure_nodes(mut self, n: Int):
        if len(self.node_timer) < n:
            self.node_timer.resize(n, Float32(-1.0))
        if len(self.node_counter) < n:
            self.node_counter.resize(n, 0)
        if len(self.service_next) < n:
            self.service_next.resize(n, Float32(0.0))

    def take_services(mut self) -> List[Int]:
        var out = self.pending_services^
        self.pending_services = List[Int]()
        return out^

    def write_bin(self, mut out: BlobWriter):
        """Lossless binary serialization of `BtExecutionState` including timers, counters & services."""
        out.f32(self.time_s)
        out.integer(self.running_node)
        out.u32(UInt32(len(self.node_running)))
        for i in range(len(self.node_running)):
            out.boolean(self.node_running[i])
        out.integer(self.active_action_id)
        out.integer(self.last_aborted_node)
        out.integer(self.last_aborted_action_id)
        out.integer(self.aborts_triggered)
        out.u32(UInt32(len(self.cooldown_ready_at)))
        for i in range(len(self.cooldown_ready_at)):
            out.f32(self.cooldown_ready_at[i])
        out.u32(UInt32(len(self.action_statuses)))
        for i in range(len(self.action_statuses)):
            out.u8(self.action_statuses[i])
        out.u32(UInt32(len(self.action_exec_counts)))
        for i in range(len(self.action_exec_counts)):
            out.integer(self.action_exec_counts[i])
        out.u32(UInt32(len(self.node_timer)))
        for i in range(len(self.node_timer)):
            out.f32(self.node_timer[i])
        out.u32(UInt32(len(self.node_counter)))
        for i in range(len(self.node_counter)):
            out.integer(self.node_counter[i])
        out.u32(UInt32(len(self.service_next)))
        for i in range(len(self.service_next)):
            out.f32(self.service_next[i])
        out.u32(UInt32(len(self.pending_services)))
        for i in range(len(self.pending_services)):
            out.integer(self.pending_services[i])

    @staticmethod
    def read_bin(mut reader: BlobReader) raises -> BtExecutionState:
        var st = BtExecutionState()
        st.time_s = reader.f32()
        st.running_node = reader.integer()
        var n_nr = Int(reader.u32())
        if reader.failed or n_nr < 0 or n_nr > 65536:
            raise Error("BtExecutionState: invalid node_running count")
        st.node_running = List[Bool](capacity=n_nr)
        for _ in range(n_nr):
            st.node_running.append(reader.boolean())
        st.active_action_id = reader.integer()
        st.last_aborted_node = reader.integer()
        st.last_aborted_action_id = reader.integer()
        st.aborts_triggered = reader.integer()
        var n_cd = Int(reader.u32())
        if reader.failed or n_cd < 0 or n_cd > 65536:
            raise Error("BtExecutionState: invalid cooldown count")
        st.cooldown_ready_at = List[Float32](capacity=n_cd)
        for _ in range(n_cd):
            st.cooldown_ready_at.append(reader.f32())
        var n_as = Int(reader.u32())
        if reader.failed or n_as < 0 or n_as > 65536:
            raise Error("BtExecutionState: invalid action_statuses count")
        st.action_statuses = List[UInt8](capacity=n_as)
        for _ in range(n_as):
            st.action_statuses.append(reader.u8())
        var n_ae = Int(reader.u32())
        if reader.failed or n_ae < 0 or n_ae > 65536:
            raise Error("BtExecutionState: invalid action_exec_counts count")
        st.action_exec_counts = List[Int](capacity=n_ae)
        for _ in range(n_ae):
            st.action_exec_counts.append(reader.integer())
        var n_nt = Int(reader.u32())
        if reader.failed or n_nt < 0 or n_nt > 65536:
            raise Error("BtExecutionState: invalid node_timer count")
        st.node_timer = List[Float32](capacity=n_nt)
        for _ in range(n_nt):
            st.node_timer.append(reader.f32())
        var n_nc = Int(reader.u32())
        if reader.failed or n_nc < 0 or n_nc > 65536:
            raise Error("BtExecutionState: invalid node_counter count")
        st.node_counter = List[Int](capacity=n_nc)
        for _ in range(n_nc):
            st.node_counter.append(reader.integer())
        var n_sn = Int(reader.u32())
        if reader.failed or n_sn < 0 or n_sn > 65536:
            raise Error("BtExecutionState: invalid service_next count")
        st.service_next = List[Float32](capacity=n_sn)
        for _ in range(n_sn):
            st.service_next.append(reader.f32())
        var n_ps = Int(reader.u32())
        if reader.failed or n_ps < 0 or n_ps > 65536:
            raise Error("BtExecutionState: invalid pending_services count")
        st.pending_services = List[Int](capacity=n_ps)
        for _ in range(n_ps):
            st.pending_services.append(reader.integer())
        if reader.failed:
            raise Error("BtExecutionState: truncated blob")
        return st^

    def set_action_status(mut self, action_id: Int, status: UInt8):
        if action_id < 0:
            return
        if action_id >= len(self.action_statuses):
            var new_len = action_id + 8
            self.action_statuses.resize(new_len, BT_SUCCESS)
            self.action_exec_counts.resize(new_len, 0)
        self.action_statuses[action_id] = status

    def is_node_running(self, idx: Int) -> Bool:
        if idx >= 0 and idx < len(self.node_running):
            return self.node_running[idx]
        return self.running_node == idx

    def first_running_in_range(self, lo: Int, hi: Int) -> Int:
        var hi_clamped = min(hi, len(self.node_running))
        var lo_clamped = max(0, lo)
        for k in range(lo_clamped, hi_clamped):
            if self.node_running[k]:
                return k
        if self.running_node >= lo and self.running_node < hi:
            return self.running_node
        return -1

    def has_running_in_range(self, lo: Int, hi: Int) -> Bool:
        return self.first_running_in_range(lo, hi) >= 0

    def _sync_running_node(mut self):
        for k in range(len(self.node_running)):
            if self.node_running[k]:
                self.running_node = k
                return
        self.running_node = -1

    def set_node_running(mut self, idx: Int, running: Bool):
        if idx < 0:
            return
        if idx >= len(self.node_running):
            self.node_running.resize(idx + 1, False)
        self.node_running[idx] = running
        if running:
            self.running_node = idx
        elif self.running_node == idx:
            self._sync_running_node()

    def clear_running_in_range(mut self, lo: Int, hi: Int):
        var hi_clamped = min(hi, len(self.node_running))
        var lo_clamped = max(0, lo)
        for k in range(lo_clamped, hi_clamped):
            self.node_running[k] = False
        if self.running_node >= lo and self.running_node < hi:
            self._sync_running_node()

    def abort_subtree_range(mut self, lo: Int, hi: Int):
        """Clears running flags and resets `node_timer`, `node_counter`, and `service_next` across `[lo, hi)` (`#086`)."""
        var lo_c = max(0, lo)
        self.clear_running_in_range(lo, hi)
        var hi_t = min(hi, len(self.node_timer))
        for k in range(lo_c, hi_t):
            self.node_timer[k] = Float32(-1.0)
        var hi_c = min(hi, len(self.node_counter))
        for k in range(lo_c, hi_c):
            self.node_counter[k] = 0
        var hi_s = min(hi, len(self.service_next))
        for k in range(lo_c, hi_s):
            self.service_next[k] = Float32(0.0)


comptime BtServiceCallback = def(mut Blackboard, Int, Float32) thin -> None


@fieldwise_init
struct BtServiceBinding(Copyable, ImplicitlyCopyable, Movable):
    var service_id: Int
    var callback: BtServiceCallback


struct BtServiceRegistry(Copyable, Movable):
    """Typed callback dispatch table for `BT_NODE_SERVICE` decorators."""
    var bindings: List[BtServiceBinding]
    var dispatch_count: Int

    def __init__(out self):
        self.bindings = List[BtServiceBinding]()
        self.dispatch_count = 0

    def register(mut self, service_id: Int, callback: BtServiceCallback):
        for i in range(len(self.bindings)):
            if self.bindings[i].service_id == service_id:
                self.bindings[i].callback = callback
                return
        self.bindings.append(BtServiceBinding(service_id, callback))

    def has_service(self, service_id: Int) -> Bool:
        for i in range(len(self.bindings)):
            if self.bindings[i].service_id == service_id:
                return True
        return False

    def dispatch_ids(
        mut self, service_ids: List[Int], mut bb: Blackboard, dt: Float32
    ) -> Int:
        var ran = 0
        for i in range(len(service_ids)):
            var sid = service_ids[i]
            for j in range(len(self.bindings)):
                if self.bindings[j].service_id == sid:
                    self.bindings[j].callback(bb, sid, dt)
                    ran += 1
                    self.dispatch_count += 1
                    break
        return ran

    def dispatch_state(
        mut self, mut state: BtExecutionState, mut bb: Blackboard, dt: Float32
    ) -> Int:
        """Dispatches matching `state.pending_services`, leaving unmatched IDs for downstream handlers."""
        if len(state.pending_services) == 0 or len(self.bindings) == 0:
            return 0
        var remaining = List[Int]()
        var ran = 0
        for i in range(len(state.pending_services)):
            var sid = state.pending_services[i]
            var matched = False
            for j in range(len(self.bindings)):
                if self.bindings[j].service_id == sid:
                    self.bindings[j].callback(bb, sid, dt)
                    ran += 1
                    self.dispatch_count += 1
                    matched = True
                    break
            if not matched:
                remaining.append(sid)
        state.pending_services = remaining^
        return ran


struct BehaviorTree(Copyable, Movable):
    """Flat contiguous DFS pre-order Behavior Tree with O(1) `subtree_skip` jumps,
    UtilitySelect composites, and reactive `BT_ABORT_LOWER_PRIORITY` / `BT_ABORT_SELF`."""
    var nodes: List[BtNode]
    var open_stack: List[Int]
    var utility_scorers: List[UtilityAiScorer]
    var subtree_names: List[String]

    def __init__(out self):
        self.nodes = List[BtNode]()
        self.open_stack = List[Int]()
        self.utility_scorers = List[UtilityAiScorer]()
        self.subtree_names = List[String]()

    def _current_parent(self) -> Int32:
        return Int32(self.open_stack[len(self.open_stack) - 1]) if len(self.open_stack) > 0 else Int32(-1)

    def _begin_composite(mut self, kind: UInt8, param: Float32 = 0.0, scorer_idx: Int = -1) -> Int:
        var idx = len(self.nodes)
        var n = BtNode(kind)
        n.parent_idx = self._current_parent()
        n.subtree_skip = Int32(idx + 1)
        n.param_f32 = param
        n.action_id = Int32(scorer_idx)
        self.nodes.append(n)
        self.open_stack.append(idx)
        return idx

    def begin_sequence(mut self) -> Int:
        return self._begin_composite(BT_NODE_SEQUENCE)

    def begin_selector(mut self) -> Int:
        return self._begin_composite(BT_NODE_SELECTOR)

    def begin_parallel(mut self, required_successes: Int = 1) -> Int:
        return self._begin_composite(BT_NODE_PARALLEL, Float32(max(1, required_successes)))

    def begin_inverter(mut self) -> Int:
        return self._begin_composite(BT_NODE_INVERTER)

    def begin_cooldown(mut self, cooldown_seconds: Float32) -> Int:
        return self._begin_composite(BT_NODE_COOLDOWN, max(Float32(0.0), cooldown_seconds))

    def begin_utility_select(mut self, var scorer: UtilityAiScorer) -> Int:
        var s_idx = len(self.utility_scorers)
        self.utility_scorers.append(scorer^)
        return self._begin_composite(BT_NODE_UTILITY_SELECT, Float32(0.0), s_idx)

    def begin_repeat(mut self, count: Int = 0) -> Int:
        """Repeats its single child `count` times (0 = forever); fails as soon as the child fails."""
        return self._begin_composite(BT_NODE_REPEAT, Float32(max(0, count)))

    def begin_timeout(mut self, seconds: Float32) -> Int:
        return self._begin_composite(BT_NODE_TIMEOUT, max(Float32(0.0), seconds))

    def begin_succeeder(mut self) -> Int:
        return self._begin_composite(BT_NODE_SUCCEEDER)

    def begin_force_failure(mut self) -> Int:
        return self._begin_composite(BT_NODE_FORCE_FAILURE)

    def begin_service(mut self, service_id: Int, interval_seconds: Float32) -> Int:
        """Decorator: while its child is being evaluated, pushes `service_id` onto
        `BtExecutionState.pending_services` every `interval_seconds` (first time on entry)."""
        var idx = self._begin_composite(BT_NODE_SERVICE, max(Float32(0.0), interval_seconds))
        self.nodes[idx].action_id = Int32(service_id)
        return idx

    def add_wait(mut self, seconds: Float32) -> Int:
        var idx = len(self.nodes)
        var n = BtNode(BT_NODE_WAIT)
        n.parent_idx = self._current_parent()
        n.subtree_skip = Int32(idx + 1)
        n.param_f32 = max(Float32(0.0), seconds)
        self.nodes.append(n)
        return idx

    def add_blackboard_bool(mut self, bb_key: Int, expected: Bool = True, abort_mode: UInt8 = BT_ABORT_NONE) -> Int:
        return self.add_blackboard_cmp(bb_key, BT_CMP_IS_TRUE if expected else BT_CMP_IS_FALSE, 0.0, abort_mode)

    def add_blackboard_entity_set(mut self, bb_key: Int, is_set: Bool = True, abort_mode: UInt8 = BT_ABORT_NONE) -> Int:
        return self.add_blackboard_cmp(bb_key, BT_CMP_ENTITY_SET if is_set else BT_CMP_ENTITY_UNSET, 0.0, abort_mode)

    def add_subtree(mut self, sub: BehaviorTree, name: String = "") -> Int:
        """Inlines `sub` under a `BT_NODE_SUBTREE` node (reusable subtree reference resolved at build
        time: indices, parents, skips and utility scorers are rebased). Returns the subtree node index."""
        var slot = len(self.subtree_names)
        self.subtree_names.append(name)
        var root = self._begin_composite(BT_NODE_SUBTREE)
        self.nodes[root].action_id = Int32(slot)
        var base = len(self.nodes)
        var scorer_base = len(self.utility_scorers)
        for i in range(len(sub.utility_scorers)):
            self.utility_scorers.append(sub.utility_scorers[i].copy())
        for i in range(len(sub.nodes)):
            var n = sub.nodes[i]
            n.subtree_skip = Int32(Int(n.subtree_skip) + base)
            n.parent_idx = Int32(root) if n.parent_idx < 0 else Int32(Int(n.parent_idx) + base)
            if n.kind == BT_NODE_UTILITY_SELECT and n.action_id >= 0:
                n.action_id = Int32(Int(n.action_id) + scorer_base)
            self.nodes.append(n)
        self.end_composite()
        return root

    def end_composite(mut self):
        """Stamps exact O(1) `subtree_skip` index on the closing composite/decorator."""
        if len(self.open_stack) == 0:
            return
        var idx = self.open_stack.pop()
        self.nodes[idx].subtree_skip = Int32(len(self.nodes))

    def add_blackboard_cmp(
        mut self,
        bb_key: Int,
        cmp_op: UInt8,
        cmp_val: Float32,
        abort_mode: UInt8 = BT_ABORT_NONE,
    ) -> Int:
        var idx = len(self.nodes)
        var n = BtNode(BT_NODE_BLACKBOARD_CMP)
        n.parent_idx = self._current_parent()
        n.subtree_skip = Int32(idx + 1)
        n.bb_key = Int32(bb_key)
        n.cmp_op = cmp_op
        n.param_f32 = cmp_val
        n.abort_mode = abort_mode
        self.nodes.append(n)
        return idx

    def add_action(mut self, action_id: Int) -> Int:
        var idx = len(self.nodes)
        var n = BtNode(BT_NODE_ACTION)
        n.parent_idx = self._current_parent()
        n.subtree_skip = Int32(idx + 1)
        n.action_id = Int32(action_id)
        self.nodes.append(n)
        return idx

    def _find_enclosing_selector_branch(self, guard_idx: Int) -> Tuple[Int, Int]:
        """Finds `(branch_end, selector_end)` for a `BT_ABORT_LOWER_PRIORITY` guard."""
        var cur = guard_idx
        while cur >= 0:
            var p = Int(self.nodes[cur].parent_idx)
            if p < 0:
                break
            if self.nodes[p].kind == BT_NODE_SELECTOR:
                return (Int(self.nodes[cur].subtree_skip), Int(self.nodes[p].subtree_skip))
            cur = p
        return (-1, -1)

    def _check_reactive_aborts(self, bb: Blackboard, mut state: BtExecutionState):
        if state.running_node < 0 or state.running_node >= len(self.nodes):
            return

        for i in range(len(self.nodes)):
            ref nd = self.nodes[i]
            if nd.kind != BT_NODE_BLACKBOARD_CMP or nd.abort_mode == BT_ABORT_NONE:
                continue
            var cond_ok = nd.eval_condition(bb)

            # 1. BT_ABORT_LOWER_PRIORITY / BT_ABORT_BOTH: condition became TRUE while a lower-priority sibling branch is running!
            if (nd.abort_mode == BT_ABORT_LOWER_PRIORITY or nd.abort_mode == BT_ABORT_BOTH) and cond_ok:
                var scope = self._find_enclosing_selector_branch(i)
                if scope[0] >= 0:
                    var r_node = state.first_running_in_range(scope[0], scope[1])
                    if r_node >= 0:
                        state.aborts_triggered += 1
                        state.last_aborted_node = r_node
                        state.last_aborted_action_id = Int(self.nodes[r_node].action_id)
                        state.abort_subtree_range(scope[0], scope[1])
                        if state.running_node < 0:
                            state.active_action_id = -1

            # 2. BT_ABORT_SELF / BT_ABORT_BOTH: condition became FALSE while its own guarded Sequence is running!
            if (nd.abort_mode == BT_ABORT_SELF or nd.abort_mode == BT_ABORT_BOTH) and (not cond_ok):
                var p = Int(nd.parent_idx)
                if p >= 0:
                    var sub_end = Int(self.nodes[p].subtree_skip)
                    var r_node = state.first_running_in_range(i + 1, sub_end)
                    if r_node >= 0:
                        state.aborts_triggered += 1
                        state.last_aborted_node = r_node
                        state.last_aborted_action_id = Int(self.nodes[r_node].action_id)
                        state.abort_subtree_range(i + 1, sub_end)
                        if state.running_node < 0:
                            state.active_action_id = -1

    def _eval_node(self, idx: Int, bb: Blackboard, mut state: BtExecutionState) -> UInt8:
        var st = self._eval_node_impl(idx, bb, state)
        if state.trace_enabled and idx >= 0 and idx < len(self.nodes):
            ref nd = self.nodes[idx]
            state.record_trace(idx, nd.kind, st, Int(nd.action_id))
        return st

    def _eval_node_impl(self, idx: Int, bb: Blackboard, mut state: BtExecutionState) -> UInt8:
        ref nd = self.nodes[idx]
        var end_sub = Int(nd.subtree_skip)

        if nd.kind == BT_NODE_BLACKBOARD_CMP:
            return BT_SUCCESS if nd.eval_condition(bb) else BT_FAILURE

        if nd.kind == BT_NODE_ACTION:
            var aid = Int(nd.action_id)
            var st = state.action_statuses[aid] if (aid >= 0 and aid < len(state.action_statuses)) else BT_SUCCESS
            if aid >= 0 and aid < len(state.action_exec_counts):
                state.action_exec_counts[aid] += 1
            if st == BT_RUNNING:
                state.set_node_running(idx, True)
                state.active_action_id = aid
            else:
                state.set_node_running(idx, False)
                state.active_action_id = aid
            return st

        if nd.kind == BT_NODE_WAIT:
            if nd.param_f32 <= Float32(0.0):
                return BT_SUCCESS
            if not state.is_node_running(idx) or state.node_timer[idx] < Float32(0.0):
                state.node_timer[idx] = state.time_s
                state.set_node_running(idx, True)
                return BT_RUNNING
            if state.time_s - state.node_timer[idx] >= nd.param_f32 - Float32(1.0e-5):
                state.node_timer[idx] = Float32(-1.0)
                state.set_node_running(idx, False)
                return BT_SUCCESS
            return BT_RUNNING

        if nd.kind == BT_NODE_SUBTREE:
            if idx + 1 >= end_sub:
                return BT_SUCCESS
            return self._eval_node(idx + 1, bb, state)

        if nd.kind == BT_NODE_SUCCEEDER or nd.kind == BT_NODE_FORCE_FAILURE:
            if idx + 1 >= end_sub:
                return BT_SUCCESS if nd.kind == BT_NODE_SUCCEEDER else BT_FAILURE
            var cs = self._eval_node(idx + 1, bb, state)
            if cs == BT_RUNNING:
                return BT_RUNNING
            return BT_SUCCESS if nd.kind == BT_NODE_SUCCEEDER else BT_FAILURE

        if nd.kind == BT_NODE_SERVICE:
            if not state.has_running_in_range(idx + 1, end_sub) or state.time_s >= state.service_next[idx]:
                if Int(nd.action_id) >= 0:
                    state.pending_services.append(Int(nd.action_id))
                state.service_next[idx] = state.time_s + nd.param_f32
            if idx + 1 >= end_sub:
                return BT_SUCCESS
            return self._eval_node(idx + 1, bb, state)

        if nd.kind == BT_NODE_TIMEOUT:
            if idx + 1 >= end_sub:
                return BT_FAILURE
            if not state.has_running_in_range(idx + 1, end_sub) or state.node_timer[idx] < Float32(0.0):
                state.node_timer[idx] = state.time_s
            var cs = self._eval_node(idx + 1, bb, state)
            if cs == BT_RUNNING:
                if state.time_s - state.node_timer[idx] >= nd.param_f32:
                    state.abort_subtree_range(idx + 1, end_sub)
                    state.node_timer[idx] = Float32(-1.0)
                    return BT_FAILURE
                return BT_RUNNING
            state.node_timer[idx] = Float32(-1.0)
            return cs

        if nd.kind == BT_NODE_REPEAT:
            if idx + 1 >= end_sub:
                return BT_FAILURE
            var cs = self._eval_node(idx + 1, bb, state)
            if cs == BT_RUNNING:
                state.set_node_running(idx, True)
                return BT_RUNNING
            if cs == BT_FAILURE:
                state.node_counter[idx] = 0
                state.set_node_running(idx, False)
                return BT_FAILURE
            state.node_counter[idx] += 1
            var limit = Int(nd.param_f32)
            if limit > 0 and state.node_counter[idx] >= limit:
                state.node_counter[idx] = 0
                state.set_node_running(idx, False)
                return BT_SUCCESS
            state.set_node_running(idx, True)
            return BT_RUNNING

        if nd.kind == BT_NODE_INVERTER:
            if idx + 1 >= end_sub:
                return BT_FAILURE
            var cs = self._eval_node(idx + 1, bb, state)
            if cs == BT_SUCCESS: return BT_FAILURE
            if cs == BT_FAILURE: return BT_SUCCESS
            return BT_RUNNING

        if nd.kind == BT_NODE_COOLDOWN:
            if idx + 1 >= end_sub:
                return BT_FAILURE
            if state.time_s < state.cooldown_ready_at[idx]:
                return BT_FAILURE
            var cs = self._eval_node(idx + 1, bb, state)
            if cs == BT_SUCCESS:
                state.cooldown_ready_at[idx] = state.time_s + nd.param_f32
            return cs

        if nd.kind == BT_NODE_SEQUENCE:
            var child = idx + 1
            while child < end_sub:
                var next_sib = Int(self.nodes[child].subtree_skip)
                # Memory resume: if a later child in this Sequence is already running, skip completed earlier children
                if state.has_running_in_range(next_sib, end_sub):
                    child = next_sib
                    continue
                var cs = self._eval_node(child, bb, state)
                if cs != BT_SUCCESS:
                    return cs
                child = next_sib
            return BT_SUCCESS

        if nd.kind == BT_NODE_SELECTOR:
            var child = idx + 1
            while child < end_sub:
                var next_sib = Int(self.nodes[child].subtree_skip)
                # Memory selector: if a lower-priority child is currently BT_RUNNING (and was NOT aborted by _check_reactive_aborts!),
                # jump directly to the running child in O(1) using subtree_skip!
                if state.has_running_in_range(next_sib, end_sub):
                    child = next_sib
                    continue
                var cs = self._eval_node(child, bb, state)
                if cs != BT_FAILURE:
                    return cs
                child = next_sib
            return BT_FAILURE

        if nd.kind == BT_NODE_PARALLEL:
            var req_succ = max(1, Int(nd.param_f32))
            var succ_cnt = 0
            var run_cnt = 0
            var child = idx + 1
            while child < end_sub:
                var cs = self._eval_node(child, bb, state)
                if cs == BT_SUCCESS:
                    succ_cnt += 1
                elif cs == BT_RUNNING:
                    run_cnt += 1
                child = Int(self.nodes[child].subtree_skip)
            if succ_cnt >= req_succ:
                state.abort_subtree_range(idx + 1, end_sub)
                return BT_SUCCESS
            if run_cnt > 0:
                return BT_RUNNING
            state.abort_subtree_range(idx + 1, end_sub)
            return BT_FAILURE

        if nd.kind == BT_NODE_UTILITY_SELECT:
            comptime _UTIL_STACK_CAP: Int = 64
            var s_idx = Int(nd.action_id)
            var s_starts = Array[Int, _UTIL_STACK_CAP](fill=0)
            var s_scores = Array[Float32, _UTIL_STACK_CAP](fill=Float32(0.0))
            var s_order = Array[Int, _UTIL_STACK_CAP](fill=0)
            var n_opts = 0
            var overflow = False
            var child = idx + 1
            while child < end_sub:
                var sc = Float32(0.0)
                if s_idx >= 0 and s_idx < len(self.utility_scorers):
                    sc = self.utility_scorers[s_idx].score_option(n_opts, bb)
                if n_opts < _UTIL_STACK_CAP:
                    s_starts[n_opts] = child
                    s_scores[n_opts] = sc
                    s_order[n_opts] = n_opts
                else:
                    overflow = True
                child = Int(self.nodes[child].subtree_skip)
                n_opts += 1

            if not overflow:
                for i in range(1, n_opts):
                    var key = s_order[i]
                    var j = i - 1
                    while j >= 0 and s_scores[s_order[j]] < s_scores[key]:
                        s_order[j + 1] = s_order[j]
                        j -= 1
                    s_order[j + 1] = key

                for i in range(n_opts):
                    var ci = s_order[i]
                    if s_scores[ci] <= Float32(0.0):
                        break
                    var c_start = s_starts[ci]
                    var c_end = Int(self.nodes[c_start].subtree_skip)
                    var cs = self._eval_node(c_start, bb, state)
                    if cs != BT_FAILURE:
                        if c_start > idx + 1:
                            var r_lo = state.first_running_in_range(idx + 1, c_start)
                            if r_lo >= 0:
                                state.aborts_triggered += 1
                                state.last_aborted_node = r_lo
                                state.last_aborted_action_id = Int(self.nodes[r_lo].action_id)
                            state.abort_subtree_range(idx + 1, c_start)
                        if c_end < end_sub:
                            var r_hi = state.first_running_in_range(c_end, end_sub)
                            if r_hi >= 0:
                                state.aborts_triggered += 1
                                state.last_aborted_node = r_hi
                                state.last_aborted_action_id = Int(self.nodes[r_hi].action_id)
                            state.abort_subtree_range(c_end, end_sub)
                        return cs
                var r_all = state.first_running_in_range(idx + 1, end_sub)
                if r_all >= 0:
                    state.aborts_triggered += 1
                    state.last_aborted_node = r_all
                    state.last_aborted_action_id = Int(self.nodes[r_all].action_id)
                state.abort_subtree_range(idx + 1, end_sub)
                return BT_FAILURE

            # Rare overflow path (> 64 utility branches)
            var child_starts = List[Int](capacity=n_opts)
            var child_scores = List[Float32](capacity=n_opts)
            var order = List[Int](capacity=n_opts)
            child = idx + 1
            var k_opt = 0
            while child < end_sub:
                child_starts.append(child)
                var sc = Float32(0.0)
                if s_idx >= 0 and s_idx < len(self.utility_scorers):
                    sc = self.utility_scorers[s_idx].score_option(k_opt, bb)
                child_scores.append(sc)
                order.append(k_opt)
                child = Int(self.nodes[child].subtree_skip)
                k_opt += 1
            for i in range(1, len(order)):
                var key = order[i]
                var j = i - 1
                while j >= 0 and child_scores[order[j]] < child_scores[key]:
                    order[j + 1] = order[j]
                    j -= 1
                order[j + 1] = key
            for i in range(len(order)):
                var ci = order[i]
                if child_scores[ci] <= Float32(0.0):
                    break
                var c_start = child_starts[ci]
                var c_end = Int(self.nodes[c_start].subtree_skip)
                var cs = self._eval_node(c_start, bb, state)
                if cs != BT_FAILURE:
                    if c_start > idx + 1:
                        var r_lo = state.first_running_in_range(idx + 1, c_start)
                        if r_lo >= 0:
                            state.aborts_triggered += 1
                            state.last_aborted_node = r_lo
                            state.last_aborted_action_id = Int(self.nodes[r_lo].action_id)
                        state.abort_subtree_range(idx + 1, c_start)
                    if c_end < end_sub:
                        var r_hi = state.first_running_in_range(c_end, end_sub)
                        if r_hi >= 0:
                            state.aborts_triggered += 1
                            state.last_aborted_node = r_hi
                            state.last_aborted_action_id = Int(self.nodes[r_hi].action_id)
                        state.abort_subtree_range(c_end, end_sub)
                    return cs
            var r_all = state.first_running_in_range(idx + 1, end_sub)
            if r_all >= 0:
                state.aborts_triggered += 1
                state.last_aborted_node = r_all
                state.last_aborted_action_id = Int(self.nodes[r_all].action_id)
            state.abort_subtree_range(idx + 1, end_sub)
            return BT_FAILURE

        return BT_FAILURE

    def tick(self, bb: Blackboard, mut state: BtExecutionState, dt: Float32) -> UInt8:
        if len(self.nodes) == 0:
            return BT_FAILURE
        var safe_dt = dt if (isfinite(dt) and dt > Float32(0.0)) else Float32(0.0)
        if not isfinite(state.time_s):
            state.time_s = Float32(0.0)
        state.time_s += safe_dt
        state.tick_counter += 1
        if len(state.cooldown_ready_at) < len(self.nodes):
            state.cooldown_ready_at.resize(len(self.nodes), Float32(0.0))
        if len(state.node_running) < len(self.nodes):
            state.node_running.resize(len(self.nodes), False)
        state._ensure_nodes(len(self.nodes))

        # 1. Reactive observer pass (`BT_ABORT_LOWER_PRIORITY` / `BT_ABORT_SELF`)
        self._check_reactive_aborts(bb, state)

        # 2. Flat DFS pre-order evaluation with O(1) `subtree_skip` jumps
        return self._eval_node(0, bb, state)

    def save_json(self) -> String:
        return _bt_to_json(self)

    def load_json(mut self, json_str: String) -> Bool:
        if json_str.byte_length() == 0:
            return False
        var raw = List[UInt8](capacity=json_str.byte_length())
        for b in json_str.as_bytes():
            raw.append(b)
        var doc = parse_json(raw)
        if not doc.valid:
            return False
        var parsed = _bt_parse_json_node(doc, doc.root)
        if not parsed[0]:
            return False
        self.nodes = parsed[1].copy()
        self.open_stack.clear()
        self.utility_scorers = parsed[2].copy()
        self.subtree_names = parsed[3].copy()
        return True


@always_inline
def _bt_f32_s(v: Float32) -> String:
    return String(Float64(v)) if isfinite(v) else String("0.0")


def _bt_vec3_json(v: Vec3) -> String:
    var x = _bt_f32_s(v.x)
    var y = _bt_f32_s(v.y)
    var z = _bt_f32_s(v.z)
    return "[" + x + ", " + y + ", " + z + "]"


def _bt_to_json(tree: BehaviorTree) -> String:
    var out = String('{"version": 1, "nodes": [')
    for i in range(len(tree.nodes)):
        if i > 0:
            out += ", "
        ref nd = tree.nodes[i]
        out += (
            '{"kind": ' + String(Int(nd.kind))
            + ', "abort_mode": ' + String(Int(nd.abort_mode))
            + ', "cmp_op": ' + String(Int(nd.cmp_op))
            + ', "subtree_skip": ' + String(Int(nd.subtree_skip))
            + ', "parent_idx": ' + String(Int(nd.parent_idx))
            + ', "bb_key": ' + String(Int(nd.bb_key))
            + ', "action_id": ' + String(Int(nd.action_id))
            + ', "param_f32": ' + _bt_f32_s(nd.param_f32)
            + "}"
        )
    out += '], "utility_scorers": ['
    for si in range(len(tree.utility_scorers)):
        if si > 0:
            out += ", "
        ref sc = tree.utility_scorers[si]
        out += '{"use_geometric_mean": ' + ("true" if sc.use_geometric_mean else "false") + ', "options": ['
        for oi in range(len(sc.options)):
            if oi > 0:
                out += ", "
            ref opt = sc.options[oi]
            out += (
                '{"option_id": ' + String(opt.option_id)
                + ', "weight": ' + _bt_f32_s(opt.weight)
                + ', "considerations": ['
            )
            for ci in range(len(opt.considerations)):
                if ci > 0:
                    out += ", "
                ref c = opt.considerations[ci]
                out += (
                    '{"bb_key": ' + String(c.bb_key)
                    + ', "input_min": ' + _bt_f32_s(c.input_min)
                    + ', "input_max": ' + _bt_f32_s(c.input_max)
                    + ', "curve_kind": ' + String(Int(c.curve_kind))
                    + ', "exponent": ' + _bt_f32_s(c.exponent)
                    + ', "invert": ' + ("true" if c.invert else "false")
                    + "}"
                )
            out += "]}"
        out += "]}"
    out += '], "subtree_names": ['
    for sni in range(len(tree.subtree_names)):
        if sni > 0:
            out += ", "
        out += json_quote(tree.subtree_names[sni])
    out += "]}"
    return out^


def _bt_parse_json_node(
    doc: JsonDocument, node: Int
) -> Tuple[Bool, List[BtNode], List[UtilityAiScorer], List[String]]:
    var empty_nodes = List[BtNode]()
    var empty_scorers = List[UtilityAiScorer]()
    var empty_subtrees = List[String]()
    if node < 0 or node >= len(doc.nodes) or doc.nodes[node].kind != 5:
        return (False, empty_nodes^, empty_scorers^, empty_subtrees^)

    var nodes_arr = doc.object_get(node, "nodes")
    if nodes_arr < 0 or nodes_arr >= len(doc.nodes) or doc.nodes[nodes_arr].kind != 4:
        return (False, empty_nodes^, empty_scorers^, empty_subtrees^)

    var new_scorers = List[UtilityAiScorer]()
    var scorers_arr = doc.object_get(node, "utility_scorers")
    if scorers_arr >= 0:
        if scorers_arr >= len(doc.nodes) or doc.nodes[scorers_arr].kind != 4:
            return (False, empty_nodes^, empty_scorers^, empty_subtrees^)
        var n_sc = doc.array_size(scorers_arr)
        if n_sc > 4096:
            return (False, empty_nodes^, empty_scorers^, empty_subtrees^)
        for si in range(n_sc):
            var sc_n = doc.at(scorers_arr, si)
            if sc_n < 0 or doc.nodes[sc_n].kind != 5:
                return (False, empty_nodes^, empty_scorers^, empty_subtrees^)
            var use_geo = doc.boolean(doc.object_get(sc_n, "use_geometric_mean"), True)
            var scorer = UtilityAiScorer(use_geo)
            var opts_n = doc.object_get(sc_n, "options")
            if opts_n >= 0:
                if doc.nodes[opts_n].kind != 4:
                    return (False, empty_nodes^, empty_scorers^, empty_subtrees^)
                var n_op = doc.array_size(opts_n)
                if n_op > 4096:
                    return (False, empty_nodes^, empty_scorers^, empty_subtrees^)
                for oi in range(n_op):
                    var op_n = doc.at(opts_n, oi)
                    if op_n < 0 or doc.nodes[op_n].kind != 5:
                        return (False, empty_nodes^, empty_scorers^, empty_subtrees^)
                    var oid = doc.integer(doc.object_get(op_n, "option_id"), 0)
                    var w_d = doc.number(doc.object_get(op_n, "weight"), 1.0)
                    if not isfinite(w_d) or not isfinite(Float32(w_d)):
                        return (False, empty_nodes^, empty_scorers^, empty_subtrees^)
                    var opt = UtilityOption(oid, Float32(w_d))
                    var cons_n = doc.object_get(op_n, "considerations")
                    if cons_n >= 0:
                        if doc.nodes[cons_n].kind != 4:
                            return (False, empty_nodes^, empty_scorers^, empty_subtrees^)
                        var n_con = doc.array_size(cons_n)
                        if n_con > 4096:
                            return (False, empty_nodes^, empty_scorers^, empty_subtrees^)
                        for ci in range(n_con):
                            var cn = doc.at(cons_n, ci)
                            if cn < 0 or doc.nodes[cn].kind != 5:
                                return (False, empty_nodes^, empty_scorers^, empty_subtrees^)
                            var c_bb = doc.integer(doc.object_get(cn, "bb_key"), -1)
                            var c_min = doc.number(doc.object_get(cn, "input_min"), 0.0)
                            var c_max = doc.number(doc.object_get(cn, "input_max"), 1.0)
                            var c_kind = doc.integer(doc.object_get(cn, "curve_kind"), Int(CURVE_LINEAR))
                            var c_exp = doc.number(doc.object_get(cn, "exponent"), 1.0)
                            var c_inv = doc.boolean(doc.object_get(cn, "invert"), False)
                            if (
                                c_kind < 0
                                or c_kind > Int(CURVE_INVERSE)
                                or not isfinite(c_min)
                                or not isfinite(Float32(c_min))
                                or not isfinite(c_max)
                                or not isfinite(Float32(c_max))
                                or not isfinite(c_exp)
                                or not isfinite(Float32(c_exp))
                            ):
                                return (False, empty_nodes^, empty_scorers^, empty_subtrees^)
                            opt.add_consideration(
                                UtilityConsideration(
                                    c_bb,
                                    Float32(c_min),
                                    Float32(c_max),
                                    UInt8(c_kind),
                                    Float32(c_exp),
                                    c_inv,
                                )
                            )
                    _ = scorer.add_option(opt^)
            new_scorers.append(scorer^)

    var new_subtrees = List[String]()
    var sub_arr = doc.object_get(node, "subtree_names")
    if sub_arr >= 0:
        if sub_arr >= len(doc.nodes) or doc.nodes[sub_arr].kind != 4:
            return (False, empty_nodes^, empty_scorers^, empty_subtrees^)
        var n_sub = doc.array_size(sub_arr)
        if n_sub > 4096:
            return (False, empty_nodes^, empty_scorers^, empty_subtrees^)
        new_subtrees = List[String](capacity=n_sub)
        for sni in range(n_sub):
            new_subtrees.append(doc.text(doc.at(sub_arr, sni), ""))

    var n_nodes = doc.array_size(nodes_arr)
    if n_nodes > 65536:
        return (False, empty_nodes^, empty_scorers^, empty_subtrees^)
    var new_nodes = List[BtNode](capacity=n_nodes)
    for i in range(n_nodes):
        var nd_n = doc.at(nodes_arr, i)
        if nd_n < 0 or doc.nodes[nd_n].kind != 5:
            return (False, empty_nodes^, empty_scorers^, empty_subtrees^)
        var k_n = doc.object_get(nd_n, "kind")
        if k_n < 0 or doc.nodes[k_n].kind != 2:
            return (False, empty_nodes^, empty_scorers^, empty_subtrees^)
        var kind = doc.integer(k_n, -1)
        if kind < 0 or kind > Int(BT_NODE_LAST):
            return (False, empty_nodes^, empty_scorers^, empty_subtrees^)
        var abort_mode = doc.integer(doc.object_get(nd_n, "abort_mode"), Int(BT_ABORT_NONE))
        if abort_mode < 0 or abort_mode > Int(BT_ABORT_BOTH):
            return (False, empty_nodes^, empty_scorers^, empty_subtrees^)
        var cmp_op = doc.integer(doc.object_get(nd_n, "cmp_op"), Int(BT_CMP_EQ))
        if cmp_op < 0 or cmp_op > Int(BT_CMP_LAST):
            return (False, empty_nodes^, empty_scorers^, empty_subtrees^)
        var subtree_skip = doc.integer(doc.object_get(nd_n, "subtree_skip"), i + 1)
        if subtree_skip <= i or subtree_skip > n_nodes:
            return (False, empty_nodes^, empty_scorers^, empty_subtrees^)
        var parent_idx = doc.integer(doc.object_get(nd_n, "parent_idx"), -1)
        if parent_idx < -1 or parent_idx >= i:
            return (False, empty_nodes^, empty_scorers^, empty_subtrees^)
        var bb_key = doc.integer(doc.object_get(nd_n, "bb_key"), -1)
        var action_id = doc.integer(doc.object_get(nd_n, "action_id"), -1)
        var pf_d = doc.number(doc.object_get(nd_n, "param_f32"), 0.0)
        if not isfinite(pf_d) or not isfinite(Float32(pf_d)):
            return (False, empty_nodes^, empty_scorers^, empty_subtrees^)
        if kind == Int(BT_NODE_UTILITY_SELECT) and action_id >= len(new_scorers):
            return (False, empty_nodes^, empty_scorers^, empty_subtrees^)
        new_nodes.append(
            BtNode(
                UInt8(kind),
                UInt8(abort_mode),
                UInt8(cmp_op),
                Int32(subtree_skip),
                Int32(parent_idx),
                Int32(bb_key),
                Int32(action_id),
                Float32(pf_d),
            )
        )
    return (True, new_nodes^, new_scorers^, new_subtrees^)


# =========================================================================
# 4. SIMD8 SpatialPerception (Vision Cones + PhysicsWorld LOS + Hearing)
# =========================================================================

@fieldwise_init
struct PerceivedStimulus(Copyable, ImplicitlyCopyable, Movable):
    var stimulus_index: Int
    var body_id: Int
    var team_id: Int
    var visible: Bool
    var audible: Bool
    var distance: Float32
    var direction: Vec3
    var vision_score: Float32
    var sound_intensity: Float32


struct SpatialPerception(Copyable, Movable):
    """SoA 8-wide SIMD sensory perception system evaluating 8 stimuli per `F8` vector
    for vision-cone frustum & inverse-square acoustic attenuation, gated by `PhysicsWorld.raycast` LOS."""
    var count: Int
    var padded: Int
    var sx: List[Float32]
    var sy: List[Float32]
    var sz: List[Float32]
    var loudness: List[Float32]
    var body_id: List[Int]
    var team_id: List[Int]
    var active: List[Bool]

    def __init__(out self):
        self.count = 0
        self.padded = 0
        self.sx = List[Float32]()
        self.sy = List[Float32]()
        self.sz = List[Float32]()
        self.loudness = List[Float32]()
        self.body_id = List[Int]()
        self.team_id = List[Int]()
        self.active = List[Bool]()

    def clear(mut self):
        self.count = 0
        self.padded = 0
        self.sx.clear()
        self.sy.clear()
        self.sz.clear()
        self.loudness.clear()
        self.body_id.clear()
        self.team_id.clear()
        self.active.clear()

    def _pad_columns(mut self):
        var req = ((self.count + LANES - 1) // LANES) * LANES
        while len(self.sx) < req:
            self.sx.append(Float32(1.0e6))
            self.sy.append(Float32(1.0e6))
            self.sz.append(Float32(1.0e6))
            self.loudness.append(Float32(0.0))
            self.body_id.append(-1)
            self.team_id.append(-1)
            self.active.append(False)
        self.padded = req

    def add_stimulus(
        mut self,
        pos: Vec3,
        loudness: Float32 = 0.0,
        body_id: Int = -1,
        team_id: Int = 0,
    ) -> Int:
        var idx = self.count
        self.count += 1
        self._pad_columns()
        self.sx[idx] = pos.x
        self.sy[idx] = pos.y
        self.sz[idx] = pos.z
        self.loudness[idx] = max(Float32(0.0), loudness)
        self.body_id[idx] = body_id
        self.team_id[idx] = team_id
        self.active[idx] = True
        return idx

    def update_stimulus_pos(mut self, idx: Int, pos: Vec3, loudness: Float32 = -1.0):
        if idx < 0 or idx >= self.count:
            return
        self.sx[idx] = pos.x
        self.sy[idx] = pos.y
        self.sz[idx] = pos.z
        if loudness >= Float32(0.0):
            self.loudness[idx] = loudness

    def query_perceiver(
        self,
        world: PhysicsWorld,
        eye_pos: Vec3,
        forward: Vec3,
        fov_deg: Float32 = 110.0,
        max_vision_dist: Float32 = 35.0,
        hearing_threshold: Float32 = 0.05,
        occlude_filter: CollisionFilter = CollisionFilter(CAT_ALL, CAT_ALL, 0),
        ignore_body_id: Int = -1,
        ignore_team_id: Int = -999999,
    ) -> List[PerceivedStimulus]:
        var out = List[PerceivedStimulus]()
        if self.count == 0:
            return out^

        var fwd = forward.normalized()
        if fwd.length_squared() < Float32(0.5):
            fwd = Vec3(0.0, 0.0, 1.0)
        var cos_half_fov = det_cos(fov_deg * Float32(0.5) * _AI_DEG_TO_RAD)

        var ex = F8(eye_pos.x)
        var ey = F8(eye_pos.y)
        var ez = F8(eye_pos.z)
        var fx = F8(fwd.x)
        var fy = F8(fwd.y)
        var fz = F8(fwd.z)
        var max_v_f8 = F8(max_vision_dist)
        var cos_f8 = F8(cos_half_fov)
        var hear_f8 = F8(hearing_threshold)

        var sx_ptr = self.sx.unsafe_ptr()
        var sy_ptr = self.sy.unsafe_ptr()
        var sz_ptr = self.sz.unsafe_ptr()
        var loud_ptr = self.loudness.unsafe_ptr()

        var n_batches = self.padded // LANES
        for b in range(n_batches):
            var at = b * LANES
            var dx = sx_ptr.unsafe_load[width=LANES](at) - ex
            var dy = sy_ptr.unsafe_load[width=LANES](at) - ey
            var dz = sz_ptr.unsafe_load[width=LANES](at) - ez
            var d2 = dx * dx + dy * dy + dz * dz
            var dist = sqrt(max(d2, F8(1.0e-12)))
            var inv_d = F8(1.0) / dist
            var cos_ang = (dx * fx + dy * fy + dz * fz) * inv_d

            var in_cone = dist.le(max_v_f8) & cos_ang.ge(cos_f8)
            var sound_int = loud_ptr.unsafe_load[width=LANES](at) / max(F8(1.0), d2)
            var is_audible = sound_int.ge(hear_f8)
            var candidate = in_cone | is_audible
            if not candidate.reduce_or():
                continue

            comptime for lane in range(LANES):
                var idx = at + lane
                if idx < self.count and self.active[idx] and candidate[lane]:
                    var t_id = self.team_id[idx]
                    var b_id = self.body_id[idx]
                    if b_id != ignore_body_id and t_id != ignore_team_id:
                        var d_s = dist[lane]
                        var dir_s = Vec3(dx[lane], dy[lane], dz[lane]) * inv_d[lane] if d_s > Float32(1.0e-5) else fwd
                        var vis = False
                        var vis_score = Float32(0.0)

                        if in_cone[lane]:
                            if d_s <= Float32(1.0e-4):
                                vis = True
                                vis_score = Float32(1.0)
                            else:
                                var hit = world.raycast(eye_pos, dir_s, d_s, occlude_filter, ignore_body_id)
                                if (not hit.hit) or hit.body_id == b_id or hit.distance >= d_s - Float32(0.05):
                                    vis = True
                                    var dist_falloff = Float32(1.0) - d_s / max(Float32(0.01), max_vision_dist)
                                    vis_score = max(Float32(0.0), dist_falloff * max(Float32(0.0), cos_ang[lane]))

                        var aud = is_audible[lane]
                        if vis or aud:
                            out.append(PerceivedStimulus(
                                idx, b_id, t_id, vis, aud, d_s, dir_s, vis_score, sound_int[lane],
                            ))

        return out^


# =========================================================================
# 5. Leaf Task Library, Tactical AI Resource, BehaviorTreeComponent & AiPlugin
# =========================================================================

comptime BT_TASK_MOVE_TO: Int = 0
comptime BT_TASK_WAIT: Int = 1
comptime BT_TASK_ROTATE_TO: Int = 2
comptime BT_TASK_SET_BLACKBOARD: Int = 3
comptime BT_TASK_RUN_EQS: Int = 4
comptime BT_TASK_FIND_COVER: Int = 5

comptime BB_VALUE_FLOAT: Int = 0
comptime BB_VALUE_INT: Int = 1
comptime BB_VALUE_VEC3: Int = 2
comptime BB_VALUE_BOOL: Int = 3
comptime BB_VALUE_ENTITY: Int = 4

comptime _TASK_IDLE: Int = 0
comptime _TASK_ACTIVE: Int = 1
comptime _TASK_DONE: Int = 2

comptime _RAD_TO_DEG: Float32 = 57.29577951
comptime _BT_DEG_TO_RAD: Float32 = 0.01745329252
comptime PerceptionBbSyncFn = def(Int, UInt64, Int) thin -> Bool


struct BtTaskSpec(Copyable, ImplicitlyCopyable, Movable):
    var kind: Int
    var action_id: Int
    var bb_key: Int
    var value_type: Int
    var value_f32: Float32
    var value_int: Int
    var value_vec: Vec3
    var value_bool: Bool
    var value_entity: UInt64
    var radius: Float32  # MoveTo acceptance / RotateTo tol (deg) / Wait s / FindCover search radius
    var aux_key: Int     # FindCover/RunEQS threat Vec3 blackboard key (-1 if unused)
    var aux_f32: Float32 # FindCover crouch height

    def __init__(
        out self,
        kind: Int,
        action_id: Int,
        bb_key: Int = -1,
        radius: Float32 = 0.0,
        aux_key: Int = -1,
        aux_f32: Float32 = 0.8,
    ):
        self.kind = kind
        self.action_id = action_id
        self.bb_key = bb_key
        self.value_type = BB_VALUE_FLOAT
        self.value_f32 = 0.0
        self.value_int = 0
        self.value_vec = Vec3()
        self.value_bool = False
        self.value_entity = 0
        self.radius = radius
        self.aux_key = aux_key
        self.aux_f32 = aux_f32


struct BtAgentContext(Copyable, Movable):
    """Agent body state the task library reads and writes."""
    var position: Vec3
    var yaw_deg: Float32  # forward = (sin(yaw), 0, cos(yaw))
    var turn_rate_deg: Float32
    var velocity: Vec3
    var follower: NavPathFollower
    var auto_integrate: Bool

    def __init__(out self, position: Vec3 = Vec3(), max_speed: Float32 = 3.5):
        self.position = position
        self.yaw_deg = 0.0
        self.turn_rate_deg = 360.0
        self.velocity = Vec3()
        self.follower = NavPathFollower(max_speed)
        self.auto_integrate = True


struct BtTaskLibrary(Copyable, Movable):
    var specs: List[BtTaskSpec]
    var phase: List[Int]
    var last_exec: List[Int]
    var timer: List[Float32]
    var goal_cache: List[Vec3]
    var eqs_handle: List[Int]
    var eqs_queries: List[EnvQuery]
    var services: BtServiceRegistry
    var eqs_tasks_executed: Int
    var cover_tasks_executed: Int

    def __init__(out self):
        self.specs = List[BtTaskSpec]()
        self.phase = List[Int]()
        self.last_exec = List[Int]()
        self.timer = List[Float32]()
        self.goal_cache = List[Vec3]()
        self.eqs_handle = List[Int]()
        self.eqs_queries = List[EnvQuery]()
        self.services = BtServiceRegistry()
        self.eqs_tasks_executed = 0
        self.cover_tasks_executed = 0

    def register_service(mut self, service_id: Int, callback: BtServiceCallback):
        self.services.register(service_id, callback)

    def _add(mut self, spec: BtTaskSpec) -> Int:
        self.specs.append(spec)
        self.phase.append(_TASK_IDLE)
        self.last_exec.append(0)
        self.timer.append(0.0)
        self.goal_cache.append(Vec3())
        self.eqs_handle.append(-1)
        return len(self.specs) - 1

    def add_move_to(mut self, action_id: Int, target_key: Int, acceptance_radius: Float32 = 0.4) -> Int:
        return self._add(BtTaskSpec(BT_TASK_MOVE_TO, action_id, target_key, max(Float32(0.05), acceptance_radius)))

    def add_wait(mut self, action_id: Int, seconds: Float32) -> Int:
        return self._add(BtTaskSpec(BT_TASK_WAIT, action_id, -1, max(Float32(0.0), seconds)))

    def add_rotate_to(mut self, action_id: Int, target_key: Int, tolerance_deg: Float32 = 3.0) -> Int:
        return self._add(BtTaskSpec(BT_TASK_ROTATE_TO, action_id, target_key, max(Float32(0.1), tolerance_deg)))

    def add_set_float(mut self, action_id: Int, key: Int, value: Float32) -> Int:
        var s = BtTaskSpec(BT_TASK_SET_BLACKBOARD, action_id, key)
        s.value_type = BB_VALUE_FLOAT
        s.value_f32 = value
        return self._add(s)

    def add_set_int(mut self, action_id: Int, key: Int, value: Int) -> Int:
        var s = BtTaskSpec(BT_TASK_SET_BLACKBOARD, action_id, key)
        s.value_type = BB_VALUE_INT
        s.value_int = value
        return self._add(s)

    def add_set_vec3(mut self, action_id: Int, key: Int, value: Vec3) -> Int:
        var s = BtTaskSpec(BT_TASK_SET_BLACKBOARD, action_id, key)
        s.value_type = BB_VALUE_VEC3
        s.value_vec = value
        return self._add(s)

    def add_set_bool(mut self, action_id: Int, key: Int, value: Bool) -> Int:
        var s = BtTaskSpec(BT_TASK_SET_BLACKBOARD, action_id, key)
        s.value_type = BB_VALUE_BOOL
        s.value_bool = value
        return self._add(s)

    def add_set_entity(mut self, action_id: Int, key: Int, value: UInt64) -> Int:
        var s = BtTaskSpec(BT_TASK_SET_BLACKBOARD, action_id, key)
        s.value_type = BB_VALUE_ENTITY
        s.value_entity = value
        return self._add(s)

    def add_run_eqs(
        mut self,
        action_id: Int,
        out_bb_key: Int,
        var query: EnvQuery,
        threat_key: Int = -1,
    ) -> Int:
        var q_idx = len(self.eqs_queries)
        self.eqs_queries.append(query^)
        var s = BtTaskSpec(BT_TASK_RUN_EQS, action_id, out_bb_key, Float32(0.0), threat_key)
        s.value_int = q_idx
        return self._add(s)

    def add_find_cover(
        mut self,
        action_id: Int,
        out_bb_key: Int,
        threat_key: Int,
        search_radius: Float32 = 12.0,
        crouch_height: Float32 = 0.8,
    ) -> Int:
        var s = BtTaskSpec(
            BT_TASK_FIND_COVER,
            action_id,
            out_bb_key,
            max(Float32(1.0), search_radius),
            threat_key,
            max(Float32(0.2), crouch_height),
        )
        return self._add(s)

    def prime(self, mut state: BtExecutionState):
        for i in range(len(self.specs)):
            state.set_action_status(self.specs[i].action_id, BT_RUNNING)

    def _exec_count(self, state: BtExecutionState, aid: Int) -> Int:
        if aid >= 0 and aid < len(state.action_exec_counts):
            return state.action_exec_counts[aid]
        return 0

    def _start(mut self, i: Int, bb: Blackboard, mut ctx: BtAgentContext, nav: NavMesh):
        var sp = self.specs[i]
        self.timer[i] = 0.0
        self.eqs_handle[i] = -1
        if sp.kind == BT_TASK_MOVE_TO:
            var tgt = bb.get_vec3(sp.bb_key)
            self.goal_cache[i] = tgt
            ctx.follower.arrival_radius = sp.radius
            ctx.follower.set_goal(nav, ctx.position, tgt)

    def _abort(mut self, i: Int, mut ctx: BtAgentContext):
        self.eqs_handle[i] = -1
        if self.specs[i].kind == BT_TASK_MOVE_TO:
            ctx.follower.stop()
            ctx.velocity = Vec3()

    def _abort(mut self, i: Int, mut ctx: BtAgentContext, mut eqs_mgr: EnvQueryManager):
        if self.eqs_handle[i] >= 0:
            _ = eqs_mgr.cancel(self.eqs_handle[i])
        self.eqs_handle[i] = -1
        if self.specs[i].kind == BT_TASK_MOVE_TO:
            ctx.follower.stop()
            ctx.velocity = Vec3()

    def cancel_all_eqs(mut self, mut eqs_mgr: EnvQueryManager):
        """Cancels any pending EQS jobs owned by this task library (cleanup / disable / abort)."""
        for i in range(len(self.eqs_handle)):
            if self.eqs_handle[i] >= 0:
                _ = eqs_mgr.cancel(self.eqs_handle[i])
                self.eqs_handle[i] = -1

    def _prepare_eqs_query(
        self, sp: BtTaskSpec, bb: Blackboard, ctx: BtAgentContext
    ) -> EnvQuery:
        """Copies the registered EQS template, centers it on the agent, and binds `threat_key`
        from the live blackboard into all threat-referenced EQS tests (`#086`)."""
        var q = self.eqs_queries[sp.value_int].copy()
        q.center = ctx.position
        if sp.aux_key >= 0 and sp.aux_key < len(bb.vecs):
            q.bind_threat(bb.get_vec3(sp.aux_key))
        return q^

    def _step(mut self, i: Int, mut bb: Blackboard, mut ctx: BtAgentContext, nav: NavMesh, dt: Float32) -> UInt8:
        var sp = self.specs[i]
        if sp.kind == BT_TASK_SET_BLACKBOARD:
            if sp.value_type == BB_VALUE_FLOAT:
                bb.set_float(sp.bb_key, sp.value_f32)
            elif sp.value_type == BB_VALUE_INT:
                bb.set_int(sp.bb_key, sp.value_int)
            elif sp.value_type == BB_VALUE_VEC3:
                bb.set_vec3(sp.bb_key, sp.value_vec)
            elif sp.value_type == BB_VALUE_BOOL:
                bb.set_bool(sp.bb_key, sp.value_bool)
            else:
                bb.set_entity(sp.bb_key, sp.value_entity)
            return BT_SUCCESS
        if sp.kind == BT_TASK_WAIT:
            self.timer[i] += dt
            return BT_SUCCESS if self.timer[i] >= sp.radius - Float32(1.0e-5) else BT_RUNNING
        if sp.kind == BT_TASK_ROTATE_TO:
            var tgt = bb.get_vec3(sp.bb_key)
            var dx = tgt.x - ctx.position.x
            var dz = tgt.z - ctx.position.z
            if dx * dx + dz * dz < Float32(1.0e-8):
                return BT_SUCCESS
            var want = det_atan2(dx, dz) * _RAD_TO_DEG
            var diff = want - ctx.yaw_deg
            while diff > Float32(180.0):
                diff -= Float32(360.0)
            while diff < Float32(-180.0):
                diff += Float32(360.0)
            if abs(diff) <= sp.radius:
                return BT_SUCCESS
            var step = ctx.turn_rate_deg * dt
            if abs(diff) <= step:
                ctx.yaw_deg = want
                return BT_SUCCESS
            ctx.yaw_deg += step if diff > Float32(0.0) else -step
            return BT_RUNNING
        if sp.kind == BT_TASK_RUN_EQS:
            # Nav-only live EQS evaluation via unified `EnvQueryManager` when ticked without PhysicsWorld
            var q_idx = sp.value_int
            if q_idx < 0 or q_idx >= len(self.eqs_queries):
                return BT_FAILURE
            var q = self._prepare_eqs_query(sp, bb, ctx)
            var empty_phys = PhysicsWorld()
            var tmp_mgr = EnvQueryManager(256)
            var res = tmp_mgr.evaluate_now(q, nav, empty_phys)
            self.eqs_tasks_executed += 1
            if res.best_index >= 0 and res.best_index < len(res.items):
                bb.set_vec3(sp.bb_key, res.items[res.best_index].pos)
                return BT_SUCCESS
            return BT_FAILURE
        if sp.kind == BT_TASK_FIND_COVER:
            return BT_FAILURE
        var tgt = bb.get_vec3(sp.bb_key)
        if (tgt - self.goal_cache[i]).length_squared() > sp.radius * sp.radius:
            self.goal_cache[i] = tgt
            ctx.follower.set_goal(nav, ctx.position, tgt)
        var dx = tgt.x - ctx.position.x
        var dz = tgt.z - ctx.position.z
        if dx * dx + dz * dz <= sp.radius * sp.radius:
            ctx.velocity = Vec3()
            ctx.follower.stop()
            return BT_SUCCESS
        ctx.velocity = ctx.follower.update(nav, ctx.position, dt)
        if ctx.follower.state == NAV_FOLLOW_FAILED:
            ctx.velocity = Vec3()
            return BT_FAILURE
        if ctx.follower.state == NAV_FOLLOW_ARRIVED:
            ctx.velocity = Vec3()
            return BT_SUCCESS
        if ctx.velocity.length_squared() > Float32(1.0e-8):
            ctx.yaw_deg = det_atan2(ctx.velocity.x, ctx.velocity.z) * _RAD_TO_DEG
        return BT_RUNNING

    def _step_with_physics(
        mut self,
        i: Int,
        mut bb: Blackboard,
        mut ctx: BtAgentContext,
        nav: NavMesh,
        physics: PhysicsWorld,
        dt: Float32,
    ) -> UInt8:
        var sp = self.specs[i]
        if sp.kind == BT_TASK_RUN_EQS:
            var q_idx = sp.value_int
            if q_idx < 0 or q_idx >= len(self.eqs_queries):
                return BT_FAILURE
            var q = self._prepare_eqs_query(sp, bb, ctx)
            var tmp_mgr = EnvQueryManager(256)
            var res = tmp_mgr.evaluate_now(q, nav, physics)
            self.eqs_tasks_executed += 1
            if res.best_index >= 0 and res.best_index < len(res.items):
                bb.set_vec3(sp.bb_key, res.items[res.best_index].pos)
                return BT_SUCCESS
            return BT_FAILURE
        if sp.kind == BT_TASK_FIND_COVER:
            var threat = bb.get_vec3(sp.aux_key) if sp.aux_key >= 0 else Vec3()
            var pts = generate_cover_points(nav, physics, Float32(1.0), sp.aux_f32)
            var filtered = List[CoverPoint]()
            var r2 = sp.radius * sp.radius
            for pi in range(len(pts)):
                if (pts[pi].pos - ctx.position).length_squared() <= r2:
                    filtered.append(pts[pi])
            var best_i = find_best_cover(filtered, ctx.position, threat, physics, sp.aux_f32)
            self.cover_tasks_executed += 1
            if best_i >= 0 and best_i < len(filtered):
                bb.set_vec3(sp.bb_key, filtered[best_i].pos)
                return BT_SUCCESS
            return BT_FAILURE
        return self._step(i, bb, ctx, nav, dt)

    def tick(
        mut self,
        tree: BehaviorTree,
        mut bb: Blackboard,
        mut state: BtExecutionState,
        mut ctx: BtAgentContext,
        nav: NavMesh,
        dt: Float32,
    ) -> UInt8:
        var empty_phys = PhysicsWorld()
        return self.tick_with_physics(tree, bb, state, ctx, nav, empty_phys, dt)

    def _tick_tasks(
        mut self,
        tree: BehaviorTree,
        mut bb: Blackboard,
        mut state: BtExecutionState,
        mut ctx: BtAgentContext,
        nav: NavMesh,
        physics: PhysicsWorld,
        dt: Float32,
        tactical: Bool = False,
        cover_addr: Int = 0,
        eqs_addr: Int = 0,
        entity: Entity = Entity.from_bits(0),
    ) -> UInt8:
        """Zero-alloc unified BT task-library tick for physics-only and full tactical (`CoverMap`/`EQS`) modes.
        Tracks per-task evaluation via `self.last_exec` (zero `prev_counts` list allocation) and
        unconditionally resets `_TASK_DONE` -> `_TASK_IDLE` + `BT_RUNNING` on re-entry (`#086`)."""
        var safe_dt = dt if (isfinite(dt) and dt > Float32(0.0)) else Float32(0.0)
        var st = tree.tick(bb, state, safe_dt)
        if len(self.services.bindings) > 0:
            _ = self.services.dispatch_state(state, bb, safe_dt)
        ctx.velocity = Vec3()
        var use_tactical = tactical and cover_addr != 0 and eqs_addr != 0
        for i in range(len(self.specs)):
            var aid = self.specs[i].action_id
            var cnt = self._exec_count(state, aid)
            var evaluated = cnt != self.last_exec[i]
            self.last_exec[i] = cnt
            if self.phase[i] == _TASK_DONE:
                self.phase[i] = _TASK_IDLE
                state.set_action_status(aid, BT_RUNNING)
                continue
            if evaluated:
                if self.phase[i] == _TASK_IDLE:
                    if use_tactical and self.eqs_handle[i] >= 0:
                        ref eqs_mgr = Pointer[EnvQueryManager, MutAnyOrigin](
                            unsafe_from_address=eqs_addr
                        )[unsafe_offset=0]
                        _ = eqs_mgr.cancel(self.eqs_handle[i])
                        self.eqs_handle[i] = -1
                    self._start(i, bb, ctx, nav)
                    self.phase[i] = _TASK_ACTIVE
                var r: UInt8
                if use_tactical:
                    ref cover_map = Pointer[CoverMap, MutAnyOrigin](
                        unsafe_from_address=cover_addr
                    )[unsafe_offset=0]
                    ref eqs_mgr = Pointer[EnvQueryManager, MutAnyOrigin](
                        unsafe_from_address=eqs_addr
                    )[unsafe_offset=0]
                    r = self._step_with_tactical(
                        i, bb, ctx, nav, physics, cover_map, eqs_mgr, safe_dt, entity
                    )
                else:
                    r = self._step_with_physics(i, bb, ctx, nav, physics, safe_dt)
                if r != BT_RUNNING:
                    self.phase[i] = _TASK_DONE
                    state.set_action_status(aid, r)
            elif self.phase[i] == _TASK_ACTIVE:
                self.phase[i] = _TASK_IDLE
                if use_tactical:
                    ref eqs_mgr = Pointer[EnvQueryManager, MutAnyOrigin](
                        unsafe_from_address=eqs_addr
                    )[unsafe_offset=0]
                    self._abort(i, ctx, eqs_mgr)
                else:
                    self._abort(i, ctx)
        if ctx.auto_integrate:
            if ctx.follower.offmesh_landed:
                ctx.follower.offmesh_landed = False
                ctx.position = ctx.follower.offmesh_to
            if ctx.follower.state == NAV_FOLLOW_OFFMESH_TRAVERSE:
                ctx.position = ctx.follower.offmesh_position()
            elif ctx.velocity.length_squared() > Float32(0.0):
                var np = ctx.position + ctx.velocity * safe_dt
                var near = nav.find_nearest_poly(np, Float32(2.0))
                if near[0] >= 0:
                    np.y = near[1].y
                ctx.position = np
        return st

    def tick_with_physics(
        mut self,
        tree: BehaviorTree,
        mut bb: Blackboard,
        mut state: BtExecutionState,
        mut ctx: BtAgentContext,
        nav: NavMesh,
        physics: PhysicsWorld,
        dt: Float32,
    ) -> UInt8:
        return self._tick_tasks(tree, bb, state, ctx, nav, physics, dt)

    def _step_with_tactical(
        mut self,
        i: Int,
        mut bb: Blackboard,
        mut ctx: BtAgentContext,
        nav: NavMesh,
        physics: PhysicsWorld,
        mut cover_map: CoverMap,
        mut eqs_mgr: EnvQueryManager,
        dt: Float32,
        entity: Entity = Entity.from_bits(0),
    ) -> UInt8:
        """Executes `BT_TASK_FIND_COVER` via cached spatial-hashed `CoverMap` and
        `BT_TASK_RUN_EQS` asynchronously across frames via `eqs_handle` + `eqs_mgr.take_result`.
        Global frame budget is enforced once per frame by `eqs_mgr.step_budgeted_ecs`."""
        var sp = self.specs[i]
        if sp.kind == BT_TASK_FIND_COVER:
            var threat = bb.get_vec3(sp.aux_key) if sp.aux_key >= 0 else Vec3()
            if cover_map.baked_epoch != nav.epoch or len(cover_map.points) == 0:
                _ = cover_map.bake(nav, physics, Float32(1.0), sp.aux_f32)
            var found = cover_map.find_best_cover(ctx.position, threat, physics, sp.radius, sp.aux_f32)
            self.cover_tasks_executed += 1
            if found[0]:
                bb.set_vec3(sp.bb_key, found[1].pos)
                return BT_SUCCESS
            return BT_FAILURE
        if sp.kind == BT_TASK_RUN_EQS:
            var q_idx = sp.value_int
            if q_idx < 0 or q_idx >= len(self.eqs_queries):
                return BT_FAILURE
            var hid = self.eqs_handle[i]
            if hid < 0:
                var q = self._prepare_eqs_query(sp, bb, ctx)
                if entity.to_bits() != 0:
                    hid = eqs_mgr.submit_for_entity(entity, q, nav)
                else:
                    hid = eqs_mgr.submit(q, nav)
                self.eqs_handle[i] = hid
                if hid < 0:
                    return BT_FAILURE
            var q_status = eqs_mgr.status(hid)
            if q_status == EQS_STATUS_IDLE:
                self.eqs_handle[i] = -1
                return BT_FAILURE
            if q_status != EQS_STATUS_DONE:
                return BT_RUNNING
            var res = eqs_mgr.take_result(hid)
            self.eqs_handle[i] = -1
            self.eqs_tasks_executed += 1
            if res.best_index >= 0 and res.best_index < len(res.items):
                bb.set_vec3(sp.bb_key, res.items[res.best_index].pos)
                return BT_SUCCESS
            return BT_FAILURE
        return self._step_with_physics(i, bb, ctx, nav, physics, dt)

    def tick_with_tactical(
        mut self,
        tree: BehaviorTree,
        mut bb: Blackboard,
        mut state: BtExecutionState,
        mut ctx: BtAgentContext,
        nav: NavMesh,
        physics: PhysicsWorld,
        mut cover_map: CoverMap,
        mut eqs_mgr: EnvQueryManager,
        dt: Float32,
        entity: Entity = Entity.from_bits(0),
    ) -> UInt8:
        """Full tactical BT tick routing cover & EQS tasks through shared `CoverMap` & `EnvQueryManager`."""
        return self._tick_tasks(
            tree,
            bb,
            state,
            ctx,
            nav,
            physics,
            dt,
            tactical=True,
            cover_addr=Int(Pointer(to=cover_map)),
            eqs_addr=Int(Pointer(to=eqs_mgr)),
            entity=entity,
        )


def _noop_perception_sync(_res_addr: Int, _entity_bits: UInt64, _bb_addr: Int) -> Bool:
    return False


struct TacticalAiResource(Resource, Movable):
    """Unified tactical AI service bridging spatial-hashed `CoverMap`, time-sliced budgeted
    `EnvQueryManager`, Perception-to-Blackboard sync hook, and `BtTaskLibrary` stats."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.ai.TacticalAiResource")
    var eqs_queries_run: Int
    var cover_queries_run: Int
    var agent_ticks: Int
    var services_drained: Int
    var services_dispatched: Int
    var services: BtServiceRegistry
    var cover_map: CoverMap
    var eqs_manager: EnvQueryManager
    var perception_sync_fn: PerceptionBbSyncFn
    var has_perception_sync: Bool

    def __init__(out self, eqs_ops_per_frame: Int = 24):
        self.eqs_queries_run = 0
        self.cover_queries_run = 0
        self.agent_ticks = 0
        self.services_drained = 0
        self.services_dispatched = 0
        self.services = BtServiceRegistry()
        self.cover_map = CoverMap()
        self.eqs_manager = EnvQueryManager(eqs_ops_per_frame)
        self.perception_sync_fn = _noop_perception_sync
        self.has_perception_sync = False

    def set_perception_sync_hook(mut self, hook: PerceptionBbSyncFn):
        self.perception_sync_fn = hook
        self.has_perception_sync = True

    def register_service(mut self, service_id: Int, callback: BtServiceCallback):
        self.services.register(service_id, callback)

    def bake_cover_map(
        mut self,
        nav: NavMesh,
        physics: PhysicsWorld,
        spacing: Float32 = 1.0,
        crouch_height: Float32 = 0.8,
    ) -> Int:
        return self.cover_map.bake(nav, physics, spacing, crouch_height)

    def submit_eqs(mut self, query: EnvQuery, nav: NavMesh) -> Int:
        self.eqs_queries_run += 1
        return self.eqs_manager.submit(query, nav)

    def run_eqs(mut self, query: EnvQuery, nav: NavMesh, physics: PhysicsWorld) -> EqsResult:
        self.eqs_queries_run += 1
        return query.run(nav, physics)

    def find_cover(
        mut self,
        agent_pos: Vec3,
        threat_pos: Vec3,
        nav: NavMesh,
        physics: PhysicsWorld,
        search_radius: Float32 = 12.0,
        crouch_height: Float32 = 0.8,
    ) -> Tuple[Bool, CoverPoint]:
        self.cover_queries_run += 1
        if self.cover_map.baked_epoch != nav.epoch or len(self.cover_map.points) == 0:
            _ = self.cover_map.bake(nav, physics, crouch_height=crouch_height)
        return self.cover_map.find_best_cover(agent_pos, threat_pos, physics, search_radius, crouch_height)

    def find_cover_in_points(
        mut self,
        points: List[CoverPoint],
        agent_pos: Vec3,
        threat_pos: Vec3,
        physics: PhysicsWorld,
        search_radius: Float32 = 12.0,
        crouch_height: Float32 = 0.8,
    ) -> Tuple[Bool, CoverPoint]:
        self.cover_queries_run += 1
        var filtered = List[CoverPoint]()
        var r2 = search_radius * search_radius
        for i in range(len(points)):
            if search_radius <= Float32(0.0) or (points[i].pos - agent_pos).length_squared() <= r2:
                filtered.append(points[i])
        var idx = find_best_cover(filtered, agent_pos, threat_pos, physics, crouch_height)
        if idx >= 0 and idx < len(filtered):
            return (True, filtered[idx])
        return (False, CoverPoint(Vec3(), Vec3(), -1, False))


struct BehaviorTreeComponent(SerializableComponent):
    """Unified ECS AI component holding a `BehaviorTree` (or zero-copy shared `tree_slot` in
    `BehaviorTreeAssetRegistry`), `Blackboard`, `BtExecutionState`, `BtTaskLibrary`, and `BtAgentContext`."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.ai.BehaviorTreeComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "BehaviorTreeComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("AIBT")
    comptime SCHEMA_VERSION: Int = 5

    var tree: BehaviorTree
    var blackboard: Blackboard
    var state: BtExecutionState
    var tree_ref: AssetRef
    var tree_slot: Int
    var tasks: BtTaskLibrary
    var ctx: BtAgentContext
    var last_status: UInt8
    var enabled: Bool
    var tick_interval_sec: Float32
    var accum_sec: Float32

    def __init__(out self):
        self.tree = BehaviorTree()
        self.blackboard = Blackboard()
        self.state = BtExecutionState()
        self.tree_ref = AssetRef()
        self.tree_slot = -1
        self.tasks = BtTaskLibrary()
        self.ctx = BtAgentContext()
        self.last_status = UInt8(0)
        self.enabled = True
        self.tick_interval_sec = 0.0
        self.accum_sec = 0.0

    def __init__(
        out self,
        var tree: BehaviorTree,
        enabled: Bool = True,
        tick_interval_sec: Float32 = 0.0,
    ):
        self.tree = tree^
        self.blackboard = Blackboard()
        self.state = BtExecutionState()
        self.tree_ref = AssetRef()
        self.tree_slot = -1
        self.tasks = BtTaskLibrary()
        self.ctx = BtAgentContext()
        self.last_status = UInt8(0)
        self.enabled = enabled
        self.tick_interval_sec = tick_interval_sec if isfinite(tick_interval_sec) else Float32(0.0)
        self.accum_sec = 0.0

    def __init__(
        out self,
        var tree: BehaviorTree,
        var tasks: BtTaskLibrary,
        max_speed: Float32 = 3.5,
        enabled: Bool = True,
    ):
        self.tree = tree^
        self.blackboard = Blackboard()
        self.state = BtExecutionState()
        self.tree_ref = AssetRef()
        self.tree_slot = -1
        self.tasks = tasks^
        self.ctx = BtAgentContext(Vec3(), max_speed)
        self.last_status = UInt8(0)
        self.enabled = enabled
        self.tick_interval_sec = 0.0
        self.accum_sec = 0.0

    def __init__(out self, *, copy: Self):
        self.tree = copy.tree.copy()
        self.blackboard = copy.blackboard.copy()
        self.state = copy.state.copy()
        self.tree_ref = copy.tree_ref.copy()
        self.tree_slot = copy.tree_slot
        self.tasks = copy.tasks.copy()
        self.ctx = copy.ctx.copy()
        self.last_status = copy.last_status
        self.enabled = copy.enabled
        self.tick_interval_sec = copy.tick_interval_sec
        self.accum_sec = copy.accum_sec

    def write_bin(self, mut out: BlobWriter):
        # 1. Tree nodes & utility scorers
        out.u32(UInt32(len(self.tree.nodes)))
        for i in range(len(self.tree.nodes)):
            ref nd = self.tree.nodes[i]
            out.u8(nd.kind)
            out.u8(nd.abort_mode)
            out.u8(nd.cmp_op)
            out.integer(Int(nd.subtree_skip))
            out.integer(Int(nd.parent_idx))
            out.integer(Int(nd.bb_key))
            out.integer(Int(nd.action_id))
            out.f32(nd.param_f32)
        out.u32(UInt32(len(self.tree.utility_scorers)))
        for si in range(len(self.tree.utility_scorers)):
            ref sc = self.tree.utility_scorers[si]
            out.boolean(sc.use_geometric_mean)
            out.u32(UInt32(len(sc.options)))
            for oi in range(len(sc.options)):
                ref opt = sc.options[oi]
                out.integer(opt.option_id)
                out.f32(opt.weight)
                out.u32(UInt32(len(opt.considerations)))
                for ci in range(len(opt.considerations)):
                    ref c = opt.considerations[ci]
                    out.integer(c.bb_key)
                    out.f32(c.input_min)
                    out.f32(c.input_max)
                    out.u8(c.curve_kind)
                    out.f32(c.exponent)
                    out.boolean(c.invert)

        # 2. Blackboard
        out.u32(UInt32(len(self.blackboard.names)))
        for i in range(len(self.blackboard.names)):
            out.text(self.blackboard.names[i])
            out.f32(self.blackboard.floats[i])
            out.integer(self.blackboard.ints[i])
            out.vec3(self.blackboard.vecs[i])
            out.boolean(self.blackboard.get_bool(i))
            out.u64(self.blackboard.get_entity(i))

        # 3. BtExecutionState
        out.f32(self.state.time_s)
        out.integer(self.state.running_node)
        out.u32(UInt32(len(self.state.node_running)))
        for i in range(len(self.state.node_running)):
            out.boolean(self.state.node_running[i])
        out.integer(self.state.active_action_id)
        out.integer(self.state.last_aborted_node)
        out.integer(self.state.last_aborted_action_id)
        out.integer(self.state.aborts_triggered)
        out.u32(UInt32(len(self.state.cooldown_ready_at)))
        for i in range(len(self.state.cooldown_ready_at)):
            out.f32(self.state.cooldown_ready_at[i])
        out.u32(UInt32(len(self.state.action_statuses)))
        for i in range(len(self.state.action_statuses)):
            out.u8(self.state.action_statuses[i])
        out.u32(UInt32(len(self.state.action_exec_counts)))
        for i in range(len(self.state.action_exec_counts)):
            out.integer(self.state.action_exec_counts[i])

        # 4. AssetRef & component settings
        self.tree_ref.write_bin(out)
        out.boolean(self.enabled)
        out.f32(self.tick_interval_sec)
        out.f32(self.accum_sec)
        # 5. v3 extension: timers, repeat counters, service schedule, pending services & subtree names
        out.u32(UInt32(len(self.state.node_timer)))
        for i in range(len(self.state.node_timer)):
            out.f32(self.state.node_timer[i])
        out.u32(UInt32(len(self.state.node_counter)))
        for i in range(len(self.state.node_counter)):
            out.integer(self.state.node_counter[i])
        out.u32(UInt32(len(self.state.service_next)))
        for i in range(len(self.state.service_next)):
            out.f32(self.state.service_next[i])
        out.u32(UInt32(len(self.state.pending_services)))
        for i in range(len(self.state.pending_services)):
            out.integer(self.state.pending_services[i])
        out.u32(UInt32(len(self.tree.subtree_names)))
        for i in range(len(self.tree.subtree_names)):
            out.text(self.tree.subtree_names[i])
        # 6. v4 extension: tree_slot, BtTaskLibrary (`tasks`), and BtAgentContext (`ctx`)
        out.integer(self.tree_slot)
        out.u32(UInt32(len(self.tasks.specs)))
        for i in range(len(self.tasks.specs)):
            ref sp = self.tasks.specs[i]
            out.integer(sp.kind)
            out.integer(sp.action_id)
            out.integer(sp.bb_key)
            out.integer(sp.value_type)
            out.f32(sp.value_f32)
            out.integer(sp.value_int)
            out.vec3(sp.value_vec)
            out.boolean(sp.value_bool)
            out.u64(sp.value_entity)
            out.f32(sp.radius)
            out.integer(sp.aux_key)
            out.f32(sp.aux_f32)
            out.integer(self.tasks.phase[i])
            out.integer(self.tasks.last_exec[i])
            out.f32(self.tasks.timer[i])
            out.vec3(self.tasks.goal_cache[i])
        out.u32(UInt32(len(self.tasks.eqs_queries)))
        for qi in range(len(self.tasks.eqs_queries)):
            ref q = self.tasks.eqs_queries[qi]
            out.integer(q.gen_kind)
            out.vec3(q.center)
            out.f32(q.radius)
            out.f32(q.inner_radius)
            out.f32(q.spacing)
            out.integer(q.rings)
            out.integer(q.points_per_ring)
            out.boolean(q.project_to_navmesh)
            out.f32(q.target_height)
            out.u32(UInt32(len(q.tests)))
            for ti in range(len(q.tests)):
                ref t = q.tests[ti]
                out.integer(t.kind)
                out.vec3(t.ref_point)
                out.vec3(t.direction)
                out.f32(t.weight)
                out.boolean(t.prefer_high)
                out.boolean(t.filter_only)
                out.boolean(t.want_visible)
                out.f32(t.eye_height)
                out.integer(t.custom_slot)
        out.integer(self.tasks.eqs_tasks_executed)
        out.integer(self.tasks.cover_tasks_executed)
        out.vec3(self.ctx.position)
        out.f32(self.ctx.yaw_deg)
        out.f32(self.ctx.turn_rate_deg)
        out.vec3(self.ctx.velocity)
        out.f32(self.ctx.follower.max_speed)
        out.f32(self.ctx.follower.arrival_radius)
        out.boolean(self.ctx.auto_integrate)
        # 7. v5 extension: lossless EQS `los_filter`, `custom_scores`, and per-test `use_threat_ref` (#086)
        for qi in range(len(self.tasks.eqs_queries)):
            ref q = self.tasks.eqs_queries[qi]
            out.u32(q.los_filter.category)
            out.u32(q.los_filter.mask)
            out.integer(q.los_filter.group)
            out.u32(UInt32(len(q.custom_scores)))
            for csi in range(len(q.custom_scores)):
                ref slot_vals = q.custom_scores[csi]
                out.u32(UInt32(len(slot_vals)))
                for vi in range(len(slot_vals)):
                    out.f32(slot_vals[vi])
            for ti in range(len(q.tests)):
                out.boolean(q.tests[ti].use_threat_ref)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        var out = Self()
        var n_nodes = Int(reader.u32())
        if reader.failed or n_nodes < 0 or n_nodes > 65536 or n_nodes > max(0, reader.limit() - reader.offset) // 16:
            raise Error("BehaviorTreeComponent: invalid node count")
        for i in range(n_nodes):
            var kind = reader.u8()
            var abort_mode = reader.u8()
            var cmp_op = reader.u8()
            var skip = reader.integer()
            var pidx = reader.integer()
            var bbk = reader.integer()
            var aid = reader.integer()
            var pf = reader.f32()
            if reader.failed:
                raise Error("BehaviorTreeComponent: truncated node")
            if kind > BT_NODE_LAST or abort_mode > BT_ABORT_BOTH or cmp_op > BT_CMP_LAST:
                raise Error("BehaviorTreeComponent: invalid node enum")
            if skip <= i or skip > n_nodes or pidx < -1 or pidx >= i:
                raise Error("BehaviorTreeComponent: invalid node hierarchy bounds")
            out.tree.nodes.append(
                BtNode(kind, abort_mode, cmp_op, Int32(skip), Int32(pidx), Int32(bbk), Int32(aid), pf)
            )

        var n_sc = Int(reader.u32())
        if reader.failed or n_sc < 0 or n_sc > 4096:
            raise Error("BehaviorTreeComponent: invalid scorer count")
        for _ in range(n_sc):
            var use_geo = reader.boolean()
            var sc = UtilityAiScorer(use_geo)
            var n_op = Int(reader.u32())
            if reader.failed or n_op < 0 or n_op > 4096:
                raise Error("BehaviorTreeComponent: invalid option count")
            for _ in range(n_op):
                var oid = reader.integer()
                var wt = reader.f32()
                var opt = UtilityOption(oid, wt)
                var n_con = Int(reader.u32())
                if reader.failed or n_con < 0 or n_con > 4096:
                    raise Error("BehaviorTreeComponent: invalid consideration count")
                for _ in range(n_con):
                    var cbb = reader.integer()
                    var cmin = reader.f32()
                    var cmax = reader.f32()
                    var ckind = reader.u8()
                    var cexp = reader.f32()
                    var cinv = reader.boolean()
                    if reader.failed:
                        raise Error("BehaviorTreeComponent: truncated consideration")
                    if ckind > CURVE_INVERSE:
                        raise Error("BehaviorTreeComponent: invalid curve_kind")
                    opt.add_consideration(UtilityConsideration(cbb, cmin, cmax, ckind, cexp, cinv))
                _ = sc.add_option(opt^)
            out.tree.utility_scorers.append(sc^)
        for i in range(n_nodes):
            if (
                out.tree.nodes[i].kind == BT_NODE_UTILITY_SELECT
                and Int(out.tree.nodes[i].action_id) >= len(out.tree.utility_scorers)
            ):
                raise Error("BehaviorTreeComponent: invalid utility_select action_id")

        var n_bb = Int(reader.u32())
        if reader.failed or n_bb < 0 or n_bb > 65536 or n_bb > max(0, reader.limit() - reader.offset) // 16:
            raise Error("BehaviorTreeComponent: invalid blackboard count")
        for _ in range(n_bb):
            var bn = reader.text()
            var bf = reader.f32()
            var bi = reader.integer()
            var bv = reader.vec3()
            var bb_flag = False
            var bb_ent = UInt64(0)
            if version >= 2:
                bb_flag = reader.boolean()
                bb_ent = reader.u64()
            if reader.failed:
                raise Error("BehaviorTreeComponent: truncated blackboard entry")
            out.blackboard.names.append(bn)
            out.blackboard.floats.append(bf)
            out.blackboard.ints.append(bi)
            out.blackboard.vecs.append(bv)
            out.blackboard.bools.append(bb_flag)
            out.blackboard.entities.append(bb_ent)

        out.state.time_s = reader.f32()
        out.state.running_node = reader.integer()
        var n_nr = Int(reader.u32())
        if reader.failed or n_nr < 0 or n_nr > 65536 or n_nr > max(0, reader.limit() - reader.offset):
            raise Error("BehaviorTreeComponent: invalid node_running count")
        out.state.node_running = List[Bool](capacity=n_nr)
        for _ in range(n_nr):
            out.state.node_running.append(reader.boolean())
        out.state.active_action_id = reader.integer()
        out.state.last_aborted_node = reader.integer()
        out.state.last_aborted_action_id = reader.integer()
        out.state.aborts_triggered = reader.integer()

        var n_cd = Int(reader.u32())
        if reader.failed or n_cd < 0 or n_cd > 65536 or n_cd > max(0, reader.limit() - reader.offset) // 4:
            raise Error("BehaviorTreeComponent: invalid cooldown count")
        out.state.cooldown_ready_at = List[Float32](capacity=n_cd)
        for _ in range(n_cd):
            out.state.cooldown_ready_at.append(reader.f32())

        var n_as = Int(reader.u32())
        if reader.failed or n_as < 0 or n_as > 65536 or n_as > max(0, reader.limit() - reader.offset):
            raise Error("BehaviorTreeComponent: invalid action_statuses count")
        out.state.action_statuses = List[UInt8](capacity=n_as)
        for _ in range(n_as):
            out.state.action_statuses.append(reader.u8())

        var n_ae = Int(reader.u32())
        if reader.failed or n_ae < 0 or n_ae > 65536 or n_ae > max(0, reader.limit() - reader.offset) // 8:
            raise Error("BehaviorTreeComponent: invalid action_exec_counts count")
        out.state.action_exec_counts = List[Int](capacity=n_ae)
        for _ in range(n_ae):
            out.state.action_exec_counts.append(reader.integer())

        out.tree_ref = AssetRef.read_bin(reader, 1)
        out.enabled = reader.boolean()
        out.tick_interval_sec = reader.f32()
        out.accum_sec = reader.f32()
        if version >= 3:
            var n_nt = Int(reader.u32())
            if reader.failed or n_nt < 0 or n_nt > 65536:
                raise Error("BehaviorTreeComponent: invalid node_timer count")
            out.state.node_timer = List[Float32](capacity=n_nt)
            for _ in range(n_nt):
                out.state.node_timer.append(reader.f32())
            var n_nc = Int(reader.u32())
            if reader.failed or n_nc < 0 or n_nc > 65536:
                raise Error("BehaviorTreeComponent: invalid node_counter count")
            out.state.node_counter = List[Int](capacity=n_nc)
            for _ in range(n_nc):
                out.state.node_counter.append(reader.integer())
            var n_sn = Int(reader.u32())
            if reader.failed or n_sn < 0 or n_sn > 65536:
                raise Error("BehaviorTreeComponent: invalid service_next count")
            out.state.service_next = List[Float32](capacity=n_sn)
            for _ in range(n_sn):
                out.state.service_next.append(reader.f32())
            var n_ps = Int(reader.u32())
            if reader.failed or n_ps < 0 or n_ps > 65536:
                raise Error("BehaviorTreeComponent: invalid pending_services count")
            out.state.pending_services = List[Int](capacity=n_ps)
            for _ in range(n_ps):
                out.state.pending_services.append(reader.integer())
            var n_st = Int(reader.u32())
            if reader.failed or n_st < 0 or n_st > 4096:
                raise Error("BehaviorTreeComponent: invalid subtree_names count")
            out.tree.subtree_names = List[String](capacity=n_st)
            for _ in range(n_st):
                out.tree.subtree_names.append(reader.text())
        if version >= 4:
            out.tree_slot = reader.integer()
            var n_sp = Int(reader.u32())
            if reader.failed or n_sp < 0 or n_sp > 4096:
                raise Error("BehaviorTreeComponent: invalid task spec count")
            for _ in range(n_sp):
                var kind = reader.integer()
                var aid = reader.integer()
                var bbk = reader.integer()
                var vt = reader.integer()
                var vf = reader.f32()
                var vi = reader.integer()
                var vv = reader.vec3()
                var vb = reader.boolean()
                var ve = reader.u64()
                var rad = reader.f32()
                var aux_k = reader.integer()
                var aux_f = reader.f32()
                var ph = reader.integer()
                var le = reader.integer()
                var tmr = reader.f32()
                var gc = reader.vec3()
                if reader.failed:
                    raise Error("BehaviorTreeComponent: truncated task spec")
                var sp = BtTaskSpec(kind, aid, bbk, rad, aux_k, aux_f)
                sp.value_type = vt
                sp.value_f32 = vf
                sp.value_int = vi
                sp.value_vec = vv
                sp.value_bool = vb
                sp.value_entity = ve
                var idx = out.tasks._add(sp)
                out.tasks.phase[idx] = ph
                out.tasks.last_exec[idx] = le
                out.tasks.timer[idx] = tmr
                out.tasks.goal_cache[idx] = gc
            var n_eqs = Int(reader.u32())
            if reader.failed or n_eqs < 0 or n_eqs > 1024:
                raise Error("BehaviorTreeComponent: invalid eqs query count")
            for _ in range(n_eqs):
                var gk = reader.integer()
                var ctr = reader.vec3()
                var qrad = reader.f32()
                var irad = reader.f32()
                var qsp = reader.f32()
                var qrg = reader.integer()
                var qppr = reader.integer()
                var qproj = reader.boolean()
                var qth = reader.f32()
                var q = EnvQuery(gk, ctr, qrad, qsp)
                q.inner_radius = irad
                q.rings = max(1, qrg)
                q.points_per_ring = max(3, qppr)
                q.project_to_navmesh = qproj
                q.target_height = qth
                var n_t = Int(reader.u32())
                if reader.failed or n_t < 0 or n_t > 256:
                    raise Error("BehaviorTreeComponent: invalid eqs test count")
                for _ in range(n_t):
                    var tk = reader.integer()
                    var trp = reader.vec3()
                    var tdir = reader.vec3()
                    var tw = reader.f32()
                    var tph = reader.boolean()
                    var tfo = reader.boolean()
                    var twv = reader.boolean()
                    var teh = reader.f32()
                    var tcs = reader.integer()
                    var t = EqsTest(tk, trp, tw, tph)
                    t.direction = tdir
                    t.filter_only = tfo
                    t.want_visible = twv
                    t.eye_height = teh
                    t.custom_slot = tcs
                    q.tests.append(t)
                out.tasks.eqs_queries.append(q^)
            out.tasks.eqs_tasks_executed = reader.integer()
            out.tasks.cover_tasks_executed = reader.integer()
            out.ctx.position = reader.vec3()
            out.ctx.yaw_deg = reader.f32()
            out.ctx.turn_rate_deg = reader.f32()
            out.ctx.velocity = reader.vec3()
            out.ctx.follower.max_speed = reader.f32()
            out.ctx.follower.arrival_radius = reader.f32()
            out.ctx.auto_integrate = reader.boolean()
        if version >= 5:
            for qi in range(len(out.tasks.eqs_queries)):
                var lf_cat = reader.u32()
                var lf_mask = reader.u32()
                var lf_grp = reader.integer()
                if reader.failed:
                    raise Error("BehaviorTreeComponent: truncated eqs v5 los_filter")
                out.tasks.eqs_queries[qi].los_filter = CollisionFilter(lf_cat, lf_mask, lf_grp)
                var n_cs = Int(reader.u32())
                if reader.failed or n_cs < 0 or n_cs > 256:
                    raise Error("BehaviorTreeComponent: invalid eqs custom_scores count")
                for _ in range(n_cs):
                    var n_vals = Int(reader.u32())
                    if reader.failed or n_vals < 0 or n_vals > 65536:
                        raise Error("BehaviorTreeComponent: invalid eqs custom_scores slot len")
                    var slot_vals = List[Float32](capacity=n_vals)
                    for _ in range(n_vals):
                        slot_vals.append(reader.f32())
                    if reader.failed:
                        raise Error("BehaviorTreeComponent: truncated eqs custom_scores")
                    out.tasks.eqs_queries[qi].custom_scores.append(slot_vals^)
                for ti in range(len(out.tasks.eqs_queries[qi].tests)):
                    out.tasks.eqs_queries[qi].tests[ti].use_threat_ref = reader.boolean()
        if reader.failed:
            raise Error("BehaviorTreeComponent: truncated tail")
        return out^

    def write_json(self) -> String:
        var out = String('{"tree": ') + self.tree.save_json()
        out += ', "blackboard": ['
        for i in range(len(self.blackboard.names)):
            if i > 0:
                out += ", "
            out += (
                '{"name": ' + json_quote(self.blackboard.names[i])
                + ', "f32": ' + _bt_f32_s(self.blackboard.floats[i])
                + ', "int": ' + String(self.blackboard.ints[i])
                + ', "vec3": ' + _bt_vec3_json(self.blackboard.vecs[i])
                + ', "bool": ' + ("true" if self.blackboard.get_bool(i) else "false")
                + ', "entity": ' + String(self.blackboard.get_entity(i))
                + "}"
            )
        out += '], "state": {'
        out += '"time_s": ' + _bt_f32_s(self.state.time_s)
        out += ', "running_node": ' + String(self.state.running_node)
        out += ', "active_action_id": ' + String(self.state.active_action_id)
        out += ', "last_aborted_node": ' + String(self.state.last_aborted_node)
        out += ', "last_aborted_action_id": ' + String(self.state.last_aborted_action_id)
        out += ', "aborts_triggered": ' + String(self.state.aborts_triggered)
        out += ', "node_running": ['
        for i in range(len(self.state.node_running)):
            if i > 0:
                out += ", "
            out += "true" if self.state.node_running[i] else "false"
        out += '], "cooldown_ready_at": ['
        for i in range(len(self.state.cooldown_ready_at)):
            if i > 0:
                out += ", "
            out += _bt_f32_s(self.state.cooldown_ready_at[i])
        out += '], "action_statuses": ['
        for i in range(len(self.state.action_statuses)):
            if i > 0:
                out += ", "
            out += String(Int(self.state.action_statuses[i]))
        out += '], "action_exec_counts": ['
        for i in range(len(self.state.action_exec_counts)):
            if i > 0:
                out += ", "
            out += String(self.state.action_exec_counts[i])
        out += '], "node_timer": ['
        for i in range(len(self.state.node_timer)):
            if i > 0:
                out += ", "
            out += _bt_f32_s(self.state.node_timer[i])
        out += '], "node_counter": ['
        for i in range(len(self.state.node_counter)):
            if i > 0:
                out += ", "
            out += String(self.state.node_counter[i])
        out += '], "service_next": ['
        for i in range(len(self.state.service_next)):
            if i > 0:
                out += ", "
            out += _bt_f32_s(self.state.service_next[i])
        out += '], "pending_services": ['
        for i in range(len(self.state.pending_services)):
            if i > 0:
                out += ", "
            out += String(self.state.pending_services[i])
        out += "]}"
        out += ', "subtree_names": ['
        for i in range(len(self.tree.subtree_names)):
            if i > 0:
                out += ", "
            out += json_quote(self.tree.subtree_names[i])
        out += "]"
        out += ', "tree_ref": ' + self.tree_ref.write_json()
        out += ', "tree_slot": ' + String(self.tree_slot)
        out += ', "tasks": {"specs": ['
        for i in range(len(self.tasks.specs)):
            if i > 0:
                out += ", "
            ref sp = self.tasks.specs[i]
            out += (
                '{"kind": ' + String(sp.kind)
                + ', "action_id": ' + String(sp.action_id)
                + ', "bb_key": ' + String(sp.bb_key)
                + ', "value_type": ' + String(sp.value_type)
                + ', "value_f32": ' + _bt_f32_s(sp.value_f32)
                + ', "value_int": ' + String(sp.value_int)
                + ', "value_vec": ' + _bt_vec3_json(sp.value_vec)
                + ', "value_bool": ' + ("true" if sp.value_bool else "false")
                + ', "value_entity": ' + String(sp.value_entity)
                + ', "radius": ' + _bt_f32_s(sp.radius)
                + ', "aux_key": ' + String(sp.aux_key)
                + ', "aux_f32": ' + _bt_f32_s(sp.aux_f32)
                + ', "phase": ' + String(self.tasks.phase[i])
                + ', "last_exec": ' + String(self.tasks.last_exec[i])
                + ', "timer": ' + _bt_f32_s(self.tasks.timer[i])
                + ', "goal_cache": ' + _bt_vec3_json(self.tasks.goal_cache[i])
                + "}"
            )
        out += '], "eqs_queries": ['
        for qi in range(len(self.tasks.eqs_queries)):
            if qi > 0:
                out += ", "
            ref q = self.tasks.eqs_queries[qi]
            out += (
                '{"gen_kind": ' + String(q.gen_kind)
                + ', "center": ' + _bt_vec3_json(q.center)
                + ', "radius": ' + _bt_f32_s(q.radius)
                + ', "inner_radius": ' + _bt_f32_s(q.inner_radius)
                + ', "spacing": ' + _bt_f32_s(q.spacing)
                + ', "rings": ' + String(q.rings)
                + ', "points_per_ring": ' + String(q.points_per_ring)
                + ', "project_to_navmesh": ' + ("true" if q.project_to_navmesh else "false")
                + ', "target_height": ' + _bt_f32_s(q.target_height)
                + ', "los_filter": {"category": ' + String(q.los_filter.category)
                + ', "mask": ' + String(q.los_filter.mask)
                + ', "group": ' + String(q.los_filter.group)
                + '}, "custom_scores": ['
            )
            for csi in range(len(q.custom_scores)):
                if csi > 0:
                    out += ", "
                out += "["
                ref slot_vals = q.custom_scores[csi]
                for vi in range(len(slot_vals)):
                    if vi > 0:
                        out += ", "
                    out += _bt_f32_s(slot_vals[vi])
                out += "]"
            out += '], "tests": ['
            for ti in range(len(q.tests)):
                if ti > 0:
                    out += ", "
                ref t = q.tests[ti]
                out += (
                    '{"kind": ' + String(t.kind)
                    + ', "ref_point": ' + _bt_vec3_json(t.ref_point)
                    + ', "direction": ' + _bt_vec3_json(t.direction)
                    + ', "weight": ' + _bt_f32_s(t.weight)
                    + ', "prefer_high": ' + ("true" if t.prefer_high else "false")
                    + ', "filter_only": ' + ("true" if t.filter_only else "false")
                    + ', "want_visible": ' + ("true" if t.want_visible else "false")
                    + ', "eye_height": ' + _bt_f32_s(t.eye_height)
                    + ', "custom_slot": ' + String(t.custom_slot)
                    + ', "use_threat_ref": ' + ("true" if t.use_threat_ref else "false")
                    + "}"
                )
            out += "]}"
        out += '], "eqs_tasks_executed": ' + String(self.tasks.eqs_tasks_executed)
        out += ', "cover_tasks_executed": ' + String(self.tasks.cover_tasks_executed) + "}"
        out += ', "ctx": {'
        out += '"position": ' + _bt_vec3_json(self.ctx.position)
        out += ', "yaw_deg": ' + _bt_f32_s(self.ctx.yaw_deg)
        out += ', "turn_rate_deg": ' + _bt_f32_s(self.ctx.turn_rate_deg)
        out += ', "velocity": ' + _bt_vec3_json(self.ctx.velocity)
        out += ', "max_speed": ' + _bt_f32_s(self.ctx.follower.max_speed)
        out += ', "arrival_radius": ' + _bt_f32_s(self.ctx.follower.arrival_radius)
        out += ', "auto_integrate": ' + ("true" if self.ctx.auto_integrate else "false") + "}"
        out += ', "enabled": ' + ("true" if self.enabled else "false")
        out += ', "tick_interval_sec": ' + _bt_f32_s(self.tick_interval_sec)
        out += ', "accum_sec": ' + _bt_f32_s(self.accum_sec)
        out += "}"
        return out^

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var out = Self()
        if node < 0 or node >= len(doc.nodes) or doc.nodes[node].kind != 5:
            return out^

        var tree_n = doc.object_get(node, "tree")
        if tree_n >= 0:
            var parsed = _bt_parse_json_node(doc, tree_n)
            if not parsed[0]:
                raise Error("BehaviorTreeComponent: invalid tree JSON")
            out.tree.nodes = parsed[1].copy()
            out.tree.utility_scorers = parsed[2].copy()
            out.tree.subtree_names = parsed[3].copy()

        var bb_n = doc.object_get(node, "blackboard")
        if bb_n >= 0 and doc.nodes[bb_n].kind == 4:
            for i in range(doc.array_size(bb_n)):
                var entry = doc.at(bb_n, i)
                if entry < 0 or doc.nodes[entry].kind != 5:
                    continue
                var bname = doc.text(doc.object_get(entry, "name"), "")
                var bf = Float32(doc.number(doc.object_get(entry, "f32"), 0.0))
                var bi = doc.integer(doc.object_get(entry, "int"), 0)
                var vn = doc.object_get(entry, "vec3")
                var bv = Vec3()
                if vn >= 0 and doc.nodes[vn].kind == 4 and doc.array_size(vn) >= 3:
                    bv = Vec3(
                        Float32(doc.number(doc.at(vn, 0), 0.0)),
                        Float32(doc.number(doc.at(vn, 1), 0.0)),
                        Float32(doc.number(doc.at(vn, 2), 0.0)),
                    )
                var bbool = doc.boolean(doc.object_get(entry, "bool"), False)
                var bent = doc.u64(doc.object_get(entry, "entity"), UInt64(0))
                out.blackboard.names.append(bname)
                out.blackboard.floats.append(bf if isfinite(bf) else Float32(0.0))
                out.blackboard.ints.append(bi)
                out.blackboard.vecs.append(bv)
                out.blackboard.bools.append(bbool)
                out.blackboard.entities.append(bent)

        var st_n = doc.object_get(node, "state")
        if st_n >= 0 and doc.nodes[st_n].kind == 5:
            var ts = Float32(doc.number(doc.object_get(st_n, "time_s"), 0.0))
            out.state.time_s = ts if isfinite(ts) else Float32(0.0)
            out.state.running_node = doc.integer(doc.object_get(st_n, "running_node"), -1)
            out.state.active_action_id = doc.integer(doc.object_get(st_n, "active_action_id"), -1)
            out.state.last_aborted_node = doc.integer(doc.object_get(st_n, "last_aborted_node"), -1)
            out.state.last_aborted_action_id = doc.integer(doc.object_get(st_n, "last_aborted_action_id"), -1)
            out.state.aborts_triggered = doc.integer(doc.object_get(st_n, "aborts_triggered"), 0)

            var nr_n = doc.object_get(st_n, "node_running")
            if nr_n >= 0 and doc.nodes[nr_n].kind == 4:
                out.state.node_running = List[Bool](capacity=doc.array_size(nr_n))
                for i in range(doc.array_size(nr_n)):
                    out.state.node_running.append(doc.boolean(doc.at(nr_n, i), False))

            var cd_n = doc.object_get(st_n, "cooldown_ready_at")
            if cd_n >= 0 and doc.nodes[cd_n].kind == 4:
                out.state.cooldown_ready_at = List[Float32](capacity=doc.array_size(cd_n))
                for i in range(doc.array_size(cd_n)):
                    var cv = Float32(doc.number(doc.at(cd_n, i), 0.0))
                    out.state.cooldown_ready_at.append(cv if isfinite(cv) else Float32(0.0))

            var as_n = doc.object_get(st_n, "action_statuses")
            if as_n >= 0 and doc.nodes[as_n].kind == 4:
                out.state.action_statuses = List[UInt8](capacity=doc.array_size(as_n))
                for i in range(doc.array_size(as_n)):
                    out.state.action_statuses.append(UInt8(max(0, min(255, doc.integer(doc.at(as_n, i), 0)))))

            var ae_n = doc.object_get(st_n, "action_exec_counts")
            if ae_n >= 0 and doc.nodes[ae_n].kind == 4:
                out.state.action_exec_counts = List[Int](capacity=doc.array_size(ae_n))
                for i in range(doc.array_size(ae_n)):
                    out.state.action_exec_counts.append(doc.integer(doc.at(ae_n, i), 0))

            var nt_n = doc.object_get(st_n, "node_timer")
            if nt_n >= 0 and doc.nodes[nt_n].kind == 4:
                out.state.node_timer = List[Float32](capacity=doc.array_size(nt_n))
                for i in range(doc.array_size(nt_n)):
                    var tv = Float32(doc.number(doc.at(nt_n, i), 0.0))
                    out.state.node_timer.append(tv if isfinite(tv) else Float32(0.0))

            var nc_n = doc.object_get(st_n, "node_counter")
            if nc_n >= 0 and doc.nodes[nc_n].kind == 4:
                out.state.node_counter = List[Int](capacity=doc.array_size(nc_n))
                for i in range(doc.array_size(nc_n)):
                    out.state.node_counter.append(doc.integer(doc.at(nc_n, i), 0))

            var sn_n = doc.object_get(st_n, "service_next")
            if sn_n >= 0 and doc.nodes[sn_n].kind == 4:
                out.state.service_next = List[Float32](capacity=doc.array_size(sn_n))
                for i in range(doc.array_size(sn_n)):
                    var sv = Float32(doc.number(doc.at(sn_n, i), 0.0))
                    out.state.service_next.append(sv if isfinite(sv) else Float32(0.0))

            var ps_n = doc.object_get(st_n, "pending_services")
            if ps_n >= 0 and doc.nodes[ps_n].kind == 4:
                out.state.pending_services = List[Int](capacity=doc.array_size(ps_n))
                for i in range(doc.array_size(ps_n)):
                    out.state.pending_services.append(doc.integer(doc.at(ps_n, i), 0))

        var sub_n = doc.object_get(node, "subtree_names")
        if sub_n >= 0 and doc.nodes[sub_n].kind == 4:
            out.tree.subtree_names = List[String](capacity=doc.array_size(sub_n))
            for i in range(doc.array_size(sub_n)):
                out.tree.subtree_names.append(doc.text(doc.at(sub_n, i), ""))

        var ref_n = doc.object_get(node, "tree_ref")
        if ref_n >= 0:
            out.tree_ref = AssetRef.read_json(doc, ref_n)
        out.tree_slot = doc.integer(doc.object_get(node, "tree_slot"), -1)
        var tasks_n = doc.object_get(node, "tasks")
        if tasks_n >= 0 and doc.nodes[tasks_n].kind == 5:
            var sp_arr = doc.object_get(tasks_n, "specs")
            if sp_arr >= 0 and doc.nodes[sp_arr].kind == 4:
                for i in range(doc.array_size(sp_arr)):
                    var sn = doc.at(sp_arr, i)
                    if sn < 0 or doc.nodes[sn].kind != 5:
                        continue
                    var sp = BtTaskSpec(
                        doc.integer(doc.object_get(sn, "kind"), 0),
                        doc.integer(doc.object_get(sn, "action_id"), 0),
                        doc.integer(doc.object_get(sn, "bb_key"), -1),
                        Float32(doc.number(doc.object_get(sn, "radius"), 0.0)),
                        doc.integer(doc.object_get(sn, "aux_key"), -1),
                        Float32(doc.number(doc.object_get(sn, "aux_f32"), 0.8)),
                    )
                    sp.value_type = doc.integer(doc.object_get(sn, "value_type"), BB_VALUE_FLOAT)
                    sp.value_f32 = Float32(doc.number(doc.object_get(sn, "value_f32"), 0.0))
                    sp.value_int = doc.integer(doc.object_get(sn, "value_int"), 0)
                    var vv_n = doc.object_get(sn, "value_vec")
                    if vv_n >= 0 and doc.nodes[vv_n].kind == 4 and doc.array_size(vv_n) >= 3:
                        sp.value_vec = Vec3(
                            Float32(doc.number(doc.at(vv_n, 0), 0.0)),
                            Float32(doc.number(doc.at(vv_n, 1), 0.0)),
                            Float32(doc.number(doc.at(vv_n, 2), 0.0)),
                        )
                    sp.value_bool = doc.boolean(doc.object_get(sn, "value_bool"), False)
                    sp.value_entity = doc.u64(doc.object_get(sn, "value_entity"), UInt64(0))
                    var tidx = out.tasks._add(sp)
                    out.tasks.phase[tidx] = doc.integer(doc.object_get(sn, "phase"), _TASK_IDLE)
                    out.tasks.last_exec[tidx] = doc.integer(doc.object_get(sn, "last_exec"), 0)
                    out.tasks.timer[tidx] = Float32(doc.number(doc.object_get(sn, "timer"), 0.0))
                    var gc_n = doc.object_get(sn, "goal_cache")
                    if gc_n >= 0 and doc.nodes[gc_n].kind == 4 and doc.array_size(gc_n) >= 3:
                        out.tasks.goal_cache[tidx] = Vec3(
                            Float32(doc.number(doc.at(gc_n, 0), 0.0)),
                            Float32(doc.number(doc.at(gc_n, 1), 0.0)),
                            Float32(doc.number(doc.at(gc_n, 2), 0.0)),
                        )
            var eq_arr = doc.object_get(tasks_n, "eqs_queries")
            if eq_arr >= 0 and doc.nodes[eq_arr].kind == 4:
                for qi in range(doc.array_size(eq_arr)):
                    var qn = doc.at(eq_arr, qi)
                    if qn < 0 or doc.nodes[qn].kind != 5:
                        continue
                    var c_n = doc.object_get(qn, "center")
                    var ctr = Vec3()
                    if c_n >= 0 and doc.nodes[c_n].kind == 4 and doc.array_size(c_n) >= 3:
                        ctr = Vec3(
                            Float32(doc.number(doc.at(c_n, 0), 0.0)),
                            Float32(doc.number(doc.at(c_n, 1), 0.0)),
                            Float32(doc.number(doc.at(c_n, 2), 0.0)),
                        )
                    var q = EnvQuery(
                        doc.integer(doc.object_get(qn, "gen_kind"), 0),
                        ctr,
                        Float32(doc.number(doc.object_get(qn, "radius"), 5.0)),
                        Float32(doc.number(doc.object_get(qn, "spacing"), 1.0)),
                    )
                    q.inner_radius = Float32(doc.number(doc.object_get(qn, "inner_radius"), 0.0))
                    q.rings = max(1, doc.integer(doc.object_get(qn, "rings"), 2))
                    q.points_per_ring = max(3, doc.integer(doc.object_get(qn, "points_per_ring"), 12))
                    q.project_to_navmesh = doc.boolean(doc.object_get(qn, "project_to_navmesh"), True)
                    q.target_height = Float32(doc.number(doc.object_get(qn, "target_height"), 1.0))
                    var lf_n = doc.object_get(qn, "los_filter")
                    if lf_n >= 0 and doc.nodes[lf_n].kind == 5:
                        var cat_n = doc.object_get(lf_n, "category")
                        if cat_n < 0:
                            cat_n = doc.object_get(lf_n, "layer_bits")
                        var mask_n = doc.object_get(lf_n, "mask")
                        if mask_n < 0:
                            mask_n = doc.object_get(lf_n, "mask_bits")
                        var lf_cat = UInt32(doc.u64(cat_n, UInt64(CAT_ALL)))
                        var lf_mask = UInt32(doc.u64(mask_n, UInt64(CAT_ALL)))
                        var lf_grp = doc.integer(doc.object_get(lf_n, "group"), 0)
                        q.los_filter = CollisionFilter(lf_cat, lf_mask, lf_grp)
                    var cs_arr = doc.object_get(qn, "custom_scores")
                    if cs_arr >= 0 and doc.nodes[cs_arr].kind == 4:
                        for csi in range(doc.array_size(cs_arr)):
                            var sn_cs = doc.at(cs_arr, csi)
                            if sn_cs < 0 or doc.nodes[sn_cs].kind != 4:
                                continue
                            var slot_vals = List[Float32](capacity=doc.array_size(sn_cs))
                            for vi in range(doc.array_size(sn_cs)):
                                var cv = Float32(doc.number(doc.at(sn_cs, vi), 0.0))
                                slot_vals.append(cv if isfinite(cv) else Float32(0.0))
                            q.custom_scores.append(slot_vals^)
                    var t_arr = doc.object_get(qn, "tests")
                    if t_arr >= 0 and doc.nodes[t_arr].kind == 4:
                        for ti in range(doc.array_size(t_arr)):
                            var tn = doc.at(t_arr, ti)
                            if tn < 0 or doc.nodes[tn].kind != 5:
                                continue
                            var rp_n = doc.object_get(tn, "ref_point")
                            var rp = Vec3()
                            if rp_n >= 0 and doc.nodes[rp_n].kind == 4 and doc.array_size(rp_n) >= 3:
                                rp = Vec3(
                                    Float32(doc.number(doc.at(rp_n, 0), 0.0)),
                                    Float32(doc.number(doc.at(rp_n, 1), 0.0)),
                                    Float32(doc.number(doc.at(rp_n, 2), 0.0)),
                                )
                            var t = EqsTest(
                                doc.integer(doc.object_get(tn, "kind"), 0),
                                rp,
                                Float32(doc.number(doc.object_get(tn, "weight"), 1.0)),
                                doc.boolean(doc.object_get(tn, "prefer_high"), False),
                            )
                            var dr_n = doc.object_get(tn, "direction")
                            if dr_n >= 0 and doc.nodes[dr_n].kind == 4 and doc.array_size(dr_n) >= 3:
                                t.direction = Vec3(
                                    Float32(doc.number(doc.at(dr_n, 0), 0.0)),
                                    Float32(doc.number(doc.at(dr_n, 1), 0.0)),
                                    Float32(doc.number(doc.at(dr_n, 2), 1.0)),
                                )
                            t.filter_only = doc.boolean(doc.object_get(tn, "filter_only"), False)
                            t.want_visible = doc.boolean(doc.object_get(tn, "want_visible"), True)
                            t.eye_height = Float32(doc.number(doc.object_get(tn, "eye_height"), 1.6))
                            t.custom_slot = doc.integer(doc.object_get(tn, "custom_slot"), -1)
                            t.use_threat_ref = doc.boolean(doc.object_get(tn, "use_threat_ref"), False)
                            q.tests.append(t)
                    out.tasks.eqs_queries.append(q^)
            out.tasks.eqs_tasks_executed = doc.integer(doc.object_get(tasks_n, "eqs_tasks_executed"), 0)
            out.tasks.cover_tasks_executed = doc.integer(doc.object_get(tasks_n, "cover_tasks_executed"), 0)
        var ctx_n = doc.object_get(node, "ctx")
        if ctx_n >= 0 and doc.nodes[ctx_n].kind == 5:
            var pos_n = doc.object_get(ctx_n, "position")
            if pos_n >= 0 and doc.nodes[pos_n].kind == 4 and doc.array_size(pos_n) >= 3:
                out.ctx.position = Vec3(
                    Float32(doc.number(doc.at(pos_n, 0), 0.0)),
                    Float32(doc.number(doc.at(pos_n, 1), 0.0)),
                    Float32(doc.number(doc.at(pos_n, 2), 0.0)),
                )
            out.ctx.yaw_deg = Float32(doc.number(doc.object_get(ctx_n, "yaw_deg"), 0.0))
            out.ctx.turn_rate_deg = Float32(doc.number(doc.object_get(ctx_n, "turn_rate_deg"), 360.0))
            var vel_n = doc.object_get(ctx_n, "velocity")
            if vel_n >= 0 and doc.nodes[vel_n].kind == 4 and doc.array_size(vel_n) >= 3:
                out.ctx.velocity = Vec3(
                    Float32(doc.number(doc.at(vel_n, 0), 0.0)),
                    Float32(doc.number(doc.at(vel_n, 1), 0.0)),
                    Float32(doc.number(doc.at(vel_n, 2), 0.0)),
                )
            out.ctx.follower.max_speed = Float32(doc.number(doc.object_get(ctx_n, "max_speed"), 3.5))
            out.ctx.follower.arrival_radius = Float32(doc.number(doc.object_get(ctx_n, "arrival_radius"), 0.4))
            out.ctx.auto_integrate = doc.boolean(doc.object_get(ctx_n, "auto_integrate"), True)
        out.enabled = doc.boolean(doc.object_get(node, "enabled"), True)
        var ti = Float32(doc.number(doc.object_get(node, "tick_interval_sec"), 0.0))
        out.tick_interval_sec = ti if isfinite(ti) else Float32(0.0)
        var acc = Float32(doc.number(doc.object_get(node, "accum_sec"), 0.0))
        out.accum_sec = acc if isfinite(acc) else Float32(0.0)
        return out^


def _ai_bin_write[C: SerializableComponent](comp_addr: Int, writer_addr: Int):
    ref comp = Pointer[C, ImmutAnyOrigin](unsafe_from_address=comp_addr)[unsafe_offset=0]
    ref out = Pointer[BlobWriter, MutAnyOrigin](unsafe_from_address=writer_addr)[unsafe_offset=0]
    out.begin(C.SCHEMA_FOURCC, C.SCHEMA_VERSION)
    comp.write_bin(out)
    out.end()


def _ai_bin_read[C: SerializableComponent](comp_addr: Int, reader_addr: Int) -> Bool:
    ref reader = Pointer[BlobReader, MutAnyOrigin](unsafe_from_address=reader_addr)[unsafe_offset=0]
    try:
        var ver = reader.enter(C.SCHEMA_FOURCC, C.SCHEMA_VERSION)
        var val = C.read_bin(reader, ver)
        reader.leave()
        var dst = Pointer[C, MutAnyOrigin](unsafe_from_address=comp_addr)
        __get_address_as_uninit_lvalue(dst._mlir_value) = val^
        return True
    except:
        return False


def _register_non_trivial_ai[C: SerializableComponent](mut world: World):
    var tid = world.register_component[C]()
    if tid >= 0 and not world.components[tid].has_custom_bin:
        world.set_component_binary_hooks(tid, _ai_bin_write[C], _ai_bin_read[C])


def register_ai_components(mut world: World):
    """Registers `BehaviorTreeComponent` and its binary snapshot hooks in `world`."""
    _register_non_trivial_ai[BehaviorTreeComponent](world)


def register_ai_codecs(mut reg: ComponentRegistry):
    """Registers `BehaviorTreeComponent` `.flscn`/`.flscnb` codecs on `ComponentRegistry`."""
    reg.register[BehaviorTreeComponent]()


struct BehaviorTreeAssetRegistry(Resource, Movable):
    """Shared registry mapping `tree_ref.rel_path` (or logical asset name) to `BehaviorTree` assets
    so `BehaviorTreeComponent.tree_ref` resolves automatically at runtime."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.ai.BehaviorTreeAssetRegistry")
    var paths: List[String]
    var trees: List[BehaviorTree]
    var services: BtServiceRegistry
    var services_dispatched: Int
    var refs_resolved: Int

    def __init__(out self):
        self.paths = List[String]()
        self.trees = List[BehaviorTree]()
        self.services = BtServiceRegistry()
        self.services_dispatched = 0
        self.refs_resolved = 0

    def register_tree(mut self, rel_path: String, var tree: BehaviorTree):
        for i in range(len(self.paths)):
            if self.paths[i] == rel_path:
                self.trees[i] = tree^
                return
        self.paths.append(rel_path)
        self.trees.append(tree^)

    def find_tree(self, rel_path: String) -> Int:
        for i in range(len(self.paths)):
            if self.paths[i] == rel_path:
                return i
        return -1

    def register_service(mut self, service_id: Int, callback: BtServiceCallback):
        self.services.register(service_id, callback)


def _tick_one_bt_entity(
    e: Entity,
    btc_ptr: Pointer[BehaviorTreeComponent, MutAnyOrigin],
    lt_addr: Int,
    is_parented: Bool,
    res_addr: Int,
    reg_addr: Int,
    tac_addr: Int,
    nav_addr: Int,
    phys_addr: Int,
    empty_nav_addr: Int,
    dt: Float32,
):
    ref btc = btc_ptr[unsafe_offset=0]
    if not btc.enabled:
        if tac_addr != 0:
            ref tac = Pointer[TacticalAiResource, MutAnyOrigin](unsafe_from_address=tac_addr)[unsafe_offset=0]
            btc.tasks.cancel_all_eqs(tac.eqs_manager)
        return

    # 2. Resolve shared `tree_slot` in `BehaviorTreeAssetRegistry` WITHOUT copying `trees[tidx]`!
    if len(btc.tree.nodes) == 0 and reg_addr != 0 and btc.tree_ref.rel_path.byte_length() > 0:
        ref reg = Pointer[BehaviorTreeAssetRegistry, MutAnyOrigin](unsafe_from_address=reg_addr)[unsafe_offset=0]
        if btc.tree_slot < 0 or btc.tree_slot >= len(reg.trees):
            var tidx = reg.find_tree(btc.tree_ref.rel_path)
            if tidx >= 0:
                btc.tree_slot = tidx
                reg.refs_resolved += 1

    var use_shared = False
    if len(btc.tree.nodes) == 0 and reg_addr != 0 and btc.tree_slot >= 0:
        ref reg = Pointer[BehaviorTreeAssetRegistry, MutAnyOrigin](unsafe_from_address=reg_addr)[unsafe_offset=0]
        use_shared = btc.tree_slot < len(reg.trees)
    if not use_shared and len(btc.tree.nodes) == 0:
        return

    # 3. Perception -> Blackboard sync hook (wired by TacticalAiPlugin / PerceptionPlugin)
    if tac_addr != 0:
        ref tac = Pointer[TacticalAiResource, MutAnyOrigin](unsafe_from_address=tac_addr)[unsafe_offset=0]
        if tac.has_perception_sync:
            _ = tac.perception_sync_fn(res_addr, e.to_bits(), Int(Pointer(to=btc.blackboard)))

    var step_dt = dt
    if btc.tick_interval_sec > Float32(0.0):
        if not isfinite(btc.accum_sec):
            btc.accum_sec = Float32(0.0)
        btc.accum_sec += dt
        if btc.accum_sec < btc.tick_interval_sec:
            return
        step_dt = btc.accum_sec
        btc.accum_sec = Float32(0.0)

    var has_tasks = len(btc.tasks.specs) > 0
    if has_tasks and lt_addr != 0:
        ref lt = Pointer[LocalTransform, MutAnyOrigin](unsafe_from_address=lt_addr)[unsafe_offset=0]
        btc.ctx.position = lt.translation
    var prev_yaw = btc.ctx.yaw_deg
    var prev_svc_disp = btc.tasks.services.dispatch_count
    var prev_eqs_tasks = btc.tasks.eqs_tasks_executed
    var prev_cov_tasks = btc.tasks.cover_tasks_executed

    if has_tasks:
        if nav_addr != 0 and phys_addr != 0 and tac_addr != 0:
            ref nav_ref = Pointer[NavPluginStateResource, ImmutAnyOrigin](unsafe_from_address=nav_addr)[unsafe_offset=0]
            ref phys_ref = Pointer[PhysicsWorld, ImmutAnyOrigin](unsafe_from_address=phys_addr)[unsafe_offset=0]
            ref tac_ref = Pointer[TacticalAiResource, MutAnyOrigin](unsafe_from_address=tac_addr)[unsafe_offset=0]
            if use_shared:
                ref reg = Pointer[BehaviorTreeAssetRegistry, MutAnyOrigin](unsafe_from_address=reg_addr)[unsafe_offset=0]
                btc.last_status = btc.tasks.tick_with_tactical(
                    reg.trees[btc.tree_slot],
                    btc.blackboard, btc.state, btc.ctx,
                    nav_ref.primary_navmesh(), phys_ref,
                    tac_ref.cover_map, tac_ref.eqs_manager, step_dt, e,
                )
            else:
                btc.last_status = btc.tasks.tick_with_tactical(
                    btc.tree, btc.blackboard, btc.state, btc.ctx,
                    nav_ref.primary_navmesh(), phys_ref,
                    tac_ref.cover_map, tac_ref.eqs_manager, step_dt, e,
                )
        elif nav_addr != 0 and phys_addr != 0:
            ref nav_ref = Pointer[NavPluginStateResource, ImmutAnyOrigin](unsafe_from_address=nav_addr)[unsafe_offset=0]
            ref phys_ref = Pointer[PhysicsWorld, ImmutAnyOrigin](unsafe_from_address=phys_addr)[unsafe_offset=0]
            if use_shared:
                ref reg = Pointer[BehaviorTreeAssetRegistry, MutAnyOrigin](unsafe_from_address=reg_addr)[unsafe_offset=0]
                btc.last_status = btc.tasks.tick_with_physics(
                    reg.trees[btc.tree_slot],
                    btc.blackboard, btc.state, btc.ctx,
                    nav_ref.primary_navmesh(), phys_ref, step_dt,
                )
            else:
                btc.last_status = btc.tasks.tick_with_physics(
                    btc.tree, btc.blackboard, btc.state, btc.ctx,
                    nav_ref.primary_navmesh(), phys_ref, step_dt,
                )
        elif nav_addr != 0:
            ref nav_ref = Pointer[NavPluginStateResource, ImmutAnyOrigin](unsafe_from_address=nav_addr)[unsafe_offset=0]
            if use_shared:
                ref reg = Pointer[BehaviorTreeAssetRegistry, MutAnyOrigin](unsafe_from_address=reg_addr)[unsafe_offset=0]
                btc.last_status = btc.tasks.tick(
                    reg.trees[btc.tree_slot],
                    btc.blackboard, btc.state, btc.ctx,
                    nav_ref.primary_navmesh(), step_dt,
                )
            else:
                btc.last_status = btc.tasks.tick(
                    btc.tree, btc.blackboard, btc.state, btc.ctx,
                    nav_ref.primary_navmesh(), step_dt,
                )
        else:
            ref empty_nav = Pointer[NavMesh, ImmutAnyOrigin](unsafe_from_address=empty_nav_addr)[unsafe_offset=0]
            if use_shared:
                ref reg = Pointer[BehaviorTreeAssetRegistry, MutAnyOrigin](unsafe_from_address=reg_addr)[unsafe_offset=0]
                btc.last_status = btc.tasks.tick(
                    reg.trees[btc.tree_slot],
                    btc.blackboard, btc.state, btc.ctx, empty_nav, step_dt,
                )
            else:
                btc.last_status = btc.tasks.tick(
                    btc.tree, btc.blackboard, btc.state, btc.ctx, empty_nav, step_dt,
                )
        if lt_addr != 0 and not is_parented:
            ref lt = Pointer[LocalTransform, MutAnyOrigin](unsafe_from_address=lt_addr)[unsafe_offset=0]
            if btc.ctx.auto_integrate:
                lt.translation = btc.ctx.position
            elif btc.ctx.velocity.length_squared() > Float32(1.0e-8):
                lt.translation = lt.translation + btc.ctx.velocity * step_dt
                btc.ctx.position = lt.translation
            if isfinite(btc.ctx.yaw_deg) and (
                abs(btc.ctx.yaw_deg - prev_yaw) > Float32(1.0e-5)
                or btc.ctx.velocity.length_squared() > Float32(1.0e-8)
            ):
                lt.rotation = Quat.from_axis_angle(
                    Vec3(0.0, 1.0, 0.0), btc.ctx.yaw_deg * _BT_DEG_TO_RAD
                )
    else:
        if use_shared:
            ref reg = Pointer[BehaviorTreeAssetRegistry, MutAnyOrigin](unsafe_from_address=reg_addr)[unsafe_offset=0]
            btc.last_status = reg.trees[btc.tree_slot].tick(btc.blackboard, btc.state, step_dt)
        else:
            btc.last_status = btc.tree.tick(btc.blackboard, btc.state, step_dt)

    # 4. Drain `pending_services` and dispatch via `BehaviorTreeAssetRegistry` & `TacticalAiResource`
    var local_dispatched = btc.tasks.services.dispatch_count - prev_svc_disp
    var svcs = btc.state.take_services()
    if len(svcs) > 0 and reg_addr != 0:
        ref reg = Pointer[BehaviorTreeAssetRegistry, MutAnyOrigin](unsafe_from_address=reg_addr)[unsafe_offset=0]
        reg.services_dispatched += reg.services.dispatch_ids(svcs, btc.blackboard, step_dt)
    if tac_addr != 0:
        ref tac = Pointer[TacticalAiResource, MutAnyOrigin](unsafe_from_address=tac_addr)[unsafe_offset=0]
        tac.eqs_queries_run += btc.tasks.eqs_tasks_executed - prev_eqs_tasks
        tac.cover_queries_run += btc.tasks.cover_tasks_executed - prev_cov_tasks
        var global_dispatched = tac.services.dispatch_ids(svcs, btc.blackboard, step_dt) if len(svcs) > 0 else 0
        tac.services_dispatched += local_dispatched + global_dispatched
        tac.services_drained += local_dispatched + len(svcs)
        tac.agent_ticks += 1


def _sys_ai_behavior_tree_tick(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    """Unified zero-alloc single-path AI tick via cached archetype chunk `for_each`:
    advances budgeted EQS, resolves zero-copy shared `tree_slot`, syncs `PerceptionResource` ->
    `Blackboard`, executes `BtTaskLibrary` / `BehaviorTree`, integrates `LocalTransform`, and
    drains all `BT_NODE_SERVICE` callbacks with zero per-frame entity-list allocations (`#086`)."""
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var dt = Float32(1.0 / 60.0)
    var ft_opt = resources.get_ptr[FrameTime]()
    if ft_opt:
        var raw_dt = ft_opt.value()[unsafe_offset=0].delta_seconds
        dt = max(Float32(0.0), raw_dt) if isfinite(raw_dt) else Float32(0.0)
    var reg_opt = resources.get_ptr_mut[BehaviorTreeAssetRegistry]()
    var tac_opt = resources.get_ptr_mut[TacticalAiResource]()
    var nav_opt = resources.get_ptr[NavPluginStateResource]()
    var phys_opt = resources.get_ptr[PhysicsWorld]()
    var empty_nav = NavMesh()

    # 1. Advance time-sliced budgeted EQS queries once per frame (reaping despawned entities first)
    if tac_opt and nav_opt and phys_opt:
        _ = tac_opt.value()[unsafe_offset=0].eqs_manager.step_budgeted_ecs(
            world,
            nav_opt.value()[unsafe_offset=0].primary_navmesh(),
            phys_opt.value()[unsafe_offset=0],
        )

    var res_addr = Int(res_ptr)
    var reg_addr = Int(reg_opt.value()) if reg_opt else 0
    var tac_addr = Int(tac_opt.value()) if tac_opt else 0
    var nav_addr = Int(nav_opt.value()) if nav_opt else 0
    var phys_addr = Int(phys_opt.value()) if phys_opt else 0
    var empty_nav_addr = Int(Pointer(to=empty_nav))

    var tid_lt = world.find_component_by_hash(LocalTransform.COMPONENT_ID)
    var tid_par = world.find_component_by_hash(Parent.COMPONENT_ID)
    var b_lt = ComponentBitSet().with_bit(tid_lt) if tid_lt >= 0 else ComponentBitSet()
    var b_par = ComponentBitSet().with_bit(tid_par) if tid_par >= 0 else ComponentBitSet()

    # Disjoint zero-alloc chunk traversal across (BT, LT, !Parent), (BT, LT, Parent), and (BT, !LT):
    # eliminates `query_entities` heap allocations and all per-entity component table lookups (`#086`).
    def _visit_bt_lt_root(
        e: Entity,
        btc_ptr: Pointer[BehaviorTreeComponent, MutAnyOrigin],
        lt_ptr: Pointer[LocalTransform, MutAnyOrigin],
    ) capturing:
        _tick_one_bt_entity(
            e, btc_ptr, Int(lt_ptr), False,
            res_addr, reg_addr, tac_addr, nav_addr, phys_addr, empty_nav_addr, dt,
        )

    def _visit_bt_lt_child(
        e: Entity,
        btc_ptr: Pointer[BehaviorTreeComponent, MutAnyOrigin],
        lt_ptr: Pointer[LocalTransform, MutAnyOrigin],
        _par_ptr: Pointer[Parent, MutAnyOrigin],
    ) capturing:
        _tick_one_bt_entity(
            e, btc_ptr, Int(lt_ptr), True,
            res_addr, reg_addr, tac_addr, nav_addr, phys_addr, empty_nav_addr, dt,
        )

    def _visit_bt_no_lt(
        e: Entity,
        btc_ptr: Pointer[BehaviorTreeComponent, MutAnyOrigin],
    ) capturing:
        _tick_one_bt_entity(
            e, btc_ptr, 0, False,
            res_addr, reg_addr, tac_addr, nav_addr, phys_addr, empty_nav_addr, dt,
        )

    if tid_lt >= 0:
        _ = world.for_each2[BehaviorTreeComponent, LocalTransform, _visit_bt_lt_root](without_mask=b_par)
        if tid_par >= 0:
            _ = world.for_each3[BehaviorTreeComponent, LocalTransform, Parent, _visit_bt_lt_child]()
    _ = world.for_each1[BehaviorTreeComponent, _visit_bt_no_lt](without_mask=b_lt)
    _ = len(empty_nav.polys)


def _has_ai_system(app: EngineApp, stage: Int, name: StaticString) -> Bool:
    ref sys = app.schedule.stages[stage].systems
    for i in range(len(sys)):
        if sys[i].name == name:
            return True
    return False


struct AiPlugin(EnginePlugin, Copyable, ImplicitlyCopyable, Movable):
    """Unified AI Plugin: registers `BehaviorTreeComponent`, `BehaviorTreeAssetRegistry`,
    `TacticalAiResource`, and schedules single-path `flint.ai.behavior_tree_tick` (`exclusive=False`)."""

    def __init__(out self):
        pass

    def build(self, mut app: EngineApp):
        register_ai_components(app.world)
        if not app.resources.has[BehaviorTreeAssetRegistry]():
            app.insert_resource[BehaviorTreeAssetRegistry](BehaviorTreeAssetRegistry())
        if not app.resources.has[TacticalAiResource]():
            app.insert_resource[TacticalAiResource](TacticalAiResource())
        if _has_ai_system(app, STAGE_UPDATE, "flint.ai.behavior_tree_tick"):
            return
        var b_bt = app.world.bit_for[BehaviorTreeComponent]()
        var b_lt = app.world.bit_for[LocalTransform]()
        var b_par = app.world.bit_for[Parent]()
        var r_reads = List[UInt64]()
        r_reads.append(FrameTime.RESOURCE_ID)
        r_reads.append(NavPluginStateResource.RESOURCE_ID)
        r_reads.append(PhysicsWorld.RESOURCE_ID)
        r_reads.append(comp_hash64("flint.ai.PerceptionResource"))  # PerceptionResource.RESOURCE_ID
        var r_writes = List[UInt64]()
        r_writes.append(BehaviorTreeAssetRegistry.RESOURCE_ID)
        r_writes.append(TacticalAiResource.RESOURCE_ID)
        _ = app.add_system(
            STAGE_UPDATE,
            "flint.ai.behavior_tree_tick",
            _sys_ai_behavior_tree_tick,
            reads=b_bt.union(b_lt).union(b_par),
            writes=b_bt.union(b_lt),
            exclusive=False,
            res_reads=r_reads,
            res_writes=r_writes,
        )
