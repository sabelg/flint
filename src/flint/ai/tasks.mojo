"""Reusable Behaviour-Tree Leaf Task Library (`flint.ai.tasks`, v5).

`BehaviorTree` action leaves are integer `action_id`s whose status the game writes into
`BtExecutionState.action_statuses`. `BtTaskLibrary` binds action ids to ready-made leaf
implementations so games do not have to hand-write common behaviours:

- `MoveTo`: navmesh path following (`NavPathFollower`, sliced A*, repath, off-mesh links) to a
  `Vec3` blackboard key; SUCCESS within `acceptance_radius`, FAILURE if no path exists.
- `Wait`: RUNNING for N seconds (see also the native `BT_NODE_WAIT` leaf).
- `RotateTo`: turns `BtAgentContext.yaw_deg` toward a `Vec3` blackboard key at `turn_rate_deg`.
- `SetBlackboard`: writes a Float32 / Int / Vec3 / Bool / entity value, then SUCCESS.

Protocol: `BtTaskLibrary.tick(tree, bb, state, ctx, nav, dt)` ticks the tree, then advances every
task leaf the tree evaluated this tick. A finished task reports its terminal status on the next
evaluation (one-tick latency) and re-arms to RUNNING afterwards; aborted tasks reset.
"""
from std.collections import List
from std.math import sqrt, abs, min, max, isfinite
from flint.core.math import Vec3
from flint.core.detmath import det_atan2
from flint.nav.navmesh import NavMesh
from flint.nav.pathfollow import NavPathFollower, NAV_FOLLOW_FAILED, NAV_FOLLOW_ARRIVED, NAV_FOLLOW_OFFMESH_TRAVERSE
from flint.physics.world import PhysicsWorld
from flint.ai.eqs import CoverMap, CoverPoint, EQS_STATUS_DONE, EnvQuery, EnvQueryManager, generate_cover_points, find_best_cover
from flint.ai.behavior_tree import (
    Blackboard,
    BehaviorTree,
    BtExecutionState,
    BtServiceCallback,
    BtServiceRegistry,
    BT_SUCCESS,
    BT_FAILURE,
    BT_RUNNING,
)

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
    var auto_integrate: Bool  # True: the library moves `position` by `velocity * dt` (snapped to the navmesh)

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
        self.eqs_queries = List[EnvQuery]()
        self.services = BtServiceRegistry()
        self.eqs_tasks_executed = 0
        self.cover_tasks_executed = 0

    def register_service(mut self, service_id: Int, callback: BtServiceCallback):
        """Registers a typed callback invoked when `BT_NODE_SERVICE` schedules `service_id`."""
        self.services.register(service_id, callback)

    def _add(mut self, spec: BtTaskSpec) -> Int:
        self.specs.append(spec)
        self.phase.append(_TASK_IDLE)
        self.last_exec.append(0)
        self.timer.append(0.0)
        self.goal_cache.append(Vec3())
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
        """Built-in `RunEQS` task leaf: evaluates `query` around the agent and writes the best
        `Vec3` candidate to `out_bb_key` (returning `BT_SUCCESS` if valid else `BT_FAILURE`)."""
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
        """Built-in `FindCover` task leaf: locates the best cover position hidden from
        `bb.get_vec3(threat_key)` within `search_radius` and writes it to `out_bb_key`."""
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
        """Arms every task action as RUNNING so the first evaluation starts the task."""
        for i in range(len(self.specs)):
            state.set_action_status(self.specs[i].action_id, BT_RUNNING)

    def _exec_count(self, state: BtExecutionState, aid: Int) -> Int:
        if aid >= 0 and aid < len(state.action_exec_counts):
            return state.action_exec_counts[aid]
        return 0

    def _start(mut self, i: Int, bb: Blackboard, mut ctx: BtAgentContext, nav: NavMesh):
        var sp = self.specs[i]
        self.timer[i] = 0.0
        if sp.kind == BT_TASK_MOVE_TO:
            var tgt = bb.get_vec3(sp.bb_key)
            self.goal_cache[i] = tgt
            ctx.follower.arrival_radius = sp.radius
            ctx.follower.set_goal(nav, ctx.position, tgt)

    def _abort(mut self, i: Int, mut ctx: BtAgentContext):
        if self.specs[i].kind == BT_TASK_MOVE_TO:
            ctx.follower.stop()
            ctx.velocity = Vec3()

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
        # MoveTo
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
            var q = self.eqs_queries[q_idx].copy()
            q.center = ctx.position
            var res = q.run(nav, physics)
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
        var safe_dt = dt if (isfinite(dt) and dt > Float32(0.0)) else Float32(0.0)
        var st = tree.tick(bb, state, safe_dt)
        _ = self.services.dispatch_state(state, bb, safe_dt)
        ctx.velocity = Vec3()
        for i in range(len(self.specs)):
            var aid = self.specs[i].action_id
            var cnt = self._exec_count(state, aid)
            var evaluated = cnt != self.last_exec[i]
            self.last_exec[i] = cnt
            if self.phase[i] == _TASK_DONE:
                # Terminal status was consumed by this evaluation (or the branch moved on): re-arm
                self.phase[i] = _TASK_IDLE
                state.set_action_status(aid, BT_RUNNING)
                continue
            if evaluated:
                if self.phase[i] == _TASK_IDLE:
                    self._start(i, bb, ctx, nav)
                    self.phase[i] = _TASK_ACTIVE
                var r = self._step_with_physics(i, bb, ctx, nav, physics, safe_dt)
                if r != BT_RUNNING:
                    self.phase[i] = _TASK_DONE
                    state.set_action_status(aid, r)
            elif self.phase[i] == _TASK_ACTIVE:
                self.phase[i] = _TASK_IDLE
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
    ) -> UInt8:
        """Executes `BT_TASK_FIND_COVER` via cached spatial-hashed `CoverMap` (baked once per
        `nav.epoch`) and `BT_TASK_RUN_EQS` via budgeted `EnvQueryManager`."""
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
            var q = self.eqs_queries[q_idx].copy()
            q.center = ctx.position
            var hid = eqs_mgr.submit(q, nav)
            # Step budgeted queue immediately if budget allows, otherwise evaluate deterministically
            _ = eqs_mgr.step_budgeted(nav, physics)
            var res = eqs_mgr.take_result(hid) if eqs_mgr.status(hid) == EQS_STATUS_DONE else q.run(nav, physics)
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
    ) -> UInt8:
        """Full tactical BT tick routing cover & EQS tasks through shared `CoverMap` & `EnvQueryManager`."""
        var safe_dt = dt if (isfinite(dt) and dt > Float32(0.0)) else Float32(0.0)
        var n = len(self.specs)
        var prev_counts = List[Int](capacity=n)
        for i in range(n):
            var aid = self.specs[i].action_id
            prev_counts.append(state.action_exec_counts[aid] if aid < len(state.action_exec_counts) else 0)
        var st = tree.tick(bb, state, safe_dt)
        if len(self.services.bindings) > 0:
            _ = self.services.dispatch_state(state, bb, safe_dt)
        for i in range(n):
            var aid = self.specs[i].action_id
            var after = state.action_exec_counts[aid] if aid < len(state.action_exec_counts) else 0
            if after > prev_counts[i]:
                if self.phase[i] == _TASK_DONE:
                    self.phase[i] = _TASK_IDLE
                    state.set_action_status(aid, BT_RUNNING)
                    continue
                if self.phase[i] == _TASK_IDLE:
                    self._start(i, bb, ctx, nav)
                    self.phase[i] = _TASK_ACTIVE
                var r = self._step_with_tactical(i, bb, ctx, nav, physics, cover_map, eqs_mgr, safe_dt)
                if r != BT_RUNNING:
                    self.phase[i] = _TASK_DONE
                    state.set_action_status(aid, r)
            elif self.phase[i] == _TASK_ACTIVE:
                self.phase[i] = _TASK_IDLE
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
