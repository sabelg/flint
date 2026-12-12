"""Tactical AI, EQS & Behavior-Tree Task Plugin (`flint.ai.tactical_plugin`).

Wires Flint's existing tactical AI stack (`flint.ai.behavior_tree`, `flint.ai.tasks`,
`flint.ai.eqs`, `flint.ai.perception_plugin`, and `flint.nav.plugin`) directly into
`EngineApp`:
  - `TacticalAiResource`: exposes live EQS queries (`run_eqs`, `find_cover`) against the
    world's `NavMesh` & `PhysicsWorld` and tracks query/tick telemetry.
  - `TacticalAgentComponent`: per-entity `BehaviorTree` + `Blackboard` + `BtExecutionState`
    + `BtTaskLibrary` + `BtAgentContext` stepped every frame in `STAGE_UPDATE`.
  - `TacticalAiPlugin`: registers `TacticalAgentComponent` & `TacticalAiResource` and
    schedules parallel-safe `flint.ai.tactical` (`exclusive=False`).
"""
from std.collections import List
from std.math import abs, isfinite, max

from flint.ai.behavior_tree import (
    BehaviorTree,
    BehaviorTreeAssetRegistry,
    BehaviorTreeComponent,
    Blackboard,
    BtExecutionState,
    BtServiceCallback,
    BtServiceRegistry,
)
from flint.ai.eqs import (
    CoverMap,
    CoverPoint,
    EnvQuery,
    EnvQueryManager,
    EqsResult,
    find_best_cover,
    generate_cover_points,
)
from flint.ai.perception_plugin import PerceptionResource
from flint.ai.tasks import BtAgentContext, BtTaskLibrary
from flint.app.engine_app import (
    EngineApp,
    EnginePlugin,
    FrameTime,
    Resource,
    Resources,
    STAGE_UPDATE,
)
from flint.core.jobs import JobPool
from flint.core.math import Quat, Vec3
from flint.ecs.world import (
    Component,
    ParallelCommands,
    STORAGE_TABLE,
    World,
    comp_hash64,
)
from flint.nav.navmesh import NavMesh
from flint.nav.plugin import NavPluginStateResource
from flint.physics.world import PhysicsWorld
from flint.scene.transform_hierarchy import LocalTransform, Parent

comptime _TACTICAL_DEG_TO_RAD: Float32 = 0.01745329252


struct TacticalAiResource(Resource, Movable):
    """Runtime tactical AI service bridging spatial-hashed `CoverMap`, time-sliced budgeted
    `EnvQueryManager`, Perception-to-Blackboard sync, and `BtTaskLibrary` stats."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.ai.TacticalAiResource")
    var eqs_queries_run: Int
    var cover_queries_run: Int
    var agent_ticks: Int
    var services_drained: Int
    var services_dispatched: Int
    var services: BtServiceRegistry
    var cover_map: CoverMap
    var eqs_manager: EnvQueryManager

    def __init__(out self, eqs_ops_per_frame: Int = 24):
        self.eqs_queries_run = 0
        self.cover_queries_run = 0
        self.agent_ticks = 0
        self.services_drained = 0
        self.services_dispatched = 0
        self.services = BtServiceRegistry()
        self.cover_map = CoverMap()
        self.eqs_manager = EnvQueryManager(eqs_ops_per_frame)

    def register_service(mut self, service_id: Int, callback: BtServiceCallback):
        """Registers a world-wide `BT_NODE_SERVICE` callback dispatched for all tactical agents."""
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


struct TacticalAgentComponent(Component, Copyable, Movable):
    """ECS agent driven by a `BehaviorTree` + `BtTaskLibrary` (MoveTo, RotateTo, Wait, Blackboard)."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.ai.TacticalAgentComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE

    var tree: BehaviorTree
    var blackboard: Blackboard
    var state: BtExecutionState
    var tasks: BtTaskLibrary
    var ctx: BtAgentContext
    var enabled: Bool
    var last_status: UInt8

    def __init__(
        out self,
        var tree: BehaviorTree = BehaviorTree(),
        var tasks: BtTaskLibrary = BtTaskLibrary(),
        max_speed: Float32 = 3.5,
        enabled: Bool = True,
    ):
        self.tree = tree^
        self.blackboard = Blackboard()
        self.state = BtExecutionState()
        self.tasks = tasks^
        self.ctx = BtAgentContext(Vec3(), max_speed)
        self.enabled = enabled
        self.last_status = UInt8(0)

    def __init__(out self, *, copy: Self):
        self.tree = copy.tree.copy()
        self.blackboard = copy.blackboard.copy()
        self.state = copy.state.copy()
        self.tasks = copy.tasks.copy()
        self.ctx = copy.ctx.copy()
        self.enabled = copy.enabled
        self.last_status = copy.last_status


def _sys_tactical_ai_update(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var dt = Float32(1.0 / 60.0)
    var ft_opt = resources.get_ptr[FrameTime]()
    if ft_opt:
        dt = max(Float32(0.0), ft_opt.value()[unsafe_offset=0].delta_seconds)
    var nav_opt = resources.get_ptr[NavPluginStateResource]()
    var phys_opt = resources.get_ptr[PhysicsWorld]()
    var perc_opt = resources.get_ptr[PerceptionResource]()
    var tac_opt = resources.get_ptr_mut[TacticalAiResource]()
    var empty_nav = NavMesh()

    # Advance time-sliced budgeted EQS queries for this frame
    if tac_opt and nav_opt and phys_opt:
        _ = tac_opt.value()[unsafe_offset=0].eqs_manager.step_budgeted(
            nav_opt.value()[unsafe_offset=0].navmesh,
            phys_opt.value()[unsafe_offset=0],
        )

    var mask = world.bit_for[TacticalAgentComponent]()
    var ents = world.query_entities(mask)
    for i in range(len(ents)):
        var e = ents[i]
        var ag_opt = world.get_ptr_mut[TacticalAgentComponent](e)
        if not ag_opt:
            continue
        ref ag = ag_opt.value()[unsafe_offset=0]
        if not ag.enabled:
            continue
        # Automatic Perception -> Blackboard threat/stimulus synchronization
        if perc_opt:
            ref pres = perc_opt.value()[unsafe_offset=0]
            var p_idx_opt = pres.entity_to_perceiver.get(e.to_bits())
            if p_idx_opt:
                pres.system.sync_to_blackboard(p_idx_opt.value(), ag.blackboard)
        var lt_opt = world.get_ptr_mut[LocalTransform](e)
        if lt_opt:
            ag.ctx.position = lt_opt.value()[unsafe_offset=0].translation
        var prev_yaw = ag.ctx.yaw_deg
        var prev_svc_disp = ag.tasks.services.dispatch_count
        var prev_eqs_tasks = ag.tasks.eqs_tasks_executed
        var prev_cov_tasks = ag.tasks.cover_tasks_executed
        if nav_opt and phys_opt and tac_opt:
            ref tac_ref = tac_opt.value()[unsafe_offset=0]
            ag.last_status = ag.tasks.tick_with_tactical(
                ag.tree,
                ag.blackboard,
                ag.state,
                ag.ctx,
                nav_opt.value()[unsafe_offset=0].navmesh,
                phys_opt.value()[unsafe_offset=0],
                tac_ref.cover_map,
                tac_ref.eqs_manager,
                dt,
            )
        elif nav_opt and phys_opt:
            ag.last_status = ag.tasks.tick_with_physics(
                ag.tree,
                ag.blackboard,
                ag.state,
                ag.ctx,
                nav_opt.value()[unsafe_offset=0].navmesh,
                phys_opt.value()[unsafe_offset=0],
                dt,
            )
        elif nav_opt:
            ag.last_status = ag.tasks.tick(
                ag.tree, ag.blackboard, ag.state, ag.ctx, nav_opt.value()[unsafe_offset=0].navmesh, dt
            )
        else:
            ag.last_status = ag.tasks.tick(
                ag.tree, ag.blackboard, ag.state, ag.ctx, empty_nav, dt
            )
        var local_dispatched = ag.tasks.services.dispatch_count - prev_svc_disp
        # Dispatch remaining pending BT_NODE_SERVICE callbacks via TacticalAiResource.services
        var svcs = ag.state.take_services()
        if tac_opt:
            ref tac = tac_opt.value()[unsafe_offset=0]
            tac.eqs_queries_run += ag.tasks.eqs_tasks_executed - prev_eqs_tasks
            tac.cover_queries_run += ag.tasks.cover_tasks_executed - prev_cov_tasks
            var global_dispatched = tac.services.dispatch_ids(svcs, ag.blackboard, dt)
            tac.services_dispatched += local_dispatched + global_dispatched
            tac.services_drained += local_dispatched + len(svcs)
        if lt_opt and not world.has[Parent](e):
            ref lt = lt_opt.value()[unsafe_offset=0]
            if ag.ctx.auto_integrate:
                lt.translation = ag.ctx.position
            elif ag.ctx.velocity.length_squared() > Float32(1.0e-8):
                lt.translation = lt.translation + ag.ctx.velocity * dt
                ag.ctx.position = lt.translation
            if isfinite(ag.ctx.yaw_deg) and (
                abs(ag.ctx.yaw_deg - prev_yaw) > Float32(1.0e-5)
                or ag.ctx.velocity.length_squared() > Float32(1.0e-8)
            ):
                lt.rotation = Quat.from_axis_angle(
                    Vec3(0.0, 1.0, 0.0), ag.ctx.yaw_deg * _TACTICAL_DEG_TO_RAD
                )
        if tac_opt:
            tac_opt.value()[unsafe_offset=0].agent_ticks += 1

    # Also unify `BehaviorTreeComponent` entities (without `TacticalAgentComponent`) with
    # `BehaviorTreeAssetRegistry` `tree_ref` resolution, `PerceptionResource` sync, and global services.
    var bt_reg_opt = resources.get_ptr_mut[BehaviorTreeAssetRegistry]()
    var bt_mask = world.bit_for[BehaviorTreeComponent]()
    var bt_ents = world.query_entities(bt_mask)
    for i in range(len(bt_ents)):
        var e = bt_ents[i]
        if world.has[TacticalAgentComponent](e):
            continue
        var btc_opt = world.get_ptr_mut[BehaviorTreeComponent](e)
        if not btc_opt:
            continue
        ref btc = btc_opt.value()[unsafe_offset=0]
        if not btc.enabled:
            continue
        if len(btc.tree.nodes) == 0 and bt_reg_opt and btc.tree_ref.rel_path.byte_length() > 0:
            var tidx = bt_reg_opt.value()[unsafe_offset=0].find_tree(btc.tree_ref.rel_path)
            if tidx >= 0:
                btc.tree = bt_reg_opt.value()[unsafe_offset=0].trees[tidx].copy()
                bt_reg_opt.value()[unsafe_offset=0].refs_resolved += 1
        if perc_opt:
            ref pres = perc_opt.value()[unsafe_offset=0]
            var p_idx_opt = pres.entity_to_perceiver.get(e.to_bits())
            if p_idx_opt:
                pres.system.sync_to_blackboard(p_idx_opt.value(), btc.blackboard)
        if tac_opt and len(btc.state.pending_services) > 0:
            var svcs = btc.state.take_services()
            ref tac = tac_opt.value()[unsafe_offset=0]
            tac.services_dispatched += tac.services.dispatch_ids(svcs, btc.blackboard, dt)
            tac.services_drained += len(svcs)


struct TacticalAiPlugin(EnginePlugin, Copyable, ImplicitlyCopyable, Movable):
    """Installs `TacticalAiResource`, `TacticalAgentComponent`, and `flint.ai.tactical` (`exclusive=False`)."""

    def __init__(out self):
        pass

    def build(self, mut app: EngineApp):
        _ = app.world.register_component[TacticalAgentComponent]()
        if not app.resources.has[TacticalAiResource]():
            app.insert_resource[TacticalAiResource](TacticalAiResource())
        if app.has_system(STAGE_UPDATE, "flint.ai.tactical"):
            return
        var b_ag = app.world.bit_for[TacticalAgentComponent]()
        var b_lt = app.world.bit_for[LocalTransform]()
        var b_par = app.world.bit_for[Parent]()
        var r_reads = List[UInt64]()
        r_reads.append(FrameTime.RESOURCE_ID)
        r_reads.append(NavPluginStateResource.RESOURCE_ID)
        var r_writes = List[UInt64]()
        r_writes.append(TacticalAiResource.RESOURCE_ID)
        _ = app.add_system(
            STAGE_UPDATE,
            "flint.ai.tactical",
            _sys_tactical_ai_update,
            reads=b_par,
            writes=b_ag.union(b_lt),
            exclusive=False,
            res_reads=r_reads,
            res_writes=r_writes,
        )
