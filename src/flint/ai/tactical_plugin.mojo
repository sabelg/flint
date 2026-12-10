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

from flint.ai.behavior_tree import BehaviorTree, Blackboard, BtExecutionState
from flint.ai.eqs import CoverPoint, EnvQuery, EqsResult, find_best_cover, generate_cover_points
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
    """Runtime tactical AI service bridging `EnvQuery`, cover search, and `BtTaskLibrary` stats."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.ai.TacticalAiResource")
    var eqs_queries_run: Int
    var cover_queries_run: Int
    var agent_ticks: Int

    def __init__(out self):
        self.eqs_queries_run = 0
        self.cover_queries_run = 0
        self.agent_ticks = 0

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
        var all_pts = generate_cover_points(nav, physics, crouch_height=crouch_height)
        var filtered = List[CoverPoint]()
        var r2 = search_radius * search_radius
        for i in range(len(all_pts)):
            if search_radius <= Float32(0.0) or (all_pts[i].pos - agent_pos).length_squared() <= r2:
                filtered.append(all_pts[i])
        var idx = find_best_cover(filtered, agent_pos, threat_pos, physics, crouch_height)
        if idx >= 0 and idx < len(filtered):
            return (True, filtered[idx])
        return (False, CoverPoint(Vec3(), Vec3(), -1, False))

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
    var tac_opt = resources.get_ptr_mut[TacticalAiResource]()
    var empty_nav = NavMesh()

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
        var lt_opt = world.get_ptr_mut[LocalTransform](e)
        if lt_opt:
            ag.ctx.position = lt_opt.value()[unsafe_offset=0].translation
        var prev_yaw = ag.ctx.yaw_deg
        if nav_opt:
            ag.last_status = ag.tasks.tick(
                ag.tree, ag.blackboard, ag.state, ag.ctx, nav_opt.value()[unsafe_offset=0].navmesh, dt
            )
        else:
            ag.last_status = ag.tasks.tick(
                ag.tree, ag.blackboard, ag.state, ag.ctx, empty_nav, dt
            )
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
