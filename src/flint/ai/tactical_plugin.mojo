"""Unified Tactical AI Compatibility Shim & Zero-Alloc Perception System (`flint.ai.tactical_plugin`, v17).

`TacticalAiResource`, `BtTaskLibrary`, `BtAgentContext`, and Perception-to-Blackboard sync
are folded directly onto `BehaviorTreeComponent` and `AiPlugin` (`flint.ai.behavior_tree`).
`TacticalAgentComponent` is aliased directly to `BehaviorTreeComponent`; `TacticalAiPlugin`
delegates to `AiPlugin`, binds `PerceptionResource.sync_to_blackboard`, and upgrades
`flint.ai.perception` onto zero-alloc `World.for_each` chunk iteration (`#086`).
"""
from std.collections import List
from std.math import isfinite, max
from flint.ai.behavior_tree import (
    AiPlugin,
    BehaviorTreeComponent,
    TacticalAiResource,
)
from flint.ai.perception import Perceiver
from flint.ai.perception_plugin import (
    PerceiverComponent,
    PerceptionResource,
    StimulusComponent,
    _sync_perception_to_bb_hook,
)
from flint.app.engine_app import (
    EngineApp,
    EnginePlugin,
    FrameTime,
    Resources,
    STAGE_UPDATE,
)
from flint.core.jobs import JobPool
from flint.core.math import Quat, Vec3
from flint.ecs.world import ComponentBitSet, Entity, ParallelCommands, World
from flint.physics.world import PhysicsWorld
from flint.scene.transform_hierarchy import GlobalTransform, LocalTransform

comptime TacticalAgentComponent = BehaviorTreeComponent


def _sync_one_perceiver(
    e: Entity,
    pc_ptr: Pointer[PerceiverComponent, MutAnyOrigin],
    has_pose: Bool,
    pos: Vec3,
    rot: Quat,
    st_addr: Int,
):
    ref st = Pointer[PerceptionResource, MutAnyOrigin](unsafe_from_address=st_addr)[unsafe_offset=0]
    ref pc = pc_ptr[unsafe_offset=0]
    var bits = e.to_bits()
    var found = st.entity_to_perceiver.get(bits)
    var idx: Int
    if found:
        idx = found.value()
    else:
        var p = Perceiver(bits, pc.team, pc.fov_deg, pc.sight_range, pc.memory_duration)
        idx = st.system.add_perceiver(p^)
        st.entity_to_perceiver[bits] = idx
    pc.perceiver_index = idx
    ref pr = st.system.perceivers[idx]
    pr.team = pc.team
    pr.fov_deg = pc.fov_deg
    pr.sight_range = pc.sight_range
    pr.hearing_scale = pc.hearing_scale
    pr.memory_duration = pc.memory_duration
    pr.body_id = pc.body_id
    pr.enabled = pc.enabled
    if has_pose:
        st.system.set_perceiver_pose(
            idx, pos + Vec3(0.0, pc.eye_height, 0.0), rot.rotate(Vec3(0.0, 0.0, 1.0))
        )


def _sys_ai_perception_zero_alloc(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    """Zero-alloc `World.for_each` AI Perception system eliminating per-frame `query_entities`
    list allocations and per-entity component table lookups (`#086`)."""
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var st_opt = resources.get_ptr_mut[PerceptionResource]()
    if not st_opt:
        return
    ref st = st_opt.value()[unsafe_offset=0]
    var dt = Float32(1.0 / 60.0)
    var ft_opt = resources.get_ptr[FrameTime]()
    if ft_opt:
        var raw = ft_opt.value()[unsafe_offset=0].delta_seconds
        dt = max(Float32(0.0), raw) if isfinite(raw) else Float32(0.0)

    # 0. Reap despawned (or component-stripped) ECS stimuli & perceivers
    var dead_stim = List[UInt64]()
    for k in st.ecs_stimuli.keys():
        var ent = Entity.from_bits(k)
        if not world.is_alive(ent) or not world.has[StimulusComponent](ent):
            dead_stim.append(k)
    for di in range(len(dead_stim)):
        var bits = dead_stim[di]
        st.system.unregister_stimulus(bits)
        try:
            _ = st.ecs_stimuli.pop(bits)
        except:
            pass
        st.reaped_entities += 1

    var dead_perc = List[UInt64]()
    for k in st.entity_to_perceiver.keys():
        var ent = Entity.from_bits(k)
        if not world.is_alive(ent) or not world.has[PerceiverComponent](ent):
            dead_perc.append(k)
    for di in range(len(dead_perc)):
        var bits = dead_perc[di]
        var idx_opt = st.entity_to_perceiver.get(bits)
        if idx_opt:
            var idx = idx_opt.value()
            if idx >= 0 and idx < len(st.system.perceivers):
                var last = len(st.system.perceivers) - 1
                if idx != last:
                    var moved_bits = st.system.perceivers[last].entity
                    st.system.perceivers[idx] = st.system.perceivers[last].copy()
                    st.entity_to_perceiver[moved_bits] = idx
                    var moved_ent = Entity.from_bits(moved_bits)
                    if world.is_alive(moved_ent):
                        var mpc = world.get_ptr_mut[PerceiverComponent](moved_ent)
                        if mpc:
                            mpc.value()[unsafe_offset=0].perceiver_index = idx
                _ = st.system.perceivers.pop()
        try:
            _ = st.entity_to_perceiver.pop(bits)
        except:
            pass
        st.reaped_entities += 1
    if len(st.system.perceivers) > 0:
        st.system.perceiver_cursor = st.system.perceiver_cursor % len(st.system.perceivers)
    else:
        st.system.perceiver_cursor = 0

    var st_addr = Int(st_opt.value())
    var tid_gt = world.find_component_by_hash(GlobalTransform.COMPONENT_ID)
    var tid_lt = world.find_component_by_hash(LocalTransform.COMPONENT_ID)
    var b_gt = ComponentBitSet().with_bit(tid_gt) if tid_gt >= 0 else ComponentBitSet()
    var b_lt = ComponentBitSet().with_bit(tid_lt) if tid_lt >= 0 else ComponentBitSet()

    # 1. Stimuli via zero-alloc cached chunk `for_each2` (GlobalTransform preferred, LocalTransform fallback)
    def _visit_stim_gt(
        e: Entity,
        sc_ptr: Pointer[StimulusComponent, MutAnyOrigin],
        gt_ptr: Pointer[GlobalTransform, MutAnyOrigin],
    ) capturing:
        ref st_r = Pointer[PerceptionResource, MutAnyOrigin](unsafe_from_address=st_addr)[unsafe_offset=0]
        var sc = sc_ptr[unsafe_offset=0]
        var e_bits = e.to_bits()
        var si = st_r.system.register_stimulus(
            e_bits, gt_ptr[unsafe_offset=0].translation + Vec3(0.0, sc.height, 0.0), sc.team, sc.body_id
        )
        st_r.system.set_stimulus_active(si, sc.active)
        st_r.ecs_stimuli[e_bits] = True

    def _visit_stim_lt(
        e: Entity,
        sc_ptr: Pointer[StimulusComponent, MutAnyOrigin],
        lt_ptr: Pointer[LocalTransform, MutAnyOrigin],
    ) capturing:
        ref st_r = Pointer[PerceptionResource, MutAnyOrigin](unsafe_from_address=st_addr)[unsafe_offset=0]
        var sc = sc_ptr[unsafe_offset=0]
        var e_bits = e.to_bits()
        var si = st_r.system.register_stimulus(
            e_bits, lt_ptr[unsafe_offset=0].translation + Vec3(0.0, sc.height, 0.0), sc.team, sc.body_id
        )
        st_r.system.set_stimulus_active(si, sc.active)
        st_r.ecs_stimuli[e_bits] = True

    if tid_gt >= 0:
        _ = world.for_each2[StimulusComponent, GlobalTransform, _visit_stim_gt](read_only=True)
    if tid_lt >= 0:
        _ = world.for_each2[StimulusComponent, LocalTransform, _visit_stim_lt](without_mask=b_gt, read_only=True)

    # 2. Perceivers via zero-alloc cached chunk `for_each2` / `for_each1`
    def _visit_perc_gt(
        e: Entity,
        pc_ptr: Pointer[PerceiverComponent, MutAnyOrigin],
        gt_ptr: Pointer[GlobalTransform, MutAnyOrigin],
    ) capturing:
        ref gt = gt_ptr[unsafe_offset=0]
        _sync_one_perceiver(e, pc_ptr, True, gt.translation, gt.rotation, st_addr)

    def _visit_perc_lt(
        e: Entity,
        pc_ptr: Pointer[PerceiverComponent, MutAnyOrigin],
        lt_ptr: Pointer[LocalTransform, MutAnyOrigin],
    ) capturing:
        ref lt = lt_ptr[unsafe_offset=0]
        _sync_one_perceiver(e, pc_ptr, True, lt.translation, lt.rotation, st_addr)

    def _visit_perc_no_pose(
        e: Entity,
        pc_ptr: Pointer[PerceiverComponent, MutAnyOrigin],
    ) capturing:
        _sync_one_perceiver(e, pc_ptr, False, Vec3(), Quat(), st_addr)

    if tid_gt >= 0:
        _ = world.for_each2[PerceiverComponent, GlobalTransform, _visit_perc_gt]()
    if tid_lt >= 0:
        _ = world.for_each2[PerceiverComponent, LocalTransform, _visit_perc_lt](without_mask=b_gt)
    _ = world.for_each1[PerceiverComponent, _visit_perc_no_pose](without_mask=b_gt.union(b_lt))

    var pw_opt = resources.get_ptr[PhysicsWorld]()
    if pw_opt:
        st.system.update(pw_opt.value()[unsafe_offset=0], dt, Int(_pool_ptr))
    else:
        st.system.update(st.fallback_world, dt, Int(_pool_ptr))


def upgrade_perception_system_zero_alloc(mut app: EngineApp) -> Bool:
    """Rebinds an existing `flint.ai.perception` schedule entry onto `_sys_ai_perception_zero_alloc` (`#086`)."""
    ref sys = app.schedule.stages[STAGE_UPDATE].systems
    for i in range(len(sys)):
        if sys[i].name == "flint.ai.perception":
            sys[i].fn_ptr = _sys_ai_perception_zero_alloc
            return True
    return False


struct TacticalAiPlugin(EnginePlugin, Copyable, ImplicitlyCopyable, Movable):
    """Delegates to `AiPlugin` (single unified `BehaviorTreeComponent` + `TacticalAiResource`
    + zero-alloc `flint.ai.behavior_tree_tick`), binds `PerceptionResource.sync_to_blackboard`,
    and upgrades `flint.ai.perception` to zero-alloc `for_each` chunk iteration (`#086`)."""

    def __init__(out self):
        pass

    def build(self, mut app: EngineApp):
        AiPlugin().build(app)
        var tac_opt = app.resources.get_ptr_mut[TacticalAiResource]()
        if tac_opt:
            tac_opt.value()[unsafe_offset=0].set_perception_sync_hook(_sync_perception_to_bb_hook)
        _ = upgrade_perception_system_zero_alloc(app)
