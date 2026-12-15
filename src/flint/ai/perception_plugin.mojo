"""ECS Perception Plugin (`flint.ai.perception_plugin`, v5).

- `PerceiverComponent`: sight/hearing/memory settings for an entity (eye height, fov, range, team).
- `StimulusComponent`: makes an entity visible to perceivers (team, optional physics body id).
- `PerceptionResource`: owns the `PerceptionSystem`; games call `report_noise(...)` on it and read
  memories via `memories_of(entity)` / `system.take_events()`.
- System `flint.ai.perception` (`STAGE_UPDATE`): syncs entity poses (`GlobalTransform`, falling back
  to `LocalTransform`; forward = rotation * +Z) into the system and updates it with the
  `PhysicsWorld` resource for line of sight (no occlusion when no physics world is present).
"""
from std.collections import Dict, List
from std.math import isfinite, max
from flint.app.engine_app import (
    EngineApp,
    EnginePlugin,
    FrameTime,
    Resource,
    Resources,
    STAGE_UPDATE,
)
from flint.core.jobs import JobPool
from flint.core.math import Vec3, Quat
from flint.ecs.world import (
    Component,
    ComponentBitSet,
    Entity,
    ParallelCommands,
    STORAGE_TABLE,
    World,
    comp_hash64,
)
from flint.physics.world import PhysicsWorld
from flint.scene.transform_hierarchy import GlobalTransform, LocalTransform
from flint.ai.behavior_tree import Blackboard, TacticalAiResource
from flint.ai.perception import PerceptionSystem, Perceiver, PerceptionMemory


struct PerceiverComponent(Component, Copyable, ImplicitlyCopyable, Movable):
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.ai.PerceiverComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    var team: Int
    var eye_height: Float32
    var fov_deg: Float32
    var sight_range: Float32
    var hearing_scale: Float32
    var memory_duration: Float32
    var body_id: Int
    var enabled: Bool
    var perceiver_index: Int  # runtime slot in `PerceptionResource.system` (-1 until registered)

    def __init__(out self, team: Int = 0, fov_deg: Float32 = 110.0, sight_range: Float32 = 25.0, memory_duration: Float32 = 5.0):
        self.team = team
        self.eye_height = 1.6
        self.fov_deg = fov_deg
        self.sight_range = sight_range
        self.hearing_scale = 1.0
        self.memory_duration = memory_duration
        self.body_id = -1
        self.enabled = True
        self.perceiver_index = -1


struct StimulusComponent(Component, Copyable, ImplicitlyCopyable, Movable):
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.ai.StimulusComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    var team: Int
    var height: Float32  # aim point above the entity origin
    var body_id: Int
    var active: Bool

    def __init__(out self, team: Int = 0, height: Float32 = 1.0, body_id: Int = -1):
        self.team = team
        self.height = height
        self.body_id = body_id
        self.active = True


struct PerceptionResource(Resource, Movable):
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.ai.PerceptionResource")
    var system: PerceptionSystem
    var entity_to_perceiver: Dict[UInt64, Int]
    var ecs_stimuli: Dict[UInt64, Bool]
    var reaped_entities: Int
    var fallback_world: PhysicsWorld
    var scratch_dead_stim: List[UInt64]
    var scratch_dead_perc: List[UInt64]

    def __init__(out self):
        self.system = PerceptionSystem()
        self.entity_to_perceiver = Dict[UInt64, Int]()
        self.ecs_stimuli = Dict[UInt64, Bool]()
        self.reaped_entities = 0
        self.fallback_world = PhysicsWorld()
        self.scratch_dead_stim = List[UInt64]()
        self.scratch_dead_perc = List[UInt64]()

    def report_noise(mut self, pos: Vec3, radius: Float32, source: UInt64 = 0, team: Int = -1, ttl: Float32 = 0.0):
        self.system.report_noise(pos, radius, source, team, ttl)

    def memories_of(self, entity: UInt64) -> List[PerceptionMemory]:
        var found = self.entity_to_perceiver.get(entity)
        if not found:
            return List[PerceptionMemory]()
        var idx = found.value()
        if idx < 0 or idx >= len(self.system.perceivers):
            return List[PerceptionMemory]()
        return self.system.perceivers[idx].memories.copy()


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


def _sys_ai_perception(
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

    # 0. Reap despawned (or component-stripped) ECS stimuli & perceivers (reusing scratch lists)
    st.scratch_dead_stim.clear()
    for k in st.ecs_stimuli.keys():
        var ent = Entity.from_bits(k)
        if not world.is_alive(ent) or not world.has[StimulusComponent](ent):
            st.scratch_dead_stim.append(k)
    for di in range(len(st.scratch_dead_stim)):
        var bits = st.scratch_dead_stim[di]
        st.system.unregister_stimulus(bits)
        try:
            _ = st.ecs_stimuli.pop(bits)
        except:
            pass
        st.reaped_entities += 1

    st.scratch_dead_perc.clear()
    for k in st.entity_to_perceiver.keys():
        var ent = Entity.from_bits(k)
        if not world.is_alive(ent) or not world.has[PerceiverComponent](ent):
            st.scratch_dead_perc.append(k)
    for di in range(len(st.scratch_dead_perc)):
        var bits = st.scratch_dead_perc[di]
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


def _has_perception_system(app: EngineApp, stage: Int, name: StaticString) -> Bool:
    ref sys = app.schedule.stages[stage].systems
    for i in range(len(sys)):
        if sys[i].name == name:
            return True
    return False


def _sync_perception_to_bb_hook(res_addr: Int, entity_bits: UInt64, bb_addr: Int) -> Bool:
    ref resources = Pointer[Resources, MutAnyOrigin](unsafe_from_address=res_addr)[unsafe_offset=0]
    var perc_opt = resources.get_ptr[PerceptionResource]()
    if not perc_opt:
        return False
    ref pres = perc_opt.value()[unsafe_offset=0]
    var p_idx_opt = pres.entity_to_perceiver.get(entity_bits)
    if not p_idx_opt:
        return False
    ref bb = Pointer[Blackboard, MutAnyOrigin](unsafe_from_address=bb_addr)[unsafe_offset=0]
    pres.system.sync_to_blackboard(p_idx_opt.value(), bb)
    return True


def register_perception_components(mut world: World):
    _ = world.register_component[PerceiverComponent]()
    _ = world.register_component[StimulusComponent]()


struct PerceptionPlugin(EnginePlugin, Copyable, ImplicitlyCopyable, Movable):
    """Registers perception components, `PerceptionResource`, live Perception->Blackboard sync
    hook on `TacticalAiResource`, and the `flint.ai.perception` system."""

    def __init__(out self):
        pass

    def build(self, mut app: EngineApp):
        register_perception_components(app.world)
        if not app.resources.has[PerceptionResource]():
            app.insert_resource[PerceptionResource](PerceptionResource())
        if not app.resources.has[TacticalAiResource]():
            app.insert_resource[TacticalAiResource](TacticalAiResource())
        var tac_opt = app.resources.get_ptr_mut[TacticalAiResource]()
        if tac_opt:
            tac_opt.value()[unsafe_offset=0].set_perception_sync_hook(_sync_perception_to_bb_hook)
        if _has_perception_system(app, STAGE_UPDATE, "flint.ai.perception"):
            return
        var b_p = app.world.bit_for[PerceiverComponent]()
        var b_s = app.world.bit_for[StimulusComponent]()
        var b_gt = app.world.bit_for[GlobalTransform]()
        var b_lt = app.world.bit_for[LocalTransform]()
        var r_reads = List[UInt64]()
        r_reads.append(FrameTime.RESOURCE_ID)
        r_reads.append(PhysicsWorld.RESOURCE_ID)
        var r_writes = List[UInt64]()
        r_writes.append(PerceptionResource.RESOURCE_ID)
        _ = app.add_system(
            STAGE_UPDATE,
            "flint.ai.perception",
            _sys_ai_perception,
            reads=b_s.union(b_gt).union(b_lt),
            writes=b_p,
            exclusive=False,
            res_reads=r_reads,
            res_writes=r_writes,
        )
