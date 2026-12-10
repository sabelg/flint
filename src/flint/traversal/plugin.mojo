"""Flint v5 Parkour Traversal Plugin & ECS Registration (`flint.traversal.plugin`).

Provides:
- `register_traversal_components(mut world: World)` & `register_traversal_codecs(mut reg: ComponentRegistry)`.
- `TraversalStateResource`: telemetry & active-maneuver tracking (`maneuvers_started`, `wall_runs_aborted`,
  `ik_targets_applied`).
- `TraversalPlugin`: runs in `STAGE_FIXED_UPDATE` to coordinate `ParkourSolver` with
  `CharacterControllerComponent` (`parkour_override` mutual-exclusion handoff), per-tick
  wall-continuation raycasts (`step_with_physics`), `LocalTransform` pose sync, and
  `NeuralInbetweenComponent` / `AnimatorComponent` active-PD & IK target updates.
"""
from std.math import isfinite, sqrt
from flint.anim.neural_motion import NeuralInbetweenComponent
from flint.anim.plugin import AnimatorComponent
from flint.app.engine_app import (
    EngineApp,
    EnginePlugin,
    FixedTime,
    Resource,
    Resources,
    STAGE_FIXED_UPDATE,
)
from flint.core.jobs import JobPool
from flint.core.math import Quat, Vec3
from flint.core.serial import BlobReader, BlobWriter
from flint.ecs.world import Entity, ParallelCommands, World, comp_hash64
from flint.physics.plugin import CharacterControllerComponent
from flint.physics.world import PhysicsWorld
from flint.scene.scene import ComponentRegistry
from flint.scene.transform_hierarchy import (
    GlobalTransform,
    LocalTransform,
    Parent,
    SerializableComponent,
)
from flint.traversal.parkour import (
    PARKOUR_NONE,
    PARKOUR_WALL_RUN_LEFT,
    PARKOUR_WALL_RUN_RIGHT,
    ParkourSolver,
)


def _traversal_bin_write[C: SerializableComponent](comp_addr: Int, writer_addr: Int):
    ref comp = Pointer[C, ImmutAnyOrigin](unsafe_from_address=comp_addr)[unsafe_offset=0]
    ref out = Pointer[BlobWriter, MutAnyOrigin](unsafe_from_address=writer_addr)[unsafe_offset=0]
    out.begin(C.SCHEMA_FOURCC, C.SCHEMA_VERSION)
    comp.write_bin(out)
    out.end()


def _traversal_bin_read[C: SerializableComponent](comp_addr: Int, reader_addr: Int) -> Bool:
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


def register_traversal_components(mut world: World):
    """Idempotently registers `ParkourSolver` with binary serialization hooks."""
    var tid = world.register_component[ParkourSolver]()
    if tid >= 0 and not world.components[tid].has_custom_bin:
        world.set_component_binary_hooks(
            tid, _traversal_bin_write[ParkourSolver], _traversal_bin_read[ParkourSolver]
        )


def register_traversal_codecs(mut reg: ComponentRegistry):
    """Registers `flint.traversal` `SerializableComponent` codecs on `ComponentRegistry`."""
    reg.register[ParkourSolver]()


struct TraversalStateResource(Resource, Movable):
    """Runtime parkour traversal telemetry and global enable toggle."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.traversal.TraversalStateResource")

    var auto_probe_enabled: Bool
    var maneuvers_started: Int
    var maneuvers_completed: Int
    var wall_runs_aborted: Int
    var ik_updates_applied: Int

    def __init__(out self, auto_probe_enabled: Bool = False):
        self.auto_probe_enabled = auto_probe_enabled
        self.maneuvers_started = 0
        self.maneuvers_completed = 0
        self.wall_runs_aborted = 0
        self.ik_updates_applied = 0


@always_inline
def _try_horiz_unit(v: Vec3) -> Tuple[Bool, Vec3]:
    var hx = v.x
    var hz = v.z
    if not (isfinite(hx) and isfinite(hz)):
        return (False, Vec3(0.0, 0.0, 1.0))
    var l2 = hx * hx + hz * hz
    if not isfinite(l2) or l2 <= Float32(1.0e-6):
        return (False, Vec3(0.0, 0.0, 1.0))
    var inv = Float32(1.0) / sqrt(l2)
    return (True, Vec3(hx * inv, Float32(0.0), hz * inv))


def _resolve_probe_forward(world: World, e: Entity, kc: CharacterControllerComponent) -> Vec3:
    """Derives the horizontal parkour probe forward vector from `LocalTransform.rotation`
    (composed with `Parent` `GlobalTransform` when parented, or `GlobalTransform.rotation`
    when `LocalTransform` is absent), rotating Flint's canonical `+Z` forward axis `(0, 0, 1)`.
    Falls back to horizontal `desired_vel`, `controller.velocity`, then `+Z`."""
    var has_rot = False
    var rot = Quat()
    var lt_opt = world.get_ptr[LocalTransform](e)
    if lt_opt:
        var lt = lt_opt.value()[unsafe_offset=0]
        rot = lt.rotation
        var par_opt = world.get_ptr[Parent](e)
        if par_opt:
            var par_e = par_opt.value()[unsafe_offset=0].entity
            if world.is_alive(par_e):
                var p_gt = world.get_ptr[GlobalTransform](par_e)
                if p_gt:
                    rot = p_gt.value()[unsafe_offset=0].compose_child(lt).rotation
        has_rot = True
    else:
        var gt_opt = world.get_ptr[GlobalTransform](e)
        if gt_opt:
            rot = gt_opt.value()[unsafe_offset=0].rotation
            has_rot = True

    if (
        has_rot
        and isfinite(rot.x)
        and isfinite(rot.y)
        and isfinite(rot.z)
        and isfinite(rot.w)
        and rot.length_squared() > Float32(1.0e-12)
    ):
        var rot_fwd = rot.normalized().rotate(Vec3(0.0, 0.0, 1.0))
        var h_rot = _try_horiz_unit(rot_fwd)
        if h_rot[0]:
            return h_rot[1]

    var h_des = _try_horiz_unit(kc.desired_vel)
    if h_des[0]:
        return h_des[1]
    var h_vel = _try_horiz_unit(kc.controller.velocity)
    if h_vel[0]:
        return h_vel[1]
    return Vec3(0.0, 0.0, 1.0)


def _sys_traversal_fixed(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    """Steps active `ParkourSolver` maneuvers with wall-continuation checks, coordinates
    `CharacterControllerComponent.parkour_override`, and drives `NeuralInbetweenComponent`."""
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var phys_opt = resources.get_ptr_mut[PhysicsWorld]()
    if not phys_opt:
        return
    ref physics = phys_opt.value()[unsafe_offset=0]

    var dt = Float32(1.0 / 60.0)
    var fix_opt = resources.get_ptr[FixedTime]()
    if fix_opt and fix_opt.value()[unsafe_offset=0].dt > Float32(1.0e-6):
        dt = fix_opt.value()[unsafe_offset=0].dt

    var st_opt = resources.get_ptr_mut[TraversalStateResource]()
    var auto_probe = st_opt.value()[unsafe_offset=0].auto_probe_enabled if st_opt else False

    var mask = world.bit_for[ParkourSolver]().union(world.bit_for[CharacterControllerComponent]())
    var entities = world.query_entities(mask)
    for i in range(len(entities)):
        var e = entities[i]
        var ps_opt = world.get_ptr_mut[ParkourSolver](e)
        var kc_opt = world.get_ptr_mut[CharacterControllerComponent](e)
        if not ps_opt or not kc_opt:
            continue
        ref ps = ps_opt.value()[unsafe_offset=0]
        ref kc = kc_opt.value()[unsafe_offset=0]

        if not ps.active and auto_probe and kc.active:
            var fwd = _resolve_probe_forward(world, e, kc)
            var probe = ps.probe_environment(physics, kc.controller, fwd)
            if probe.detected and ps.begin_action_on_body(probe, physics):
                if st_opt:
                    st_opt.value()[unsafe_offset=0].maneuvers_started += 1

        if not ps.active:
            kc.parkour_override = False
            continue

        # Claim KCC mutual-exclusion override so PhysicsPlugin suspends normal move_and_slide
        kc.parkour_override = True
        var was_wall_run = (
            ps.action == PARKOUR_WALL_RUN_LEFT or ps.action == PARKOUR_WALL_RUN_RIGHT
        )
        var sample = ps.step_with_physics(dt, kc.controller, physics)
        # Keep KCC trigger/overlap proxy synchronized during parkour_override!
        var kcc_pid = physics.find_kcc_proxy_by_owner(e.to_bits())
        if kcc_pid >= 0:
            _ = physics.sync_kcc_proxy(
                kcc_pid,
                kc.controller.pos,
                kc.controller.cfg.radius,
                kc.controller.cfg.half_height,
                kc.controller.cfg.up,
                kc.controller.cfg.filter,
                kc.active,
            )

        var lt_opt = world.get_ptr_mut[LocalTransform](e)
        if lt_opt:
            lt_opt.value()[unsafe_offset=0].translation = kc.controller.pos
        var gt_opt = world.get_ptr_mut[GlobalTransform](e)
        if gt_opt:
            gt_opt.value()[unsafe_offset=0].translation = kc.controller.pos

        # Pipe active-PD blend and IK weights into NeuralInbetweenComponent if present
        var ni_opt = world.get_ptr_mut[NeuralInbetweenComponent](e)
        if ni_opt:
            ps.apply_to_neural_inbetween(sample, ni_opt.value()[unsafe_offset=0])
            if st_opt:
                st_opt.value()[unsafe_offset=0].ik_updates_applied += 1

        # Also suspend foot-plant locking on AnimatorComponent during active aerial/mantle maneuvers
        var anim_opt = world.get_ptr_mut[AnimatorComponent](e)
        if anim_opt:
            anim_opt.value()[unsafe_offset=0].enable_foot_plant = not ps.active

        if not ps.active:
            kc.parkour_override = False
            if st_opt:
                if was_wall_run and sample.progress < Float32(0.99):
                    st_opt.value()[unsafe_offset=0].wall_runs_aborted += 1
                else:
                    st_opt.value()[unsafe_offset=0].maneuvers_completed += 1


def _has_traversal_system(app: EngineApp, stage: Int, name: StaticString) -> Bool:
    ref sys = app.schedule.stages[stage].systems
    for i in range(len(sys)):
        if sys[i].name == name:
            return True
    return False


struct TraversalPlugin(EnginePlugin, Copyable, ImplicitlyCopyable, Movable):
    """Registers `ParkourSolver`, `TraversalStateResource`, and fixed-tick parkour execution."""
    var auto_probe_enabled: Bool

    def __init__(out self, auto_probe_enabled: Bool = False):
        self.auto_probe_enabled = auto_probe_enabled

    def build(self, mut app: EngineApp):
        register_traversal_components(app.world)
        if not app.resources.has[TraversalStateResource]():
            app.insert_resource[TraversalStateResource](
                TraversalStateResource(auto_probe_enabled=self.auto_probe_enabled)
            )
        var b_ps = app.world.bit_for[ParkourSolver]()
        var b_kc = app.world.bit_for[CharacterControllerComponent]()
        var b_lt = app.world.bit_for[LocalTransform]()
        var b_gt = app.world.bit_for[GlobalTransform]()
        if not _has_traversal_system(app, STAGE_FIXED_UPDATE, "flint.traversal.fixed"):
            _ = app.add_system(
                STAGE_FIXED_UPDATE,
                "flint.traversal.fixed",
                _sys_traversal_fixed,
                reads=b_ps.union(b_kc).union(b_lt).union(b_gt),
                writes=b_ps.union(b_kc).union(b_lt).union(b_gt),
                exclusive=True,
            )
