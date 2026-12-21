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
from std.math import abs, isfinite, max, sqrt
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
from flint.assets.json import JsonDocument
from flint.core.jobs import JobPool
from flint.core.math import Quat, Vec3
from flint.core.serial import BlobReader, BlobWriter, fourcc
from flint.ecs.world import Entity, ParallelCommands, STORAGE_TABLE, World, comp_hash64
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


struct TraversalIntent(SerializableComponent):
    """Buffered player/AI traversal trigger intent (`ComponentRegistry`-serializable)."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.traversal.TraversalIntent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "TraversalIntent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("TINT")
    comptime SCHEMA_VERSION: Int = 1

    var want_parkour: Bool
    var buffer_sec: Float32
    var preferred_action: Int
    var forward_hint: Vec3
    var has_forward_hint: Bool

    def __init__(out self):
        self.want_parkour = False
        self.buffer_sec = Float32(0.0)
        self.preferred_action = PARKOUR_NONE
        self.forward_hint = Vec3()
        self.has_forward_hint = False

    def request(mut self, buffer_sec: Float32 = Float32(0.18), preferred_action: Int = PARKOUR_NONE):
        self.want_parkour = True
        self.buffer_sec = max(Float32(0.02), buffer_sec)
        self.preferred_action = preferred_action

    def write_bin(self, mut out: BlobWriter):
        out.boolean(self.want_parkour)
        out.f32(self.buffer_sec)
        out.integer(self.preferred_action)
        out.vec3(self.forward_hint)
        out.boolean(self.has_forward_hint)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        _ = version
        var t = Self()
        t.want_parkour = reader.boolean()
        t.buffer_sec = max(Float32(0.0), reader.f32())
        t.preferred_action = reader.integer()
        t.forward_hint = reader.vec3()
        t.has_forward_hint = reader.boolean()
        return t^

    def write_json(self) -> String:
        var s = String("{")
        s += '"want_parkour":' + ("true" if self.want_parkour else "false")
        s += ',"buffer_sec":' + String(Float64(self.buffer_sec))
        s += ',"preferred_action":' + String(self.preferred_action)
        s += ',"has_forward_hint":' + ("true" if self.has_forward_hint else "false")
        s += ',"forward_hint":[' + String(Float64(self.forward_hint.x)) + "," + String(Float64(self.forward_hint.y)) + "," + String(Float64(self.forward_hint.z)) + "]}"
        return s

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var t = Self()
        t.want_parkour = doc.boolean(doc.object_get(node, "want_parkour"), False)
        t.buffer_sec = max(Float32(0.0), Float32(doc.number(doc.object_get(node, "buffer_sec"), 0.0)))
        t.preferred_action = doc.integer(doc.object_get(node, "preferred_action"), PARKOUR_NONE)
        t.has_forward_hint = doc.boolean(doc.object_get(node, "has_forward_hint"), False)
        var fn_node = doc.object_get(node, "forward_hint")
        if fn_node >= 0 and doc.array_size(fn_node) >= 3:
            t.forward_hint = Vec3(
                Float32(doc.number(doc.at(fn_node, 0), 0.0)),
                Float32(doc.number(doc.at(fn_node, 1), 0.0)),
                Float32(doc.number(doc.at(fn_node, 2), 0.0)),
            )
        return t^


def _traversal_bin_write[C: SerializableComponent](comp_addr: Int, writer_addr: Int):
    ref comp = Pointer[C, ImmAnyOrigin](unsafe_from_address=comp_addr)[unsafe_offset=0]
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
        dst.unsafe_write(val^)
        return True
    except:
        return False


def register_traversal_components(mut world: World):
    """Idempotently registers `ParkourSolver` & `TraversalIntent` with binary serialization hooks."""
    var tid = world.register_component[ParkourSolver]()
    if tid >= 0 and not world.components[tid].has_custom_bin:
        world.set_component_binary_hooks(
            tid, _traversal_bin_write[ParkourSolver], _traversal_bin_read[ParkourSolver]
        )
    var iid = world.register_component[TraversalIntent]()
    if iid >= 0 and not world.components[iid].has_custom_bin:
        world.set_component_binary_hooks(
            iid, _traversal_bin_write[TraversalIntent], _traversal_bin_read[TraversalIntent]
        )


def register_traversal_codecs(mut reg: ComponentRegistry):
    """Registers `flint.traversal` `SerializableComponent` codecs on `ComponentRegistry`."""
    reg.register[ParkourSolver]()
    reg.register[TraversalIntent]()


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
def _safe_up_unit(up_in: Vec3) -> Vec3:
    var l2 = up_in.length_squared()
    if not isfinite(l2) or l2 <= Float32(1.0e-8):
        return Vec3(0.0, 1.0, 0.0)
    return up_in * (Float32(1.0) / sqrt(l2))


@always_inline
def _try_horiz_unit(v: Vec3, up_in: Vec3 = Vec3(0.0, 1.0, 0.0)) -> Tuple[Bool, Vec3]:
    if not (isfinite(v.x) and isfinite(v.y) and isfinite(v.z)):
        return (False, Vec3(0.0, 0.0, 1.0))
    var up = _safe_up_unit(up_in)
    var h = v - up * v.dot(up)
    var l2 = h.length_squared()
    if not isfinite(l2) or l2 <= Float32(1.0e-6):
        return (False, Vec3(0.0, 0.0, 1.0))
    var inv = Float32(1.0) / sqrt(l2)
    return (True, h * inv)


def _parkour_world_rot(facing_in: Vec3, up_in: Vec3, wall_tilt_rad: Float32) -> Quat:
    """Builds world-space orientation quaternion facing `facing_in` around `up_in` with lateral roll `wall_tilt_rad`."""
    var up = _safe_up_unit(up_in)
    var fwd_res = _try_horiz_unit(facing_in, up)
    if not fwd_res[0]:
        return Quat()
    var fwd = fwd_res[1]
    # Right-handed orthonormal basis: +X = right = up x fwd, +Y = up, +Z = fwd
    var right = up.cross(fwd)
    var rl = right.length()
    if rl <= Float32(1.0e-6):
        return Quat()
    right = right * (Float32(1.0) / rl)
    var m00 = right.x; var m01 = up.x; var m02 = fwd.x
    var m10 = right.y; var m11 = up.y; var m12 = fwd.y
    var m20 = right.z; var m21 = up.z; var m22 = fwd.z
    var tr = m00 + m11 + m22
    var qx: Float32
    var qy: Float32
    var qz: Float32
    var qw: Float32
    if tr > Float32(0.0):
        var s = Float32(2.0) * sqrt(max(Float32(1.0e-8), tr + Float32(1.0)))
        qw = Float32(0.25) * s
        qx = (m21 - m12) / s
        qy = (m02 - m20) / s
        qz = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        var s = Float32(2.0) * sqrt(max(Float32(1.0e-8), Float32(1.0) + m00 - m11 - m22))
        qw = (m21 - m12) / s
        qx = Float32(0.25) * s
        qy = (m01 + m10) / s
        qz = (m02 + m20) / s
    elif m11 > m22:
        var s = Float32(2.0) * sqrt(max(Float32(1.0e-8), Float32(1.0) + m11 - m00 - m22))
        qw = (m02 - m20) / s
        qx = (m01 + m10) / s
        qy = Float32(0.25) * s
        qz = (m12 + m21) / s
    else:
        var s = Float32(2.0) * sqrt(max(Float32(1.0e-8), Float32(1.0) + m22 - m00 - m11))
        qw = (m10 - m01) / s
        qx = (m02 + m20) / s
        qy = (m12 + m21) / s
        qz = Float32(0.25) * s
    var base_q = Quat(qx, qy, qz, qw).normalized()
    if abs(wall_tilt_rad) > Float32(1.0e-5) and isfinite(wall_tilt_rad):
        var tilt_q = Quat.from_axis_angle(fwd, wall_tilt_rad)
        return (tilt_q * base_q).normalized()
    return base_q


def _write_world_pose_to_local(
    mut world: World,
    e: Entity,
    world_pos: Vec3,
    facing_dir: Vec3 = Vec3(),
    up_vec: Vec3 = Vec3(0.0, 1.0, 0.0),
    wall_tilt_rad: Float32 = Float32(0.0),
):
    """Writes `world_pos` and parkour `facing_dir`/`wall_tilt_rad` orientation to
    `GlobalTransform` and converts into `LocalTransform` through any `Parent`."""
    var has_rot = _try_horiz_unit(facing_dir, up_vec)[0]
    var world_rot = _parkour_world_rot(facing_dir, up_vec, wall_tilt_rad) if has_rot else Quat()
    var gt_opt = world.get_ptr_mut[GlobalTransform](e)
    if gt_opt:
        gt_opt.value()[unsafe_offset=0].translation = world_pos
        if has_rot:
            gt_opt.value()[unsafe_offset=0].rotation = world_rot
    var lt_opt = world.get_ptr_mut[LocalTransform](e)
    if not lt_opt:
        return
    var par_opt = world.get_ptr[Parent](e)
    if par_opt:
        var par_e = par_opt.value()[unsafe_offset=0].entity
        if world.is_alive(par_e):
            var p_gt_opt = world.get_ptr[GlobalTransform](par_e)
            if p_gt_opt:
                ref pgt = p_gt_opt.value()[unsafe_offset=0]
                var inv_p_rot = pgt.rotation.conjugate()
                var rel = inv_p_rot.rotate(world_pos - pgt.translation)
                var sx = pgt.scale.x if abs(pgt.scale.x) > Float32(1.0e-6) else Float32(1.0)
                var sy = pgt.scale.y if abs(pgt.scale.y) > Float32(1.0e-6) else Float32(1.0)
                var sz = pgt.scale.z if abs(pgt.scale.z) > Float32(1.0e-6) else Float32(1.0)
                lt_opt.value()[unsafe_offset=0].translation = Vec3(rel.x / sx, rel.y / sy, rel.z / sz)
                if has_rot:
                    lt_opt.value()[unsafe_offset=0].rotation = (inv_p_rot * world_rot).normalized()
                return
    lt_opt.value()[unsafe_offset=0].translation = world_pos
    if has_rot:
        lt_opt.value()[unsafe_offset=0].rotation = world_rot


def _resolve_probe_forward(world: World, e: Entity, kc: CharacterControllerComponent) -> Vec3:
    """Derives the tangential parkour probe forward vector perpendicular to `kc.controller.cfg.up`
    from `TraversalIntent.forward_hint`, `LocalTransform.rotation` (composed with `Parent`),
    `GlobalTransform.rotation`, `desired_vel`, `controller.velocity`, or an orthogonal fallback."""
    var up = _safe_up_unit(kc.controller.cfg.up)
    var intent_opt = world.get_ptr[TraversalIntent](e)
    if intent_opt and intent_opt.value()[unsafe_offset=0].has_forward_hint:
        var h_int = _try_horiz_unit(intent_opt.value()[unsafe_offset=0].forward_hint, up)
        if h_int[0]:
            return h_int[1]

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
        var h_rot = _try_horiz_unit(rot_fwd, up)
        if h_rot[0]:
            return h_rot[1]

    var h_des = _try_horiz_unit(kc.desired_vel, up)
    if h_des[0]:
        return h_des[1]
    var h_vel = _try_horiz_unit(kc.controller.velocity, up)
    if h_vel[0]:
        return h_vel[1]
    var fb = _try_horiz_unit(Vec3(0.0, 0.0, 1.0), up)
    if fb[0]:
        return fb[1]
    var fb2 = _try_horiz_unit(Vec3(1.0, 0.0, 0.0), up)
    return fb2[1]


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

    def _visit_traversal(
        e: Entity,
        ps_ptr: Pointer[ParkourSolver, MutAnyOrigin],
        kc_ptr: Pointer[CharacterControllerComponent, MutAnyOrigin],
    ) {ref}:
        var st_opt = resources.get_ptr_mut[TraversalStateResource]()
        ref w_cur = world
        ref ps = ps_ptr[unsafe_offset=0]
        ref kc = kc_ptr[unsafe_offset=0]

        var want_intent = False
        var preferred_action = PARKOUR_NONE
        var intent_opt = w_cur.get_ptr_mut[TraversalIntent](e)
        if intent_opt:
            ref ti = intent_opt.value()[unsafe_offset=0]
            if ti.want_parkour and ti.buffer_sec > Float32(0.0):
                want_intent = True
                preferred_action = ti.preferred_action
                ti.buffer_sec = max(Float32(0.0), ti.buffer_sec - dt)
                if ti.buffer_sec <= Float32(0.0):
                    ti.want_parkour = False

        if not ps.active and (auto_probe or want_intent) and kc.active:
            var fwd = _resolve_probe_forward(w_cur, e, kc)
            var probe = ps.probe_environment(physics, kc.controller, fwd)
            var matches_pref = preferred_action == PARKOUR_NONE or probe.action == preferred_action
            if probe.detected and matches_pref and ps.begin_action_on_body(probe, physics):
                if intent_opt:
                    intent_opt.value()[unsafe_offset=0].want_parkour = False
                    intent_opt.value()[unsafe_offset=0].buffer_sec = Float32(0.0)
                if st_opt:
                    st_opt.value()[unsafe_offset=0].maneuvers_started += 1

        if not ps.active:
            ps.defer_override_clear = False
            kc.parkour_override = False
            return

        # Claim KCC mutual-exclusion override so PhysicsPlugin suspends normal move_and_slide
        kc.parkour_override = True
        ps.defer_override_clear = False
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

        _write_world_pose_to_local(
            w_cur, e, kc.controller.pos, sample.facing_dir, ps.up_vec, sample.wall_tilt_rad
        )

        # Pipe active-PD blend and IK weights into NeuralInbetweenComponent if present
        var ni_opt = w_cur.get_ptr_mut[NeuralInbetweenComponent](e)
        if ni_opt:
            ps.apply_to_neural_inbetween(sample, ni_opt.value()[unsafe_offset=0])
            if st_opt:
                st_opt.value()[unsafe_offset=0].ik_updates_applied += 1

        # Also suspend foot-plant locking on AnimatorComponent during active aerial/mantle maneuvers
        var anim_opt = w_cur.get_ptr_mut[AnimatorComponent](e)
        if anim_opt:
            anim_opt.value()[unsafe_offset=0].enable_foot_plant = not ps.active

        if not ps.active:
            # Keep `kc.parkour_override = True` across `flint.physics.fixed_step` on the exit
            # tick so KCC never double-steps `dt` after `ps.step_with_physics` already advanced
            # `kc.controller` by `dt`. `_sys_traversal_post_fixed` clears it right after physics!
            ps.defer_override_clear = True
            if st_opt:
                if was_wall_run and sample.progress < Float32(0.99):
                    st_opt.value()[unsafe_offset=0].wall_runs_aborted += 1
                else:
                    st_opt.value()[unsafe_offset=0].maneuvers_completed += 1

    _ = world.for_each2[ParkourSolver, CharacterControllerComponent](_visit_traversal)


def _sys_traversal_post_fixed(
    world_ptr: Pointer[World, MutAnyOrigin],
    _res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    """Clears deferred `CharacterControllerComponent.parkour_override` flags AFTER
    `flint.physics.fixed_step` so maneuver exit frames never double-step KCC `dt`."""
    ref world = world_ptr[unsafe_offset=0]

    def _visit_clear(
        _e: Entity,
        ps_ptr: Pointer[ParkourSolver, MutAnyOrigin],
        kc_ptr: Pointer[CharacterControllerComponent, MutAnyOrigin],
    ) {ref}:
        ref ps = ps_ptr[unsafe_offset=0]
        ref kc = kc_ptr[unsafe_offset=0]
        if (not ps.active) and ps.defer_override_clear:
            kc.parkour_override = False
            ps.defer_override_clear = False

    _ = world.for_each2[ParkourSolver, CharacterControllerComponent](_visit_clear)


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
            _ = app.add_system_before_name(
                STAGE_FIXED_UPDATE,
                "flint.traversal.fixed",
                "flint.physics.fixed_step",
                _sys_traversal_fixed,
                reads=b_ps.union(b_kc).union(b_lt).union(b_gt),
                writes=b_ps.union(b_kc).union(b_lt).union(b_gt),
                exclusive=True,
            )
        if not _has_traversal_system(app, STAGE_FIXED_UPDATE, "flint.traversal.post_fixed"):
            _ = app.add_system_after_name(
                STAGE_FIXED_UPDATE,
                "flint.traversal.post_fixed",
                "flint.physics.fixed_step",
                _sys_traversal_post_fixed,
                reads=b_ps.union(b_kc),
                writes=b_ps.union(b_kc),
                exclusive=True,
            )
