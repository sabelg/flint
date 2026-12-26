"""Flint Studio Play-In-Editor (PIE) Lifecycle, World/Physics Snapshot Isolation,
Deterministic Simulation Tick & Live F6 Tweak Controller (`flint.studio.studio_pie`).

Extracted out of `studio_app.mojo` (`#100`, `#101`) to cleanly isolate:
  - `PieSession`, `PieAuthoringMetaSnapshot`, `BufferedTriggerEvent`, `PieTriggerEventBuffer`
  - Isolated authoring `World` + `PhysicsWorld` + `PhysicsSyncStateResource` snapshot & swap
  - Deterministic multi-tick `pie_step_simulation` & interactive `pie_step_frame` (`FixedTime`,
    `SteppedAnimClock`, `HotReloadHost`, trigger event capture & event swap hooks)
  - Live PIE F6 tweak defaults, application & reset (`pie_seed_tweaks`, `pie_apply_tweaks`)
  - Clean PIE abort/stop teardown & asset/style epoch restoration
"""
from std.collections import Dict, List, Optional
from std.math import abs, isfinite, max, min
from flint.anim.flanim_ecs import SteppedAnimClock
from flint.app.engine_app import (
    EngineApp,
    FixedTime,
    FrameTime,
    STAGE_FIXED_UPDATE,
    STAGE_POST_UPDATE,
    STAGE_PRE_UPDATE,
    STAGE_UPDATE,
    WorldTickSyncResource,
)
from flint.app.hot_reload import HotReloadHost
from flint.assets.asset_plugin import PieResolverEpochSnapshot, SceneAssetResolver
from flint.assets.server import AssetServer
from flint.audio.plugin import AudioSyncStateResource
from flint.audio.server import AudioServer
from flint.core.detmath import set_sim_float_mode
from flint.core.math import Vec3
from flint.core.serial import BlobReader, BlobWriter
from flint.devtools.tweaks import TWEAK_ACTION, TWEAK_DEFAULT_PATH, TweakPanel
from flint.ecs.world import World
from flint.input.input_map import InputMap
from flint.physics.plugin import PhysicsSyncStateResource, TriggerEventsResource
from flint.physics.world import PhysicsWorld
from flint.render.plugin import CameraComponent, EnvironmentComponent, RenderPluginStateResource
from flint.scene.scene import ComponentRegistry, Scene
from flint.studio.studio_ecs_sync import (
    StudioFlmatStyleSyncResource,
    StudioStyleComponent,
    _copy_u64_style_epoch_dict,
    _sync_studio_flmat_styles,
)
from flint.studio.studio_scene_io import studio_tweaks_cfg_path

comptime PIE_STOPPED: Int = 0
comptime PIE_PLAYING: Int = 1
comptime PIE_PAUSED: Int = 2
comptime MAX_PIE_TRIGGER_EVENT_BUFFER: Int = 4096


def _clone_physics_sync(src: PhysicsSyncStateResource) -> PhysicsSyncStateResource:
    """Clones `PhysicsSyncStateResource` so PIE runs against an isolated physics sync table."""
    var dst = PhysicsSyncStateResource()
    for item in src.entity_to_slot.items():
        dst.entity_to_slot[item.key] = item.value
    dst.tracked = src.tracked.copy()
    for item in src.body_to_entity.items():
        dst.body_to_entity[item.key] = item.value
    for item in src.trigger_to_entity.items():
        dst.trigger_to_entity[item.key] = item.value
    dst.tracked_vehicles = src.tracked_vehicles.copy()
    dst.tracked_aeros = src.tracked_aeros.copy()
    dst.tracked_cloths = src.tracked_cloths.copy()
    dst.tracked_triggers = src.tracked_triggers.copy()
    dst.tracked_joints = src.tracked_joints.copy()
    dst.tracked_kccs = src.tracked_kccs.copy()
    return dst^


struct PieAuthoringMetaSnapshot(Copyable, Movable):
    """Authoring-side Studio editor/sim metadata parked untouched alongside `pie_authoring_world`."""
    var valid: Bool
    var selected_entity_id: Int
    var selected_entity_ids: List[Int]
    var selection_anchor_id: Int
    var sim_tick: Int
    var gravity: Vec3
    var ground_plane_y: Float32
    var has_ground_plane: Bool
    var ground_body_id: Int
    var stepped_clock: SteppedAnimClock
    var preview_impact_blend: Float32
    var preview_impact_invert: Bool
    var preview_shockwave_active: Bool
    var preview_shockwave_radius: Float32

    def __init__(out self):
        self.valid = False
        self.selected_entity_id = -1
        self.selected_entity_ids = List[Int]()
        self.selection_anchor_id = -1
        self.sim_tick = 0
        self.gravity = Vec3(0.0, -9.81, 0.0)
        self.ground_plane_y = Float32(0.0)
        self.has_ground_plane = True
        self.ground_body_id = -1
        self.stepped_clock = SteppedAnimClock()
        self.preview_impact_blend = Float32(0.0)
        self.preview_impact_invert = False
        self.preview_shockwave_active = False
        self.preview_shockwave_radius = Float32(0.22)


struct PieSession(Copyable, Movable):
    """1-Click Play-In-Editor session backed by isolated cloned `World` + `PhysicsWorld` and LZ4 checkpoint."""
    var mode: Int
    var checkpoint_lz4: List[UInt8]
    var pre_play_hash: UInt64
    var ticks_simulated: Int
    var last_restore_verified: Bool

    def __init__(out self):
        self.mode = PIE_STOPPED
        self.checkpoint_lz4 = List[UInt8]()
        self.pre_play_hash = 0
        self.ticks_simulated = 0
        self.last_restore_verified = False


@fieldwise_init
# ============================================================================
# 4. `FlintStudioState`: EngineApp + World + Scene + PhysicsWorld + Multi-Select
# ============================================================================


struct BufferedTriggerEvent(Copyable, ImplicitlyCopyable, Movable):
    var kind: Int
    var trigger_id: Int
    var body_id: Int
    var trigger_entity_id: Int
    var entity_id: Int
    var point: Vec3


struct PieTriggerEventBuffer(Movable):
    var ring: List[BufferedTriggerEvent]
    var head: Int
    var count: Int
    var base_seq: Int
    var total_seq: Int

    def __init__(out self):
        self.ring = List[BufferedTriggerEvent]()
        self.head = 0
        self.count = 0
        self.base_seq = 0
        self.total_seq = 0

    def push(mut self, ev: BufferedTriggerEvent):
        if len(self.ring) < MAX_PIE_TRIGGER_EVENT_BUFFER:
            self.ring.append(ev)
            self.count = len(self.ring)
            self.total_seq += 1
        else:
            self.ring[self.head] = ev
            self.head = (self.head + 1) % MAX_PIE_TRIGGER_EVENT_BUFFER
            self.base_seq += 1
            self.total_seq += 1

    def read_since(self, mut cursor: Int) -> List[BufferedTriggerEvent]:
        var out = List[BufferedTriggerEvent]()
        var start = max(cursor, self.base_seq)
        if start < self.total_seq and self.count > 0:
            var first_off = start - self.base_seq
            var n = len(self.ring)
            for off in range(first_off, self.count):
                out.append(self.ring[(self.head + off) % n])
        cursor = self.total_seq
        return out^

    def reset(mut self):
        self.ring.clear()
        self.head = 0
        self.count = 0
        self.base_seq = self.total_seq


@always_inline


def pie_advance_frame_time(mut app: EngineApp, dt: Float32, clamp_max: Bool = True) -> Float32:
    """Advances `FrameTime` resource on `app` with optional `max_frame_dt` clamping."""
    var safe_dt = dt if isfinite(dt) else Float32(0.0)
    var eff_dt = max(Float32(0.0), safe_dt)
    if clamp_max:
        var safe_max = (
            app.config.max_frame_dt
            if isfinite(app.config.max_frame_dt)
            else Float32(0.1)
        )
        eff_dt = min(safe_max, eff_dt)
    var ft_opt = app.resources.get_ptr_mut[FrameTime]()
    if ft_opt:
        var ft_ptr = ft_opt.value()
        ft_ptr[unsafe_offset=0].delta_seconds = eff_dt
        ft_ptr[unsafe_offset=0].elapsed_seconds += Float64(eff_dt)
        ft_ptr[unsafe_offset=0].frame_index += 1
    return eff_dt


def pie_capture_trigger_events(
    mut app: EngineApp,
    pie_mode: Int,
    mut buffer: PieTriggerEventBuffer,
    mut drain_cursor: Int,
):
    var tev_opt = app.resources.get_ptr_mut[TriggerEventsResource]()
    if not tev_opt:
        return
    ref tev = tev_opt.value()[unsafe_offset=0]
    if pie_mode == PIE_STOPPED:
        drain_cursor = tev.events.total_sent
        return
    var evs = tev.events.read_since(drain_cursor)
    drain_cursor = tev.events.total_sent
    var sync_opt = app.resources.get_ptr[PhysicsSyncStateResource]()
    for i in range(len(evs)):
        ref ev = evs[i]
        var trig_eid = -1
        var body_eid = -1
        if sync_opt:
            ref sync = sync_opt.value()[unsafe_offset=0]
            var te = sync.lookup_trigger_entity(ev.trigger_id)
            if app.world.is_alive(te):
                trig_eid = Int(te.index)
            var be = sync.lookup_entity(ev.body_id)
            if app.world.is_alive(be):
                body_eid = Int(be.index)
        buffer.push(
            BufferedTriggerEvent(ev.kind, ev.trigger_id, ev.body_id, trig_eid, body_eid, ev.point)
        )


def pie_reset_trigger_buffer(
    app: EngineApp,
    mut buffer: PieTriggerEventBuffer,
    mut drain_cursor: Int,
):
    buffer.reset()
    var tev_opt = app.resources.get_ptr[TriggerEventsResource]()
    drain_cursor = tev_opt.value()[unsafe_offset=0].events.total_sent if tev_opt else 0


def pie_invoke_event_swap_hooks(
    mut app: EngineApp,
    pie_mode: Int,
    mut buffer: PieTriggerEventBuffer,
    mut drain_cursor: Int,
):
    pie_capture_trigger_events(app, pie_mode, buffer, drain_cursor)
    var res_ptr = Pointer[EngineApp, MutAnyOrigin](unsafe_from_address=Int(Pointer(to=app)))
    var r_ptr = Pointer(to=res_ptr[unsafe_offset=0].resources)
    for i in range(len(app.event_swap_hooks)):
        var hook = app.event_swap_hooks[i]
        hook(r_ptr)


def pie_compute_tweak_scene_defaults(
    mut world: World,
    gravity_y: Float32,
    fov_y_deg: Float32,
) -> Tuple[Float32, Float32, Float32]:
    var def_grav = max(Float32(-30.0), min(Float32(0.0), gravity_y))
    var def_fov = max(Float32(25.0), min(Float32(110.0), fov_y_deg))
    var cam_mask = world.bit_for[CameraComponent]()
    var cam_ents = world.query_entities(cam_mask)
    for i in range(len(cam_ents)):
        var c_opt = world.get_ptr[CameraComponent](cam_ents[i])
        if c_opt and c_opt.value()[unsafe_offset=0].active:
            def_fov = max(Float32(25.0), min(Float32(110.0), c_opt.value()[unsafe_offset=0].fov_y_deg))
            break
    var def_exp = Float32(1.08)
    var found_env_exp = False
    var env_mask = world.bit_for[EnvironmentComponent]()
    var env_ents = world.query_entities(env_mask)
    for i in range(len(env_ents)):
        var e_opt = world.get_ptr[EnvironmentComponent](env_ents[i])
        if e_opt and e_opt.value()[unsafe_offset=0].enabled:
            def_exp = max(Float32(0.1), min(Float32(4.0), e_opt.value()[unsafe_offset=0].exposure))
            found_env_exp = True
            break
    if not found_env_exp:
        for i in range(len(cam_ents)):
            var c_opt = world.get_ptr[CameraComponent](cam_ents[i])
            if c_opt and c_opt.value()[unsafe_offset=0].active and c_opt.value()[unsafe_offset=0].exposure > Float32(0.0):
                def_exp = max(Float32(0.1), min(Float32(4.0), c_opt.value()[unsafe_offset=0].exposure))
                break
    return (def_grav, def_fov, def_exp)


def pie_refresh_tweak_default(mut pie_tweaks: TweakPanel, name: String, raw_default: Float32):
    """Updates a PIE tweak's default from Edit-mode scene state; if untouched, updates its value too."""
    var idx = pie_tweaks.find(name)
    if idx < 0:
        return
    ref t = pie_tweaks.tweaks[idx]
    var clamped = max(t.min_value, min(t.max_value, raw_default))
    var was_untouched = t.value == t.default
    t.default = clamped
    if was_untouched:
        t.value = clamped


def pie_seed_tweaks(
    mut world: World,
    mut pie_tweaks: TweakPanel,
    mut seeded: Bool,
    mut applied_rev: Int,
    project_root: String,
    gravity_y: Float32,
    fov_y_deg: Float32,
):
    if pie_tweaks.path == TWEAK_DEFAULT_PATH and project_root.byte_length() > 0:
        pie_tweaks.path = studio_tweaks_cfg_path(project_root)
    var defs = pie_compute_tweak_scene_defaults(world, gravity_y, fov_y_deg)
    if not seeded:
        _ = pie_tweaks.number("time.scale", Float32(1.0), Float32(0.05), Float32(2.0), Float32(0.05))
        _ = pie_tweaks.number("physics.gravity_y", defs[0], Float32(-30.0), Float32(0.0), Float32(0.1))
        _ = pie_tweaks.number("camera.fov", defs[1], Float32(25.0), Float32(110.0), Float32(1.0))
        _ = pie_tweaks.number("lighting.exposure", defs[2], Float32(0.1), Float32(4.0), Float32(0.05))
        var loaded = pie_tweaks.load()
        seeded = True
        applied_rev = -1 if (loaded > 0 or pie_tweaks.changed_count() > 0) else pie_tweaks.revision
    else:
        pie_refresh_tweak_default(pie_tweaks, "physics.gravity_y", defs[0])
        pie_refresh_tweak_default(pie_tweaks, "camera.fov", defs[1])
        pie_refresh_tweak_default(pie_tweaks, "lighting.exposure", defs[2])
        applied_rev = -1 if pie_tweaks.changed_count() > 0 else pie_tweaks.revision


def pie_apply_tweaks(
    mut app: EngineApp,
    pie_mode: Int,
    pie_tweaks: TweakPanel,
    mut applied_rev: Int,
    mut gravity: Vec3,
) -> Bool:
    """Applies live F6 tweak panel sliders to physics gravity, active cameras, and environment exposure.
    Returns True if a revision update was applied."""
    if pie_mode == PIE_STOPPED or pie_tweaks.revision == applied_rev:
        return False
    applied_rev = pie_tweaks.revision
    if pie_tweaks.find("physics.gravity_y") >= 0:
        gravity.y = pie_tweaks.get("physics.gravity_y")
        var phys_opt = app.resources.get_ptr_mut[PhysicsWorld]()
        if phys_opt:
            phys_opt.value()[unsafe_offset=0].gravity = -gravity.y
    if pie_tweaks.find("camera.fov") >= 0:
        var fov = max(Float32(25.0), min(Float32(110.0), pie_tweaks.get("camera.fov")))
        var cam_mask = app.world.bit_for[CameraComponent]()
        var cam_ents = app.world.query_entities(cam_mask)
        for i in range(len(cam_ents)):
            var c_opt = app.world.get_ptr_mut[CameraComponent](cam_ents[i])
            if c_opt and c_opt.value()[unsafe_offset=0].active:
                c_opt.value()[unsafe_offset=0].fov_y_deg = fov
    if pie_tweaks.find("lighting.exposure") >= 0:
        var exp_v = max(Float32(0.05), min(Float32(8.0), pie_tweaks.get("lighting.exposure")))
        var env_mask = app.world.bit_for[EnvironmentComponent]()
        var env_ents = app.world.query_entities(env_mask)
        for i in range(len(env_ents)):
            var e_opt = app.world.get_ptr_mut[EnvironmentComponent](env_ents[i])
            if e_opt and e_opt.value()[unsafe_offset=0].enabled:
                e_opt.value()[unsafe_offset=0].exposure = exp_v
        var cam_mask = app.world.bit_for[CameraComponent]()
        var cam_ents = app.world.query_entities(cam_mask)
        for i in range(len(cam_ents)):
            var c_opt = app.world.get_ptr_mut[CameraComponent](cam_ents[i])
            if c_opt and c_opt.value()[unsafe_offset=0].active:
                c_opt.value()[unsafe_offset=0].exposure = exp_v
    return True


def pie_reset_tweaks_ui(mut pie_tweaks: TweakPanel, mut applied_rev: Int):
    pie_tweaks.visible = False
    pie_tweaks.dragging = -1
    pie_tweaks.hot_row = -1
    pie_tweaks.hot_button = -1
    pie_tweaks.clear_bounds()
    for i in range(len(pie_tweaks.tweaks)):
        if pie_tweaks.tweaks[i].kind == TWEAK_ACTION:
            pie_tweaks.tweaks[i].value = Float32(0.0)
    applied_rev = -1


def pie_reset_tweaks_for_scene(
    mut pie_tweaks: TweakPanel, mut seeded: Bool, mut applied_rev: Int
):
    pie_reset_tweaks_ui(pie_tweaks, applied_rev)
    pie_tweaks.tweaks.clear()
    pie_tweaks.slot_a.clear()
    pie_tweaks.slot_b.clear()
    pie_tweaks.collapsed.clear()
    pie_tweaks.ab_mode = 0
    pie_tweaks.scroll = 0
    pie_tweaks.revision = 0
    seeded = False
    applied_rev = -1


def pie_step_simulation(
    mut app: EngineApp,
    mut hot_reload_host: HotReloadHost,
    pie_mode: Int,
    mut sim_tick: Int,
    mut trigger_buffer: PieTriggerEventBuffer,
    mut trigger_drain_cursor: Int,
    ticks: Int,
    dt: Float32,
    step_gameplay_plugin: Bool,
) -> Tuple[Int, Bool]:
    """Advances `ticks` deterministic simulation steps (`FrameTime`, `STAGE_PRE_UPDATE`,
    `STAGE_FIXED_UPDATE`, `STAGE_UPDATE`, optional `HotReloadHost.step`, `STAGE_POST_UPDATE`,
    and `event_swap_hooks`). Returns `(ticks_done, stepped_plugin)`."""
    if ticks <= 0:
        return (0, False)
    set_sim_float_mode()
    var safe_dt = max(Float32(0.0), dt) if isfinite(dt) else Float32(0.0)
    var stepped_plugin = False

    for _ in range(ticks):
        _ = pie_advance_frame_time(app, safe_dt, clamp_max=False)
        app._observe_tick_sync()

        app.schedule.run_stage(STAGE_PRE_UPDATE, app.world, app.resources, app.pool, app.commands)
        app.world.flush_commands(app.commands)
        app._observe_tick_sync()

        var fix_opt = app.resources.get_ptr_mut[FixedTime]()
        var saved_dt = Float32(1.0 / 60.0)
        var saved_dt_f64 = Float64(1.0 / 60.0)
        if fix_opt:
            saved_dt = fix_opt.value()[unsafe_offset=0].dt
            saved_dt_f64 = fix_opt.value()[unsafe_offset=0].dt_f64
            fix_opt.value()[unsafe_offset=0].dt = safe_dt
            fix_opt.value()[unsafe_offset=0].dt_f64 = Float64(safe_dt)
            fix_opt.value()[unsafe_offset=0].overstep_alpha = Float32(1.0)

        _ = app.world.advance_tick()
        app.schedule.run_stage(STAGE_FIXED_UPDATE, app.world, app.resources, app.pool, app.commands)
        app.world.flush_commands(app.commands)
        app._observe_tick_sync()
        sim_tick += 1

        var fix_post = app.resources.get_ptr_mut[FixedTime]()
        if fix_post:
            fix_post.value()[unsafe_offset=0].tick_count += 1
            fix_post.value()[unsafe_offset=0].dt = saved_dt
            fix_post.value()[unsafe_offset=0].dt_f64 = saved_dt_f64
            fix_post.value()[unsafe_offset=0].overstep_alpha = Float32(1.0)

        app.schedule.run_stage(STAGE_UPDATE, app.world, app.resources, app.pool, app.commands)
        app.world.flush_commands(app.commands)
        app._observe_tick_sync()

        if (
            pie_mode == PIE_PLAYING
            or (step_gameplay_plugin and pie_mode == PIE_PAUSED)
        ) and hot_reload_host.is_loaded():
            _ = hot_reload_host.step(app.world, app.resources, safe_dt)
            stepped_plugin = True
            app.world.flush_commands(app.commands)
            app._observe_tick_sync()

        app.schedule.run_stage(STAGE_POST_UPDATE, app.world, app.resources, app.pool, app.commands)
        app.world.flush_commands(app.commands)

        var sync_rst = app.resources.get_ptr_mut[WorldTickSyncResource]()
        if sync_rst:
            sync_rst.value()[unsafe_offset=0].reset()

        pie_invoke_event_swap_hooks(app, pie_mode, trigger_buffer, trigger_drain_cursor)
        _ = app.world.advance_tick()

    return (ticks, stepped_plugin)


def pie_step_frame(
    mut app: EngineApp,
    mut hot_reload_host: HotReloadHost,
    mut pie: PieSession,
    pie_tweaks: TweakPanel,
    mut sim_tick: Int,
    mut stepped_clock: SteppedAnimClock,
    mut pie_frame_updated: Bool,
    dt: Float32,
) -> Tuple[Int, Bool]:
    """Advances one interactive PIE frame using `FixedTime.advance_frame(dt)` (`STAGE_PRE_UPDATE`
    -> `due_steps` x `STAGE_FIXED_UPDATE` -> `STAGE_UPDATE` -> `STAGE_POST_UPDATE`).
    Returns `(due_steps, stepped_plugin)`."""
    if pie.mode != PIE_PLAYING:
        return (0, False)
    set_sim_float_mode()
    var ts_idx = pie_tweaks.find("time.scale")
    var time_scale = max(Float32(0.0), pie_tweaks.tweaks[ts_idx].value) if ts_idx >= 0 else Float32(1.0)
    var clamped_dt = pie_advance_frame_time(app, dt * time_scale, clamp_max=True)
    app._observe_tick_sync()

    app.schedule.run_stage(STAGE_PRE_UPDATE, app.world, app.resources, app.pool, app.commands)
    app.world.flush_commands(app.commands)
    app._observe_tick_sync()

    var due_steps = 0
    var fixed_dt = Float32(1.0 / 60.0)
    var fix_opt = app.resources.get_ptr_mut[FixedTime]()
    if fix_opt:
        due_steps = fix_opt.value()[unsafe_offset=0].advance_frame(clamped_dt)
        fixed_dt = fix_opt.value()[unsafe_offset=0].dt

    for _ in range(due_steps):
        _ = app.world.advance_tick()
        app.schedule.run_stage(STAGE_FIXED_UPDATE, app.world, app.resources, app.pool, app.commands)
        app.world.flush_commands(app.commands)
        app._observe_tick_sync()
        var fp2 = app.resources.get_ptr_mut[FixedTime]()
        if fp2:
            fp2.value()[unsafe_offset=0].tick_count += 1
        sim_tick += 1
        _ = stepped_clock.advance(fixed_dt)
    pie.ticks_simulated += due_steps

    app.schedule.run_stage(STAGE_UPDATE, app.world, app.resources, app.pool, app.commands)
    app.world.flush_commands(app.commands)
    app._observe_tick_sync()

    var stepped_plugin = False
    if pie.mode == PIE_PLAYING and hot_reload_host.is_loaded():
        _ = hot_reload_host.step(app.world, app.resources, clamped_dt)
        stepped_plugin = True
        app.world.flush_commands(app.commands)
        app._observe_tick_sync()

    app.schedule.run_stage(STAGE_POST_UPDATE, app.world, app.resources, app.pool, app.commands)
    app.world.flush_commands(app.commands)

    var sync_rst = app.resources.get_ptr_mut[WorldTickSyncResource]()
    if sync_rst:
        sync_rst.value()[unsafe_offset=0].reset()

    pie_frame_updated = True
    return (due_steps, stepped_plugin)


def pie_isolate_world_and_physics(
    mut app: EngineApp,
    registry: ComponentRegistry,
    gravity_y: Float32,
    mut pie_authoring_world: Optional[World],
    mut pie_authoring_physics: Optional[PhysicsWorld],
    mut pie_authoring_physics_sync: Optional[PhysicsSyncStateResource],
):
    """Clones the live authoring `World`, `PhysicsWorld`, and `PhysicsSyncStateResource` into
    isolated backup slots so PIE executes exclusively on cloned runtime state."""
    pie_authoring_world = None
    pie_authoring_physics = None
    pie_authoring_physics_sync = None
    try:
        var runtime_world = app.world.copy_for_reload()
        var auth_epoch = app.world.restore_epoch
        swap(app.world, runtime_world)
        pie_authoring_world = Optional[World](runtime_world^)
        app.world.restore_epoch = auth_epoch + 1
        registry.ensure_registered_in_world(app.world)
    except:
        pie_authoring_world = None

    if pie_authoring_world:
        var phys_opt = app.resources.get_ptr_mut[PhysicsWorld]()
        if phys_opt:
            try:
                var pb = BlobWriter()
                phys_opt.value()[unsafe_offset=0].serialize(pb)
                var runtime_phys = PhysicsWorld(gravity=-gravity_y)
                runtime_phys.meshes = phys_opt.value()[unsafe_offset=0].meshes.copy()
                runtime_phys.heightfields = phys_opt.value()[unsafe_offset=0].heightfields.copy()
                var pb_bytes = List[UInt8]()
                swap(pb_bytes, pb.data)
                if len(pb_bytes) > 0:
                    var pr = BlobReader(pb_bytes^)
                    runtime_phys.deserialize(pr)
                runtime_phys.gravity = -gravity_y
                swap(phys_opt.value()[unsafe_offset=0], runtime_phys)
                pie_authoring_physics = Optional[PhysicsWorld](runtime_phys^)
                var sync_opt = app.resources.get_ptr_mut[PhysicsSyncStateResource]()
                if sync_opt:
                    var runtime_sync = _clone_physics_sync(sync_opt.value()[unsafe_offset=0])
                    swap(sync_opt.value()[unsafe_offset=0], runtime_sync)
                    pie_authoring_physics_sync = Optional[PhysicsSyncStateResource](runtime_sync^)
            except:
                pie_authoring_physics = None
                pie_authoring_physics_sync = None


def pie_teardown_runtime_subsystems(
    mut app: EngineApp,
    mut hot_reload_host: HotReloadHost,
    mut input_map: InputMap,
    mut pie_camera_ejected: Bool,
):
    """Unloads PIE gameplay plugin, pops `StudioPlay` input context, stops audio & resets FixedTime."""
    if hot_reload_host.is_loaded():
        _ = hot_reload_host.unload(app.world, app.resources, is_reload=False)
    _ = input_map.pop_context("StudioPlay")
    pie_camera_ejected = False
    var aud_opt = app.resources.get_ptr_mut[AudioServer]()
    if aud_opt:
        aud_opt.value()[unsafe_offset=0].stop_all()
    var async_opt = app.resources.get_ptr_mut[AudioSyncStateResource]()
    if async_opt:
        async_opt.value()[unsafe_offset=0].active_emitters.clear()
        async_opt.value()[unsafe_offset=0].emitter_to_slot.clear()
    var fix_rst = app.resources.get_ptr_mut[FixedTime]()
    if fix_rst:
        fix_rst.value()[unsafe_offset=0].accumulator = 0.0
        fix_rst.value()[unsafe_offset=0].overstep_alpha = Float32(1.0)
        fix_rst.value()[unsafe_offset=0].clamped_last_frame = False
    var rps_stop = app.resources.get_ptr_mut[RenderPluginStateResource]()
    if rps_stop:
        rps_stop.value()[unsafe_offset=0].editor_camera_override = True


def pie_restore_epochs_after_stop(
    mut app: EngineApp,
    mut pie_entry_hot_reloads: Int,
    pie_entry_epochs: PieResolverEpochSnapshot,
    mut pie_entry_style_epochs: Dict[UInt64, Tuple[String, UInt64]],
) -> Bool:
    """Restores `.flmat` style sync and `SceneAssetResolver` epochs if assets hot-reloaded during PIE.
    Returns True if compat view should be refreshed."""
    var style_sync_opt = app.resources.get_ptr_mut[StudioFlmatStyleSyncResource]()
    if style_sync_opt:
        style_sync_opt.value()[unsafe_offset=0].synced_entity_epochs = _copy_u64_style_epoch_dict(
            pie_entry_style_epochs
        )
    var srv_stop = app.resources.get_ptr_mut[AssetServer]()
    var cur_hr = srv_stop.value()[unsafe_offset=0].hot_reloads_applied if srv_stop else 0
    var need_sync = False
    if srv_stop and cur_hr != pie_entry_hot_reloads:
        var res_stop = app.resources.get_ptr_mut[SceneAssetResolver]()
        if res_stop:
            res_stop.value()[unsafe_offset=0].restore_pie_epoch_snapshot(pie_entry_epochs)
            res_stop.value()[unsafe_offset=0].resolve_world(
                app.world,
                srv_stop.value()[unsafe_offset=0],
                app.resources,
            )
        _sync_studio_flmat_styles(app.world, app.resources)
        need_sync = True
    pie_entry_hot_reloads = 0
    pie_entry_style_epochs.clear()
    return need_sync
