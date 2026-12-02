"""Flint Creative 3D Stage Facade (`flint.sketch.stage`).

Hides `EngineApp`, `World`, `Resources`, `TransformPlugin`, `WindowPlugin`, `InputPlugin`,
`RenderPlugin`, and `GamePresentPlugin` behind a concise `Stage3D` + `StageMaterial` API with:
- Move-safe state stored in `StageStateResource` + `TweakPanel` inside `app.resources`
- Forgiving defaults (AgX Rec.709 filmic tone mapping, VSM + RT soft shadows, Bruneton sky + IBL)
- 6 atmospheric `stage.mood(...)` presets (`golden_hour`, `overcast_studio`, `neon_rain`,
  `moonlit_fog`, `stylized_meadow`, `void_gallery`)
- Built-in orbit/pan/dolly camera + `frame_all()` world AABB auto-framing
- F6 `TweakPanel` controls & input capture gating
- `--shots` / `--out` / `--headless-smoke` multi-subframe TSR PNG capture
"""
from std.atomic import Atomic
from std.collections import Dict, List
from std.ffi import external_call, _Global
from std.math import abs, isfinite, max, min, sqrt, tan
from std.sys import argv
from flint.app import (
    AppConfig,
    EngineApp,
    FrameTime,
    Resource,
    Resources,
    STAGE_UPDATE,
)
from flint.app.game_runtime import GamePresentPlugin, GamePresentStateResource
from flint.app.window_plugin import WindowPlugin, WindowStateResource
from flint.assets.image import write_png
from flint.assets.model import NativeMesh
from flint.camera.rig import CAM_MODE_ORBIT_FOLLOW, CameraRig
from flint.core.detmath import PI, det_atan2, det_cos, det_sin
from flint.core.jobs import JobPool
from flint.core.math import Mat4, Quat, Vec3
from flint.core.serial import BlobWriter, fnv64
from flint.devtools.tweaks import TWEAK_KEY_TOGGLE, TweakPanel
from flint.ecs.world import (
    Entity,
    NULL_ENTITY,
    ParallelCommands,
    World,
    comp_hash64,
)
from flint.input.plugin import InputPlugin, InputStateResource
from flint.physics.world import PhysicsWorld
from flint.platform.kms import on_virtual_console
from flint.platform.os import env_flag, env_value, get_time, make_dirs, parent_directory
from flint.render.aaa_gpu_particles import AaaParticleEmitter
from flint.render.aaa_ibl import SkyDomeParams, bake_bc6h_ibl_cubemap_and_sh9
from flint.render.aaa_post_tsr import AAA_DISPLAY_AGX_REC709
from flint.render.aaa_sky_atmosphere import BrunetonAtmosphereParams
from flint.render.plugin import (
    CameraComponent,
    EnvironmentComponent,
    MeshRendererComponent,
    PointLightComponent,
    RenderPlugin,
    RenderPluginStateResource,
    SpotLightComponent,
)
from flint.render.render_world import (
    RENDER_TIER_0_HEADLESS_SIMD,
    RENDER_TIER_2_AAA_VISBUFFER_RT,
    RenderCameraPacket,
    RenderWorld,
    ScalableRenderer,
)
from flint.render.stage_material import (
    STAGE_MAT_CEL,
    STAGE_MAT_GLASS,
    STAGE_MAT_PBR,
    STAGE_MAT_SURFACE_SHADER,
    StageMaterial,
    TextureUploadTarget,
    hex_to_linear,
    stage_material_signature,
)
from flint.render.surface_shader import SurfaceShader
from flint.scene.transform_hierarchy import (
    GlobalTransform,
    LocalTransform,
    Parent,
    TransformPlugin,
    set_parent,
)
from flint.sketch._scatter_sampler import ScatterPlacement, sample_surface_scatter

comptime _DEG_TO_RAD: Float32 = 0.017453292519943295
comptime _RAD_TO_DEG: Float32 = 57.29577951308232

comptime StageFrameFn = def(mut Stage3D, Float32) thin -> None


def _stage_uid_on_exit(ctrl: Int) abi("C"):
    if ctrl != 0:
        external_call["free", NoneType](ctrl)


def _init_stage_uid_ctrl() -> Int:
    var ctrl = external_call["aligned_alloc", Int](Int(64), Int(64))
    if ctrl == 0:
        return 0
    var p = Pointer[Int64, origin=MutAnyOrigin](unsafe_from_address=ctrl)
    for i in range(8):
        p[unsafe_offset=i] = 0
    _ = external_call["__cxa_atexit", Int32](_stage_uid_on_exit, ctrl, Int(0))
    return ctrl


comptime _STAGE_UID_GLOBAL = _Global["FLINT_STAGE_UID_CTRL", _init_stage_uid_ctrl]


def _next_stage_uid() -> UInt64:
    try:
        var ctrl = _STAGE_UID_GLOBAL.get_or_create_ptr()[unsafe_offset=0]
        if ctrl != 0:
            var prev = Pointer[Atomic[Int64], origin=MutAnyOrigin](unsafe_from_address=ctrl)[unsafe_offset=0].fetch_add(Int64(1))
            return UInt64(prev + Int64(1))
    except:
        pass
    return UInt64(1)


def _noop_stage_frame(mut _stage: Stage3D, _dt: Float32):
    pass


def _mesh_signature(mesh: NativeMesh) -> UInt64:
    var w = BlobWriter()
    w.integer(len(mesh.positions))
    w.integer(len(mesh.indices))
    w.integer(len(mesh.texcoords))
    w.integer(len(mesh.normals))
    w.integer(len(mesh.colors))
    w.integer(len(mesh.ao))
    w.boolean(mesh.double_sided)
    w.integer(mesh.alpha_mode)
    w.f32(mesh.alpha_cutoff)
    for i in range(len(mesh.positions)):
        w.f32(mesh.positions[i])
    for i in range(len(mesh.indices)):
        w.integer(mesh.indices[i])
    for i in range(len(mesh.texcoords)):
        w.f32(mesh.texcoords[i])
    for i in range(len(mesh.normals)):
        w.f32(mesh.normals[i])
    for i in range(len(mesh.colors)):
        w.u8(mesh.colors[i])
    for i in range(len(mesh.ao)):
        w.u8(mesh.ao[i])
    var h = fnv64(w.data)
    return h if h != 0 else UInt64(1)


@always_inline
def _finite_f32(v: Float32, fallback: Float32) -> Float32:
    return v if isfinite(v) else fallback


@always_inline
def _finite_v3(v: Vec3, fallback: Vec3) -> Vec3:
    return Vec3(
        v.x if isfinite(v.x) else fallback.x,
        v.y if isfinite(v.y) else fallback.y,
        v.z if isfinite(v.z) else fallback.z,
    )


@always_inline
def _is_finite_v3(v: Vec3) -> Bool:
    return isfinite(v.x) and isfinite(v.y) and isfinite(v.z)


@always_inline
def _finite_nonneg_v3(v: Vec3, fallback: Vec3) -> Vec3:
    return Vec3(
        max(Float32(0.0), v.x) if isfinite(v.x) else fallback.x,
        max(Float32(0.0), v.y) if isfinite(v.y) else fallback.y,
        max(Float32(0.0), v.z) if isfinite(v.z) else fallback.z,
    )


@always_inline
def _safe_dir_v3(v: Vec3, fallback: Vec3) -> Vec3:
    if not _is_finite_v3(v):
        return fallback
    var l2 = v.length_squared()
    if not isfinite(l2) or l2 <= Float32(1e-8):
        return fallback
    var d = v.normalized()
    return d if _is_finite_v3(d) else fallback


def _mesh_local_aabb(mesh: NativeMesh) -> Tuple[Vec3, Vec3]:
    var vc = len(mesh.positions) // 3
    if vc <= 0:
        return (Vec3(-0.5, -0.5, -0.5), Vec3(0.5, 0.5, 0.5))
    var ptr = mesh.positions.unsafe_ptr()
    var min_x = ptr[unsafe_offset=0]
    var max_x = min_x
    var min_y = ptr[unsafe_offset=1]
    var max_y = min_y
    var min_z = ptr[unsafe_offset=2]
    var max_z = min_z
    for i in range(1, vc):
        var px = ptr[unsafe_offset=i * 3 + 0]
        var py = ptr[unsafe_offset=i * 3 + 1]
        var pz = ptr[unsafe_offset=i * 3 + 2]
        if px < min_x:
            min_x = px
        elif px > max_x:
            max_x = px
        if py < min_y:
            min_y = py
        elif py > max_y:
            max_y = py
        if pz < min_z:
            min_z = pz
        elif pz > max_z:
            max_z = pz
    return (Vec3(min_x, min_y, min_z), Vec3(max_x, max_y, max_z))


@fieldwise_init
struct _StageMeshBound(Copyable, Movable):
    var entity: Entity
    var local_min: Vec3
    var local_max: Vec3


@fieldwise_init
struct _StageParticleEntry(Copyable, Movable):
    var preset: String
    var pos: Vec3
    var rate: Float32
    var scale: Float32
    var accum: Float32
    var first_emit: Bool


struct StageStateResource(Resource, Movable):
    """Heap-allocated resource in `EngineApp.resources` owning all move-safe `Stage3D` scene & camera state."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.sketch.StageStateResource")
    var stage_uid: UInt64
    var handles: List[Entity]
    var mesh_bounds: List[_StageMeshBound]
    var material_cache: Dict[UInt64, Int]
    var mesh_cache: Dict[UInt64, Int]
    var cam_rig: CameraRig
    var dummy_phys: PhysicsWorld
    var cam_target: Vec3
    var cam_near_z: Float32
    var cam_far_z: Float32
    var cam_exposure: Float32
    var camera_entity: Entity
    var camera_explicitly_set: Bool
    var env_entity: Entity
    var active_mood: String
    var sun_az_deg: Float32
    var sun_el_deg: Float32
    var particles: List[_StageParticleEntry]
    var time_sec: Float32
    var dt: Float32
    var frame_count: Int
    var shots_mode: Bool
    var headless_smoke: Bool
    var effective_headless: Bool
    var shot_out_path: String
    var shot_written: Bool

    def __init__(
        out self,
        shots_mode: Bool,
        headless_smoke: Bool,
        effective_headless: Bool,
        shot_out_path: String,
        stage_uid: UInt64 = 0,
    ):
        self.stage_uid = stage_uid if stage_uid != 0 else _next_stage_uid()
        self.handles = List[Entity]()
        self.mesh_bounds = List[_StageMeshBound]()
        self.material_cache = Dict[UInt64, Int]()
        self.mesh_cache = Dict[UInt64, Int]()
        self.cam_rig = CameraRig(CAM_MODE_ORBIT_FOLLOW)
        self.cam_rig.yaw_deg = Float32(34.0)
        self.cam_rig.pitch_deg = Float32(12.0)
        self.cam_rig.fov_deg = Float32(55.0)
        self.cam_rig.look_offset = Vec3(0.0, 0.0, 0.0)
        self.cam_rig.spring_arm.target_length = Float32(8.0)
        self.cam_rig.spring_arm.current_length.value = Float32(8.0)
        self.dummy_phys = PhysicsWorld()
        self.cam_target = Vec3(0.0, 0.5, 0.0)
        self.cam_near_z = Float32(0.1)
        self.cam_far_z = Float32(1000.0)
        self.cam_exposure = Float32(1.0)
        self.camera_entity = NULL_ENTITY
        self.camera_explicitly_set = False
        self.env_entity = NULL_ENTITY
        self.active_mood = String("golden_hour")
        self.sun_az_deg = Float32(27.35)
        self.sun_el_deg = Float32(12.6)
        self.particles = List[_StageParticleEntry]()
        self.time_sec = Float32(0.0)
        self.dt = Float32(1.0 / 60.0)
        self.frame_count = 0
        self.shots_mode = shots_mode
        self.headless_smoke = headless_smoke
        self.effective_headless = effective_headless
        self.shot_out_path = shot_out_path
        self.shot_written = False


def _compute_world_matrix(world: World, entity: Entity) -> Mat4:
    var chain = List[Entity]()
    var cur = entity
    var limit = max(1, world.entity_count() + 1)
    var steps = 0
    while not cur.is_null() and steps < limit:
        chain.append(cur)
        var p_opt = world.get_ptr[Parent](cur)
        if not p_opt:
            break
        cur = p_opt.value()[unsafe_offset=0].entity
        steps += 1
    var mat = Mat4()
    for i in range(len(chain) - 1, -1, -1):
        var lt_opt = world.get_ptr[LocalTransform](chain[i])
        if lt_opt:
            mat = mat.multiply(lt_opt.value()[unsafe_offset=0].to_mat4())
    return mat^


def _sync_camera_to_world_and_render(
    mut state: StageStateResource,
    mut world: World,
    mut rstate: RenderPluginStateResource,
):
    var eye = state.cam_rig.world_pos
    var fwd = state.cam_rig.forward()
    var up = state.cam_rig.up()
    var target = eye + fwd * max(Float32(0.35), state.cam_rig.spring_arm.current_length.value)

    if not state.camera_entity.is_null() and world.is_alive(state.camera_entity):
        var lt_opt = world.get_ptr_mut[LocalTransform](state.camera_entity)
        if lt_opt:
            lt_opt.value()[unsafe_offset=0].translation = eye
            lt_opt.value()[unsafe_offset=0].rotation = state.cam_rig.world_rot
        var gt_opt = world.get_ptr_mut[GlobalTransform](state.camera_entity)
        if gt_opt:
            gt_opt.value()[unsafe_offset=0] = GlobalTransform.from_local(
                LocalTransform(eye, state.cam_rig.world_rot, Vec3(1.0, 1.0, 1.0))
            )
        var cam_opt = world.get_ptr_mut[CameraComponent](state.camera_entity)
        if cam_opt:
            ref cc = cam_opt.value()[unsafe_offset=0]
            cc.fov_y_deg = state.cam_rig.fov_deg
            cc.near_z = state.cam_near_z
            cc.far_z = state.cam_far_z
            cc.exposure = state.cam_exposure
            cc.look_target_offset = Vec3(0.0, 0.0, 1.0)

    rstate.editor_camera_override = True
    rstate.has_editor_camera = True
    rstate.editor_camera = RenderCameraPacket(
        eye,
        target,
        up,
        state.cam_rig.fov_deg,
        state.cam_near_z,
        state.cam_far_z,
        state.cam_exposure,
    )


def _frame_all_state(
    mut state: StageStateResource,
    mut world: World,
    mut rstate: RenderPluginStateResource,
    view_w: Int,
    view_h: Int,
    padding: Float32 = 1.15,
):
    state.camera_explicitly_set = True
    var has_any = False
    var lo = Vec3()
    var hi = Vec3()
    for i in range(len(state.mesh_bounds)):
        ref mb = state.mesh_bounds[i]
        if not world.is_alive(mb.entity):
            continue
        var m = _compute_world_matrix(world, mb.entity)
        var bmin = mb.local_min
        var bmax = mb.local_max
        for cx in range(2):
            var x = bmin.x if cx == 0 else bmax.x
            for cy in range(2):
                var y = bmin.y if cy == 0 else bmax.y
                for cz in range(2):
                    var z = bmin.z if cz == 0 else bmax.z
                    var wp = m.transform_point(Vec3(x, y, z))
                    if not (isfinite(wp.x) and isfinite(wp.y) and isfinite(wp.z)):
                        continue
                    if not has_any:
                        lo = wp
                        hi = wp
                        has_any = True
                    else:
                        lo = Vec3(min(lo.x, wp.x), min(lo.y, wp.y), min(lo.z, wp.z))
                        hi = Vec3(max(hi.x, wp.x), max(hi.y, wp.y), max(hi.z, wp.z))

    var center = Vec3(0.0, 0.5, 0.0)
    var arm = Float32(8.0)
    if has_any:
        center = (lo + hi) * Float32(0.5)
        var half_ext = (hi - lo) * Float32(0.5)
        state.cam_rig.update(state.dummy_phys, center, Float32(0.0))
        var cam_fwd = state.cam_rig.forward()
        var cam_up = state.cam_rig.up()
        var cam_right = cam_fwd.cross(cam_up).normalized()
        var ext_x = (
            abs(cam_right.x) * half_ext.x
            + abs(cam_right.y) * half_ext.y
            + abs(cam_right.z) * half_ext.z
        )
        var ext_y = (
            abs(cam_up.x) * half_ext.x
            + abs(cam_up.y) * half_ext.y
            + abs(cam_up.z) * half_ext.z
        )
        var ext_z = (
            abs(cam_fwd.x) * half_ext.x
            + abs(cam_fwd.y) * half_ext.y
            + abs(cam_fwd.z) * half_ext.z
        )
        var safe_pad = max(Float32(0.5), padding) if isfinite(padding) else Float32(1.15)
        var aspect = Float32(max(1, view_w)) / Float32(max(1, view_h))
        var tan_y = max(Float32(0.05), tan(state.cam_rig.fov_deg * Float32(0.5) * _DEG_TO_RAD))
        var tan_x = max(Float32(0.05), tan_y * aspect)
        var fit_dist = max(ext_y / tan_y, ext_x / tan_x)
        arm = max(Float32(0.8), min(Float32(800.0), fit_dist * safe_pad + ext_z))

    state.cam_target = center
    state.cam_rig.pivot_spring.value = center
    state.cam_rig.pivot_spring.velocity = Vec3()
    state.cam_rig.pivot_initialized = True
    state.cam_rig.spring_arm.target_length = arm
    state.cam_rig.spring_arm.current_length.value = arm
    state.cam_rig.spring_arm.current_length.velocity = Float32(0.0)
    state.cam_rig.update(state.dummy_phys, center, Float32(0.0))
    _sync_camera_to_world_and_render(state, world, rstate)


def _build_particle_emitter(
    preset: String,
    pos: Vec3,
    spawn_count: Int,
    scale: Float32,
    use_vulkan: Bool,
) -> AaaParticleEmitter:
    var p = preset.lower()
    var sc = max(Float32(0.05), scale) if isfinite(scale) else Float32(1.0)
    if p == "sparks" or p == "spark" or p == "spark_burst" or p == "embers":
        if use_vulkan:
            return AaaParticleEmitter.sparks(
                pos,
                Vec3(0.0, Float32(2.4) * sc, 0.0),
                spawn_count=spawn_count,
                spread=Float32(4.2) * sc,
                lifetime=Float32(0.85),
                ground_y=pos.y - Float32(2.0),
            )
        return AaaParticleEmitter.generic(
            pos,
            Vec3(0.0, Float32(2.2) * sc, 0.0),
            spawn_count,
            color=Vec3(1.0, 0.62, 0.18),
            end_color=Vec3(0.85, 0.20, 0.04),
            size=Float32(0.06) * sc,
            end_size=Float32(0.02) * sc,
            lifetime=Float32(0.85),
            spawn_radius=Float32(0.08) * sc,
            velocity_spread=Float32(3.0) * sc,
            gravity_scale=Float32(0.85),
            additive=True,
        )
    if p == "smoke" or p == "drift_smoke" or p == "steam":
        if use_vulkan:
            return AaaParticleEmitter.drift_smoke(
                pos,
                Vec3(0.0, Float32(0.85) * sc, 0.0),
                spawn_count=spawn_count,
                size=Float32(0.65) * sc,
                lifetime=Float32(1.05),
            )
        return AaaParticleEmitter.generic(
            pos,
            Vec3(0.0, Float32(0.85) * sc, 0.0),
            spawn_count,
            color=Vec3(0.74, 0.76, 0.80),
            end_color=Vec3(0.42, 0.44, 0.48),
            size=Float32(0.32) * sc,
            end_size=Float32(0.62) * sc,
            alpha=Float32(0.72),
            end_alpha=Float32(0.0),
            lifetime=Float32(1.05),
            spawn_radius=Float32(0.18) * sc,
            velocity_spread=Float32(1.2) * sc,
            gravity_scale=Float32(-0.15),
            additive=False,
            lit=True,
        )
    if p == "spray" or p == "water_spray" or p == "splash":
        if use_vulkan:
            return AaaParticleEmitter.water_spray(
                pos,
                Vec3(0.0, Float32(1.4) * sc, 0.0),
                spawn_count=spawn_count,
                size=Float32(0.42) * sc,
                lifetime=Float32(0.60),
            )
        return AaaParticleEmitter.generic(
            pos,
            Vec3(0.0, Float32(1.4) * sc, 0.0),
            spawn_count,
            color=Vec3(0.78, 0.86, 0.95),
            size=Float32(0.22) * sc,
            alpha=Float32(0.78),
            end_alpha=Float32(0.0),
            lifetime=Float32(0.60),
            spawn_radius=Float32(0.14) * sc,
            velocity_spread=Float32(1.8) * sc,
            gravity_scale=Float32(0.45),
            additive=False,
            lit=True,
        )
    if p == "plasma" or p == "exhaust_plasma" or p == "magic":
        if use_vulkan:
            return AaaParticleEmitter.exhaust_plasma(
                pos,
                Vec3(0.0, Float32(1.8) * sc, 0.0),
                spawn_count=spawn_count,
                size=Float32(0.14) * sc,
                lifetime=Float32(0.22),
            )
        return AaaParticleEmitter.generic(
            pos,
            Vec3(0.0, Float32(1.6) * sc, 0.0),
            spawn_count,
            color=Vec3(0.42, 0.78, 1.0),
            size=Float32(0.11) * sc,
            lifetime=Float32(0.32),
            spawn_radius=Float32(0.04) * sc,
            velocity_spread=Float32(0.8) * sc,
            gravity_scale=Float32(0.0),
            additive=True,
        )
    if p == "fire" or p == "flame":
        return AaaParticleEmitter.generic(
            pos,
            Vec3(0.0, Float32(1.9) * sc, 0.0),
            spawn_count,
            color=Vec3(4.2, 1.5, 0.25),
            end_color=Vec3(1.1, 0.15, 0.02),
            size=Float32(0.18) * sc,
            end_size=Float32(0.03) * sc,
            lifetime=Float32(0.65),
            spawn_radius=Float32(0.14) * sc,
            velocity_spread=Float32(0.85) * sc,
            gravity_scale=Float32(-0.35),
            additive=True,
        )
    return AaaParticleEmitter.generic(
        pos,
        Vec3(0.0, Float32(0.25) * sc, 0.0),
        spawn_count,
        color=Vec3(1.6, 1.45, 0.65),
        size=Float32(0.07) * sc,
        lifetime=Float32(1.5),
        spawn_radius=Float32(1.4) * sc,
        velocity_spread=Float32(0.6) * sc,
        gravity_scale=Float32(-0.02),
        additive=True,
    )


def _sys_stage_update(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var st_opt = resources.get_ptr_mut[StageStateResource]()
    var rend_opt = resources.get_ptr_mut[ScalableRenderer]()
    var rstate_opt = resources.get_ptr_mut[RenderPluginStateResource]()
    if not st_opt or not rend_opt or not rstate_opt:
        return
    ref state = st_opt.value()[unsafe_offset=0]
    ref renderer = rend_opt.value()[unsafe_offset=0]
    ref rstate = rstate_opt.value()[unsafe_offset=0]

    var frame_dt = Float32(1.0 / 60.0)
    var ft_opt = resources.get_ptr[FrameTime]()
    if ft_opt:
        frame_dt = ft_opt.value()[unsafe_offset=0].delta_seconds

    var panel_used = False
    var tw_opt = resources.get_ptr_mut[TweakPanel]()
    var inp_opt = resources.get_ptr_mut[InputStateResource]()
    var win_opt = resources.get_ptr_mut[WindowStateResource]()

    if tw_opt:
        ref tweaks = tw_opt.value()[unsafe_offset=0]
        tweaks.canvas_w = renderer.width
        tweaks.canvas_h = renderer.height
        if inp_opt:
            ref input = inp_opt.value()[unsafe_offset=0].input
            var ptr_scale = Float32(1.0)
            if win_opt and win_opt.value()[unsafe_offset=0].width > 0:
                ptr_scale = Float32(renderer.width) / Float32(win_opt.value()[unsafe_offset=0].width)
            panel_used = tweaks.handle_input(input, ptr_scale, TWEAK_KEY_TOGGLE)

    if inp_opt:
        ref input = inp_opt.value()[unsafe_offset=0].input
        if input.key_pressed(256) and win_opt:  # Escape closes interactive window
            win_opt.value()[unsafe_offset=0].request_close()

        if not panel_used:
            if input.key_pressed(70):  # F -> frame_all()
                _frame_all_state(state, world, rstate, renderer.width, renderer.height)

            var shift_down = input.key_down(340) or input.key_down(344)
            var ctrl_down = input.key_down(341) or input.key_down(345)
            var alt_down = input.key_down(342) or input.key_down(346)

            var dyaw = Float32(0.0)
            var dpitch = Float32(0.0)
            var nav_dt = frame_dt if frame_dt > Float32(0.0) else Float32(1.0 / 60.0)

            # Arrow keys orbit
            if input.key_down(262):
                dyaw += Float32(80.0) * nav_dt
            if input.key_down(263):
                dyaw -= Float32(80.0) * nav_dt
            if input.key_down(265):
                dpitch += Float32(65.0) * nav_dt
            if input.key_down(264):
                dpitch -= Float32(65.0) * nav_dt

            var dx = input.mouse_delta_x()
            var dy = input.mouse_delta_y()
            var arm = max(Float32(0.35), state.cam_rig.spring_arm.target_length)

            # Pan: MMB or Shift+LMB
            var panning = input.mouse_down(2) or (shift_down and input.mouse_down(0))
            if panning:
                var cam_fwd = state.cam_rig.forward()
                var cam_up = state.cam_rig.up()
                var cam_right = cam_fwd.cross(cam_up).normalized()
                var k_pan = arm * Float32(2.0) * tan(state.cam_rig.fov_deg * Float32(0.5) * _DEG_TO_RAD) / Float32(max(1, renderer.height))
                var pan = (cam_right * (-dx) + cam_up * dy) * k_pan
                if isfinite(pan.x) and isfinite(pan.y) and isfinite(pan.z):
                    state.cam_target = state.cam_target + pan
                    state.cam_rig.pivot_spring.value = state.cam_target
                    state.cam_rig.pivot_spring.velocity = Vec3()
            elif input.mouse_down(0):
                # Orbit: LMB or Alt+LMB
                dyaw += dx * Float32(0.28)
                dpitch += dy * Float32(0.28)

            # Dolly: Mouse wheel or Alt+RMB
            var wheel = input.mouse_wheel()
            var dolly = Float32(1.0)
            if wheel != Float32(0.0) and isfinite(wheel):
                var cw = max(Float32(-10.0), min(Float32(10.0), wheel))
                dolly = Float32(0.88) ** cw
            if alt_down and input.mouse_down(1):
                dolly *= max(Float32(0.5), min(Float32(2.0), Float32(1.0) + dy * Float32(0.01)))
            if dolly != Float32(1.0):
                var new_arm = max(Float32(0.35), min(Float32(800.0), arm * dolly))
                state.cam_rig.spring_arm.target_length = new_arm
                state.cam_rig.spring_arm.current_length.value = new_arm

            # WASD / QE target pan
            if not ctrl_down:
                var move_f = Float32(0.0)
                var move_r = Float32(0.0)
                var move_u = Float32(0.0)
                if input.key_down(87):
                    move_f += Float32(1.0)
                if input.key_down(83):
                    move_f -= Float32(1.0)
                if input.key_down(68):
                    move_r += Float32(1.0)
                if input.key_down(65):
                    move_r -= Float32(1.0)
                if input.key_down(69):
                    move_u += Float32(1.0)
                if input.key_down(81):
                    move_u -= Float32(1.0)
                if move_f != Float32(0.0) or move_r != Float32(0.0) or move_u != Float32(0.0):
                    var f_xz = state.cam_rig.forward()
                    f_xz = Vec3(f_xz.x, Float32(0.0), f_xz.z)
                    if f_xz.length_squared() > Float32(1e-6):
                        f_xz = f_xz.normalized()
                    else:
                        f_xz = Vec3(0.0, 0.0, -1.0)
                    var r_xz = f_xz.cross(Vec3(0.0, 1.0, 0.0)).normalized()
                    var speed = max(Float32(2.0), arm * Float32(0.85))
                    var delta_p = (f_xz * move_f + r_xz * move_r + Vec3(0.0, 1.0, 0.0) * move_u) * (speed * nav_dt)
                    state.cam_target = state.cam_target + delta_p
                    state.cam_rig.pivot_spring.value = state.cam_target
                    state.cam_rig.pivot_spring.velocity = Vec3()

            if dyaw != Float32(0.0) or dpitch != Float32(0.0):
                state.cam_rig.rotate_orbit(dyaw, dpitch)

    state.cam_rig.update(state.dummy_phys, state.cam_target, frame_dt)
    _sync_camera_to_world_and_render(state, world, rstate)

    var use_vk = renderer.uses_vulkan()
    for pi in range(len(state.particles)):
        ref entry = state.particles[pi]
        var spawn_n = 0
        if entry.first_emit:
            entry.first_emit = False
            if entry.rate > Float32(0.0):
                spawn_n = max(1, Int(entry.rate + Float32(0.5)))
        elif frame_dt > Float32(0.0) and entry.rate > Float32(0.0):
            entry.accum += entry.rate * frame_dt
            spawn_n = Int(entry.accum)
            if spawn_n > 0:
                entry.accum -= Float32(spawn_n)
        if spawn_n > 0:
            rstate.extra_particle_emitters.append(
                _build_particle_emitter(entry.preset, entry.pos, spawn_n, entry.scale, use_vk)
            )

    if tw_opt:
        tw_opt.value()[unsafe_offset=0].render(rstate.ui_draw_list, renderer.width, renderer.height)


def _detect_cli_and_headless(
    headless_arg: Bool,
) -> Tuple[Bool, Bool, Bool, String]:
    var shots_mode = False
    var headless_smoke = False
    var out_path = String("")
    var args = argv()
    var i = 1
    while i < len(args):
        var a = String(args[i])
        if a == "--shots":
            shots_mode = True
        elif a == "--headless-smoke":
            headless_smoke = True
        elif a == "--out" and i + 1 < len(args):
            out_path = String(args[i + 1])
            i += 1
        elif a.startswith("--out="):
            out_path = String(a[byte=6:])
        i += 1
    if out_path.byte_length() == 0:
        out_path = (
            "/tmp/flint_sketch_smoke.png"
            if (headless_smoke and not shots_mode)
            else "build/shots/flint_sketch.png"
        )
    var no_display = (
        env_flag("FLINT_HEADLESS")
        or (
            env_value("FLINT_BACKEND").byte_length() == 0
            and env_value("WAYLAND_DISPLAY").byte_length() == 0
            and env_value("DISPLAY").byte_length() == 0
            and not on_virtual_console()
        )
    )
    var effective_headless = headless_arg or shots_mode or headless_smoke or no_display
    return (shots_mode, headless_smoke, effective_headless, out_path^)


struct Stage3D(Movable, TextureUploadTarget):
    """High-level creative 3D stage hiding ECS, Vulkan, plugins, camera rig, and screenshot loops."""
    var app: EngineApp
    var time_sec: Float32
    var dt: Float32
    var _frame_cb: StageFrameFn
    var _has_frame_cb: Bool
    var _last_time_s: Float64
    var _stage_uid: UInt64

    def __init__(
        out self,
        title: String = "Flint Sketch",
        width: Int = 1280,
        height: Int = 720,
        mood: String = "golden_hour",
        headless: Bool = False,
        tier: UInt32 = RENDER_TIER_2_AAA_VISBUFFER_RT,
    ):
        var cli = _detect_cli_and_headless(headless)
        var shots_mode = cli[0]
        var headless_smoke = cli[1]
        var effective_headless = cli[2]
        var out_path = cli[3]

        self.app = EngineApp(
            AppConfig(
                title=title,
                headless=effective_headless,
                fixed_hz=Float32(60.0),
            )
        )
        self.time_sec = Float32(0.0)
        self.dt = Float32(1.0 / 60.0)
        self._frame_cb = _noop_stage_frame
        self._has_frame_cb = False
        self._last_time_s = get_time()
        self._stage_uid = _next_stage_uid()

        self.app.add_plugin(TransformPlugin(snapshot_prev_in_fixed=False))
        self.app.add_plugin(
            WindowPlugin(headless=effective_headless, width=width, height=height, title=title)
        )
        self.app.add_plugin(InputPlugin(enable_evdev=not effective_headless))
        self.app.add_plugin(RenderPlugin(tier=tier, width=width, height=height))
        self.app.add_plugin(GamePresentPlugin(vsync=True))

        var gp_opt = self.app.resources.get_ptr_mut[GamePresentStateResource]()
        if gp_opt:
            gp_opt.value()[unsafe_offset=0].primitives_registered = True

        var tw = TweakPanel(visible=False)
        tw.canvas_w = max(64, width)
        tw.canvas_h = max(64, height)
        self.app.insert_resource[TweakPanel](tw^)

        var st = StageStateResource(
            shots_mode,
            headless_smoke,
            effective_headless,
            out_path,
            stage_uid=self._stage_uid,
        )

        var env_e = self.app.world.spawn()
        _ = self.app.world.insert[EnvironmentComponent](env_e, EnvironmentComponent())
        st.env_entity = env_e

        var cam_e = self.app.world.spawn()
        _ = self.app.world.insert[LocalTransform](cam_e, LocalTransform())
        _ = self.app.world.insert[GlobalTransform](cam_e, GlobalTransform())
        _ = self.app.world.insert[CameraComponent](
            cam_e, CameraComponent(fov_y_deg=55.0, near_z=0.1, far_z=1000.0, exposure=1.0, active=True, look_target_offset=Vec3(0.0, 0.0, 1.0))
        )
        st.camera_entity = cam_e
        st.cam_rig.update(st.dummy_phys, st.cam_target, Float32(0.0))

        self.app.insert_resource[StageStateResource](st^)
        _ = self.app.add_system(STAGE_UPDATE, "flint.sketch.stage_update", _sys_stage_update, exclusive=True)

        # Forgiving defaults on Vulkan renderer
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if rend_opt and rend_opt.value()[unsafe_offset=0].uses_vulkan():
            ref gpu = rend_opt.value()[unsafe_offset=0].gpu_slot[0]
            gpu.display_mode = AAA_DISPLAY_AGX_REC709
            gpu.enable_vsm = True
            gpu.enable_vsm_clipmap_cascades = True
            gpu.enable_rt_shadows = gpu.vk.has_ray_query
            gpu.enable_rt_reflections = gpu.vk.has_ray_query
            gpu.enable_rt_gi = gpu.vk.has_ray_query
            gpu.sun_shadow_softness = Float32(0.012)

        self.mood(mood)
        self._sync_camera_now()

    def _state(mut self) -> ref [self] StageStateResource:
        return Pointer[StageStateResource, origin_of(self)](
            unsafe_from_address=Int(self.app.resources.get_ptr_mut[StageStateResource]().value())
        )[]

    def _sync_camera_now(mut self):
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        var rs_opt = self.app.resources.get_ptr_mut[RenderPluginStateResource]()
        if st_opt and rs_opt:
            _sync_camera_to_world_and_render(
                st_opt.value()[unsafe_offset=0],
                self.app.world,
                rs_opt.value()[unsafe_offset=0],
            )

    def uses_vulkan(self) -> Bool:
        var r_opt = self.app.resources.get_ptr[ScalableRenderer]()
        if r_opt:
            return r_opt.value()[unsafe_offset=0].uses_vulkan()
        return False

    def renderer_tier(self) -> UInt32:
        var r_opt = self.app.resources.get_ptr[ScalableRenderer]()
        if r_opt:
            return r_opt.value()[unsafe_offset=0].tier
        return RENDER_TIER_0_HEADLESS_SIMD

    def width(self) -> Int:
        var r_opt = self.app.resources.get_ptr[ScalableRenderer]()
        return r_opt.value()[unsafe_offset=0].width if r_opt else 0

    def height(self) -> Int:
        var r_opt = self.app.resources.get_ptr[ScalableRenderer]()
        return r_opt.value()[unsafe_offset=0].height if r_opt else 0

    def active_mood(self) -> String:
        var s_opt = self.app.resources.get_ptr[StageStateResource]()
        return s_opt.value()[unsafe_offset=0].active_mood if s_opt else String("golden_hour")

    def sun_azimuth(self) -> Float32:
        var s_opt = self.app.resources.get_ptr[StageStateResource]()
        return s_opt.value()[unsafe_offset=0].sun_az_deg if s_opt else Float32(38.0)

    def sun_elevation(self) -> Float32:
        var s_opt = self.app.resources.get_ptr[StageStateResource]()
        return s_opt.value()[unsafe_offset=0].sun_el_deg if s_opt else Float32(22.0)

    def camera_eye(self) -> Vec3:
        var s_opt = self.app.resources.get_ptr[StageStateResource]()
        return s_opt.value()[unsafe_offset=0].cam_rig.world_pos if s_opt else Vec3()

    def camera_target(self) -> Vec3:
        var s_opt = self.app.resources.get_ptr[StageStateResource]()
        return s_opt.value()[unsafe_offset=0].cam_target if s_opt else Vec3()

    def entity_of(self, handle: Int) -> Entity:
        var s_opt = self.app.resources.get_ptr[StageStateResource]()
        if not s_opt:
            return NULL_ENTITY
        ref handles = s_opt.value()[unsafe_offset=0].handles
        if handle < 0 or handle >= len(handles):
            return NULL_ENTITY
        return handles[handle]

    def upload_procedural_texture(
        mut self,
        pixels_argb: List[UInt32],
        w: Int,
        h: Int,
        kind: Int,
        srgb: Bool = True,
        generate_mips: Bool = True,
    ) -> Int:
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not rend_opt:
            return -1
        return rend_opt.value()[unsafe_offset=0].upload_procedural_texture(
            pixels_argb, w, h, kind, srgb=srgb, generate_mips=generate_mips
        )

    def register_material(mut self, mut mat: StageMaterial) -> Int:
        """Registers `mat` onto `ScalableRenderer` (caching `mat.mat_id` and `mat.mat_stage_uid` in-place)."""
        if mat.mat_id >= 0 and mat.mat_stage_uid == self._stage_uid and self._stage_uid != 0:
            if mat.kind == STAGE_MAT_SURFACE_SHADER and mat.shader_id < 0:
                var rend_opt = self.app.resources.get_ptr[ScalableRenderer]()
                if rend_opt:
                    mat.shader_id = rend_opt.value()[unsafe_offset=0].surface_shader_id_for_material(mat.mat_id)
            return mat.mat_id
        var res = self._resolve_material_ex(mat)
        var id = res[0]
        var upload_degraded = res[1]
        mat.mat_id = id
        mat.mat_stage_uid = self._stage_uid if (id >= 0 and not upload_degraded) else UInt64(0)
        if id >= 0 and mat.kind == STAGE_MAT_SURFACE_SHADER:
            var rend_opt = self.app.resources.get_ptr[ScalableRenderer]()
            if rend_opt:
                mat.shader_id = rend_opt.value()[unsafe_offset=0].surface_shader_id_for_material(id)
        return id

    def hotswap_surface_shader(mut self, name: String, shader: SurfaceShader) -> Bool:
        """Compiles `shader` and hot-swaps every registered shader slot matching `name`."""
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not rend_opt:
            return False
        return rend_opt.value()[unsafe_offset=0].hotswap_surface_shader(name, shader)

    def hotswap_surface_shader(mut self, shader_id: Int, shader: SurfaceShader) -> Bool:
        """Compiles `shader` and hot-swaps registered shader slot `shader_id`."""
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not rend_opt:
            return False
        return rend_opt.value()[unsafe_offset=0].hotswap_surface_shader(shader_id, shader)

    def hotswap_surface_shader_spirv(
        mut self,
        name: String,
        shader_id: Int,
        spv_words: List[UInt32],
        spv_rt_words: List[UInt32] = List[UInt32](),
    ) -> Bool:
        """Hot-swaps a registered surface shader slot by `name` or `shader_id` from precompiled SPIR-V."""
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not rend_opt:
            return False
        ref ren = rend_opt.value()[unsafe_offset=0]
        if shader_id >= 0:
            return ren.hotswap_surface_shader_spirv(shader_id, spv_words, spv_rt_words)
        if name.byte_length() > 0:
            var ok = False
            if ren.uses_vulkan() and len(ren.gpu_slot) > 0:
                ref gpu = ren.gpu_slot[0]
                for sid in range(len(gpu.surface_shaders)):
                    if gpu.surface_shaders[sid].name == name:
                        if ren.hotswap_surface_shader_spirv(sid, spv_words, spv_rt_words):
                            ok = True
            else:
                for sid in range(len(ren.cpu_surface_shaders)):
                    if ren.cpu_surface_shaders[sid][0] == name:
                        if ren.hotswap_surface_shader_spirv(sid, spv_words, spv_rt_words):
                            ok = True
            return ok
        return False

    def _resolve_material(mut self, mat: StageMaterial) -> Int:
        return self._resolve_material_ex(mat)[0]

    def _resolve_material_ex(mut self, mat: StageMaterial) -> Tuple[Int, Bool]:
        if mat.mat_id >= 0 and mat.mat_stage_uid == self._stage_uid and self._stage_uid != 0:
            return (mat.mat_id, False)
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not st_opt or not rend_opt:
            return (-1, False)
        ref st = st_opt.value()[unsafe_offset=0]
        ref ren = rend_opt.value()[unsafe_offset=0]
        var sig = stage_material_signature(mat)
        var cached = st.material_cache.get(sig)
        if cached:
            return (cached.value(), False)
        var eff_asset = mat.asset.copy()
        var upload_failed = False
        if (
            mat.pending_albedo_w > 0
            and mat.pending_albedo_h > 0
            and len(mat.pending_albedo_px) >= mat.pending_albedo_w * mat.pending_albedo_h
        ):
            var s_alb = ren.upload_procedural_texture(
                mat.pending_albedo_px, mat.pending_albedo_w, mat.pending_albedo_h, 0, srgb=True, generate_mips=True
            )
            if s_alb >= 0:
                eff_asset.set_albedo_slot(s_alb)
            else:
                upload_failed = True
        if (
            mat.pending_normal_w > 0
            and mat.pending_normal_h > 0
            and len(mat.pending_normal_px) >= mat.pending_normal_w * mat.pending_normal_h
        ):
            var s_nrm = ren.upload_procedural_texture(
                mat.pending_normal_px, mat.pending_normal_w, mat.pending_normal_h, 1, srgb=False, generate_mips=True
            )
            if s_nrm >= 0:
                eff_asset.set_normal_slot(s_nrm)
            else:
                upload_failed = True
        if (
            mat.pending_orm_w > 0
            and mat.pending_orm_h > 0
            and len(mat.pending_orm_px) >= mat.pending_orm_w * mat.pending_orm_h
        ):
            var s_orm = ren.upload_procedural_texture(
                mat.pending_orm_px, mat.pending_orm_w, mat.pending_orm_h, 2, srgb=False, generate_mips=True
            )
            if s_orm >= 0:
                eff_asset.set_orm_slot(s_orm)
            else:
                upload_failed = True
        var upload_degraded = ren.uses_vulkan() and upload_failed
        var mat_id: Int
        if mat.kind == STAGE_MAT_GLASS:
            mat_id = ren.register_glass_material(eff_asset, mat.glass_params)
        elif mat.kind == STAGE_MAT_CEL:
            mat_id = ren.register_cel_material(eff_asset, mat.cel_params)
        elif mat.kind == STAGE_MAT_SURFACE_SHADER:
            mat_id = ren.register_surface_shader_material_spirv(
                mat.shader_name,
                mat.pending_shader_spv,
                mat.pending_shader_spv_rt,
                eff_asset,
            )[0]
        else:
            mat_id = ren.register_material(eff_asset)
        if mat_id >= 0 and not upload_degraded:
            st.material_cache[sig] = mat_id
        return (mat_id, upload_degraded)

    def _resolve_mesh(mut self, mesh: NativeMesh, mat_id: Int) -> Int:
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not st_opt or not rend_opt:
            return -1
        ref st = st_opt.value()[unsafe_offset=0]
        ref ren = rend_opt.value()[unsafe_offset=0]
        var sig = _mesh_signature(mesh)
        if len(mesh.positions) >= 3:
            var cached = st.mesh_cache.get(sig)
            if cached:
                return cached.value()
        var mesh_id = ren.register_mesh(mesh, max(0, mat_id), build_lods=False)
        if mesh_id >= 0 and len(mesh.positions) >= 3:
            st.mesh_cache[sig] = mesh_id
        return mesh_id

    def group(
        mut self,
        name: String = "group",
        pos: Vec3 = Vec3(0.0, 0.0, 0.0),
        rot_deg: Vec3 = Vec3(0.0, 0.0, 0.0),
        scale: Vec3 = Vec3(1.0, 1.0, 1.0),
        parent: Int = -1,
    ) -> Int:
        """Spawns a hierarchy transform group entity and returns its `Stage3D` handle."""
        _ = name
        var q = Quat.from_euler(
            rot_deg.x * _DEG_TO_RAD,
            rot_deg.y * _DEG_TO_RAD,
            rot_deg.z * _DEG_TO_RAD,
        )
        var lt = LocalTransform(pos, q, scale)
        var e = self.app.world.spawn()
        _ = self.app.world.insert[LocalTransform](e, lt)
        _ = self.app.world.insert[GlobalTransform](e, GlobalTransform.from_local(lt))

        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if not st_opt:
            return -1
        ref st = st_opt.value()[unsafe_offset=0]
        if parent >= 0 and parent < len(st.handles):
            var p_ent = st.handles[parent]
            if self.app.world.is_alive(p_ent):
                _ = set_parent(self.app.world, e, p_ent)
        st.handles.append(e)
        return len(st.handles) - 1

    def add(
        mut self,
        mesh: NativeMesh,
        mat: StageMaterial,
        pos: Vec3 = Vec3(0.0, 0.0, 0.0),
        rot_deg: Vec3 = Vec3(0.0, 0.0, 0.0),
        scale: Vec3 = Vec3(1.0, 1.0, 1.0),
        parent: Int = -1,
        cast_shadows: Bool = True,
    ) -> Int:
        """Registers `mesh` + `mat`, spawns an entity under optional `parent`, and returns its handle."""
        var mat_id = self._resolve_material(mat)
        var mesh_id = self._resolve_mesh(mesh, mat_id)
        var q = Quat.from_euler(
            rot_deg.x * _DEG_TO_RAD,
            rot_deg.y * _DEG_TO_RAD,
            rot_deg.z * _DEG_TO_RAD,
        )
        var lt = LocalTransform(pos, q, scale)
        var e = self.app.world.spawn()
        _ = self.app.world.insert[LocalTransform](e, lt)
        _ = self.app.world.insert[GlobalTransform](e, GlobalTransform.from_local(lt))
        _ = self.app.world.insert[MeshRendererComponent](
            e, MeshRendererComponent(mesh_id=mesh_id, material_id=mat_id, cast_shadows=cast_shadows, visible=True)
        )

        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if not st_opt:
            return -1
        ref st = st_opt.value()[unsafe_offset=0]
        if parent >= 0 and parent < len(st.handles):
            var p_ent = st.handles[parent]
            if self.app.world.is_alive(p_ent):
                _ = set_parent(self.app.world, e, p_ent)
        var bounds = _mesh_local_aabb(mesh)
        st.mesh_bounds.append(_StageMeshBound(e, bounds[0], bounds[1]))
        st.handles.append(e)
        return len(st.handles) - 1

    def scatter(
        mut self,
        mesh_proto: NativeMesh,
        mat: StageMaterial,
        surface_mesh: NativeMesh,
        count: Int = 64,
        min_dist: Float32 = 1.0,
        seed: Int = 1,
        yaw_jitter: Float32 = 180.0,
        scale_min: Float32 = 0.85,
        scale_max: Float32 = 1.15,
        tilt_max_deg: Float32 = 0.0,
        noise_mask_threshold: Float32 = 0.0,
        align_normal: Bool = True,
        parent: Int = -1,
        cast_shadows: Bool = True,
    ) -> List[Int]:
        """Deterministically scatters `mesh_proto` instances onto `surface_mesh` and returns their handles."""
        var out_handles = List[Int]()
        if (
            count <= 0
            or mesh_proto.vertex_count() < 3
            or mesh_proto.triangle_count() <= 0
            or surface_mesh.vertex_count() < 3
            or surface_mesh.triangle_count() <= 0
        ):
            return out_handles^

        var placements = sample_surface_scatter(
            surface_mesh,
            count=count,
            min_dist=min_dist,
            seed=seed,
            yaw_jitter=yaw_jitter,
            scale_min=scale_min,
            scale_max=scale_max,
            tilt_max_deg=tilt_max_deg,
            noise_mask_threshold=noise_mask_threshold,
            align_normal=align_normal,
        )
        if len(placements) == 0:
            return out_handles^

        var mat_id = self._resolve_material(mat)
        var mesh_id = self._resolve_mesh(mesh_proto, mat_id)
        var bounds = _mesh_local_aabb(mesh_proto)

        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if not st_opt:
            return out_handles^
        ref st = st_opt.value()[unsafe_offset=0]

        var has_parent = False
        var parent_ent = NULL_ENTITY
        if parent >= 0 and parent < len(st.handles):
            var p_ent = st.handles[parent]
            if self.app.world.is_alive(p_ent):
                has_parent = True
                parent_ent = p_ent

        out_handles.reserve(len(placements))
        for i in range(len(placements)):
            ref p = placements[i]
            var lt = LocalTransform(p.pos, p.rot, Vec3(p.scale, p.scale, p.scale))
            var e = self.app.world.spawn()
            _ = self.app.world.insert[LocalTransform](e, lt)
            _ = self.app.world.insert[GlobalTransform](e, GlobalTransform.from_local(lt))
            _ = self.app.world.insert[MeshRendererComponent](
                e,
                MeshRendererComponent(
                    mesh_id=mesh_id,
                    material_id=mat_id,
                    cast_shadows=cast_shadows,
                    visible=True,
                ),
            )
            if has_parent:
                _ = set_parent(self.app.world, e, parent_ent)
            st.mesh_bounds.append(_StageMeshBound(e, bounds[0], bounds[1]))
            st.handles.append(e)
            out_handles.append(len(st.handles) - 1)

        return out_handles^

    def set_pos(mut self, handle: Int, pos: Vec3):
        var e = self.entity_of(handle)
        if e.is_null() or not self.app.world.is_alive(e):
            return
        var lt_opt = self.app.world.get_ptr_mut[LocalTransform](e)
        if lt_opt:
            lt_opt.value()[unsafe_offset=0].translation = pos

    def set_rot(mut self, handle: Int, rot_deg: Vec3):
        var e = self.entity_of(handle)
        if e.is_null() or not self.app.world.is_alive(e):
            return
        var lt_opt = self.app.world.get_ptr_mut[LocalTransform](e)
        if lt_opt:
            lt_opt.value()[unsafe_offset=0].rotation = Quat.from_euler(
                rot_deg.x * _DEG_TO_RAD,
                rot_deg.y * _DEG_TO_RAD,
                rot_deg.z * _DEG_TO_RAD,
            )

    def set_scale(mut self, handle: Int, scale: Vec3):
        var e = self.entity_of(handle)
        if e.is_null() or not self.app.world.is_alive(e):
            return
        var lt_opt = self.app.world.get_ptr_mut[LocalTransform](e)
        if lt_opt:
            lt_opt.value()[unsafe_offset=0].scale = scale

    def _apply_env_and_sun(
        mut self,
        sun_dir: Vec3,
        sun_rad: Vec3,
        ibl_intensity: Float32,
        exposure: Float32,
        turbidity: Float32,
    ):
        var sdir = _safe_dir_v3(sun_dir, Vec3(0.38, 0.80, -0.46).normalized())
        var srad = _finite_nonneg_v3(sun_rad, Vec3(1.0, 0.96, 0.88) * Float32(3.2))
        var safe_ibl = max(Float32(0.0), ibl_intensity) if isfinite(ibl_intensity) else Float32(1.0)
        var safe_exp = max(Float32(0.05), min(Float32(16.0), exposure)) if isfinite(exposure) else Float32(1.0)
        var safe_turb = max(Float32(0.5), min(Float32(20.0), turbidity)) if isfinite(turbidity) else Float32(1.35)
        var az_deg = det_atan2(sdir.x, sdir.z) * _RAD_TO_DEG
        if az_deg < Float32(0.0):
            az_deg += Float32(360.0)
        var horiz = sqrt(max(Float32(1e-8), sdir.x * sdir.x + sdir.z * sdir.z))
        var el_deg = det_atan2(sdir.y, horiz) * _RAD_TO_DEG
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if st_opt:
            ref st = st_opt.value()[unsafe_offset=0]
            st.cam_exposure = safe_exp
            st.sun_az_deg = az_deg
            st.sun_el_deg = el_deg
            if not st.env_entity.is_null() and self.app.world.is_alive(st.env_entity):
                var ec_opt = self.app.world.get_ptr_mut[EnvironmentComponent](st.env_entity)
                if ec_opt:
                    ref ec = ec_opt.value()[unsafe_offset=0]
                    ec.sun_dir = sdir
                    ec.sun_radiance = srad
                    ec.ibl_intensity = safe_ibl
                    ec.exposure = safe_exp
                    ec.turbidity = safe_turb
                    ec.enabled = True
        var rw_opt = self.app.resources.get_ptr_mut[RenderWorld]()
        if rw_opt:
            ref rw = rw_opt.value()[unsafe_offset=0]
            rw.sun_dir = sdir
            rw.sun_radiance = srad
            rw.ibl_intensity = safe_ibl
            rw.camera.exposure = safe_exp
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if rend_opt and rend_opt.value()[unsafe_offset=0].uses_vulkan():
            ref gpu = rend_opt.value()[unsafe_offset=0].gpu_slot[0]
            gpu.sun_dir = sdir
            gpu.sun_radiance = srad
            gpu.ibl_intensity = safe_ibl
            gpu.exposure = safe_exp
        self._sync_camera_now()

    def sun(
        mut self,
        azimuth_deg: Float32,
        elevation_deg: Float32,
        color: Vec3 = Vec3(1.0, 0.96, 0.88),
        intensity: Float32 = 3.2,
    ):
        """Sets the directional sun angle (`azimuth_deg`, `elevation_deg`) and HDR radiance."""
        var cur_az = Float32(38.0)
        var cur_el = Float32(22.0)
        var ibl = Float32(1.0)
        var exp = Float32(1.0)
        var turb = Float32(1.35)
        var st_opt = self.app.resources.get_ptr[StageStateResource]()
        if st_opt:
            ref st_r = st_opt.value()[unsafe_offset=0]
            if isfinite(st_r.sun_az_deg):
                cur_az = st_r.sun_az_deg
            if isfinite(st_r.sun_el_deg):
                cur_el = st_r.sun_el_deg
            var ee = st_r.env_entity
            var ec_opt = self.app.world.get_ptr[EnvironmentComponent](ee)
            if ec_opt:
                ibl = ec_opt.value()[unsafe_offset=0].ibl_intensity
                exp = ec_opt.value()[unsafe_offset=0].exposure
                turb = ec_opt.value()[unsafe_offset=0].turbidity
        var safe_az = _finite_f32(azimuth_deg, cur_az)
        var safe_el = _finite_f32(elevation_deg, cur_el)
        var az = safe_az * _DEG_TO_RAD
        var el = safe_el * _DEG_TO_RAD
        var cos_el = det_cos(el)
        var sin_el = det_sin(el)
        var sdir = _safe_dir_v3(Vec3(det_sin(az) * cos_el, sin_el, det_cos(az) * cos_el), Vec3(0.38, 0.80, -0.46).normalized())
        var safe_col = _finite_nonneg_v3(color, Vec3(1.0, 0.96, 0.88))
        var safe_int = max(Float32(0.0), intensity) if isfinite(intensity) else Float32(3.2)
        var srad = _finite_nonneg_v3(safe_col * safe_int, Vec3(1.0, 0.96, 0.88) * Float32(3.2))
        self._apply_env_and_sun(sdir, srad, ibl, exp, turb)

    def sun_direction(mut self, azimuth_deg: Float32, elevation_deg: Float32):
        """Updates only the sun direction while preserving active mood sun color, intensity, IBL, and exposure."""
        var cur_az = Float32(38.0)
        var cur_el = Float32(22.0)
        var srad = Vec3(1.0, 0.96, 0.88) * Float32(3.2)
        var ibl = Float32(1.0)
        var exp = Float32(1.0)
        var turb = Float32(1.35)
        var st_opt = self.app.resources.get_ptr[StageStateResource]()
        if st_opt:
            ref st_r = st_opt.value()[unsafe_offset=0]
            if isfinite(st_r.sun_az_deg):
                cur_az = st_r.sun_az_deg
            if isfinite(st_r.sun_el_deg):
                cur_el = st_r.sun_el_deg
            var ee = st_r.env_entity
            var ec_opt = self.app.world.get_ptr[EnvironmentComponent](ee)
            if ec_opt:
                ref ec = ec_opt.value()[unsafe_offset=0]
                srad = ec.sun_radiance
                ibl = ec.ibl_intensity
                exp = ec.exposure
                turb = ec.turbidity
        var safe_az = _finite_f32(azimuth_deg, cur_az)
        var safe_el = _finite_f32(elevation_deg, cur_el)
        var az = safe_az * _DEG_TO_RAD
        var el = safe_el * _DEG_TO_RAD
        var cos_el = det_cos(el)
        var sin_el = det_sin(el)
        var sdir = _safe_dir_v3(Vec3(det_sin(az) * cos_el, sin_el, det_cos(az) * cos_el), Vec3(0.38, 0.80, -0.46).normalized())
        self._apply_env_and_sun(sdir, srad, ibl, exp, turb)

    def mood(mut self, preset: String):
        """Applies one of 6 curated lighting/atmosphere/post-FX mood presets:
        `golden_hour`, `overcast_studio`, `neon_rain`, `moonlit_fog`, `stylized_meadow`, `void_gallery`."""
        var key = preset.lower()
        var eff = key
        if (
            key != "golden_hour"
            and key != "overcast_studio"
            and key != "neon_rain"
            and key != "moonlit_fog"
            and key != "stylized_meadow"
            and key != "void_gallery"
        ):
            eff = String("golden_hour")

        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not st_opt or not rend_opt:
            return
        st_opt.value()[unsafe_offset=0].active_mood = eff
        ref ren = rend_opt.value()[unsafe_offset=0]

        if eff == "overcast_studio":
            var sdir = Vec3(0.28, 0.88, -0.38).normalized()
            var atmo = BrunetonAtmosphereParams(
                sun_dir=sdir,
                turbidity=Float32(2.2),
                solar_intensity=Float32(2.4),
                aerial_km_per_unit=Float32(0.004),
                cloud_coverage=Float32(0.88),
                star_intensity=Float32(0.0),
            )
            atmo.ground_albedo = Vec3(0.22, 0.22, 0.23)
            ren.set_bruneton_atmosphere(atmo, enable_aerial=True)
            ren.sky_top_rgb = 0x7A8794
            ren.sky_bottom_rgb = 0xBAC4CE
            if ren.uses_vulkan():
                ref gpu = ren.gpu_slot[0]
                gpu.enable_froxel_fog = True
                gpu.fog_density = Float32(0.004)
                gpu.fog_height_falloff = Float32(0.04)
                gpu.fog_anisotropy_g = Float32(0.35)
                gpu.fog_base_height_y = Float32(0.0)
                gpu.fog_albedo = Vec3(0.76, 0.80, 0.85)
                gpu.froxel_far_z = Float32(140.0)
                gpu.enable_gpu_rain = False
                gpu.rain_intensity = Float32(0.0)
                gpu.weather_wetness = Float32(0.0)
                gpu.wind_velocity = Vec3(0.0, 0.0, 0.0)
                gpu.bloom_intensity = Float32(0.04)
                gpu.bloom_threshold = Float32(1.10)
                gpu.glare_streak_strength = Float32(0.0)
                gpu.grade_saturation = Float32(0.95)
                gpu.grade_contrast = Float32(0.98)
                gpu.camera_lens.vignette_strength = Float32(0.08)
                gpu.sun_shadow_softness = Float32(0.045)
            self._apply_env_and_sun(sdir, Vec3(1.35, 1.38, 1.42), Float32(1.35), Float32(1.00), Float32(2.2))

        elif eff == "neon_rain":
            var sdir = Vec3(-0.32, 0.35, -0.88).normalized()
            var atmo = BrunetonAtmosphereParams(
                sun_dir=Vec3(-0.32, -0.15, 0.94).normalized(),
                turbidity=Float32(1.6),
                solar_intensity=Float32(0.45),
                aerial_km_per_unit=Float32(0.005),
                cloud_coverage=Float32(0.55),
                star_intensity=Float32(0.0),
            )
            atmo.ground_albedo = Vec3(0.02, 0.02, 0.03)
            ren.set_bruneton_atmosphere(atmo, enable_aerial=False)
            ren.sky_top_rgb = 0x0B1024
            ren.sky_bottom_rgb = 0x221638
            if ren.uses_vulkan():
                ref gpu = ren.gpu_slot[0]
                var dome = SkyDomeParams()
                dome.zenith_rgb = Vec3(0.025, 0.035, 0.085)
                dome.horizon_rgb = Vec3(0.08, 0.055, 0.14)
                dome.ground_rgb = Vec3(0.02, 0.02, 0.03)
                dome.sun_dir = sdir
                dome.sun_lobe_rgb = Vec3(0.4, 0.5, 0.9)
                var ibl = bake_bc6h_ibl_cubemap_and_sh9(
                    dome, base_dim=gpu.env_cube_dim, mip_levels=gpu.env_mip_levels
                )
                gpu.upload_ibl_environment(ibl)
                gpu.cloud_coverage = Float32(0.55)
                gpu.star_intensity = Float32(0.0)
                gpu.enable_aerial_perspective = False
                gpu.sky_zenith_clear = Vec3(0.025, 0.035, 0.085)
                gpu.sky_horizon_clear = Vec3(0.09, 0.06, 0.16)
                gpu.enable_froxel_fog = True
                gpu.fog_density = Float32(0.014)
                gpu.fog_height_falloff = Float32(0.09)
                gpu.fog_anisotropy_g = Float32(0.68)
                gpu.fog_base_height_y = Float32(0.0)
                gpu.fog_albedo = Vec3(0.22, 0.28, 0.42)
                gpu.froxel_far_z = Float32(120.0)
                gpu.enable_gpu_rain = True
                gpu.rain_intensity = Float32(0.85)
                gpu.weather_wetness = Float32(0.92)
                gpu.wind_velocity = Vec3(1.8, -0.6, 0.9)
                gpu.bloom_intensity = Float32(0.28)
                gpu.bloom_threshold = Float32(0.65)
                gpu.glare_streak_strength = Float32(0.22)
                gpu.grade_saturation = Float32(1.18)
                gpu.grade_contrast = Float32(1.12)
                gpu.camera_lens.vignette_strength = Float32(0.28)
                gpu.sun_shadow_softness = Float32(0.020)
            self._apply_env_and_sun(sdir, Vec3(0.28, 0.38, 0.68), Float32(0.48), Float32(1.18), Float32(1.6))

        elif eff == "moonlit_fog":
            var moon_dir = Vec3(-0.28, 0.44, -0.85).normalized()
            var atmo = BrunetonAtmosphereParams(
                sun_dir=Vec3(-0.28, -0.15, 0.95).normalized(),
                turbidity=Float32(1.10),
                solar_intensity=Float32(0.85),
                aerial_km_per_unit=Float32(0.006),
                cloud_coverage=Float32(0.22),
                star_intensity=Float32(1.25),
            )
            atmo.ground_albedo = Vec3(0.04, 0.05, 0.08)
            ren.set_bruneton_atmosphere(atmo, enable_aerial=True)
            ren.sky_top_rgb = 0x081126
            ren.sky_bottom_rgb = 0x1D2E4D
            if ren.uses_vulkan():
                ref gpu = ren.gpu_slot[0]
                gpu.sky_zenith_clear = Vec3(0.012, 0.020, 0.055)
                gpu.sky_horizon_clear = Vec3(0.045, 0.065, 0.125)
                gpu.enable_froxel_fog = True
                gpu.fog_density = Float32(0.022)
                gpu.fog_height_falloff = Float32(0.14)
                gpu.fog_anisotropy_g = Float32(0.76)
                gpu.fog_base_height_y = Float32(0.0)
                gpu.fog_albedo = Vec3(0.42, 0.54, 0.78)
                gpu.froxel_far_z = Float32(110.0)
                gpu.enable_gpu_rain = False
                gpu.rain_intensity = Float32(0.0)
                gpu.weather_wetness = Float32(0.15)
                gpu.wind_velocity = Vec3(0.0, 0.0, 0.0)
                gpu.bloom_intensity = Float32(0.16)
                gpu.bloom_threshold = Float32(0.75)
                gpu.glare_streak_strength = Float32(0.06)
                gpu.grade_saturation = Float32(0.88)
                gpu.grade_contrast = Float32(1.08)
                gpu.camera_lens.vignette_strength = Float32(0.26)
                gpu.sun_shadow_softness = Float32(0.015)
            self._apply_env_and_sun(moon_dir, Vec3(0.42, 0.55, 0.92), Float32(0.42), Float32(1.22), Float32(1.10))

        elif eff == "stylized_meadow":
            var sdir = Vec3(0.38, 0.76, 0.52).normalized()
            var atmo = BrunetonAtmosphereParams(
                sun_dir=sdir,
                turbidity=Float32(0.85),
                solar_intensity=Float32(6.2),
                aerial_km_per_unit=Float32(0.0035),
                cloud_coverage=Float32(0.42),
                star_intensity=Float32(0.0),
            )
            atmo.ground_albedo = Vec3(0.16, 0.24, 0.12)
            ren.set_bruneton_atmosphere(atmo, enable_aerial=True)
            ren.sky_top_rgb = 0x3478C6
            ren.sky_bottom_rgb = 0xA8D4F5
            if ren.uses_vulkan():
                ref gpu = ren.gpu_slot[0]
                gpu.enable_froxel_fog = True
                gpu.fog_density = Float32(0.0025)
                gpu.fog_height_falloff = Float32(0.05)
                gpu.fog_anisotropy_g = Float32(0.65)
                gpu.fog_base_height_y = Float32(0.0)
                gpu.fog_albedo = Vec3(0.75, 0.88, 1.0)
                gpu.froxel_far_z = Float32(220.0)
                gpu.enable_gpu_rain = False
                gpu.rain_intensity = Float32(0.0)
                gpu.weather_wetness = Float32(0.0)
                gpu.wind_velocity = Vec3(0.0, 0.0, 0.0)
                gpu.bloom_intensity = Float32(0.08)
                gpu.bloom_threshold = Float32(0.95)
                gpu.glare_streak_strength = Float32(0.0)
                gpu.grade_saturation = Float32(1.20)
                gpu.grade_contrast = Float32(1.04)
                gpu.camera_lens.vignette_strength = Float32(0.10)
                gpu.sun_shadow_softness = Float32(0.008)
            self._apply_env_and_sun(sdir, Vec3(3.8, 3.65, 3.35), Float32(1.18), Float32(1.02), Float32(0.85))

        elif eff == "void_gallery":
            var sdir = Vec3(0.42, 0.74, -0.52).normalized()
            ren.sky_top_rgb = 0x14161B
            ren.sky_bottom_rgb = 0x22262E
            if ren.uses_vulkan():
                ref gpu = ren.gpu_slot[0]
                var dome = SkyDomeParams()
                dome.zenith_rgb = Vec3(0.035, 0.038, 0.045)
                dome.horizon_rgb = Vec3(0.065, 0.070, 0.082)
                dome.ground_rgb = Vec3(0.025, 0.025, 0.028)
                dome.sun_dir = sdir
                dome.sun_lobe_rgb = Vec3(1.8, 1.75, 1.65)
                var ibl = bake_bc6h_ibl_cubemap_and_sh9(
                    dome, base_dim=gpu.env_cube_dim, mip_levels=gpu.env_mip_levels
                )
                gpu.upload_ibl_environment(ibl)
                gpu.cloud_coverage = Float32(0.0)
                gpu.star_intensity = Float32(0.0)
                gpu.enable_aerial_perspective = False
                gpu.sky_zenith_clear = dome.zenith_rgb
                gpu.sky_horizon_clear = dome.horizon_rgb
                gpu.enable_froxel_fog = False
                gpu.fog_density = Float32(0.0)
                gpu.enable_gpu_rain = False
                gpu.rain_intensity = Float32(0.0)
                gpu.weather_wetness = Float32(0.0)
                gpu.wind_velocity = Vec3(0.0, 0.0, 0.0)
                gpu.bloom_intensity = Float32(0.05)
                gpu.bloom_threshold = Float32(1.05)
                gpu.glare_streak_strength = Float32(0.0)
                gpu.grade_saturation = Float32(1.00)
                gpu.grade_contrast = Float32(1.05)
                gpu.camera_lens.vignette_strength = Float32(0.22)
                gpu.sun_shadow_softness = Float32(0.010)
            self._apply_env_and_sun(sdir, Vec3(2.8, 2.75, 2.65), Float32(0.62), Float32(1.00), Float32(1.0))

        else:
            # golden_hour (default)
            var sdir = Vec3(0.45, 0.22, 0.87).normalized()
            var atmo = BrunetonAtmosphereParams(
                sun_dir=sdir,
                turbidity=Float32(1.35),
                solar_intensity=Float32(7.5),
                aerial_km_per_unit=Float32(0.008),
                cloud_coverage=Float32(0.35),
                star_intensity=Float32(0.0),
            )
            atmo.ground_albedo = Vec3(0.20, 0.14, 0.09)
            ren.set_bruneton_atmosphere(atmo, enable_aerial=True)
            ren.sky_top_rgb = 0x2B4878
            ren.sky_bottom_rgb = 0xF29F58
            if ren.uses_vulkan():
                ref gpu = ren.gpu_slot[0]
                gpu.enable_froxel_fog = True
                gpu.fog_density = Float32(0.0022)
                gpu.fog_height_falloff = Float32(0.12)
                gpu.fog_anisotropy_g = Float32(0.78)
                gpu.fog_base_height_y = Float32(-0.5)
                gpu.fog_albedo = Vec3(1.0, 0.78, 0.55)
                gpu.froxel_far_z = Float32(180.0)
                gpu.enable_gpu_rain = False
                gpu.rain_intensity = Float32(0.0)
                gpu.weather_wetness = Float32(0.0)
                gpu.wind_velocity = Vec3(0.0, 0.0, 0.0)
                gpu.bloom_intensity = Float32(0.14)
                gpu.bloom_threshold = Float32(0.85)
                gpu.glare_streak_strength = Float32(0.08)
                gpu.grade_saturation = Float32(1.10)
                gpu.grade_contrast = Float32(1.06)
                gpu.camera_lens.vignette_strength = Float32(0.18)
                gpu.sun_shadow_softness = Float32(0.012)
            self._apply_env_and_sun(sdir, Vec3(4.8, 2.55, 0.95), Float32(1.10), Float32(1.05), Float32(1.35))

    def point_light(
        mut self,
        pos: Vec3,
        color: Vec3,
        intensity: Float32 = 10.0,
        radius: Float32 = 8.0,
    ) -> Int:
        """Spawns a clustered point light at `pos` with HDR radiance `color * intensity`."""
        var safe_pos = _finite_v3(pos, Vec3(0.0, 0.0, 0.0))
        var safe_col = _finite_nonneg_v3(color, Vec3(1.0, 1.0, 1.0))
        var safe_int = max(Float32(0.0), intensity) if isfinite(intensity) else Float32(10.0)
        var safe_rad = max(Float32(0.1), radius) if isfinite(radius) else Float32(8.0)
        var rad = _finite_nonneg_v3(safe_col * safe_int, Vec3(10.0, 10.0, 10.0))
        var e = self.app.world.spawn()
        var lt = LocalTransform(safe_pos, Quat.identity(), Vec3(1.0, 1.0, 1.0))
        _ = self.app.world.insert[LocalTransform](e, lt)
        _ = self.app.world.insert[GlobalTransform](e, GlobalTransform.from_local(lt))
        _ = self.app.world.insert[PointLightComponent](e, PointLightComponent(radiance=rad, radius=safe_rad, enabled=True))
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if not st_opt:
            return -1
        st_opt.value()[unsafe_offset=0].handles.append(e)
        return len(st_opt.value()[unsafe_offset=0].handles) - 1

    def spot_light(
        mut self,
        pos: Vec3,
        target: Vec3,
        color: Vec3,
        intensity: Float32 = 20.0,
        radius: Float32 = 12.0,
        inner_deg: Float32 = 20.0,
        outer_deg: Float32 = 35.0,
    ) -> Int:
        """Spawns a clustered spotlight at `pos` aimed at `target`."""
        var safe_pos = _finite_v3(pos, Vec3(0.0, 3.0, 0.0))
        var safe_tgt = _finite_v3(target, Vec3(0.0, 0.0, 0.0))
        var d = safe_tgt - safe_pos
        var dir = _safe_dir_v3(d, Vec3(0.0, -1.0, 0.0))
        var safe_col = _finite_nonneg_v3(color, Vec3(1.0, 1.0, 1.0))
        var safe_int = max(Float32(0.0), intensity) if isfinite(intensity) else Float32(20.0)
        var safe_range = max(Float32(0.1), radius) if isfinite(radius) else Float32(12.0)
        var rad = _finite_nonneg_v3(safe_col * safe_int, Vec3(20.0, 20.0, 20.0))
        var safe_in = inner_deg if isfinite(inner_deg) else Float32(20.0)
        var safe_out = outer_deg if isfinite(outer_deg) else Float32(35.0)
        var inn = max(Float32(1.0), min(Float32(85.0), safe_in))
        var out_d = max(inn + Float32(0.5), min(Float32(89.0), safe_out))
        var e = self.app.world.spawn()
        var lt = LocalTransform(safe_pos, Quat.identity(), Vec3(1.0, 1.0, 1.0))
        _ = self.app.world.insert[LocalTransform](e, lt)
        _ = self.app.world.insert[GlobalTransform](e, GlobalTransform.from_local(lt))
        _ = self.app.world.insert[SpotLightComponent](
            e,
            SpotLightComponent(
                radiance=rad,
                range=safe_range,
                inner_deg=inn,
                outer_deg=out_d,
                direction=dir,
                enabled=True,
            ),
        )
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if not st_opt:
            return -1
        st_opt.value()[unsafe_offset=0].handles.append(e)
        return len(st_opt.value()[unsafe_offset=0].handles) - 1

    def water_plane(
        mut self,
        y: Float32 = 0.0,
        absorption: Vec3 = Vec3(0.35, 0.08, 0.04),
        wave_scale: Float32 = 1.0,
        foam: Float32 = 0.25,
        bounds_min_xz: Tuple[Float32, Float32] = (Float32(-200.0), Float32(-200.0)),
        bounds_max_xz: Tuple[Float32, Float32] = (Float32(200.0), Float32(200.0)),
    ):
        """Enables the Tier-2 refractive water plane (and Tier-0 water mesh fallback) without
        spawning an opaque VisBuffer water mesh that would occlude `z_bed`."""
        var safe_y = _finite_f32(y, Float32(0.0))
        var safe_abs = _finite_nonneg_v3(absorption, Vec3(0.35, 0.08, 0.04))
        var safe_wave = max(Float32(0.0), wave_scale) if isfinite(wave_scale) else Float32(1.0)
        var safe_foam = max(Float32(0.0), min(Float32(1.0), foam)) if isfinite(foam) else Float32(0.25)
        var safe_min = (
            _finite_f32(bounds_min_xz[0], Float32(-200.0)),
            _finite_f32(bounds_min_xz[1], Float32(-200.0)),
        )
        var safe_max = (
            _finite_f32(bounds_max_xz[0], Float32(200.0)),
            _finite_f32(bounds_max_xz[1], Float32(200.0)),
        )
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if rend_opt:
            rend_opt.value()[unsafe_offset=0].set_water_plane(
                enabled=True,
                level_y=safe_y,
                absorption_rgb=safe_abs,
                min_xz=safe_min,
                max_xz=safe_max,
                wave_scale=safe_wave,
                foam=safe_foam,
            )

    def particles(
        mut self,
        preset: String,
        pos: Vec3 = Vec3(0.0, 0.0, 0.0),
        rate: Float32 = 24.0,
        scale: Float32 = 1.0,
    ) -> Int:
        """Registers a persistent particle emitter (`sparks`, `smoke`, `spray`, `plasma`, `fire`, `fireflies`)."""
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if not st_opt:
            return -1
        ref ps = st_opt.value()[unsafe_offset=0].particles
        ps.append(_StageParticleEntry(preset, pos, max(Float32(0.0), rate), scale, Float32(0.0), True))
        return len(ps) - 1

    def frame_all(mut self, padding: Float32 = 1.15):
        """Auto-frames the orbit camera around the world AABB of all added scene meshes."""
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        var rs_opt = self.app.resources.get_ptr_mut[RenderPluginStateResource]()
        var rend_opt = self.app.resources.get_ptr[ScalableRenderer]()
        if not st_opt or not rs_opt or not rend_opt:
            return
        _frame_all_state(
            st_opt.value()[unsafe_offset=0],
            self.app.world,
            rs_opt.value()[unsafe_offset=0],
            rend_opt.value()[unsafe_offset=0].width,
            rend_opt.value()[unsafe_offset=0].height,
            padding=padding,
        )

    def set_camera(mut self, eye: Vec3, target: Vec3, fov_deg: Float32 = 55.0):
        """Explicitly positions and aims the camera from `eye` toward `target`."""
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        var rs_opt = self.app.resources.get_ptr_mut[RenderPluginStateResource]()
        if not st_opt or not rs_opt:
            return
        ref st = st_opt.value()[unsafe_offset=0]
        var prev_eye = st.cam_rig.world_pos if _is_finite_v3(st.cam_rig.world_pos) else Vec3(0.0, 2.0, 5.0)
        var prev_tgt = st.cam_target if _is_finite_v3(st.cam_target) else Vec3(0.0, 0.0, 0.0)
        var safe_eye = _finite_v3(eye, prev_eye)
        var safe_target = _finite_v3(target, prev_tgt)
        st.camera_explicitly_set = True
        st.cam_target = safe_target
        var safe_fov = max(Float32(15.0), min(Float32(120.0), fov_deg)) if isfinite(fov_deg) else Float32(55.0)
        var d = safe_target - safe_eye
        var raw_len = d.length()
        var dist = max(Float32(0.35), raw_len) if isfinite(raw_len) else Float32(5.0)
        var fwd = _safe_dir_v3(d, Vec3(0.0, 0.0, 1.0)) if (isfinite(raw_len) and raw_len > Float32(1e-5)) else Vec3(0.0, 0.0, 1.0)
        var horiz = sqrt(max(Float32(1e-8), fwd.x * fwd.x + fwd.z * fwd.z))
        st.cam_rig.yaw_deg = det_atan2(fwd.x, fwd.z) * _RAD_TO_DEG
        st.cam_rig.pitch_deg = det_atan2(-fwd.y, horiz) * _RAD_TO_DEG
        st.cam_rig.fov_deg = safe_fov
        st.cam_rig.look_offset = Vec3(0.0, 0.0, 0.0)
        st.cam_rig.shoulder_offset = Vec3()
        st.cam_rig.pivot_spring.value = safe_target
        st.cam_rig.pivot_spring.velocity = Vec3()
        st.cam_rig.pivot_initialized = True
        st.cam_rig.spring_arm.target_length = dist
        st.cam_rig.spring_arm.current_length.value = dist
        st.cam_rig.spring_arm.current_length.velocity = Float32(0.0)
        st.cam_rig.fly_pos = safe_eye
        st.cam_rig.update(st.dummy_phys, safe_target, Float32(0.0))
        _sync_camera_to_world_and_render(st, self.app.world, rs_opt.value()[unsafe_offset=0])

    def tweaks(mut self) -> ref [self] TweakPanel:
        return Pointer[TweakPanel, origin_of(self)](
            unsafe_from_address=Int(self.app.resources.get_ptr_mut[TweakPanel]().value())
        )[]

    def tweak_number(
        mut self,
        name: String,
        default: Float32,
        min_value: Float32,
        max_value: Float32,
        step: Float32 = 0,
    ) -> Int:
        var tw = self.app.resources.get_ptr_mut[TweakPanel]()
        return tw.value()[unsafe_offset=0].number(name, default, min_value, max_value, step) if tw else -1

    def tweak_int(mut self, name: String, default: Int, min_value: Int, max_value: Int) -> Int:
        var tw = self.app.resources.get_ptr_mut[TweakPanel]()
        return tw.value()[unsafe_offset=0].integer(name, default, min_value, max_value) if tw else -1

    def tweak_toggle(mut self, name: String, default: Bool = False) -> Int:
        var tw = self.app.resources.get_ptr_mut[TweakPanel]()
        return tw.value()[unsafe_offset=0].toggle(name, default) if tw else -1

    def tweak_choice(mut self, name: String, var options: List[String], default: Int = 0) -> Int:
        var tw = self.app.resources.get_ptr_mut[TweakPanel]()
        return tw.value()[unsafe_offset=0].choice(name, options^, default) if tw else -1

    def tweak_action(mut self, name: String) -> Int:
        var tw = self.app.resources.get_ptr_mut[TweakPanel]()
        return tw.value()[unsafe_offset=0].action(name) if tw else -1

    def tweak_get(self, name: String) -> Float32:
        var tw = self.app.resources.get_ptr[TweakPanel]()
        return tw.value()[unsafe_offset=0].get(name) if tw else Float32(0.0)

    def tweak_get_int(self, name: String) -> Int:
        var tw = self.app.resources.get_ptr[TweakPanel]()
        return tw.value()[unsafe_offset=0].get_int(name) if tw else 0

    def tweak_on(self, name: String) -> Bool:
        var tw = self.app.resources.get_ptr[TweakPanel]()
        return tw.value()[unsafe_offset=0].on(name) if tw else False

    def tweak_option(self, name: String) -> String:
        var tw = self.app.resources.get_ptr[TweakPanel]()
        return tw.value()[unsafe_offset=0].option(name) if tw else String()

    def tweak_fired(mut self, name: String) -> Bool:
        var tw = self.app.resources.get_ptr_mut[TweakPanel]()
        return tw.value()[unsafe_offset=0].fired(name) if tw else False

    def tweak_press(mut self, name: String):
        var tw = self.app.resources.get_ptr_mut[TweakPanel]()
        if tw:
            tw.value()[unsafe_offset=0].press(name)

    def tweak_set(mut self, name: String, value: Float32) -> Bool:
        var tw = self.app.resources.get_ptr_mut[TweakPanel]()
        return tw.value()[unsafe_offset=0].set(name, value) if tw else False

    def tweak_load(mut self) -> Int:
        var tw = self.app.resources.get_ptr_mut[TweakPanel]()
        return tw.value()[unsafe_offset=0].load() if tw else 0

    def tweak_save(mut self) -> Bool:
        var tw = self.app.resources.get_ptr_mut[TweakPanel]()
        return tw.value()[unsafe_offset=0].save() if tw else False

    def on_frame(mut self, cb: StageFrameFn):
        """Registers a per-frame callback `def(mut stage: Stage3D, dt: Float32)` invoked during `run()` / `step()`."""
        self._frame_cb = cb
        self._has_frame_cb = True

    def step_callback(mut self, cb: StageFrameFn):
        self.on_frame(cb)

    def _sync_time_to_renderer(mut self):
        var rw_opt = self.app.resources.get_ptr_mut[RenderWorld]()
        if rw_opt:
            rw_opt.value()[unsafe_offset=0].scene_time_sec = self.time_sec
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if rend_opt:
            ref ren = rend_opt.value()[unsafe_offset=0]
            if len(ren.gpu_slot) > 0:
                ren.gpu_slot[0].external_scene_time_sec = self.time_sec
                ren.gpu_slot[0].scene_time_sec = self.time_sec

    def step(mut self, dt: Float32 = -1.0) -> Bool:
        """Advances the stage by one frame. Returns `False` when the window has been closed."""
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if not st_opt:
            return False
        if not self.app.started:
            if not st_opt.value()[unsafe_offset=0].camera_explicitly_set:
                self.frame_all()
            self.app.startup()
            self._last_time_s = get_time()

        var eff_headless = st_opt.value()[unsafe_offset=0].effective_headless
        if not eff_headless:
            var win_opt = self.app.resources.get_ptr[WindowStateResource]()
            if not win_opt or not win_opt.value()[unsafe_offset=0].is_open():
                return False

        var step_dt = dt
        if step_dt < Float32(0.0) or not isfinite(step_dt):
            var now = get_time()
            step_dt = Float32(min(0.05, max(0.001, now - self._last_time_s)))
            self._last_time_s = now

        self.dt = step_dt
        self.time_sec += step_dt
        st_opt.value()[unsafe_offset=0].dt = step_dt
        st_opt.value()[unsafe_offset=0].time_sec = self.time_sec

        if self._has_frame_cb:
            self._frame_cb(self, step_dt)

        self._sync_time_to_renderer()
        self.app.step_one_frame(step_dt)
        st_opt.value()[unsafe_offset=0].frame_count += 1

        if not eff_headless:
            var win_opt = self.app.resources.get_ptr[WindowStateResource]()
            if not win_opt or not win_opt.value()[unsafe_offset=0].is_open():
                return False
        return True

    def capture_shot(mut self, out_path: String) -> Bool:
        """Renders and writes a PNG screenshot to `out_path` (`5` TSR subframes on Vulkan, `1` on Tier 0)."""
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not st_opt or not rend_opt:
            return False
        ref st = st_opt.value()[unsafe_offset=0]
        if not st.camera_explicitly_set:
            self.frame_all()
        if not self.app.started:
            self.app.startup()

        var step_dt = Float32(1.0 / 60.0)
        self.dt = step_dt
        self.time_sec += step_dt
        st.dt = step_dt
        st.time_sec = self.time_sec

        if self._has_frame_cb:
            self._frame_cb(self, step_dt)

        self._sync_time_to_renderer()
        ref ren = rend_opt.value()[unsafe_offset=0]
        if ren.uses_vulkan():
            var prev_tsr = ren.gpu_slot[0].tsr_history_weight
            var prev_readback = ren.gpu_slot[0].force_readback
            for sub in range(5):
                ren.gpu_slot[0].tsr_history_weight = Float32(0.0) if sub == 0 else Float32(0.80)
                if sub == 4:
                    ren.gpu_slot[0].force_readback = True
                self.app.step_one_frame(step_dt if sub == 0 else Float32(0.0))
            ren.gpu_slot[0].force_readback = prev_readback
            ren.gpu_slot[0].tsr_history_weight = prev_tsr
        else:
            self.app.step_one_frame(step_dt)
        st.frame_count += 1

        var px = ren.readback_pixels()
        var pdir = parent_directory(out_path)
        if pdir.byte_length() > 0 and pdir != ".":
            _ = make_dirs(pdir)
        var ok = write_png(out_path, px, ren.width, ren.height)
        st.shot_written = ok
        return ok

    def run(mut self, max_frames: Int = 0):
        """Runs `--shots`/`--headless-smoke` capture, bounded headless steps, or the interactive window loop."""
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if not st_opt:
            return
        var shots_mode = st_opt.value()[unsafe_offset=0].shots_mode
        var headless_smoke = st_opt.value()[unsafe_offset=0].headless_smoke
        var eff_headless = st_opt.value()[unsafe_offset=0].effective_headless
        var shot_path = st_opt.value()[unsafe_offset=0].shot_out_path

        if shots_mode or headless_smoke:
            _ = self.capture_shot(shot_path)
            self.app.shutdown()
            return

        if eff_headless:
            var n = max(1, max_frames)
            for _ in range(n):
                if not self.step(Float32(1.0 / 60.0)):
                    break
            self.app.shutdown()
            return

        if not st_opt.value()[unsafe_offset=0].camera_explicitly_set:
            self.frame_all()
        if not self.app.started:
            self.app.startup()

        var win_opt = self.app.resources.get_ptr[WindowStateResource]()
        if not win_opt or not win_opt.value()[unsafe_offset=0].is_open():
            print("[Flint] No interactive window opened. Run with '--shots' for headless PNG output.")
            self.app.shutdown()
            return

        self._last_time_s = get_time()
        var f = 0
        while max_frames <= 0 or f < max_frames:
            if not self.step():
                break
            f += 1
        self.app.shutdown()
