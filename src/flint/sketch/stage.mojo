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
from flint.sketch.stage_props import StagePropStore
from flint.app import (
    AppConfig,
    EngineApp,
    FrameTime,
    Resource,
    Resources,
    STAGE_POST_UPDATE,
    STAGE_UPDATE,
)
from flint.app.game_runtime import GamePresentPlugin, GamePresentStateResource
from flint.app.window_plugin import WindowPlugin, WindowStateResource
from flint.assets.image import write_png
from flint.assets.jpeg import decode_image_auto
from flint.platform.os import read_bytes, file_size
from flint.assets.server import AssetServer
from flint.sketch._assets import SketchAssetFiles, packed_entry, packed_model_entry
from flint.render.aaa_skinning_rt import DualQuat
from flint.render.material_graph import MAT_FLAG_ALPHA_BLEND, MaterialAsset
from flint.sketch.objects import _compute_world_matrix
from flint.sketch._models import ModelInstance, ModelSkin, StageModels, node_transform
from flint.assets.model import NativeMesh
from flint.sketch.camera import StageCamera
from flint.render.sketch_effects import ImageEffectFn, ImageEffectInputs, compile_image_effect, CameraFeed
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
from flint.procedural.textures import TexCanvas
from flint.platform.kms import on_virtual_console
from flint.platform.os import env_flag, env_value, get_time, make_dirs, parent_directory
from flint.render.aaa_renderer import aaa_camera_basis
from flint.render.aaa_gpu_particles import AaaParticleEmitter
from flint.render.aaa_ibl import BakedIblEnvironment, SkyDomeParams, bake_bc6h_ibl_cubemap_and_sh9, bake_hdr_image_ibl_cubemap_and_sh9
from flint.render.aaa_post_tsr import AAA_DISPLAY_AGX_REC709, srgb_u8_to_linear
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
from flint.sketch.objects import StageHit, StageObjects, hit_mesh, local_euler_degrees, within_pick_bounds
from flint.scene.transform_hierarchy import (
    Children, clear_parent, collect_subtree, despawn_recursive,
    GlobalTransform,
    LocalTransform,
    Parent,
    TransformPlugin,
    set_parent,
)
from flint.sketch.geometry import line_geometry, point_geometry
from flint.render.instance_batch import InstanceBatch, valid_instances
from flint.sketch._strokes import StrokePath, StrokeView, stroke_geometry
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


def _mean_glass_surface_color(pixels: List[UInt32], count: Int) -> Vec3:
    var linear = Array[Float64, 256](fill=0)
    for c in range(256):
        linear[c] = Float64(srgb_u8_to_linear(c))
    var r: Float64 = 0
    var g: Float64 = 0
    var b: Float64 = 0
    for i in range(count):
        var p = pixels[i]
        r += linear[Int((p >> 16) & 255)]
        g += linear[Int((p >> 8) & 255)]
        b += linear[Int(p & 255)]
    var inv_count = Float64(1) / Float64(count)
    return Vec3(Float32(r * inv_count), Float32(g * inv_count), Float32(b * inv_count))


def _sketch_material_asset(mat: StageMaterial, mut ren: ScalableRenderer) -> Tuple[MaterialAsset, Bool]:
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
            if mat.kind == STAGE_MAT_GLASS and eff_asset.emissive.length_squared() > 0:
                # Preserve the integrated glow of a sparse painted shell on untextured backends.
                var n = mat.pending_albedo_w * mat.pending_albedo_h
                var mean = _mean_glass_surface_color(mat.pending_albedo_px, n)
                ref e = mat.asset.emissive
                eff_asset.emissive = Vec3(e.x * mean.x, e.y * mean.y, e.z * mean.z)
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
    return (eff_asset^, upload_failed)


def _mesh_signature(mesh: NativeMesh) -> UInt64:
    var w = BlobWriter()
    w.integer(len(mesh.positions))
    w.integer(len(mesh.indices))
    w.integer(len(mesh.texcoords))
    w.integer(len(mesh.texcoords1))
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
    for uv in mesh.texcoords1:
        w.f32(uv)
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
def _is_finite_quat(q: Quat) -> Bool:
    return isfinite(q.x) and isfinite(q.y) and isfinite(q.z) and isfinite(q.w)


@always_inline
def _safe_scale_comp(v: Float32, fallback: Float32) -> Float32:
    if not isfinite(v):
        return fallback
    return max(Float32(-1.0e6), min(Float32(1.0e6), v))


@always_inline
def _safe_scale_v3(v: Vec3, fallback: Vec3) -> Vec3:
    return Vec3(
        _safe_scale_comp(v.x, fallback.x),
        _safe_scale_comp(v.y, fallback.y),
        _safe_scale_comp(v.z, fallback.z),
    )


@always_inline
def _safe_quat_from_euler_deg(rot_deg: Vec3, fallback: Quat) -> Quat:
    if not _is_finite_v3(rot_deg):
        return fallback
    var q = Quat.from_euler(
        rot_deg.x * _DEG_TO_RAD,
        rot_deg.y * _DEG_TO_RAD,
        rot_deg.z * _DEG_TO_RAD,
    )
    return q if _is_finite_quat(q) else fallback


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
    var has_valid = False
    var min_x = Float32(0.0)
    var max_x = Float32(0.0)
    var min_y = Float32(0.0)
    var max_y = Float32(0.0)
    var min_z = Float32(0.0)
    var max_z = Float32(0.0)
    for i in range(vc):
        var px = ptr[unsafe_offset=i * 3 + 0]
        var py = ptr[unsafe_offset=i * 3 + 1]
        var pz = ptr[unsafe_offset=i * 3 + 2]
        if not (isfinite(px) and isfinite(py) and isfinite(pz)):
            continue
        if not has_valid:
            min_x = px
            max_x = px
            min_y = py
            max_y = py
            min_z = pz
            max_z = pz
            has_valid = True
        else:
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
    if not has_valid:
        return (Vec3(-0.5, -0.5, -0.5), Vec3(0.5, 0.5, 0.5))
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
    var objects: StageObjects
    var panel_used_pointer: Bool
    var frame_context: Int
    var frame_dispatch: def(Int) thin -> None
    var handles: List[Entity]
    var mesh_bounds: List[_StageMeshBound]
    var paint_slots: Dict[String, Tuple[Int, UInt64]]
    var material_cache: Dict[UInt64, Int]
    var asset_files: SketchAssetFiles
    var models: StageModels
    var model_parts: Dict[Int, List[Entity]]
    var strokes: List[StrokePath]
    var dynamic_geometry: Dict[UInt64, Int]
    var mesh_cache: Dict[UInt64, Int]
    var cam_rig: CameraRig
    var dummy_phys: PhysicsWorld
    var cam_target: Vec3
    var cam_near_z: Float32
    var cam_far_z: Float32
    var ortho_height: Float32
    var camera_controls: Bool
    var cam_exposure: Float32
    var camera_entity: Entity
    var camera_explicitly_set: Bool
    var env_entity: Entity
    var environment_probe: BakedIblEnvironment
    var probe_revision: Int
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
        self.objects = StageObjects()
        self.panel_used_pointer = False
        self.frame_context = 0
        self.frame_dispatch = _stage_frame_dispatch
        self.handles = List[Entity]()
        self.mesh_bounds = List[_StageMeshBound]()
        self.paint_slots = Dict[String, Tuple[Int, UInt64]]()
        self.material_cache = Dict[UInt64, Int]()
        self.asset_files = SketchAssetFiles()
        self.models = StageModels()
        self.model_parts = Dict[Int, List[Entity]]()
        self.strokes = List[StrokePath]()
        self.dynamic_geometry = Dict[UInt64, Int]()
        self.mesh_cache = Dict[UInt64, Int]()
        self.cam_rig = CameraRig(CAM_MODE_ORBIT_FOLLOW)
        self.cam_rig.min_pitch_deg = -90
        self.cam_rig.max_pitch_deg = 90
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
        self.ortho_height = 0.0
        self.camera_controls = True
        self.cam_exposure = Float32(1.0)
        self.camera_entity = NULL_ENTITY
        self.camera_explicitly_set = False
        self.env_entity = NULL_ENTITY
        self.environment_probe = BakedIblEnvironment()
        self.probe_revision = 0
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


@always_inline
def _clamp_f32_from_f64(v: Float64, lo: Float64, hi: Float64, fallback: Float32 = 0.0) -> Float32:
    if not isfinite(v):
        return fallback
    return Float32(max(lo, min(hi, v)))


@always_inline
def _global_transform_is_safe(gt: GlobalTransform) -> Bool:
    for i in range(16):
        if not isfinite(gt.matrix.values[i]):
            return False
    for col in range(3):
        var cb = col * 4
        if (
            abs(gt.matrix.values[cb + 0]) > Float32(1.0e6)
            or abs(gt.matrix.values[cb + 1]) > Float32(1.0e6)
            or abs(gt.matrix.values[cb + 2]) > Float32(1.0e6)
        ):
            return False
    if not (_is_finite_v3(gt.translation) and _is_finite_quat(gt.rotation) and _is_finite_v3(gt.scale)):
        return False
    if (
        abs(gt.scale.x) > Float32(1.0e6)
        or abs(gt.scale.y) > Float32(1.0e6)
        or abs(gt.scale.z) > Float32(1.0e6)
    ):
        return False
    return True


def _compose_world_transform_f64(world: World, entity: Entity) -> GlobalTransform:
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

    var acc = List[Float64](length=16, fill=0.0)
    acc[0] = 1.0
    acc[5] = 1.0
    acc[10] = 1.0
    acc[15] = 1.0
    var world_rot = Quat.identity()
    var wsx = 1.0
    var wsy = 1.0
    var wsz = 1.0

    for i in range(len(chain) - 1, -1, -1):
        var lt_opt = world.get_ptr[LocalTransform](chain[i])
        if not lt_opt:
            continue
        ref lt = lt_opt.value()[unsafe_offset=0]
        var tx = Float64(lt.translation.x) if isfinite(lt.translation.x) else 0.0
        var ty = Float64(lt.translation.y) if isfinite(lt.translation.y) else 0.0
        var tz = Float64(lt.translation.z) if isfinite(lt.translation.z) else 0.0
        var sx = max(-1.0e6, min(1.0e6, Float64(lt.scale.x))) if isfinite(lt.scale.x) else 1.0
        var sy = max(-1.0e6, min(1.0e6, Float64(lt.scale.y))) if isfinite(lt.scale.y) else 1.0
        var sz = max(-1.0e6, min(1.0e6, Float64(lt.scale.z))) if isfinite(lt.scale.z) else 1.0

        var rq = lt.rotation.normalized() if _is_finite_quat(lt.rotation) else Quat.identity()
        var qx = Float64(rq.x)
        var qy = Float64(rq.y)
        var qz = Float64(rq.z)
        var qw = Float64(rq.w)
        var qn2 = qx * qx + qy * qy + qz * qz + qw * qw
        if not isfinite(qn2) or qn2 <= 1.0e-12:
            qx = 0.0
            qy = 0.0
            qz = 0.0
            qw = 1.0
            rq = Quat.identity()
        else:
            var inv_qn = 1.0 / sqrt(qn2)
            qx *= inv_qn
            qy *= inv_qn
            qz *= inv_qn
            qw *= inv_qn
        world_rot = (world_rot * rq).normalized()
        if not _is_finite_quat(world_rot):
            world_rot = Quat.identity()
        wsx *= sx
        wsy *= sy
        wsz *= sz

        var xx = qx * qx
        var yy = qy * qy
        var zz = qz * qz
        var xy = qx * qy
        var xz = qx * qz
        var yz = qy * qz
        var wx = qw * qx
        var wy = qw * qy
        var wz = qw * qz

        var loc = List[Float64](length=16, fill=0.0)
        loc[0] = (1.0 - 2.0 * (yy + zz)) * sx
        loc[1] = (2.0 * (xy + wz)) * sx
        loc[2] = (2.0 * (xz - wy)) * sx
        loc[4] = (2.0 * (xy - wz)) * sy
        loc[5] = (1.0 - 2.0 * (xx + zz)) * sy
        loc[6] = (2.0 * (yz + wx)) * sy
        loc[8] = (2.0 * (xz + wy)) * sz
        loc[9] = (2.0 * (yz - wx)) * sz
        loc[10] = (1.0 - 2.0 * (xx + yy)) * sz
        loc[12] = tx
        loc[13] = ty
        loc[14] = tz
        loc[15] = 1.0

        var nxt = List[Float64](length=16, fill=0.0)
        for col in range(4):
            var cb = col * 4
            for row in range(4):
                nxt[cb + row] = (
                    acc[0 + row] * loc[cb + 0]
                    + acc[4 + row] * loc[cb + 1]
                    + acc[8 + row] * loc[cb + 2]
                    + acc[12 + row] * loc[cb + 3]
                )
        acc = nxt^

    for col in range(3):
        var cb = col * 4
        var c0 = acc[cb + 0]
        var c1 = acc[cb + 1]
        var c2 = acc[cb + 2]
        var clen = sqrt(c0 * c0 + c1 * c1 + c2 * c2)
        if not isfinite(clen):
            acc[cb + 0] = 1.0 if col == 0 else 0.0
            acc[cb + 1] = 1.0 if col == 1 else 0.0
            acc[cb + 2] = 1.0 if col == 2 else 0.0
        elif clen > 1.0e6:
            var s = 1.0e6 / clen
            acc[cb + 0] = c0 * s
            acc[cb + 1] = c1 * s
            acc[cb + 2] = c2 * s

    var out_m = Mat4()
    for col in range(3):
        var cb = col * 4
        out_m.values[cb + 0] = _clamp_f32_from_f64(acc[cb + 0], -1.0e6, 1.0e6)
        out_m.values[cb + 1] = _clamp_f32_from_f64(acc[cb + 1], -1.0e6, 1.0e6)
        out_m.values[cb + 2] = _clamp_f32_from_f64(acc[cb + 2], -1.0e6, 1.0e6)
        out_m.values[cb + 3] = Float32(0.0)

    var wpx = _clamp_f32_from_f64(acc[12], -3.4e38, 3.4e38)
    var wpy = _clamp_f32_from_f64(acc[13], -3.4e38, 3.4e38)
    var wpz = _clamp_f32_from_f64(acc[14], -3.4e38, 3.4e38)
    out_m.values[12] = wpx
    out_m.values[13] = wpy
    out_m.values[14] = wpz
    out_m.values[15] = Float32(1.0)

    var w_scale = Vec3(
        _clamp_f32_from_f64(wsx, -1.0e6, 1.0e6, Float32(1.0)),
        _clamp_f32_from_f64(wsy, -1.0e6, 1.0e6, Float32(1.0)),
        _clamp_f32_from_f64(wsz, -1.0e6, 1.0e6, Float32(1.0)),
    )
    return GlobalTransform(out_m^, Vec3(wpx, wpy, wpz), world_rot, w_scale)


def _sys_stage_sanitize_transforms(
    world_ptr: Pointer[World, MutAnyOrigin],
    _res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref world = world_ptr[unsafe_offset=0]
    var gt_mask = world.bit_for[GlobalTransform]()
    var entities = world.query_entities(gt_mask)
    for i in range(len(entities)):
        var e = entities[i]
        var gt_opt = world.get_ptr_mut[GlobalTransform](e)
        if not gt_opt:
            continue
        ref gt = gt_opt.value()[unsafe_offset=0]
        if _global_transform_is_safe(gt):
            continue
        gt = _compose_world_transform_f64(world, e)


def _compute_world_matrix(world: World, entity: Entity) -> Mat4:
    return _compose_world_transform_f64(world, entity).matrix.copy()


def _sync_camera_to_world_and_render(
    mut state: StageStateResource,
    mut world: World,
    mut rstate: RenderPluginStateResource,
):
    var eye = _finite_v3(state.cam_rig.world_pos, Vec3(0.0, 2.0, 5.0))
    state.cam_rig.world_pos = eye
    var fwd = _safe_dir_v3(state.cam_rig.forward(), Vec3(0.0, 0.0, 1.0))
    var up = _safe_dir_v3(state.cam_rig.up(), Vec3(0.0, 1.0, 0.0))
    var raw_arm = _finite_f32(state.cam_rig.spring_arm.current_length.value, Float32(8.0))
    var eff_arm = max(Float32(0.35), min(Float32(800.0), raw_arm))
    var target = eye + fwd * eff_arm
    if not _is_finite_v3(target):
        target = _finite_v3(state.cam_target, Vec3(0.0, 0.5, 0.0))
    if not _is_finite_v3(target):
        target = eye
    var safe_rot = state.cam_rig.world_rot if _is_finite_quat(state.cam_rig.world_rot) else Quat.identity()
    state.cam_rig.world_rot = safe_rot
    var safe_fov = max(Float32(15.0), min(Float32(120.0), _finite_f32(state.cam_rig.fov_deg, Float32(55.0))))

    if not state.camera_entity.is_null() and world.is_alive(state.camera_entity):
        var lt_opt = world.get_ptr_mut[LocalTransform](state.camera_entity)
        if lt_opt:
            lt_opt.value()[unsafe_offset=0].translation = eye
            lt_opt.value()[unsafe_offset=0].rotation = safe_rot
        var gt_opt = world.get_ptr_mut[GlobalTransform](state.camera_entity)
        if gt_opt:
            gt_opt.value()[unsafe_offset=0] = GlobalTransform.from_local(
                LocalTransform(eye, safe_rot, Vec3(1.0, 1.0, 1.0))
            )
        var cam_opt = world.get_ptr_mut[CameraComponent](state.camera_entity)
        if cam_opt:
            ref cc = cam_opt.value()[unsafe_offset=0]
            cc.fov_y_deg = safe_fov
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
        safe_fov,
        state.cam_near_z,
        state.cam_far_z,
        state.cam_exposure,
        state.ortho_height,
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
    var lo_x = 0.0
    var lo_y = 0.0
    var lo_z = 0.0
    var hi_x = 0.0
    var hi_y = 0.0
    var hi_z = 0.0
    for i in range(len(state.mesh_bounds)):
        ref mb = state.mesh_bounds[i]
        if not world.is_alive(mb.entity):
            continue
        var m = _compute_world_matrix(world, mb.entity)
        var bmin = mb.local_min
        var bmax = mb.local_max
        var key = mb.entity.to_bits()
        if key in rstate.instance_batches:
            try:
                var bounds = rstate.instance_batches[key].bounds(bmin, bmax)
                bmin = bounds[0]
                bmax = bounds[1]
            except:
                continue
        for cx in range(2):
            var x = Float64(bmin.x if cx == 0 else bmax.x)
            for cy in range(2):
                var y = Float64(bmin.y if cy == 0 else bmax.y)
                for cz in range(2):
                    var z = Float64(bmin.z if cz == 0 else bmax.z)
                    var wx = Float64(m.at(0, 0)) * x + Float64(m.at(0, 1)) * y + Float64(m.at(0, 2)) * z + Float64(m.at(0, 3))
                    var wy = Float64(m.at(1, 0)) * x + Float64(m.at(1, 1)) * y + Float64(m.at(1, 2)) * z + Float64(m.at(1, 3))
                    var wz = Float64(m.at(2, 0)) * x + Float64(m.at(2, 1)) * y + Float64(m.at(2, 2)) * z + Float64(m.at(2, 3))
                    if not (isfinite(wx) and isfinite(wy) and isfinite(wz)):
                        continue
                    var wx = Float64(wp.x)
                    var wy = Float64(wp.y)
                    var wz = Float64(wp.z)
                    if not has_any:
                        lo_x = wx
                        lo_y = wy
                        lo_z = wz
                        hi_x = wx
                        hi_y = wy
                        hi_z = wz
                        has_any = True
                    else:
                        if wx < lo_x:
                            lo_x = wx
                        elif wx > hi_x:
                            hi_x = wx
                        if wy < lo_y:
                            lo_y = wy
                        elif wy > hi_y:
                            hi_y = wy
                        if wz < lo_z:
                            lo_z = wz
                        elif wz > hi_z:
                            hi_z = wz

    var center = Vec3(0.0, 0.5, 0.0)
    var arm = Float32(8.0)
    if has_any:
        var cx_64 = max(-3.4e38, min(3.4e38, lo_x * 0.5 + hi_x * 0.5))
        var cy_64 = max(-3.4e38, min(3.4e38, lo_y * 0.5 + hi_y * 0.5))
        var cz_64 = max(-3.4e38, min(3.4e38, lo_z * 0.5 + hi_z * 0.5))
        var raw_center = Vec3(Float32(cx_64), Float32(cy_64), Float32(cz_64))
        center = _finite_v3(raw_center, Vec3(0.0, 0.5, 0.0))
        var hx_64 = max(0.0, hi_x * 0.5 - lo_x * 0.5)
        var hy_64 = max(0.0, hi_y * 0.5 - lo_y * 0.5)
        var hz_64 = max(0.0, hi_z * 0.5 - lo_z * 0.5)
        state.cam_rig.update(state.dummy_phys, center, Float32(0.0))
        var cam_fwd = _safe_dir_v3(state.cam_rig.forward(), Vec3(0.0, 0.0, 1.0))
        var cam_up = _safe_dir_v3(state.cam_rig.up(), Vec3(0.0, 1.0, 0.0))
        var cam_right = _safe_dir_v3(cam_fwd.cross(cam_up), Vec3(1.0, 0.0, 0.0))
        var ext_x = (
            abs(Float64(cam_right.x)) * hx_64
            + abs(Float64(cam_right.y)) * hy_64
            + abs(Float64(cam_right.z)) * hz_64
        )
        var ext_y = (
            abs(Float64(cam_up.x)) * hx_64
            + abs(Float64(cam_up.y)) * hy_64
            + abs(Float64(cam_up.z)) * hz_64
        )
        var ext_z = (
            abs(Float64(cam_fwd.x)) * hx_64
            + abs(Float64(cam_fwd.y)) * hy_64
            + abs(Float64(cam_fwd.z)) * hz_64
        )
        var safe_pad = Float64(max(Float32(0.5), padding) if isfinite(padding) else Float32(1.15))
        var aspect = Float64(max(1, view_w)) / Float64(max(1, view_h))
        var tan_y = Float64(max(Float32(0.05), tan(state.cam_rig.fov_deg * Float32(0.5) * _DEG_TO_RAD)))
        var tan_x = max(0.05, tan_y * aspect)
        if state.ortho_height > 0:
            state.ortho_height = Float32(max(0.001, min(1e7, 2 * max(ext_y, ext_x / aspect) * safe_pad)))
        var fit_dist = max(ext_y / tan_y, ext_x / tan_x)
        var arm_64 = max(0.8, min(800.0, fit_dist * safe_pad + ext_z))
        arm = Float32(arm_64) if isfinite(arm_64) else Float32(800.0)

    state.cam_target = center
    state.cam_rig.pivot_spring.value = center
    state.cam_rig.pivot_spring.velocity = Vec3()
    state.cam_rig.pivot_initialized = True
    state.cam_rig.spring_arm.target_length = arm
    state.cam_rig.spring_arm.current_length.value = arm
    state.cam_rig.spring_arm.current_length.velocity = Float32(0.0)
    state.cam_rig.update(state.dummy_phys, center, Float32(0.0))
    if not _is_finite_v3(state.cam_rig.world_pos):
        var fb_fwd = _safe_dir_v3(state.cam_rig.forward(), Vec3(0.0, 0.0, 1.0))
        var fb_eye = center - fb_fwd * arm
        state.cam_rig.world_pos = _finite_v3(fb_eye, Vec3(0.0, 2.0, 5.0))
    _sync_camera_to_world_and_render(state, world, rstate)


def _build_particle_emitter(
    preset: String,
    pos: Vec3,
    spawn_count: Int,
    scale: Float32,
    use_vulkan: Bool,
) -> AaaParticleEmitter:
    var p = preset.lower()
    var safe_pos = _finite_v3(pos, Vec3(0.0, 0.0, 0.0))
    var sc = max(Float32(0.05), min(Float32(1000.0), scale)) if isfinite(scale) else Float32(1.0)
    var safe_spawn = max(0, min(8191, spawn_count))
    var safe_gy = safe_pos.y - Float32(2.0)
    if not isfinite(safe_gy):
        safe_gy = safe_pos.y
    if p == "sparks" or p == "spark" or p == "spark_burst" or p == "embers":
        if use_vulkan:
            return AaaParticleEmitter.sparks(
                safe_pos,
                Vec3(0.0, Float32(2.4) * sc, 0.0),
                spawn_count=safe_spawn,
                spread=Float32(4.2) * sc,
                lifetime=Float32(0.85),
                ground_y=safe_gy,
            )
        return AaaParticleEmitter.generic(
            safe_pos,
            Vec3(0.0, Float32(2.2) * sc, 0.0),
            safe_spawn,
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
                safe_pos,
                Vec3(0.0, Float32(0.85) * sc, 0.0),
                spawn_count=safe_spawn,
                size=Float32(0.65) * sc,
                lifetime=Float32(1.05),
            )
        return AaaParticleEmitter.generic(
            safe_pos,
            Vec3(0.0, Float32(0.85) * sc, 0.0),
            safe_spawn,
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
                safe_pos,
                Vec3(0.0, Float32(1.4) * sc, 0.0),
                spawn_count=safe_spawn,
                size=Float32(0.42) * sc,
                lifetime=Float32(0.60),
            )
        return AaaParticleEmitter.generic(
            safe_pos,
            Vec3(0.0, Float32(1.4) * sc, 0.0),
            safe_spawn,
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
                safe_pos,
                Vec3(0.0, Float32(1.8) * sc, 0.0),
                spawn_count=safe_spawn,
                size=Float32(0.14) * sc,
                lifetime=Float32(0.22),
            )
        return AaaParticleEmitter.generic(
            safe_pos,
            Vec3(0.0, Float32(1.6) * sc, 0.0),
            safe_spawn,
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
            safe_pos,
            Vec3(0.0, Float32(1.9) * sc, 0.0),
            safe_spawn,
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
        safe_pos,
        Vec3(0.0, Float32(0.25) * sc, 0.0),
        safe_spawn,
        color=Vec3(1.6, 1.45, 0.65),
        size=Float32(0.07) * sc,
        lifetime=Float32(1.5),
        spawn_radius=Float32(1.4) * sc,
        velocity_spread=Float32(0.6) * sc,
        gravity_scale=Float32(-0.02),
        additive=True,
    )


def _update_mesh_vertices(
    mut mesh_bounds: List[_StageMeshBound], mut dynamic_geometry: Dict[UInt64, Int],
    mut renderer: ScalableRenderer, entity: Entity, mut component: MeshRendererComponent, mesh: NativeMesh,
) -> Bool:
    var id = component.mesh_id
    if id < 0 or id >= len(renderer.cpu_meshes) or len(mesh.positions) == 0:
        return False
    ref old = renderer.cpu_meshes[id]
    if len(mesh.positions) != len(old.positions) or len(mesh.positions) % 3 != 0:
        return False
    if len(mesh.normals) != 0 and len(mesh.normals) != len(mesh.positions):
        return False
    if len(mesh.indices) > 0 and mesh.indices != old.indices:
        return False
    for value in mesh.positions:
        if not isfinite(value):
            return False
    for value in mesh.normals:
        if not isfinite(value):
            return False

    var bounds = _mesh_local_aabb(mesh)
    var center = bounds[0] * Float32(0.5) + bounds[1] * Float32(0.5)
    var radius = (bounds[1] - center).length() + Float32(0.01)
    if not isfinite(radius):
        return False
    var key = entity.to_bits()
    var is_private = dynamic_geometry.get(key, -1) == id
    if is_private:
        if renderer.uses_vulkan() and not renderer.gpu_slot[0].update_sketch_vertices(id, mesh, center, radius):
            return False
        for i in range(len(mesh.positions)):
            old.positions[i] = mesh.positions[i]
        if len(mesh.normals) > 0:
            old.normals.resize(len(mesh.normals), 0.0)
            for i in range(len(mesh.normals)):
                old.normals[i] = mesh.normals[i]
        old.bounds_verts = len(mesh.positions)
        old.bounds_center = center
        old.bounds_radius = radius
    else:
        # An ordinary stage.add shares immutable mesh data between identical instances.
        # Preserve UVs, vertex colours and untouched attributes of that source.
        var owned = old.copy()
        owned.positions = mesh.positions.copy()
        if len(mesh.normals) > 0:
            owned.normals = mesh.normals.copy()
        owned.bounds_verts = 0
        owned.ensure_bounds()
        var private_id = renderer.register_mesh(owned, component.material_id, build_lods=False)
        if private_id < 0 or (renderer.uses_vulkan() and renderer.gpu_slot[0].geom.meshes[private_id].lod_count == 0):
            return False
        component.mesh_id = private_id
        dynamic_geometry[key] = private_id
    for i in range(len(mesh_bounds)):
        if mesh_bounds[i].entity == entity:
            mesh_bounds[i].local_min = bounds[0]
            mesh_bounds[i].local_max = bounds[1]
            break
    return True


def _stage_frame_dispatch(addr: Int):
    ref stage = Pointer[Stage3D, MutAnyOrigin](unsafe_from_address=addr)[]
    stage._frame_cb(stage, stage.dt)
    stage._sync_time_to_renderer()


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

    state.models.update(world, renderer, frame_dt)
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

    state.panel_used_pointer = panel_used
    if inp_opt:
        ref input = inp_opt.value()[unsafe_offset=0].input
        if input.key_pressed(256) and win_opt:  # Escape closes interactive window
            win_opt.value()[unsafe_offset=0].request_close()

        var safe_frame_dt = frame_dt if (isfinite(frame_dt) and frame_dt > Float32(0.0)) else Float32(0.0)
        if safe_frame_dt > Float32(1.0):
            safe_frame_dt = Float32(1.0)

        if not panel_used and state.camera_controls:
            if input.key_pressed(70):  # F -> frame_all()
                _frame_all_state(state, world, rstate, renderer.width, renderer.height)

            var shift_down = input.key_down(340) or input.key_down(344)
            var ctrl_down = input.key_down(341) or input.key_down(345)
            var alt_down = input.key_down(342) or input.key_down(346)

            var dyaw = Float32(0.0)
            var dpitch = Float32(0.0)
            var nav_dt = safe_frame_dt if safe_frame_dt > Float32(0.0) else Float32(1.0 / 60.0)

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
                if state.ortho_height > 0:
                    k_pan = state.ortho_height / Float32(max(1, renderer.height))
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
            if dolly != Float32(1.0) and state.ortho_height > 0:
                state.ortho_height = max(Float32(0.001), min(Float32(1e7), state.ortho_height * dolly))
            elif dolly != Float32(1.0):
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

    var safe_dt = frame_dt if (isfinite(frame_dt) and frame_dt > Float32(0.0)) else Float32(0.0)
    if safe_dt > Float32(1.0):
        safe_dt = Float32(1.0)
    state.cam_rig.update(state.dummy_phys, state.cam_target, safe_dt)
    _sync_camera_to_world_and_render(state, world, rstate)

    var use_vk = renderer.uses_vulkan()
    var safe_dt = frame_dt if (isfinite(frame_dt) and frame_dt > Float32(0.0)) else Float32(0.0)
    if safe_dt > Float32(1.0):
        safe_dt = Float32(1.0)
    for pi in range(len(state.particles)):
        ref entry = state.particles[pi]
        var eff_rate = max(Float32(0.0), min(Float32(500000.0), entry.rate)) if isfinite(entry.rate) else Float32(0.0)
        var spawn_n = 0
        if entry.first_emit:
            entry.first_emit = False
            if eff_rate > Float32(0.0):
                spawn_n = max(1, min(8191, Int(eff_rate + Float32(0.5))))
        elif safe_dt > Float32(0.0) and eff_rate > Float32(0.0):
            var prev_acc = entry.accum if (isfinite(entry.accum) and entry.accum >= Float32(0.0)) else Float32(0.0)
            var next_acc = min(Float32(8191.0), prev_acc + eff_rate * safe_dt)
            spawn_n = max(0, min(8191, Int(next_acc)))
            entry.accum = max(Float32(0.0), next_acc - Float32(spawn_n))
        if spawn_n > 0:
            rstate.extra_particle_emitters.append(
                _build_particle_emitter(entry.preset, entry.pos, spawn_n, entry.scale, use_vk)
            )

    if tw_opt:
        tw_opt.value()[unsafe_offset=0].render(rstate.ui_draw_list, renderer.width, renderer.height)

    # Window/input systems have pumped this frame; extraction and rendering still follow.
    # Consume the callback before calling it, so nested captures cannot dispatch it twice.
    if state.frame_context != 0:
        var addr = state.frame_context
        state.frame_context = 0
        state.frame_dispatch(addr)

    for i in range(len(state.strokes)):
        ref stroke = state.strokes[i]
        var view = StrokeView(_compute_world_matrix(world, stroke.entity), rstate.editor_camera, renderer.height)
        if stroke.view.matches(view):
            continue
        var mr = world.get_ptr_mut[MeshRendererComponent](stroke.entity)
        if mr:
            var mesh = stroke_geometry(stroke.points, stroke.width_px, stroke.tip_width_px, view)
            if _update_mesh_vertices(state.mesh_bounds, state.dynamic_geometry, renderer, stroke.entity, mr.value()[], mesh):
                stroke.view = view^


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


struct Stage3D(Movable, TextureUploadTarget, StagePropStore):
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

        var pack_path = env_value("FLINT_ASSET_PACK")
        if not pack_path:
            pack_path = "assets.flpk"
        if file_size(pack_path) > 0:
            var server = AssetServer(enable_watcher=False)
            if server.mount_flpk(pack_path):
                self.app.insert_resource[AssetServer](server^)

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
        var b_loc = self.app.world.bit_for[LocalTransform]()
        var b_gt = self.app.world.bit_for[GlobalTransform]()
        var b_par = self.app.world.bit_for[Parent]()
        var prop_id = -1
        ref st_post = self.app.schedule.stages[STAGE_POST_UPDATE].systems
        for i in range(len(st_post)):
            if st_post[i].name == "flint.scene.propagate_transforms":
                prop_id = st_post[i].id
                break
        _ = self.app.add_system(
            STAGE_POST_UPDATE,
            "flint.sketch.sanitize_global_transforms",
            _sys_stage_sanitize_transforms,
            reads=b_loc.union(b_par),
            writes=b_gt,
            after_system_id=prop_id,
            exclusive=False,
        )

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
        ref st = s_opt.value()[]
        var e = st.objects.entities_by_handle.get(handle, NULL_ENTITY)
        return e if self.app.world.is_alive(e) else NULL_ENTITY

    def handle_for(self, entity: Entity) -> Int:
        var st = self.app.resources.get_ptr[StageStateResource]()
        if not st or not self.app.world.is_alive(entity):
            return -1
        return st.value()[].objects.handles_by_entity.get(entity.to_bits(), -1)

    def name_of(self, handle: Int) -> String:
        var st = self.app.resources.get_ptr[StageStateResource]()
        if not st or self.entity_of(handle).is_null():
            return String()
        return st.value()[].objects.names.get(handle, String())

    def set_name(mut self, handle: Int, name: String) -> Bool:
        if self.entity_of(handle).is_null():
            return False
        self._state().objects.set_name(handle, name)
        return True

    def find(self, name: String) -> Int:
        """First live object with this name in creation order, or -1."""
        var st = self.app.resources.get_ptr[StageStateResource]()
        if not st or not name:
            return -1
        return st.value()[].objects.find(self.app.world, name)

    def parent_of(self, handle: Int) -> Int:
        var p = self.app.world.get_ptr[Parent](self.entity_of(handle))
        return self.handle_for(p.value()[].entity) if p else -1

    def children(self, handle: Int) -> List[Int]:
        var out = List[Int]()
        var ch = self.app.world.get_ptr[Children](self.entity_of(handle))
        if ch:
            for i in range(ch.value()[].len()):
                var h = self.handle_for(ch.value()[].at(i))
                if h >= 0:
                    out.append(h)
        return out^

    def position(self, handle: Int) -> Vec3:
        var lt = self.app.world.get_ptr[LocalTransform](self.entity_of(handle))
        return lt.value()[].translation if lt else Vec3()

    def rotation(self, handle: Int) -> Vec3:
        """Local pitch/yaw/roll in degrees, equivalent to the orientation passed to set_rot."""
        var lt = self.app.world.get_ptr[LocalTransform](self.entity_of(handle))
        return local_euler_degrees(lt.value()[].rotation) if lt else Vec3()

    def scale(self, handle: Int) -> Vec3:
        var lt = self.app.world.get_ptr[LocalTransform](self.entity_of(handle))
        return lt.value()[].scale if lt else Vec3()

    def world_position(self, handle: Int) -> Vec3:
        var e = self.entity_of(handle)
        return Vec3() if e.is_null() else _compute_world_matrix(self.app.world, e).transform_point(Vec3())

    def visible(self, handle: Int) -> Bool:
        """True when this node and every ancestor is visible."""
        var st = self.app.resources.get_ptr[StageStateResource]()
        return st.value()[].objects.visible(self.app.world, self.entity_of(handle)) if st else False

    def _sync_subtree_visibility(mut self, root: Entity):
        var nodes = collect_subtree(self.app.world, root)
        var st = self.app.resources.get_ptr[StageStateResource]()
        for i in range(len(nodes)):
            var e = nodes[i]
            var show = st.value()[].objects.visible(self.app.world, e)
            var mr = self.app.world.get_ptr_mut[MeshRendererComponent](e)
            if mr:
                mr.value()[].visible = show
            var pt = self.app.world.get_ptr_mut[PointLightComponent](e)
            if pt:
                pt.value()[].enabled = show
            var spot = self.app.world.get_ptr_mut[SpotLightComponent](e)
            if spot:
                spot.value()[].enabled = show

    def set_visible(mut self, handle: Int, value: Bool) -> Bool:
        var e = self.entity_of(handle)
        if e.is_null():
            return False
        self._state().objects.hidden[e.to_bits()] = not value
        self._sync_subtree_visibility(e)
        return True

    def reparent(mut self, handle: Int, new_parent: Int = -1) -> Bool:
        """Keep the local transform. Passing -1 moves the node to the scene root."""
        var e = self.entity_of(handle)
        if e.is_null():
            return False
        if new_parent == -1:
            _ = clear_parent(self.app.world, e)
        elif not set_parent(self.app.world, e, self.entity_of(new_parent)):
            return False
        self._sync_subtree_visibility(e)
        return True

    def remove(mut self, handle: Int) -> Bool:
        var e = self.entity_of(handle)
        if e.is_null():
            return False
        _ = clear_parent(self.app.world, e)
        var nodes = collect_subtree(self.app.world, e)
        ref st = self.app.resources.get_ptr_mut[StageStateResource]().value()[]
        ref batches = self.app.resources.get_ptr_mut[RenderPluginStateResource]().value()[].instance_batches
        for i in range(len(nodes)):
            var bits = nodes[i].to_bits()
            var h = st.objects.handles_by_entity.get(bits, -1)
            if bits in batches:
                try:
                    _ = batches.pop(bits)
                except:
                    pass
            if h >= 0:
                _ = st.model_parts.pop(h, List[Entity]())
                _ = st.objects.entities_by_handle.pop(h, NULL_ENTITY)
                st.objects.set_name(h, "")
                _ = st.objects.handles_by_entity.pop(bits, -1)
            _ = st.objects.hidden.pop(bits, False)
            _ = st.dynamic_geometry.pop(bits, -1)
        var removed = despawn_recursive(self.app.world, e)
        for i in range(len(st.strokes)-1, -1, -1):
            if not self.app.world.is_alive(st.strokes[i].entity):
                _ = st.strokes.pop(i)
        var keep_handles = List[Entity]()
        for i in range(len(st.handles)):
            if self.app.world.is_alive(st.handles[i]):
                keep_handles.append(st.handles[i])
        st.handles = keep_handles^
        var keep_bounds = List[_StageMeshBound]()
        for i in range(len(st.mesh_bounds)):
            if self.app.world.is_alive(st.mesh_bounds[i].entity):
                keep_bounds.append(st.mesh_bounds[i].copy())
        st.mesh_bounds = keep_bounds^
        var renderer = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if renderer:
            st.models.prune(self.app.world, renderer.value()[])
        return removed > 0

    def state_get(self, name: String, default: Float32 = 0.0) -> Float32:
        var st = self.app.resources.get_ptr[StageStateResource]()
        return st.value()[].objects.frame_values.get(name, default) if st else default

    def state_set(mut self, name: String, value: Float32):
        """Named animation value held by the stage across callbacks and successful guest rebuilds."""
        self._state().objects.frame_values[name] = value

    def pointer_x(self) -> Float32:
        var inp = self.app.resources.get_ptr[InputStateResource]()
        var win = self.app.resources.get_ptr[WindowStateResource]()
        if not inp or not inp.value()[].input.has_mouse_position:
            return -1
        var w = win.value()[].width if win else 0
        var ratio = Float32(self.width()) / Float32(w) if w > 0 else Float32(1)
        return inp.value()[].input.last_mouse_x * ratio

    def pointer_y(self) -> Float32:
        var inp = self.app.resources.get_ptr[InputStateResource]()
        var win = self.app.resources.get_ptr[WindowStateResource]()
        if not inp or not inp.value()[].input.has_mouse_position:
            return -1
        var h = win.value()[].height if win else 0
        var ratio = Float32(self.height()) / Float32(h) if h > 0 else Float32(1)
        return inp.value()[].input.last_mouse_y * ratio

    def pointer_clicked(self, button: Int = 0) -> Bool:
        var inp = self.app.resources.get_ptr[InputStateResource]()
        var st = self.app.resources.get_ptr[StageStateResource]()
        if not inp or not st or st.value()[].panel_used_pointer:
            return False
        return inp.value()[].input.mouse_clicked(button)

    def pointer_down(self, button: Int = 0) -> Bool:
        var inp = self.app.resources.get_ptr[InputStateResource]()
        return inp.value()[].input.mouse_down(button) if inp else False

    def key_pressed(self, key: Int) -> Bool:
        var inp = self.app.resources.get_ptr[InputStateResource]()
        return inp.value()[].input.key_pressed(key) if inp else False

    def key_down(self, key: Int) -> Bool:
        var inp = self.app.resources.get_ptr[InputStateResource]()
        return inp.value()[].input.key_down(key) if inp else False

    def pick(self, x: Float32, y: Float32) -> StageHit:
        """Raycast visible sketch meshes at framebuffer-pixel coordinates (top-left origin)."""
        var best = StageHit()
        var width = self.width()
        var height = self.height()
        if not isfinite(x) or not isfinite(y) or x < 0 or x >= Float32(width) or y < 0 or y >= Float32(height):
            return best
        ref st = self.app.resources.get_ptr[StageStateResource]().value()[]
        ref ren = self.app.resources.get_ptr[ScalableRenderer]().value()[]
        ref cam = self.app.resources.get_ptr[RenderPluginStateResource]().value()[].editor_camera
        var fwd = (cam.target - cam.eye).normalized()
        var right = fwd.cross(cam.up).normalized()
        var up = right.cross(fwd).normalized()
        if ren.uses_vulkan():
            # The AAA rasterizer uses the rig's left-handed camera frame. The CPU
            # rasterizer's Camera3D uses its own right-handed, up-hint-aware frame.
            var basis = aaa_camera_basis(fwd)
            right = basis[0]
            up = basis[1]
        var ux = (2*x/Float32(width) - 1) * Float32(width)/Float32(height)
        var uy = 1 - 2*y/Float32(height)
        var offset = right * ux + up * uy
        var origin = cam.eye
        var direction = fwd
        if cam.ortho_height > 0:
            origin = origin + offset * (cam.ortho_height * Float32(0.5))
        else:
            direction = (fwd + offset * tan(cam.fov_y_deg * _DEG_TO_RAD * Float32(0.5))).normalized()
        var cos_view = direction.dot(fwd)
        for i in range(len(st.mesh_bounds)):
            ref b = st.mesh_bounds[i]
            var m = self.app.world.get_ptr[MeshRendererComponent](b.entity)
            if not m or not m.value()[].visible:
                continue
            var id = m.value()[].mesh_id
            if id < 0 or id >= len(ren.cpu_meshes):
                continue
            var matrix = _compute_world_matrix(self.app.world, b.entity)
            var near_t = cam.near_z / cos_view
            var far_t = best.distance if best.hit() else cam.far_z / cos_view
            ref batches = self.app.resources.get_ptr[RenderPluginStateResource]().value()[].instance_batches
            var key = b.entity.to_bits()
            if key in batches:
                try:
                    ref batch = batches[key]
                    for k in range(len(batch.matrices)):
                        var wm = matrix.multiply(batch.matrices[k])
                        var limit = best.distance if best.hit() else far_t
                        if within_pick_bounds(wm, b.local_min, b.local_max, origin, direction, near_t, limit):
                            var had_hit = best.hit()
                            hit_mesh(ren.cpu_meshes[id], wm, origin, direction, near_t, limit, self.handle_for(b.entity), best)
                            if best.hit() and (not had_hit or best.distance < limit):
                                best.instance_index = k
                except:
                    pass
                continue
            if within_pick_bounds(matrix, b.local_min, b.local_max, origin, direction, near_t, far_t):
                hit_mesh(ren.cpu_meshes[id], matrix, origin, direction, near_t, far_t, self.handle_for(b.entity), best)
        return best

    def create_paint_texture(mut self, name: String, canvas: TexCanvas) -> Int:
        """Create a named, editable sRGB texture for a material. Returns its GPU slot, or -1."""
        return self._paint_pixels(name, canvas.pixels, canvas.width, canvas.height, 0, 0, create=True)

    def paint_region(mut self, name: String, x: Int, y: Int, stamp: TexCanvas) -> Bool:
        """Copy a rectangular stamp into an existing paint texture without changing its material slot."""
        return self._paint_pixels(name, stamp.pixels, stamp.width, stamp.height, x, y, create=False) >= 0

    def _paint_pixels(mut self, name: String, pixels: List[UInt32], w: Int, h: Int, x: Int, y: Int, create: Bool) -> Int:
        if not name or w <= 0 or h <= 0 or w > 16384 or h > 16384 or w > 40_000_000 // h or len(pixels) != w*h:
            return -1
        ref ren = self.app.resources.get_ptr_mut[ScalableRenderer]().value()[]
        ref slots = self.app.resources.get_ptr_mut[StageStateResource]().value()[].paint_slots
        var old = slots.get(name)
        if ren.texture_bake.enabled:
            if create and not old:
                var slot = ren.texture_bake.add(pixels, w, h, editable=True)
                if slot >= 0:
                    slots[name] = (slot, UInt64(0))
                return slot
            if not create and old and ren.texture_bake.patch(old.value()[0], x, y, w, h, pixels):
                return old.value()[0]
            return -1
        if not ren.uses_vulkan():
            return -1
        ref gpu = ren.gpu_slot[0]
        var slot = -1
        if old:
            var entry = old.value()
            if entry[0] < len(gpu.bindless_slot_generations) and gpu.bindless_slot_generations[entry[0]] == entry[1]:
                slot = entry[0]
        if create == (slot >= 0):
            return -1
        var rgba = List[UInt8](capacity=w*h*4)
        for c in pixels:
            rgba.append(UInt8(c >> 16))
            rgba.append(UInt8(c >> 8))
            rgba.append(UInt8(c))
            rgba.append(UInt8(c >> 24))
        if create:
            slot = gpu.upload_rgba8_texture(rgba, w, h, max_slot=255, srgb=True)
            if slot >= 0:
                slots[name] = (slot, gpu.bindless_slot_generations[slot])
        elif not gpu.update_rgba8_region(slot, x, y, w, h, rgba):
            return -1
        return slot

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

    def _renew_material_owner(mut self):
        self._stage_uid = _next_stage_uid()
        self._state().stage_uid = self._stage_uid

    def load_texture(mut self, path: String, role: String = "albedo") -> Int:
        """Loads PNG/JPEG color, normal, or packed ORM pixels into a renderer texture slot.
        Color maps use sRGB, data maps use linear sampling. Returns -1 on failure
        or on the untextured Tier-0 renderer.
        """
        if role != "albedo" and role != "normal" and role != "orm":
            return -1
        ref files = self.app.resources.get_ptr_mut[StageStateResource]().value()[].asset_files
        var server = self.app.resources.get_ptr[AssetServer]()
        if server:
            var loc = packed_entry(server.value()[], path, 0)
            if loc[0] >= 0:
                ref renderer = self.app.resources.get_ptr_mut[ScalableRenderer]().value()[]
                return files.load_packed_texture(server.value()[], role, renderer, loc)
        files.track(path)
        if not self.uses_vulkan() and not self.app.resources.get_ptr[ScalableRenderer]().value()[].texture_bake.enabled:
            return -1
        var image = decode_image_auto(read_bytes(path), 4096)
        if not image.valid:
            return -1
        var kind = 0 if role == "albedo" else (1 if role == "normal" else 2)
        return self.upload_procedural_texture(image.pixels, image.width, image.height, kind, srgb=kind == 0)

    def set_shader_parameters(
        mut self, material_id: Int, color: Vec3, values: Vec3, texture: Int = -1,
    ) -> Bool:
        """Change a registered custom material's inputs while keeping its shader program."""
        ref ren = self.app.resources.get_ptr_mut[ScalableRenderer]().value()[]
        if ren.surface_shader_id_for_material(material_id) < 0 or texture < -1 or texture > 254:
            return False
        if texture >= 0 and (not ren.uses_vulkan() or texture >= len(ren.gpu_slot[0].bindless_images)):
            return False
        var asset = ren.materials[material_id].copy()
        asset.base_color = color
        asset.sheen_color = values
        asset.set_albedo_slot(texture)
        ren.update_material_asset_deferred(material_id, asset)
        self._forget_cached_material(material_id)
        return True

    def update_material(mut self, mat: StageMaterial) -> Bool:
        """Edits a shared PBR or glass material in place, including its painted surface and glass optics."""
        if (mat.kind != STAGE_MAT_PBR and mat.kind != STAGE_MAT_GLASS) or mat.mat_id < 0 or mat.mat_stage_uid != self._stage_uid:
            return False
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        var ren_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not st_opt or not ren_opt:
            return False
        ref st = st_opt.value()[unsafe_offset=0]
        ref ren = ren_opt.value()[unsafe_offset=0]
        if mat.mat_id >= len(ren.materials):
            return False
        var resolved = _sketch_material_asset(mat, ren)
        if resolved[1] and ren.uses_vulkan():
            return False
        if mat.kind == STAGE_MAT_GLASS:
            if not ren.update_glass_material_asset_deferred(mat.mat_id, resolved[0], mat.glass_params):
                return False
        else:
            ren.update_material_asset_deferred(mat.mat_id, resolved[0])
            if ren.uses_vulkan():
                ren.gpu_slot[0].set_material_alpha_blend(
                    mat.mat_id, resolved[0].opacity if (resolved[0].flags & MAT_FLAG_ALPHA_BLEND) != 0 else Float32(-1.0)
                )
        # Re-interning the previous descriptor must no longer find this edited slot.
        self._forget_cached_material(mat.mat_id)
        st.material_cache[stage_material_signature(mat)] = mat.mat_id
        return True

    def _forget_cached_material(mut self, material_id: Int):
        ref st = self._state()
        var old_keys = List[UInt64]()
        for kv in st.material_cache.items():
            if kv.value == material_id:
                old_keys.append(kv.key)
        for key in old_keys:
            _ = st.material_cache.pop(key, -1)

    def set_material(mut self, handle: Int, mat: StageMaterial) -> Bool:
        """Rebinds the material of an individual mesh or an imported multi-primitive mesh node."""
        var entity = self.entity_of(handle)
        var component = self.app.world.get_ptr_mut[MeshRendererComponent](entity)
        if not component:
            return False
        var id = self._resolve_material(mat)
        if id < 0:
            return False
        component.value()[unsafe_offset=0].material_id = id
        var st = self.app.resources.get_ptr[StageStateResource]()
        if st:
            ref extra = st.value()[unsafe_offset=0].model_parts
            var parts = extra.get(handle)
            if parts:
                for child in parts.value():
                    var part = self.app.world.get_ptr_mut[MeshRendererComponent](child)
                    if part:
                        part.value()[unsafe_offset=0].material_id = id
        return True

    def load_model(mut self, path: String, parent: Int = -1) -> Int:
        """Instantiates the active scene of a .glb or local .gltf file. Returns its group handle, or -1."""
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        var ren_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not st_opt or not ren_opt or (parent >= 0 and not self.app.world.is_alive(self.entity_of(parent))):
            return -1
        ref st = st_opt.value()[unsafe_offset=0]
        ref ren = ren_opt.value()[unsafe_offset=0]
        var server = self.app.resources.get_ptr[AssetServer]()
        if st.asset_files.watching and (not server or packed_model_entry(server.value()[], path)[0] < 0):
            st.asset_files.track(path, model=True)
        var dependencies = List[String]()
        var slot = st.models.load(path, ren, dependencies, server)
        if st.asset_files.watching and len(dependencies):
            st.asset_files.track_dependencies(path, dependencies)
        if slot < 0:
            return -1
        ref asset = st.models.assets[slot]
        var root = self.group(name=path, parent=parent)
        var instance = ModelInstance(root, self.entity_of(root), asset)
        for node_index in instance.pose.topo_order:
            ref node = instance.pose.nodes[node_index]
            var parent_index = instance.pose.parents[node_index]
            var node_parent = root
            if node_index not in instance.pose.roots:
                if parent_index < 0 or instance.handles[parent_index] < 0:
                    continue
                node_parent = instance.handles[parent_index]
            var handle = self.group(name=node.name, parent=node_parent)
            var entity = self.entity_of(handle)
            instance.handles[node_index] = handle
            instance.entities[node_index] = entity
            var lt = self.app.world.get_ptr_mut[LocalTransform](entity)
            lt.value()[unsafe_offset=0] = node_transform(node)
            for p in range(len(node.mesh_indices)):
                var mi = node.mesh_indices[p]
                if mi < 0 or mi >= len(asset.meshes):
                    continue
                ref source = asset.model.meshes[mi]
                var mat_id = asset.materials[mi]
                var mesh_id = asset.meshes[mi]
                var primitive = entity
                if p > 0:
                    var sub = self.group(name=node.name + "#" + String(p), parent=handle)
                    primitive = self.entity_of(sub)
                    var parts = st.model_parts.pop(handle, List[Entity]())
                    parts.append(primitive)
                    st.model_parts[handle] = parts^
                var skin = node.skin
                var rigged = skin >= 0 and skin < len(instance.pose.skins) and len(source.joints) >= source.vertex_count() * 4 and len(source.weights) >= source.vertex_count() * 4
                if rigged or source.morph_count > 0:
                    if not rigged:
                        skin = -1
                    var entry = ren.add_skinned_mesh(source, mat_id, len(instance.pose.skins[skin].joints)) if rigged else ren.add_morph_mesh(source, mat_id)
                    if entry.mesh_entry.mesh_id < 0 or entry.vertex_count <= 0:
                        instance.release(ren)
                        _ = self.remove(root)
                        return -1
                    mesh_id = entry.mesh_entry.mesh_id
                    instance.skins.append(ModelSkin(entry^, skin, node_index, primitive, List[DualQuat]()))
                _ = self.app.world.insert[MeshRendererComponent](
                    primitive, MeshRendererComponent(mesh_id=mesh_id, material_id=mat_id)
                )
                var bounds = _mesh_local_aabb(source)
                st.mesh_bounds.append(_StageMeshBound(primitive, bounds[0], bounds[1]))
        self._sync_subtree_visibility(instance.root_entity)
        instance.sync_skin(self.app.world, ren)
        st.models.instances.append(instance^)
        return root

    def model_node(self, root: Int, name: String) -> Int:
        """Looks up a named node in this model instance (duplicate names return the first live match)."""
        var st = self.app.resources.get_ptr[StageStateResource]()
        if not st or not self.app.world.is_alive(self.entity_of(root)):
            return -1
        ref models = st.value()[unsafe_offset=0].models
        var i = models.find(root)
        if i < 0:
            return -1
        ref instance = models.instances[i]
        for n in range(len(instance.handles)):
            if instance.pose.nodes[n].name == name and self.app.world.is_alive(instance.entities[n]):
                return instance.handles[n]
        return -1

    def play_clip(mut self, root: Int, name: String, loop: Bool = True) -> Bool:
        """Starts a named GLB animation at time zero for this instance."""
        return self.crossfade_clip(root, name, 0, loop)

    def crossfade_clip(mut self, root: Int, name: String, seconds: Float32, loop: Bool = True) -> Bool:
        """Blend two advancing clips in seconds, including their morph weights."""
        if not isfinite(seconds) or seconds < 0:
            return False
        var st = self.app.resources.get_ptr_mut[StageStateResource]()
        var ren = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not st or not ren or not self.app.world.is_alive(self.entity_of(root)):
            return False
        ref models = st.value()[unsafe_offset=0].models
        var i = models.find(root)
        if i < 0:
            return False
        ref instance = models.instances[i]
        for n in range(len(instance.pose.animations)):
            if instance.pose.animations[n].name == name:
                instance.change_clip(n, loop, seconds, self.app.world, ren.value()[])
                return True
        return False

    def _set_clip_playing(mut self, root: Int, playing: Bool) -> Bool:
        var st = self.app.resources.get_ptr_mut[StageStateResource]()
        if not st or not self.app.world.is_alive(self.entity_of(root)):
            return False
        ref models = st.value()[unsafe_offset=0].models
        var i = models.find(root)
        if i < 0 or models.instances[i].clip < 0:
            return False
        models.instances[i].playing = playing
        return True

    def seek_clip(mut self, root: Int, seconds: Float32) -> Bool:
        """Sample the active clip immediately. Seeking ends any transition and preserves pause."""
        ref models = self._state().models
        var i = models.find(root)
        if not isfinite(seconds) or i < 0 or models.instances[i].clip < 0 or self.entity_of(root).is_null():
            return False
        ref instance = models.instances[i]
        instance.time = max(Float32(0), min(seconds, instance.pose.animations[instance.clip].duration))
        instance.fade_elapsed = instance.fade_duration
        instance.sample(self.app.world, self.app.resources.get_ptr_mut[ScalableRenderer]().value()[])
        return True

    def set_clip_rate(mut self, root: Int, rate: Float32) -> Bool:
        """Set signed clip speed. Negative values play backwards."""
        ref models = self._state().models
        var i = models.find(root)
        if not isfinite(rate) or i < 0 or self.entity_of(root).is_null():
            return False
        models.instances[i].rate = rate
        return True

    def pause_clip(mut self, root: Int) -> Bool:
        return self._set_clip_playing(root, False)

    def resume_clip(mut self, root: Int) -> Bool:
        return self._set_clip_playing(root, True)

    def clip_time(self, root: Int) -> Float32:
        var st = self.app.resources.get_ptr[StageStateResource]()
        if st and self.app.world.is_alive(self.entity_of(root)):
            ref models = st.value()[unsafe_offset=0].models
            var i = models.find(root)
            if i >= 0:
                return models.instances[i].time
        return -1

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
        var resolved = _sketch_material_asset(mat, ren)
        var eff_asset = resolved[0].copy()
        var upload_failed = resolved[1]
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

    def line(mut self, points: List[Vec3], mat: StageMaterial, width: Float32 = 0.025, parent: Int = -1) -> Int:
        """Add a connected, depth-tested polyline. Width is in world units."""
        var mesh = line_geometry(points, width)
        if mesh.vertex_count() == 0:
            return -1
        return self.add(mesh, mat, parent=parent)

    def stroke(
        mut self, points: List[Vec3], mat: StageMaterial, width_px: Float32 = 2.0,
        tip_width_px: Float32 = 1.0, parent: Int = -1,
    ) -> Int:
        """Draw a depth-tested ribbon tapering from width_px to tip_width_px along its world arc length."""
        var cam = self.app.resources.get_ptr[RenderPluginStateResource]().value()[].editor_camera
        var view = StrokeView(_compute_world_matrix(self.app.world, self.entity_of(parent)), cam, self.height())
        var mesh = stroke_geometry(points, width_px, tip_width_px, view)
        if mesh.vertex_count() == 0:
            return -1
        var handle = self.add(mesh, mat, parent=parent, cast_shadows=False)
        if handle >= 0:
            var entity = self.entity_of(handle)
            self._state().strokes.append(StrokePath(entity, points.copy(), width_px, tip_width_px, view^))
        return handle

    def update_stroke(
        mut self, handle: Int, points: List[Vec3], width_px: Float32 = 2.0, tip_width_px: Float32 = 1.0,
    ) -> Bool:
        """Replace the control points and taper of a stroke with the same point count."""
        var entity = self.entity_of(handle)
        ref state = self.app.resources.get_ptr_mut[StageStateResource]().value()[]
        ref ren = self.app.resources.get_ptr_mut[ScalableRenderer]().value()[]
        var cam = self.app.resources.get_ptr[RenderPluginStateResource]().value()[].editor_camera
        for i in range(len(state.strokes)):
            ref stroke = state.strokes[i]
            if stroke.entity != entity:
                continue
            var view = StrokeView(_compute_world_matrix(self.app.world, entity), cam, ren.height)
            var mesh = stroke_geometry(points, width_px, tip_width_px, view)
            var mr = self.app.world.get_ptr_mut[MeshRendererComponent](entity)
            if not mr or not _update_mesh_vertices(state.mesh_bounds, state.dynamic_geometry, ren, entity, mr.value()[], mesh):
                return False
            stroke = StrokePath(entity, points.copy(), width_px, tip_width_px, view^)
            return True
        return False

    def points(mut self, positions: List[Vec3], mat: StageMaterial, size: Float32 = 0.05, parent: Int = -1) -> Int:
        """Add a cloud of world-space markers as one scene object."""
        var mesh = point_geometry(positions, size)
        if mesh.vertex_count() == 0:
            return -1
        return self.add(mesh, mat, parent=parent)

    def update_line(mut self, handle: Int, points: List[Vec3], width: Float32 = 0.025) -> Bool:
        return self.update_geometry(handle, line_geometry(points, width))

    def update_points(mut self, handle: Int, positions: List[Vec3], size: Float32 = 0.05) -> Bool:
        return self.update_geometry(handle, point_geometry(positions, size))

    def update_geometry(mut self, handle: Int, mesh: NativeMesh) -> Bool:
        """Replace positions and optional normals for one fixed-topology object.
        First edit detaches its shared geometry. Later edits retain the CPU/GPU mesh slot."""
        var entity = self.entity_of(handle)
        if entity.is_null() or not self.app.world.is_alive(entity):
            return False
        var mr = self.app.world.get_ptr_mut[MeshRendererComponent](entity)
        var rs = self.app.resources.get_ptr_mut[ScalableRenderer]()
        var ss = self.app.resources.get_ptr_mut[StageStateResource]()
        if not mr or not rs or not ss:
            return False
        ref renderer = rs.value()[unsafe_offset=0]
        ref state = ss.value()[unsafe_offset=0]
        if not _update_mesh_vertices(state.mesh_bounds, state.dynamic_geometry, renderer, entity, mr.value()[], mesh):
            return False
        for i in range(len(state.strokes)):
            if state.strokes[i].entity == entity:
                _ = state.strokes.pop(i)
                break
        return True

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
        var safe_pos = _finite_v3(pos, Vec3(0.0, 0.0, 0.0))
        var safe_rot = _finite_v3(rot_deg, Vec3(0.0, 0.0, 0.0))
        var q = _safe_quat_from_euler_deg(safe_rot, Quat.identity())
        var safe_scale = _safe_scale_v3(scale, Vec3(1.0, 1.0, 1.0))
        var lt = LocalTransform(safe_pos, q, safe_scale)
        var e = self.app.world.spawn()
        _ = self.app.world.insert[LocalTransform](e, lt)
        _ = self.app.world.insert[GlobalTransform](e, GlobalTransform.from_local(lt))

        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        if not st_opt:
            return -1
        ref st = st_opt.value()[unsafe_offset=0]
        var p_ent = self.entity_of(parent)
        if not p_ent.is_null():
            _ = set_parent(self.app.world, e, p_ent)
        return st.objects.append(st.handles, e, name)

    def add(
        mut self,
        mesh: NativeMesh,
        mat: StageMaterial,
        pos: Vec3 = Vec3(0.0, 0.0, 0.0),
        rot_deg: Vec3 = Vec3(0.0, 0.0, 0.0),
        scale: Vec3 = Vec3(1.0, 1.0, 1.0),
        parent: Int = -1,
        cast_shadows: Bool = True,
        name: String = "",
    ) -> Int:
        """Registers `mesh` + `mat`, spawns an entity under optional `parent`, and returns its handle."""
        var mat_id = self._resolve_material(mat)
        var mesh_id = self._resolve_mesh(mesh, mat_id)
        var safe_pos = _finite_v3(pos, Vec3(0.0, 0.0, 0.0))
        var safe_rot = _finite_v3(rot_deg, Vec3(0.0, 0.0, 0.0))
        var q = _safe_quat_from_euler_deg(safe_rot, Quat.identity())
        var safe_scale = _safe_scale_v3(scale, Vec3(1.0, 1.0, 1.0))
        var lt = LocalTransform(safe_pos, q, safe_scale)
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
        var p_ent = self.entity_of(parent)
        if not p_ent.is_null():
            _ = set_parent(self.app.world, e, p_ent)
        if not p_ent.is_null() and not st.objects.visible(self.app.world, p_ent):
            self.app.world.get_ptr_mut[MeshRendererComponent](e).value()[].visible = False
        var bounds = _mesh_local_aabb(mesh)
        st.mesh_bounds.append(_StageMeshBound(e, bounds[0], bounds[1]))
        return st.objects.append(st.handles, e, name)

    def instances(
        mut self, mesh: NativeMesh, mat: StageMaterial, transforms: List[Mat4],
        materials: List[Int] = List[Int](), parent: Int = -1, cast_shadows: Bool = True,
    ) -> Int:
        """One root and shared mesh. Each local matrix can select its own registered material/color."""
        ref ren = self.app.resources.get_ptr[ScalableRenderer]().value()[]
        if not transforms or not valid_instances(transforms, materials, len(ren.materials)):
            return -1
        if mesh.vertex_count() == 0 or mesh.triangle_count() == 0 or (parent >= 0 and self.entity_of(parent).is_null()):
            return -1
        var root = self.add(mesh, mat, parent=parent, cast_shadows=cast_shadows)
        if root >= 0:
            var key = self.entity_of(root).to_bits()
            self.app.resources.get_ptr_mut[RenderPluginStateResource]().value()[].instance_batches[key] = InstanceBatch(transforms, materials)
        return root

    def update_instances(
        mut self, root: Int, first: Int, transforms: List[Mat4], materials: List[Int] = List[Int](),
    ) -> Bool:
        """Update a consecutive range. Omit materials to preserve the existing colors."""
        ref batches = self.app.resources.get_ptr_mut[RenderPluginStateResource]().value()[].instance_batches
        ref ren = self.app.resources.get_ptr[ScalableRenderer]().value()[]
        var key = self.entity_of(root).to_bits()
        if not valid_instances(transforms, materials, len(ren.materials)):
            return False
        try:
            return batches[key].update(first, transforms, materials)
        except:
            return False

    def set_instance_materials(mut self, root: Int, first: Int, materials: List[Int]) -> Bool:
        """Recolor a consecutive range from a registered palette without uploading transforms."""
        ref batches = self.app.resources.get_ptr_mut[RenderPluginStateResource]().value()[].instance_batches
        ref ren = self.app.resources.get_ptr[ScalableRenderer]().value()[]
        var key = self.entity_of(root).to_bits()
        try:
            ref batch = batches[key]
            if first < 0 or first > len(batch.materials) - len(materials):
                return False
            for slot in materials:
                if slot < -1 or slot >= len(ren.materials):
                    return False
            for i in range(len(materials)):
                batch.materials[first+i] = materials[i]
            return True
        except:
            return False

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

        var parent_ent = self.entity_of(parent)
        var has_parent = not parent_ent.is_null()
        var show = not has_parent or st.objects.visible(self.app.world, parent_ent)

        out_handles.reserve(len(placements))
        for i in range(len(placements)):
            ref p = placements[i]
            var safe_pos = _finite_v3(p.pos, Vec3(0.0, 0.0, 0.0))
            var safe_rot = p.rot if _is_finite_quat(p.rot) else Quat.identity()
            var safe_scale = _safe_scale_v3(Vec3(p.scale, p.scale, p.scale), Vec3(1.0, 1.0, 1.0))
            var lt = LocalTransform(safe_pos, safe_rot, safe_scale)
            var e = self.app.world.spawn()
            _ = self.app.world.insert[LocalTransform](e, lt)
            _ = self.app.world.insert[GlobalTransform](e, GlobalTransform.from_local(lt))
            _ = self.app.world.insert[MeshRendererComponent](
                e,
                MeshRendererComponent(
                    mesh_id=mesh_id,
                    material_id=mat_id,
                    cast_shadows=cast_shadows,
                    visible=show,
                ),
            )
            if has_parent:
                _ = set_parent(self.app.world, e, parent_ent)
            st.mesh_bounds.append(_StageMeshBound(e, bounds[0], bounds[1]))
            out_handles.append(st.objects.append(st.handles, e))

        return out_handles^

    def set_pos(mut self, handle: Int, pos: Vec3):
        var e = self.entity_of(handle)
        if e.is_null() or not self.app.world.is_alive(e):
            return
        var lt_opt = self.app.world.get_ptr_mut[LocalTransform](e)
        if lt_opt:
            ref lt = lt_opt.value()[unsafe_offset=0]
            var prev = _finite_v3(lt.translation, Vec3(0.0, 0.0, 0.0))
            lt.translation = _finite_v3(pos, prev)

    def set_rot(mut self, handle: Int, rot_deg: Vec3):
        var e = self.entity_of(handle)
        if e.is_null() or not self.app.world.is_alive(e):
            return
        var lt_opt = self.app.world.get_ptr_mut[LocalTransform](e)
        if lt_opt:
            ref lt = lt_opt.value()[unsafe_offset=0]
            var prev = lt.rotation if _is_finite_quat(lt.rotation) else Quat.identity()
            lt.rotation = _safe_quat_from_euler_deg(rot_deg, prev)

    def set_scale(mut self, handle: Int, scale: Vec3):
        var e = self.entity_of(handle)
        if e.is_null() or not self.app.world.is_alive(e):
            return
        var lt_opt = self.app.world.get_ptr_mut[LocalTransform](e)
        if lt_opt:
            ref lt = lt_opt.value()[unsafe_offset=0]
            var prev = _safe_scale_v3(lt.scale, Vec3(1.0, 1.0, 1.0))
            lt.scale = _safe_scale_v3(scale, prev)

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
        var has_authored_probe = st_opt.value()[].probe_revision > 0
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
                if not has_authored_probe:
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
                if not has_authored_probe:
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

        if has_authored_probe and ren.uses_vulkan():
            ren.gpu_slot[0].upload_ibl_environment(st_opt.value()[].environment_probe)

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
        ref st = st_opt.value()[]
        return st.objects.append(st.handles, e)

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
        ref st = st_opt.value()[]
        return st.objects.append(st.handles, e)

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
        var safe_pos = _finite_v3(pos, Vec3(0.0, 0.0, 0.0))
        var safe_rate = max(Float32(0.0), min(Float32(500000.0), rate)) if isfinite(rate) else Float32(24.0)
        var safe_scale = max(Float32(0.05), min(Float32(1000.0), scale)) if isfinite(scale) else Float32(1.0)
        ref ps = st_opt.value()[unsafe_offset=0].particles
        ps.append(_StageParticleEntry(preset, safe_pos, safe_rate, safe_scale, Float32(0.0), True))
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

    def camera_texture(mut self, view: StageCamera, width: Int, height: Int) -> Int:
        """Create a live secondary view for use as a material texture. Uses Vulkan ray queries or depth-tested rasterization."""
        return self._configure_camera_texture(-1, view, width, height)

    def update_camera_texture(mut self, slot: Int, view: StageCamera, width: Int = 0, height: Int = 0) -> Bool:
        """Move or resize the secondary view in its existing material slot."""
        return slot >= 0 and self._configure_camera_texture(slot, view, width, height) == slot

    def _configure_camera_texture(mut self, slot: Int, view: StageCamera, w: Int, h: Int) -> Int:
        if not self.uses_vulkan() or not isfinite(view.fov_deg) or view.fov_deg <= 0 or view.fov_deg >= 179:
            return -1
        var distance = (view.target-view.eye).length_squared()
        if not isfinite(distance) or distance < 1e-10 or not isfinite(view.ortho_height) or view.ortho_height < 0:
            return -1
        ref ren = self.app.resources.get_ptr_mut[ScalableRenderer]().value()[]
        return ren.gpu_slot[0].configure_camera_feed(slot, CameraFeed(slot, view.eye, view.target, view.fov_deg, view.ortho_height), w, h)

    def add_image_effect(mut self, effect: ImageEffectFn) -> Bool:
        """Run an HDR pixel shader after the preceding effects and before bloom and display mapping."""
        return self._add_image_effect(compile_image_effect(effect))

    def _add_image_effect(mut self, words: List[UInt32]) -> Bool:
        if not self.uses_vulkan():
            return False
        return self.app.resources.get_ptr_mut[ScalableRenderer]().value()[].gpu_slot[0].add_image_effect(words)

    def clear_image_effects(mut self):
        if self.uses_vulkan():
            self.app.resources.get_ptr_mut[ScalableRenderer]().value()[].gpu_slot[0].clear_image_effects()

    def camera_view(self) -> StageCamera:
        var st = self.app.resources.get_ptr[StageStateResource]().value()
        return StageCamera(self.camera_eye(), self.camera_target(), st[].cam_rig.fov_deg, st[].ortho_height)

    def use_camera(mut self, view: StageCamera):
        self.set_camera(view.eye, view.target, view.fov_deg)
        if view.ortho_height > 0:
            _ = self.set_orthographic(view.ortho_height)
        else:
            self.set_perspective(view.fov_deg)

    def set_orthographic(mut self, height: Float32) -> Bool:
        """Switch to parallel projection. Height is the visible vertical span in world units."""
        if not isfinite(height) or height <= 0:
            return False
        self._state().ortho_height = max(Float32(0.001), min(Float32(1e7), height))
        self._sync_camera_now()
        return True

    def set_perspective(mut self, fov_deg: Float32 = 55.0):
        self._state().ortho_height = 0
        self._state().cam_rig.fov_deg = max(Float32(15), min(Float32(120), _finite_f32(fov_deg, 55)))
        self._sync_camera_now()

    def set_camera_controls(mut self, enabled: Bool):
        self._state().camera_controls = enabled

    def set_light(mut self, handle: Int, color: Vec3, intensity: Float32) -> Bool:
        """Edit the emitted radiance of an existing point or spot light."""
        var e = self.entity_of(handle)
        if not self.app.world.is_alive(e) or not _is_finite_v3(color) or not isfinite(intensity):
            return False
        var radiance = _finite_nonneg_v3(color, Vec3()) * max(Float32(0), intensity)
        var point = self.app.world.get_ptr_mut[PointLightComponent](e)
        if point:
            point.value()[].radiance = radiance
            return True
        var spot = self.app.world.get_ptr_mut[SpotLightComponent](e)
        if spot:
            spot.value()[].radiance = radiance
            return True
        return False

    def set_background(mut self, color: Vec3):
        """Use a solid linear RGB background, retaining the environment for reflections."""
        var renderer = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if renderer and _is_finite_v3(color):
            renderer.value()[].solid_background = _finite_nonneg_v3(color, Vec3())

    def use_sky_background(mut self):
        var renderer = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if renderer:
            renderer.value()[].solid_background = Vec3(-1, -1, -1)

    def set_environment_map(mut self, path: String) -> Bool:
        """Bake linear HDR reflections and diffuse irradiance for Vulkan and web export."""
        ref files = self._state().asset_files
        var image = files.read_environment(path, self.app.resources.get_ptr[AssetServer]())
        if not image.valid: return False
        ref renderer = self.app.resources.get_ptr_mut[ScalableRenderer]().value()[]
        var dim = 64
        var levels = 5
        if renderer.uses_vulkan():
            dim = renderer.gpu_slot[0].env_cube_dim
            levels = renderer.gpu_slot[0].env_mip_levels
        var probe = bake_hdr_image_ibl_cubemap_and_sh9(image,dim,levels)
        if renderer.uses_vulkan(): renderer.gpu_slot[0].upload_ibl_environment(probe)
        ref st = self._state()
        st.environment_probe = probe^
        st.probe_revision += 1
        return True

    def set_environment_intensity(mut self, intensity: Float32):
        var env = self.app.world.get_ptr_mut[EnvironmentComponent](self._state().env_entity)
        if env and isfinite(intensity):
            env.value()[].ibl_intensity = max(Float32(0), intensity)

    def set_exposure(mut self, exposure: Float32):
        if not isfinite(exposure):
            return
        var value = max(Float32(0.05), min(Float32(16), exposure))
        self._state().cam_exposure = value
        var env = self.app.world.get_ptr_mut[EnvironmentComponent](self._state().env_entity)
        if env:
            env.value()[].exposure = value
        self._sync_camera_now()

    def set_bloom(mut self, intensity: Float32, threshold: Float32 = 1.0) -> Bool:
        var renderer = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if not renderer or not renderer.value()[].uses_vulkan() or not isfinite(intensity) or not isfinite(threshold):
            return False
        renderer.value()[].gpu_slot[0].bloom_intensity = max(Float32(0), intensity)
        renderer.value()[].gpu_slot[0].bloom_threshold = max(Float32(0), threshold)
        return True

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
        var safe_t = _finite_f32(self.time_sec, Float32(0.0))
        self.time_sec = safe_t
        var rw_opt = self.app.resources.get_ptr_mut[RenderWorld]()
        if rw_opt:
            rw_opt.value()[unsafe_offset=0].scene_time_sec = safe_t
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        if rend_opt:
            ref ren = rend_opt.value()[unsafe_offset=0]
            if len(ren.gpu_slot) > 0:
                ren.gpu_slot[0].image_frame_dt = self.dt
                ren.gpu_slot[0].external_scene_time_sec = safe_t
                ren.gpu_slot[0].scene_time_sec = safe_t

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
        elif step_dt > Float32(10.0):
            step_dt = Float32(10.0)

        var next_time_64 = Float64(_finite_f32(self.time_sec, Float32(0.0))) + Float64(step_dt)
        if not isfinite(next_time_64) or next_time_64 > 1.0e12:
            next_time_64 = 1.0e12
        self.dt = step_dt
        self.time_sec = Float32(next_time_64)
        st_opt.value()[unsafe_offset=0].dt = step_dt
        st_opt.value()[unsafe_offset=0].time_sec = self.time_sec

        if self._has_frame_cb:
            st_opt.value()[].frame_context = Int(Pointer(to=self))
            st_opt.value()[].frame_dispatch = _stage_frame_dispatch

        self._sync_time_to_renderer()
        self.app.step_one_frame(step_dt)
        st_opt.value()[].frame_context = 0
        st_opt.value()[unsafe_offset=0].frame_count += 1

        if not eff_headless:
            var win_opt = self.app.resources.get_ptr[WindowStateResource]()
            if not win_opt or not win_opt.value()[unsafe_offset=0].is_open():
                return False
        return True

    def capture_shot(mut self, out_path: String) -> Bool:
        """Renders and writes a PNG screenshot to `out_path` (`5` TSR subframes on Vulkan, `1` on Tier 0)."""
        return self._capture_at(out_path, 1.0 / 60.0, -1.0)

    def _capture_at(mut self, out_path: String, dt: Float32, sample_time: Float32) -> Bool:
        """Advance once by dt. A nonnegative timeline sample overrides the accumulated stage time."""
        var st_opt = self.app.resources.get_ptr_mut[StageStateResource]()
        var rend_opt = self.app.resources.get_ptr_mut[ScalableRenderer]()
        var render_state = self.app.resources.get_ptr[RenderPluginStateResource]()
        if not st_opt or not rend_opt or not render_state:
            return False
        ref st = st_opt.value()[unsafe_offset=0]
        if not st.camera_explicitly_set:
            self.frame_all()
        if not self.app.started:
            self.app.startup()

        var step_dt = _clamp_f32_from_f64(Float64(dt), 0.0, 10.0)
        var next_time = Float64(_finite_f32(self.time_sec, 0.0)) + Float64(step_dt)
        if isfinite(sample_time) and sample_time >= 0:
            next_time = Float64(sample_time)
        self.dt = step_dt
        self.time_sec = _clamp_f32_from_f64(next_time, 0.0, 1.0e12)
        st.dt = step_dt
        st.time_sec = self.time_sec

        if self._has_frame_cb:
            st_opt.value()[].frame_context = Int(Pointer(to=self))
            st_opt.value()[].frame_dispatch = _stage_frame_dispatch

        self._sync_time_to_renderer()
        ref ren = rend_opt.value()[unsafe_offset=0]
        ref stats = render_state.value()[]
        var previous_frames = stats.rendered_frames
        if ren.uses_vulkan():
            var prev_tsr = ren.gpu_slot[0].tsr_history_weight
            var prev_readback = ren.gpu_slot[0].force_readback
            var prev_commit = ren.gpu_slot[0].commit_image_history
            for sub in range(5):
                ren.gpu_slot[0].commit_image_history = sub == 4
                ren.gpu_slot[0].tsr_history_weight = Float32(0.0) if sub == 0 else Float32(0.80)
                if sub == 4:
                    ren.gpu_slot[0].force_readback = True
                self.app.step_one_frame(step_dt if sub == 0 else Float32(0.0))
                if not stats.last_render_ok:
                    break
            ren.gpu_slot[0].force_readback = prev_readback
            ren.gpu_slot[0].commit_image_history = prev_commit
            ren.gpu_slot[0].tsr_history_weight = prev_tsr
        else:
            self.app.step_one_frame(step_dt)
        st.frame_context = 0
        st.frame_count += 1
        if stats.rendered_frames == previous_frames or not stats.last_render_ok:
            st.shot_written = False
            return False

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
