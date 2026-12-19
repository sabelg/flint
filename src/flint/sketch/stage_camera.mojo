"""Stage3D Camera Sync, Orbit/WASD Navigation & World-Bounds Framing (`flint.sketch.stage_camera`).

Extracted from `flint.sketch.stage` to keep the stage facade modular. Provides:
- `StageMeshBound`: per-entity local AABB tracked for world-space framing
- `global_transform_is_safe`, `compose_world_transform_f64`, `compute_world_matrix`:
  overflow/NaN-safe Float64 hierarchy transform composition
- `sync_camera_to_world_and_render`: publishes sanitized camera pose to ECS `CameraComponent` and `RenderPluginStateResource`
- `frame_all_camera`: computes tight world AABB across meshes and instance batches and frames the orbit camera
- `set_camera_pose`: positions and aims the orbit camera from `eye` toward `target`
- `handle_camera_navigation`: interactive LMB orbit, MMB/Shift+LMB pan, wheel/Alt+RMB dolly, WASD/QE target pan, and F auto-frame
"""
from std.collections import List
from std.math import abs, isfinite, max, min, sqrt, tan
from flint.camera.rig import CameraRig
from flint.core.detmath import det_atan2
from flint.core.math import Mat4, Quat, Vec3
from flint.ecs.world import Entity, World
from flint.physics.world import PhysicsWorld
from flint.platform.input import InputState
from flint.render.plugin import CameraComponent, RenderPluginStateResource
from flint.render.render_world import RenderCameraPacket
from flint.scene.transform_hierarchy import GlobalTransform, LocalTransform, Parent

comptime _DEG_TO_RAD: Float32 = 0.017453292519943295
comptime _RAD_TO_DEG: Float32 = 57.29577951308232


@fieldwise_init
struct StageMeshBound(Copyable, Movable):
    var entity: Entity
    var local_min: Vec3
    var local_max: Vec3


@always_inline
def clamp_f32_from_f64(v: Float64, lo: Float64, hi: Float64, fallback: Float32 = 0.0) -> Float32:
    if not isfinite(v):
        return fallback
    return Float32(max(lo, min(hi, v)))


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
def _safe_dir_v3(v: Vec3, fallback: Vec3) -> Vec3:
    if not _is_finite_v3(v):
        return fallback
    var l2 = v.length_squared()
    if not isfinite(l2) or l2 <= Float32(1e-8):
        return fallback
    var d = v.normalized()
    return d if _is_finite_v3(d) else fallback


@always_inline
def global_transform_is_safe(gt: GlobalTransform) -> Bool:
    """Returns True if every entry of `gt` is finite and within bounded basis scale limits."""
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


def compose_world_transform_f64(world: World, entity: Entity) -> GlobalTransform:
    """Composes an entity's ancestor chain in Float64 to guard against Float32 overflow/NaN."""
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
        out_m.values[cb + 0] = clamp_f32_from_f64(acc[cb + 0], -1.0e6, 1.0e6)
        out_m.values[cb + 1] = clamp_f32_from_f64(acc[cb + 1], -1.0e6, 1.0e6)
        out_m.values[cb + 2] = clamp_f32_from_f64(acc[cb + 2], -1.0e6, 1.0e6)
        out_m.values[cb + 3] = Float32(0.0)

    var wpx = clamp_f32_from_f64(acc[12], -3.4e38, 3.4e38)
    var wpy = clamp_f32_from_f64(acc[13], -3.4e38, 3.4e38)
    var wpz = clamp_f32_from_f64(acc[14], -3.4e38, 3.4e38)
    out_m.values[12] = wpx
    out_m.values[13] = wpy
    out_m.values[14] = wpz
    out_m.values[15] = Float32(1.0)

    var w_scale = Vec3(
        clamp_f32_from_f64(wsx, -1.0e6, 1.0e6, Float32(1.0)),
        clamp_f32_from_f64(wsy, -1.0e6, 1.0e6, Float32(1.0)),
        clamp_f32_from_f64(wsz, -1.0e6, 1.0e6, Float32(1.0)),
    )
    return GlobalTransform(out_m^, Vec3(wpx, wpy, wpz), world_rot, w_scale)


def compute_world_matrix(world: World, entity: Entity) -> Mat4:
    """Computes the Float64-guarded world 4x4 matrix of `entity`."""
    return compose_world_transform_f64(world, entity).matrix.copy()


def sync_camera_to_world_and_render(
    mut cam_rig: CameraRig,
    cam_target: Vec3,
    cam_near_z: Float32,
    cam_far_z: Float32,
    ortho_height: Float32,
    cam_exposure: Float32,
    camera_entity: Entity,
    mut world: World,
    mut rstate: RenderPluginStateResource,
):
    """Publishes the current `CameraRig` pose into ECS `CameraComponent` and `RenderPluginStateResource`."""
    var eye = _finite_v3(cam_rig.world_pos, Vec3(0.0, 2.0, 5.0))
    cam_rig.world_pos = eye
    var fwd = _safe_dir_v3(cam_rig.forward(), Vec3(0.0, 0.0, 1.0))
    var up = _safe_dir_v3(cam_rig.up(), Vec3(0.0, 1.0, 0.0))
    var raw_arm = _finite_f32(cam_rig.spring_arm.current_length.value, Float32(8.0))
    var eff_arm = max(Float32(0.35), min(Float32(800.0), raw_arm))
    var target = eye + fwd * eff_arm
    if not _is_finite_v3(target):
        target = _finite_v3(cam_target, Vec3(0.0, 0.5, 0.0))
    if not _is_finite_v3(target):
        target = eye
    var safe_rot = cam_rig.world_rot if _is_finite_quat(cam_rig.world_rot) else Quat.identity()
    cam_rig.world_rot = safe_rot
    var safe_fov = max(Float32(15.0), min(Float32(120.0), _finite_f32(cam_rig.fov_deg, Float32(55.0))))

    if not camera_entity.is_null() and world.is_alive(camera_entity):
        var lt_opt = world.get_ptr_mut[LocalTransform](camera_entity)
        if lt_opt:
            lt_opt.value()[unsafe_offset=0].translation = eye
            lt_opt.value()[unsafe_offset=0].rotation = safe_rot
        var gt_opt = world.get_ptr_mut[GlobalTransform](camera_entity)
        if gt_opt:
            gt_opt.value()[unsafe_offset=0] = GlobalTransform.from_local(
                LocalTransform(eye, safe_rot, Vec3(1.0, 1.0, 1.0))
            )
        var cam_opt = world.get_ptr_mut[CameraComponent](camera_entity)
        if cam_opt:
            ref cc = cam_opt.value()[unsafe_offset=0]
            cc.fov_y_deg = safe_fov
            cc.near_z = cam_near_z
            cc.far_z = cam_far_z
            cc.exposure = cam_exposure
            cc.look_target_offset = Vec3(0.0, 0.0, 1.0)

    rstate.editor_camera_override = True
    rstate.has_editor_camera = True
    rstate.editor_camera = RenderCameraPacket(
        eye,
        target,
        up,
        safe_fov,
        cam_near_z,
        cam_far_z,
        cam_exposure,
        ortho_height,
    )


def frame_all_camera(
    mut cam_rig: CameraRig,
    mut dummy_phys: PhysicsWorld,
    mut cam_target: Vec3,
    mut ortho_height: Float32,
    mut camera_explicitly_set: Bool,
    cam_near_z: Float32,
    cam_far_z: Float32,
    cam_exposure: Float32,
    camera_entity: Entity,
    mesh_bounds: List[StageMeshBound],
    mut world: World,
    mut rstate: RenderPluginStateResource,
    view_w: Int,
    view_h: Int,
    padding: Float32 = 1.15,
):
    """Auto-frames the orbit camera around the world AABB of all scene meshes and instance batches."""
    camera_explicitly_set = True
    var has_any = False
    var lo_x = 0.0
    var lo_y = 0.0
    var lo_z = 0.0
    var hi_x = 0.0
    var hi_y = 0.0
    var hi_z = 0.0
    for i in range(len(mesh_bounds)):
        ref mb = mesh_bounds[i]
        if not world.is_alive(mb.entity):
            continue
        var m = compute_world_matrix(world, mb.entity)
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
        cam_rig.update(dummy_phys, center, Float32(0.0))
        var cam_fwd = _safe_dir_v3(cam_rig.forward(), Vec3(0.0, 0.0, 1.0))
        var cam_up = _safe_dir_v3(cam_rig.up(), Vec3(0.0, 1.0, 0.0))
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
        var tan_y = Float64(max(Float32(0.05), tan(cam_rig.fov_deg * Float32(0.5) * _DEG_TO_RAD)))
        var tan_x = max(0.05, tan_y * aspect)
        if ortho_height > 0:
            ortho_height = Float32(max(0.001, min(1e7, 2 * max(ext_y, ext_x / aspect) * safe_pad)))
        var fit_dist = max(ext_y / tan_y, ext_x / tan_x)
        var arm_64 = max(0.8, min(800.0, fit_dist * safe_pad + ext_z))
        arm = Float32(arm_64) if isfinite(arm_64) else Float32(800.0)

    cam_target = center
    cam_rig.pivot_spring.value = center
    cam_rig.pivot_spring.velocity = Vec3()
    cam_rig.pivot_initialized = True
    cam_rig.spring_arm.target_length = arm
    cam_rig.spring_arm.current_length.value = arm
    cam_rig.spring_arm.current_length.velocity = Float32(0.0)
    cam_rig.update(dummy_phys, center, Float32(0.0))
    if not _is_finite_v3(cam_rig.world_pos):
        var fb_fwd = _safe_dir_v3(cam_rig.forward(), Vec3(0.0, 0.0, 1.0))
        var fb_eye = center - fb_fwd * arm
        cam_rig.world_pos = _finite_v3(fb_eye, Vec3(0.0, 2.0, 5.0))
    sync_camera_to_world_and_render(
        cam_rig, cam_target, cam_near_z, cam_far_z, ortho_height, cam_exposure, camera_entity, world, rstate
    )


def set_camera_pose(
    mut cam_rig: CameraRig,
    mut dummy_phys: PhysicsWorld,
    mut cam_target: Vec3,
    mut camera_explicitly_set: Bool,
    cam_near_z: Float32,
    cam_far_z: Float32,
    ortho_height: Float32,
    cam_exposure: Float32,
    camera_entity: Entity,
    mut world: World,
    mut rstate: RenderPluginStateResource,
    eye: Vec3,
    target: Vec3,
    fov_deg: Float32 = 55.0,
):
    """Positions and aims the orbit camera from `eye` toward `target` with finite guards."""
    var prev_eye = cam_rig.world_pos if _is_finite_v3(cam_rig.world_pos) else Vec3(0.0, 2.0, 5.0)
    var prev_tgt = cam_target if _is_finite_v3(cam_target) else Vec3(0.0, 0.0, 0.0)
    var safe_eye = _finite_v3(eye, prev_eye)
    var safe_target = _finite_v3(target, prev_tgt)
    camera_explicitly_set = True
    cam_target = safe_target
    var safe_fov = max(Float32(15.0), min(Float32(120.0), fov_deg)) if isfinite(fov_deg) else Float32(55.0)
    var d = safe_target - safe_eye
    var raw_len = d.length()
    var dist = max(Float32(0.35), raw_len) if isfinite(raw_len) else Float32(5.0)
    var fwd = _safe_dir_v3(d, Vec3(0.0, 0.0, 1.0)) if (isfinite(raw_len) and raw_len > Float32(1e-5)) else Vec3(0.0, 0.0, 1.0)
    var horiz = sqrt(max(Float32(1e-8), fwd.x * fwd.x + fwd.z * fwd.z))
    cam_rig.yaw_deg = det_atan2(fwd.x, fwd.z) * _RAD_TO_DEG
    cam_rig.pitch_deg = det_atan2(-fwd.y, horiz) * _RAD_TO_DEG
    cam_rig.fov_deg = safe_fov
    cam_rig.look_offset = Vec3(0.0, 0.0, 0.0)
    cam_rig.shoulder_offset = Vec3()
    cam_rig.pivot_spring.value = safe_target
    cam_rig.pivot_spring.velocity = Vec3()
    cam_rig.pivot_initialized = True
    cam_rig.spring_arm.target_length = dist
    cam_rig.spring_arm.current_length.value = dist
    cam_rig.spring_arm.current_length.velocity = Float32(0.0)
    cam_rig.fly_pos = safe_eye
    cam_rig.update(dummy_phys, safe_target, Float32(0.0))
    sync_camera_to_world_and_render(
        cam_rig, cam_target, cam_near_z, cam_far_z, ortho_height, cam_exposure, camera_entity, world, rstate
    )


def handle_camera_navigation(
    input: InputState,
    mut cam_rig: CameraRig,
    mut dummy_phys: PhysicsWorld,
    mut cam_target: Vec3,
    mut ortho_height: Float32,
    mut camera_explicitly_set: Bool,
    cam_near_z: Float32,
    cam_far_z: Float32,
    cam_exposure: Float32,
    camera_entity: Entity,
    mesh_bounds: List[StageMeshBound],
    mut world: World,
    mut rstate: RenderPluginStateResource,
    view_w: Int,
    view_h: Int,
    safe_frame_dt: Float32,
):
    """Handles interactive orbit, pan, dolly, WASD/QE navigation, and F-to-frame controls."""
    if input.key_pressed(70):  # F -> frame_all()
        frame_all_camera(
            cam_rig,
            dummy_phys,
            cam_target,
            ortho_height,
            camera_explicitly_set,
            cam_near_z,
            cam_far_z,
            cam_exposure,
            camera_entity,
            mesh_bounds,
            world,
            rstate,
            view_w,
            view_h,
        )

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
    var arm = max(Float32(0.35), cam_rig.spring_arm.target_length)

    # Pan: MMB or Shift+LMB
    var panning = input.mouse_down(2) or (shift_down and input.mouse_down(0))
    if panning:
        var cam_fwd = cam_rig.forward()
        var cam_up = cam_rig.up()
        var cam_right = cam_fwd.cross(cam_up).normalized()
        var k_pan = arm * Float32(2.0) * tan(cam_rig.fov_deg * Float32(0.5) * _DEG_TO_RAD) / Float32(max(1, view_h))
        if ortho_height > 0:
            k_pan = ortho_height / Float32(max(1, view_h))
        var pan = (cam_right * (-dx) + cam_up * dy) * k_pan
        if isfinite(pan.x) and isfinite(pan.y) and isfinite(pan.z):
            cam_target = cam_target + pan
            cam_rig.pivot_spring.value = cam_target
            cam_rig.pivot_spring.velocity = Vec3()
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
    if dolly != Float32(1.0) and ortho_height > 0:
        ortho_height = max(Float32(0.001), min(Float32(1e7), ortho_height * dolly))
    elif dolly != Float32(1.0):
        var new_arm = max(Float32(0.35), min(Float32(800.0), arm * dolly))
        cam_rig.spring_arm.target_length = new_arm
        cam_rig.spring_arm.current_length.value = new_arm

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
            var f_xz = cam_rig.forward()
            f_xz = Vec3(f_xz.x, Float32(0.0), f_xz.z)
            if f_xz.length_squared() > Float32(1e-6):
                f_xz = f_xz.normalized()
            else:
                f_xz = Vec3(0.0, 0.0, -1.0)
            var r_xz = f_xz.cross(Vec3(0.0, 1.0, 0.0)).normalized()
            var speed = max(Float32(2.0), arm * Float32(0.85))
            var delta_p = (f_xz * move_f + r_xz * move_r + Vec3(0.0, 1.0, 0.0) * move_u) * (speed * nav_dt)
            cam_target = cam_target + delta_p
            cam_rig.pivot_spring.value = cam_target
            cam_rig.pivot_spring.velocity = Vec3()

    if dyaw != Float32(0.0) or dpitch != Float32(0.0):
        cam_rig.rotate_orbit(dyaw, dpitch)
