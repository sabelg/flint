"""ECS Camera Plugin: Virtual Camera Components + Camera Brain Resource (`flint.camera.plugin`, v5).

Games add `CameraPlugin()` to an `EngineApp`, spawn entities with `VirtualCameraComponent`
(priority, mode, follow / lock-on target entities, blend time, orbit params) and read the blended
pose from `CameraBrainResource.brain` (`pos`, `rot`, `fov_deg`, `world_matrix()`). Shake is
event-driven: `CameraBrainResource.add_trauma(x)` or `shake_event(pos, strength, radius)`.

System `flint.camera.brain` (`STAGE_POST_UPDATE`, after transforms) syncs component settings and
target entity `GlobalTransform`s (falling back to `LocalTransform`) into the brain, uses the
`PhysicsWorld` resource for spring-arm occluders when present, and updates the brain with
`FrameTime.delta_seconds`.
"""
from std.collections import Dict, List
from std.math import isfinite, max, min
from flint.app.engine_app import (
    EngineApp,
    EnginePlugin,
    FrameTime,
    Resource,
    Resources,
    STAGE_POST_UPDATE,
)
from flint.assets.json import JsonDocument
from flint.core.jobs import JobPool
from flint.core.math import Vec3, Quat
from flint.core.detmath import det_atan2
from flint.core.serial import BlobReader, BlobWriter, fourcc
from flint.ecs.world import Entity, ParallelCommands, STORAGE_TABLE, World, comp_hash64
from flint.physics.world import PhysicsWorld
from flint.render.aaa_post_tsr import AaaPhysicalCamera
from flint.render.render_world import RenderCameraPacket, RenderWorld, ScalableRenderer
from flint.scene.scene import ComponentRegistry
from flint.scene.sequencer import SequencePlayerComponent
from flint.scene.transform_hierarchy import GlobalTransform, LocalTransform, SerializableComponent
from flint.camera.physical import CameraOpticsPacket, PhysicalCameraModel
from flint.camera.vcam import (
    CAM_BLEND_SMOOTHSTEP,
    VirtualCamera,
    CameraBrain,
    VCAM_FOLLOW,
    VCAM_FIXED,
    VCAM_LOCK_ON,
)


def sync_aaa_physical_camera(
    lens: PhysicalCameraModel, mut aaa_cam: AaaPhysicalCamera, enabled: Bool = True
):
    """Projects canonical `PhysicalCameraModel` optics onto `AaaPhysicalCamera` (v11-E `#096`).

    Eliminates duplicate drifting lens parameters between `CameraRig`/`CameraBrain` and the
    renderer's `AaaPhysicalCamera` so focal length, aperture, shutter, ISO, sensor height,
    focus plane, diaphragm blades, and optical vignetting share one canonical source of truth.
    """
    aaa_cam.focal_length_mm = max(Float32(8.0), lens.focal_length_mm)
    aaa_cam.aperture_fstop = max(Float32(0.7), lens.fstop)
    aaa_cam.shutter_seconds = max(Float32(1.0e-5), lens.shutter_s)
    aaa_cam.iso = max(Float32(10.0), lens.iso)
    aaa_cam.sensor_height_mm = max(Float32(1.0), lens.sensor_height_mm)
    aaa_cam.focus_distance_m = max(Float32(0.15), lens.focus_distance_m)
    aaa_cam.diaphragm_blades = max(5, min(12, lens.aperture_blades))
    aaa_cam.vignette_strength = (
        max(Float32(0.0), min(Float32(1.0), lens.optical_vignette_strength()))
        if enabled
        else Float32(0.0)
    )


def to_aaa_physical_camera(
    lens: PhysicalCameraModel, enabled: Bool = True
) -> AaaPhysicalCamera:
    """Builds an `AaaPhysicalCamera` directly from canonical `PhysicalCameraModel`."""
    var cam = AaaPhysicalCamera()
    sync_aaa_physical_camera(lens, cam, enabled)
    return cam^


def from_aaa_physical_camera(
    aaa_cam: AaaPhysicalCamera, sensor_width_mm: Float32 = Float32(36.0)
) -> PhysicalCameraModel:
    """Converts an `AaaPhysicalCamera` snapshot back into canonical `PhysicalCameraModel`."""
    return PhysicalCameraModel(
        focal_length_mm=aaa_cam.focal_length_mm,
        fstop=aaa_cam.aperture_fstop,
        shutter_s=aaa_cam.shutter_seconds,
        iso=aaa_cam.iso,
        focus_distance_m=aaa_cam.focus_distance_m,
        sensor_width_mm=sensor_width_mm,
        sensor_height_mm=aaa_cam.sensor_height_mm,
        aperture_blades=aaa_cam.diaphragm_blades,
    )


@always_inline
def _cam_f32_s(v: Float32) -> String:
    return String(Float64(v))


def _cam_vec3_json(v: Vec3) -> String:
    return "[" + _cam_f32_s(v.x) + ", " + _cam_f32_s(v.y) + ", " + _cam_f32_s(v.z) + "]"


def _cam_read_vec3_json(doc: JsonDocument, node: Int, fallback: Vec3 = Vec3()) -> Vec3:
    if doc.array_size(node) < 3:
        return fallback
    return Vec3(
        Float32(doc.number(doc.at(node, 0), Float64(fallback.x))),
        Float32(doc.number(doc.at(node, 1), Float64(fallback.y))),
        Float32(doc.number(doc.at(node, 2), Float64(fallback.z))),
    )


struct VirtualCameraComponent(SerializableComponent, ImplicitlyCopyable):
    """Virtual camera shot attached to an entity (FIXED vcams use the entity's own transform)."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.camera.VirtualCameraComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "VirtualCameraComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("VCAM")
    comptime SCHEMA_VERSION: Int = 2

    var priority: Int
    var mode: UInt8
    var enabled: Bool
    var follow_entity: UInt64  # Entity.to_bits(), 0 = none
    var lock_entity: UInt64  # lock-on target, 0 = none
    var blend_in_time: Float32
    var fov_deg: Float32
    var distance: Float32
    var pitch_deg: Float32
    var yaw_deg: Float32
    var look_offset: Vec3
    var follow_yaw_from_target: Bool  # VCAM_FOLLOW: chase the follow entity's facing (rotation yaw)
    var use_physical_lens: Bool
    var lens: PhysicalCameraModel  # v11-E `#096`: canonical lens model shared with CameraBrain & AaaPhysicalCamera
    var focal_length_mm: Float32
    var aperture_fstop: Float32
    var focus_distance_m: Float32
    var shutter_speed_s: Float32
    var iso: Float32
    var sensor_width_mm: Float32
    var dead_zone_radius: Float32
    var look_ahead_time: Float32
    var vcam_id: Int  # brain id (runtime, -1 until registered)

    def __init__(out self, mode: UInt8 = VCAM_FOLLOW, priority: Int = 0, follow_entity: UInt64 = 0):
        self.priority = priority
        self.mode = mode
        self.enabled = True
        self.follow_entity = follow_entity
        self.lock_entity = 0
        self.blend_in_time = 0.5
        self.fov_deg = 65.0
        self.distance = 4.5
        self.pitch_deg = 15.0
        self.yaw_deg = 0.0
        self.look_offset = Vec3(0.0, 1.5, 0.0)
        self.follow_yaw_from_target = True
        self.use_physical_lens = False
        self.lens = PhysicalCameraModel(
            focal_length_mm=Float32(35.0),
            fstop=Float32(2.8),
            shutter_s=Float32(1.0 / 60.0),
            iso=Float32(100.0),
            focus_distance_m=Float32(5.0),
            sensor_width_mm=Float32(36.0),
        )
        self.focal_length_mm = self.lens.focal_length_mm
        self.aperture_fstop = self.lens.fstop
        self.focus_distance_m = self.lens.focus_distance_m
        self.shutter_speed_s = self.lens.shutter_s
        self.iso = self.lens.iso
        self.sensor_width_mm = self.lens.sensor_width_mm
        self.dead_zone_radius = 0.0
        self.look_ahead_time = 0.0
        self.vcam_id = -1

    def set_physical_lens(mut self, lens: PhysicalCameraModel):
        """Sets the canonical `PhysicalCameraModel` and mirrors legacy flat fields for compatibility."""
        self.use_physical_lens = True
        self.lens = lens
        self.focal_length_mm = lens.focal_length_mm
        self.aperture_fstop = lens.fstop
        self.focus_distance_m = lens.focus_distance_m
        self.shutter_speed_s = lens.shutter_s
        self.iso = lens.iso
        self.sensor_width_mm = lens.sensor_width_mm

    def canonical_lens(self) -> PhysicalCameraModel:
        """Returns canonical `PhysicalCameraModel`, incorporating any direct legacy flat-field edits."""
        var out = self.lens
        out.focal_length_mm = max(Float32(4.0), self.focal_length_mm)
        out.fstop = max(Float32(0.7), self.aperture_fstop)
        out.focus_distance_m = max(Float32(0.05), self.focus_distance_m)
        out.shutter_s = max(Float32(1.0e-5), self.shutter_speed_s)
        out.iso = max(Float32(25.0), self.iso)
        out.sensor_width_mm = max(Float32(1.0), self.sensor_width_mm)
        return out

    def write_bin(self, mut out: BlobWriter):
        var l = self.canonical_lens()
        out.integer(self.priority)
        out.u8(self.mode)
        out.boolean(self.enabled)
        out.u64(self.follow_entity)
        out.u64(self.lock_entity)
        out.f32(self.blend_in_time)
        out.f32(self.fov_deg)
        out.f32(self.distance)
        out.f32(self.pitch_deg)
        out.f32(self.yaw_deg)
        out.vec3(self.look_offset)
        out.boolean(self.follow_yaw_from_target)
        out.boolean(self.use_physical_lens)
        out.f32(l.focal_length_mm)
        out.f32(l.fstop)
        out.f32(l.focus_distance_m)
        out.f32(l.shutter_s)
        out.f32(l.iso)
        out.f32(l.sensor_width_mm)
        out.f32(self.dead_zone_radius)
        out.f32(self.look_ahead_time)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        var prio = reader.integer()
        var mode = reader.u8()
        var en = reader.boolean()
        var fol = reader.u64()
        var lck = reader.u64()
        var bt = reader.f32()
        var fov = reader.f32()
        var dist = reader.f32()
        var pitch = reader.f32()
        var yaw = reader.f32()
        var loff = reader.vec3()
        var fyaw = reader.boolean()
        if reader.failed:
            raise Error("VirtualCameraComponent: truncated blob")
        var out = Self(mode, prio, fol)
        out.enabled = en
        out.lock_entity = lck
        out.blend_in_time = bt
        out.fov_deg = fov
        out.distance = dist
        out.pitch_deg = pitch
        out.yaw_deg = yaw
        out.look_offset = loff
        out.follow_yaw_from_target = fyaw
        if version >= 2:
            out.use_physical_lens = reader.boolean()
            var fl = reader.f32()
            var ap = reader.f32()
            var fd = reader.f32()
            var ss = reader.f32()
            var iso = reader.f32()
            var sw = reader.f32()
            out.dead_zone_radius = reader.f32()
            out.look_ahead_time = reader.f32()
            if reader.failed:
                raise Error("VirtualCameraComponent: truncated v2 blob")
            out.lens = PhysicalCameraModel(
                focal_length_mm=fl,
                fstop=ap,
                shutter_s=ss,
                iso=iso,
                focus_distance_m=fd,
                sensor_width_mm=sw,
            )
            out.focal_length_mm = fl
            out.aperture_fstop = ap
            out.focus_distance_m = fd
            out.shutter_speed_s = ss
            out.iso = iso
            out.sensor_width_mm = sw
        out.vcam_id = -1
        return out

    def write_json(self) -> String:
        var l = self.canonical_lens()
        return (
            "{\"priority\": " + String(self.priority)
            + ", \"mode\": " + String(Int(self.mode))
            + ", \"enabled\": " + ("true" if self.enabled else "false")
            + ", \"follow_entity\": " + String(self.follow_entity)
            + ", \"lock_entity\": " + String(self.lock_entity)
            + ", \"blend_in_time\": " + _cam_f32_s(self.blend_in_time)
            + ", \"fov_deg\": " + _cam_f32_s(self.fov_deg)
            + ", \"distance\": " + _cam_f32_s(self.distance)
            + ", \"pitch_deg\": " + _cam_f32_s(self.pitch_deg)
            + ", \"yaw_deg\": " + _cam_f32_s(self.yaw_deg)
            + ", \"look_offset\": " + _cam_vec3_json(self.look_offset)
            + ", \"follow_yaw_from_target\": " + ("true" if self.follow_yaw_from_target else "false")
            + ", \"use_physical_lens\": " + ("true" if self.use_physical_lens else "false")
            + ", \"focal_length_mm\": " + _cam_f32_s(l.focal_length_mm)
            + ", \"aperture_fstop\": " + _cam_f32_s(l.fstop)
            + ", \"focus_distance_m\": " + _cam_f32_s(l.focus_distance_m)
            + ", \"shutter_speed_s\": " + _cam_f32_s(l.shutter_s)
            + ", \"iso\": " + _cam_f32_s(l.iso)
            + ", \"sensor_width_mm\": " + _cam_f32_s(l.sensor_width_mm)
            + ", \"dead_zone_radius\": " + _cam_f32_s(self.dead_zone_radius)
            + ", \"look_ahead_time\": " + _cam_f32_s(self.look_ahead_time)
            + "}"
        )

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var prio = doc.integer(doc.object_get(node, "priority"), 0)
        var mode = UInt8(max(0, doc.integer(doc.object_get(node, "mode"), Int(VCAM_FOLLOW))))
        var fol = UInt64(max(0, doc.integer(doc.object_get(node, "follow_entity"), 0)))
        var out = Self(mode, prio, fol)
        out.enabled = doc.boolean(doc.object_get(node, "enabled"), True)
        out.lock_entity = UInt64(max(0, doc.integer(doc.object_get(node, "lock_entity"), 0)))
        out.blend_in_time = Float32(doc.number(doc.object_get(node, "blend_in_time"), 0.5))
        out.fov_deg = Float32(doc.number(doc.object_get(node, "fov_deg"), 65.0))
        out.distance = Float32(doc.number(doc.object_get(node, "distance"), 4.5))
        out.pitch_deg = Float32(doc.number(doc.object_get(node, "pitch_deg"), 15.0))
        out.yaw_deg = Float32(doc.number(doc.object_get(node, "yaw_deg"), 0.0))
        out.look_offset = _cam_read_vec3_json(doc, doc.object_get(node, "look_offset"), Vec3(0.0, 1.5, 0.0))
        out.follow_yaw_from_target = doc.boolean(doc.object_get(node, "follow_yaw_from_target"), True)
        out.use_physical_lens = doc.boolean(doc.object_get(node, "use_physical_lens"), False)
        var fl = Float32(doc.number(doc.object_get(node, "focal_length_mm"), 35.0))
        var ap = Float32(doc.number(doc.object_get(node, "aperture_fstop"), 2.8))
        var fd = Float32(doc.number(doc.object_get(node, "focus_distance_m"), 5.0))
        var ss = Float32(doc.number(doc.object_get(node, "shutter_speed_s"), 1.0 / 60.0))
        var iso = Float32(doc.number(doc.object_get(node, "iso"), 100.0))
        var sw = Float32(doc.number(doc.object_get(node, "sensor_width_mm"), 36.0))
        out.lens = PhysicalCameraModel(
            focal_length_mm=fl,
            fstop=ap,
            shutter_s=ss,
            iso=iso,
            focus_distance_m=fd,
            sensor_width_mm=sw,
        )
        out.focal_length_mm = fl
        out.aperture_fstop = ap
        out.focus_distance_m = fd
        out.shutter_speed_s = ss
        out.iso = iso
        out.sensor_width_mm = sw
        out.dead_zone_radius = Float32(doc.number(doc.object_get(node, "dead_zone_radius"), 0.0))
        out.look_ahead_time = Float32(doc.number(doc.object_get(node, "look_ahead_time"), 0.0))
        out.vcam_id = -1
        return out


struct CameraBrainResource(Resource, Movable):
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.camera.CameraBrainResource")
    var brain: CameraBrain
    var optics: CameraOpticsPacket
    var aaa_camera: AaaPhysicalCamera  # v11-E `#096`: synced directly from `brain.lens`
    var entity_to_vcam: Dict[UInt64, Int]
    var fallback_world: PhysicsWorld
    var was_physical_lens: Bool
    var enable_bokeh_dof: Bool
    var motion_blur_shutter: Float32

    def __init__(out self):
        self.brain = CameraBrain()
        self.optics = CameraOpticsPacket()
        self.aaa_camera = to_aaa_physical_camera(self.brain.lens, False)
        self.entity_to_vcam = Dict[UInt64, Int]()
        self.fallback_world = PhysicsWorld()
        self.was_physical_lens = False
        self.enable_bokeh_dof = False
        self.motion_blur_shutter = Float32(0.0)

    def sync_canonical_lens(mut self):
        """Projects `self.brain.lens` onto `self.aaa_camera` so both share one lens source."""
        sync_aaa_physical_camera(
            self.brain.lens, self.aaa_camera, self.brain.has_physical_lens
        )

    def add_trauma(mut self, amount: Float32):
        self.brain.add_trauma(amount)

    def shake_event(mut self, pos: Vec3, strength: Float32, radius: Float32):
        self.brain.shake_event(pos, strength, radius)


def _entity_pose(world: World, bits: UInt64) -> Tuple[Bool, Vec3, Quat]:
    if bits == 0:
        return (False, Vec3(), Quat())
    var e = Entity.from_bits(bits)
    if not world.is_alive(e):
        return (False, Vec3(), Quat())
    var gt = world.get_ptr[GlobalTransform](e)
    if gt:
        return (True, gt.value()[unsafe_offset=0].translation, gt.value()[unsafe_offset=0].rotation)
    var lt = world.get_ptr[LocalTransform](e)
    if lt:
        return (True, lt.value()[unsafe_offset=0].translation, lt.value()[unsafe_offset=0].rotation)
    return (False, Vec3(), Quat())


def _sys_camera_brain(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref world = world_ptr[unsafe_offset=0]
    ref resources = res_ptr[unsafe_offset=0]
    var st_opt = resources.get_ptr_mut[CameraBrainResource]()
    if not st_opt:
        return
    ref st = st_opt.value()[unsafe_offset=0]

    var dt = Float32(1.0 / 60.0)
    var ft_opt = resources.get_ptr[FrameTime]()
    if ft_opt:
        var d = ft_opt.value()[unsafe_offset=0].delta_seconds
        if isfinite(d) and d >= Float32(0.0):
            dt = d

    var mask = world.bit_for[VirtualCameraComponent]()
    var ents = world.query_entities(mask)
    var seen = List[UInt64]()
    for i in range(len(ents)):
        var e = ents[i]
        var vc_opt = world.get_ptr_mut[VirtualCameraComponent](e)
        if not vc_opt:
            continue
        ref vc = vc_opt.value()[unsafe_offset=0]
        var bits = e.to_bits()
        seen.append(bits)
        var found = st.entity_to_vcam.get(bits)
        var vid: Int
        if found:
            vid = found.value()
        else:
            var nv = VirtualCamera(vc.mode, vc.priority, vc.blend_in_time)
            nv.rig.yaw_deg = vc.yaw_deg
            vid = st.brain.add_vcam(nv^)
            st.entity_to_vcam[bits] = vid
        vc.vcam_id = vid
        var bi = st.brain.index_of(vid)
        if bi < 0:
            continue
        st.brain.set_priority(vid, vc.priority)
        st.brain.set_enabled(vid, vc.enabled)
        ref cam = st.brain.vcams[bi]
        cam.mode = vc.mode
        cam.blend_in_time = vc.blend_in_time
        cam.fov_deg = vc.fov_deg
        cam.rig.spring_arm.target_length = vc.distance
        cam.rig.pitch_deg = vc.pitch_deg
        cam.rig.look_offset = vc.look_offset
        cam.rig.dead_zone_radius = vc.dead_zone_radius
        cam.rig.look_ahead_time = vc.look_ahead_time
        cam.lock_distance = vc.distance
        if vc.use_physical_lens:
            cam.set_physical_lens(vc.canonical_lens())
        else:
            cam.use_physical_lens = False
        var own = _entity_pose(world, bits)
        if vc.mode == VCAM_FIXED and own[0]:
            cam.fixed_pos = own[1]
            cam.fixed_rot = own[2]
        var fol = _entity_pose(world, vc.follow_entity)
        if fol[0]:
            cam.follow_target = fol[1]
            if vc.follow_yaw_from_target:
                var f = fol[2].rotate(Vec3(0.0, 0.0, 1.0))
                cam.follow_yaw_deg = det_atan2(f.x, f.z) * Float32(57.29577951)
        var lk = _entity_pose(world, vc.lock_entity)
        cam.has_lock_target = lk[0] and vc.mode == VCAM_LOCK_ON
        if lk[0]:
            cam.lock_target = lk[1]

    # Drop vcams whose entity lost the component / despawned
    var stale = List[UInt64]()
    for item in st.entity_to_vcam.items():
        var keep = False
        for k in range(len(seen)):
            if seen[k] == item.key:
                keep = True
                break
        if not keep:
            stale.append(item.key)
    for k in range(len(stale)):
        try:
            var vid = st.entity_to_vcam.pop(stale[k])
            st.brain.remove_vcam(vid)
        except:
            pass

    # Bridge active `SequencePlayerComponent` `SEQ_TRACK_CAMERA_CUT` outputs directly into `CameraBrain`
    var seq_mask = world.bit_for[SequencePlayerComponent]()
    var seq_ents = world.query_entities(seq_mask)
    var seq_found = False
    var best_seq_prio = -2147483647
    var best_eye = Vec3()
    var best_target = Vec3()
    var best_fov = Float32(52.0)
    var best_blend = Float32(0.0)
    var best_curve = CAM_BLEND_SMOOTHSTEP
    var best_target_vcam = -1
    for si in range(len(seq_ents)):
        var sp_opt = world.get_ptr[SequencePlayerComponent](seq_ents[si])
        if not sp_opt:
            continue
        ref sp = sp_opt.value()[unsafe_offset=0]
        if sp.has_camera and sp.cam_priority >= best_seq_prio:
            seq_found = True
            best_seq_prio = sp.cam_priority
            best_eye = sp.cam_eye
            best_target = sp.cam_target
            best_fov = sp.cam_fov_deg
            best_blend = sp.cam_blend_sec
            best_curve = sp.cam_blend_curve
            best_target_vcam = sp.cam_target_vcam_id
    if seq_found:
        var target_idx = st.brain.index_of(best_target_vcam) if best_target_vcam >= 0 else -1
        if target_idx >= 0:
            if st.brain.sequencer_active:
                st.brain.clear_sequencer_cut()
            st.brain.set_enabled(best_target_vcam, True)
            st.brain.set_priority(best_target_vcam, best_seq_prio)
            st.brain.vcams[target_idx].blend_in_time = max(Float32(0.0), best_blend)
            st.brain.vcams[target_idx].blend_curve = best_curve
            st.brain.sequencer_cuts_applied += 1
        else:
            _ = st.brain.apply_sequencer_cut(
                best_eye, best_target, best_fov, best_blend, best_seq_prio, best_curve
            )
    elif st.brain.sequencer_active:
        st.brain.clear_sequencer_cut()

    var pw_opt = resources.get_ptr[PhysicsWorld]()
    if pw_opt:
        st.brain.update(pw_opt.value()[unsafe_offset=0], dt)
    else:
        st.brain.update(st.fallback_world, dt)

    var has_enabled_vcam = False
    for vi in range(len(st.brain.vcams)):
        if st.brain.vcams[vi].enabled:
            has_enabled_vcam = True
            break
    if not has_enabled_vcam:
        st.brain.active_id = -1

    # Sync active blended CameraBrain pose & full PhysicalCameraModel optics into CameraBrainResource, AaaPhysicalCamera & RenderWorld
    if st.brain.active_id >= 0:
        st.optics = CameraOpticsPacket.from_lens(
            st.brain.lens, st.brain.has_physical_lens, dt
        )
        st.sync_canonical_lens()
        if st.brain.has_physical_lens:
            st.enable_bokeh_dof = st.optics.coc_scale_mm > Float32(0.0)
            st.motion_blur_shutter = st.optics.shutter_angle_deg / Float32(360.0)
            st.was_physical_lens = True
            var sr_opt = resources.get_ptr_mut[ScalableRenderer]()
            if sr_opt:
                ref sr = sr_opt.value()[unsafe_offset=0]
                if len(sr.gpu_slot) > 0:
                    sync_aaa_physical_camera(st.brain.lens, sr.gpu_slot[0].camera_lens, True)
                    sr.gpu_slot[0].enable_bokeh_dof = st.enable_bokeh_dof
                    sr.gpu_slot[0].motion_blur_shutter = st.motion_blur_shutter
        else:
            st.optics.use_physical_lens = False
            st.optics.coc_scale_mm = Float32(0.0)
            st.optics.shutter_angle_deg = Float32(0.0)
            st.optics.vignette_intensity = Float32(0.0)
            st.enable_bokeh_dof = False
            st.motion_blur_shutter = Float32(0.0)
            if st.was_physical_lens:
                st.was_physical_lens = False
                var sr_opt = resources.get_ptr_mut[ScalableRenderer]()
                if sr_opt:
                    ref sr = sr_opt.value()[unsafe_offset=0]
                    if len(sr.gpu_slot) > 0:
                        sync_aaa_physical_camera(st.brain.lens, sr.gpu_slot[0].camera_lens, False)
                        sr.gpu_slot[0].enable_bokeh_dof = False
                        sr.gpu_slot[0].motion_blur_shutter = Float32(0.0)
        var rw_opt = resources.get_ptr_mut[RenderWorld]()
        if rw_opt:
            var eye = st.brain.pos
            var fwd = st.brain.rot.rotate(Vec3(0.0, 0.0, 1.0))
            if fwd.length_squared() < Float32(1.0e-6):
                fwd = Vec3(0.0, 0.0, 1.0)
            var up = st.brain.rot.rotate(Vec3(0.0, 1.0, 0.0)).normalized()
            if up.length_squared() < Float32(1.0e-6):
                up = Vec3(0.0, 1.0, 0.0)
            var fov = st.brain.fov_deg if (isfinite(st.brain.fov_deg) and st.brain.fov_deg > Float32(1.0)) else Float32(65.0)
            ref prev_cam = rw_opt.value()[unsafe_offset=0].camera
            var eff_exposure = (
                st.brain.lens.exposure_scale()
                if st.brain.has_physical_lens
                else prev_cam.exposure
            )
            rw_opt.value()[unsafe_offset=0].camera = RenderCameraPacket(
                eye,
                eye + fwd.normalized() * Float32(10.0),
                up,
                fov,
                prev_cam.near_z,
                prev_cam.far_z,
                eff_exposure,
                prev_cam.ortho_height,
                st.optics,
            )
    else:
        # Reset optics, blend/shake/override, and renderer physical-lens state cleanly when no vcam is active (#096)
        st.brain.blending = False
        st.brain.blend_t = Float32(0.0)
        st.brain.blend_duration = Float32(0.0)
        st.brain.trauma = Float32(0.0)
        st.brain.has_physical_lens = False
        st.brain.blend_stack.clear()
        st.optics = CameraOpticsPacket()
        st.enable_bokeh_dof = False
        st.motion_blur_shutter = Float32(0.0)
        if st.was_physical_lens:
            st.was_physical_lens = False
            var sr_opt = resources.get_ptr_mut[ScalableRenderer]()
            if sr_opt:
                ref sr = sr_opt.value()[unsafe_offset=0]
                if len(sr.gpu_slot) > 0:
                    sync_aaa_physical_camera(st.brain.lens, sr.gpu_slot[0].camera_lens, False)
                    sr.gpu_slot[0].enable_bokeh_dof = False
                    sr.gpu_slot[0].motion_blur_shutter = Float32(0.0)
        var rw_opt = resources.get_ptr_mut[RenderWorld]()
        if rw_opt:
            rw_opt.value()[unsafe_offset=0].camera.optics = st.optics


def _has_camera_system(app: EngineApp, stage: Int, name: StaticString) -> Bool:
    ref sys = app.schedule.stages[stage].systems
    for i in range(len(sys)):
        if sys[i].name == name:
            return True
    return False


def register_camera_components(mut world: World):
    _ = world.register_component[VirtualCameraComponent]()


def register_camera_codecs(mut reg: ComponentRegistry):
    """Registers `VirtualCameraComponent` binary/JSON codecs on `ComponentRegistry`."""
    reg.register[VirtualCameraComponent]()


struct CameraPlugin(EnginePlugin, Copyable, ImplicitlyCopyable, Movable):
    """Registers `VirtualCameraComponent`, `CameraBrainResource`, and the `flint.camera.brain` system."""

    def __init__(out self):
        pass

    def build(self, mut app: EngineApp):
        register_camera_components(app.world)
        if not app.resources.has[CameraBrainResource]():
            app.insert_resource[CameraBrainResource](CameraBrainResource())
        var b_vc = app.world.bit_for[VirtualCameraComponent]()
        var b_gt = app.world.bit_for[GlobalTransform]()
        var b_lt = app.world.bit_for[LocalTransform]()
        var b_seq = app.world.bit_for[SequencePlayerComponent]()
        if not _has_camera_system(app, STAGE_POST_UPDATE, "flint.camera.brain"):
            var cam_r_reads = List[UInt64]()
            cam_r_reads.append(FrameTime.RESOURCE_ID)
            cam_r_reads.append(PhysicsWorld.RESOURCE_ID)
            var cam_r_writes = List[UInt64]()
            cam_r_writes.append(CameraBrainResource.RESOURCE_ID)
            cam_r_writes.append(RenderWorld.RESOURCE_ID)
            cam_r_writes.append(ScalableRenderer.RESOURCE_ID)
            _ = app.add_system(
                STAGE_POST_UPDATE,
                "flint.camera.brain",
                _sys_camera_brain,
                reads=b_gt.union(b_lt).union(b_seq),
                writes=b_vc,
                exclusive=False,
                res_reads=cam_r_reads,
                res_writes=cam_r_writes,
            )
