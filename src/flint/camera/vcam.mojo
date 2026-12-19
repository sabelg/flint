"""Virtual Cameras, Priority Blending, Lock-On Framing & Event-Driven Shake (`flint.camera.vcam`, v5).

Game-facing camera layer usable without Studio:
- `VirtualCamera`: a shot with `priority`, `enabled`, `blend_in_time` and one rig mode:
  `VCAM_FOLLOW` (orbit-follow whose yaw lazily tracks `follow_yaw_deg`, spring-arm occluders),
  `VCAM_ORBIT` (input-driven orbit via `rig.rotate_orbit`), `VCAM_FIXED` (static position, optional
  look-at), `VCAM_LOCK_ON` (frames `follow_target` + `lock_target` from behind the player with
  spring-arm occlusion) and `VCAM_FIRST_PERSON`. Orbit/follow modes reuse `CameraRig` + `SpringArm`.
- `CameraBrain`: picks the highest-priority enabled vcam (latest activation wins ties), blends
  position/rotation/FOV from the previous output with smoothstep easing over the new vcam's
  `blend_in_time`, and applies deterministic `trauma^2` Perlin shake fed by `add_trauma` or
  positional `shake_event(pos, strength, radius)` calls.
"""
from std.collections import List
from std.math import sqrt, min, max, isfinite, floor
from flint.core.math import Vec3, Quat, Mat4
from flint.core.transform import trs
from flint.core.detmath import det_sin, det_cos, det_atan2
from flint.physics.filter import CAT_STATIC, CAT_TERRAIN, CollisionFilter
from flint.physics.world import PhysicsWorld
from flint.camera.physical import PhysicalCameraModel
from flint.camera.spline_sequencer import DroneSplinePath
from flint.camera.rig import (
    CameraRig,
    SpringArm,
    CAM_MODE_FIRST_PERSON,
    CAM_MODE_ORBIT_FOLLOW,
    CAM_MODE_RAIL_DOLLY,
    _look_rotation,
    _det_perlin_1d,
)

comptime VCAM_FOLLOW: UInt8 = 0
comptime VCAM_ORBIT: UInt8 = 1
comptime VCAM_FIXED: UInt8 = 2
comptime VCAM_LOCK_ON: UInt8 = 3
comptime VCAM_FIRST_PERSON: UInt8 = 4
comptime VCAM_RAIL_DOLLY: UInt8 = 5
comptime VCAM_DRONE_SPLINE: UInt8 = 6

# Camera blend curve types (aligned with `.flseq` shot blend curves)
comptime CAM_BLEND_CUT: UInt8 = 0
comptime CAM_BLEND_LINEAR: UInt8 = 1
comptime CAM_BLEND_SMOOTHSTEP: UInt8 = 2
comptime CAM_BLEND_EASE_IN: UInt8 = 3
comptime CAM_BLEND_EASE_OUT: UInt8 = 4
comptime CAM_BLEND_CUBIC_IN_OUT: UInt8 = 5

comptime _VC_DEG_TO_RAD: Float32 = 0.01745329252


@always_inline
def eval_camera_blend_curve(t: Float32, curve: UInt8) -> Float32:
    """Evaluates a `.flseq` / `CameraBrain` blend ease curve on `[0, 1]`."""
    var x = max(Float32(0.0), min(Float32(1.0), t)) if isfinite(t) else Float32(1.0)
    if curve == CAM_BLEND_CUT:
        return Float32(1.0) if x > Float32(0.0) else Float32(0.0)
    if curve == CAM_BLEND_LINEAR:
        return x
    if curve == CAM_BLEND_EASE_IN:
        return x * x * x
    if curve == CAM_BLEND_EASE_OUT:
        var u = Float32(1.0) - x
        return Float32(1.0) - u * u * u
    if curve == CAM_BLEND_CUBIC_IN_OUT:
        if x < Float32(0.5):
            return Float32(4.0) * x * x * x
        var u = Float32(-2.0) * x + Float32(2.0)
        return Float32(1.0) - u * u * u * Float32(0.5)
    return x * x * (Float32(3.0) - Float32(2.0) * x)


def _lerp_physical_lens(
    a: PhysicalCameraModel, b: PhysicalCameraModel, w: Float32
) -> PhysicalCameraModel:
    var t = max(Float32(0.0), min(Float32(1.0), w)) if isfinite(w) else Float32(1.0)
    var out = b
    out.focal_length_mm = max(Float32(4.0), a.focal_length_mm + (b.focal_length_mm - a.focal_length_mm) * t)
    out.fstop = max(Float32(0.7), a.fstop + (b.fstop - a.fstop) * t)
    out.max_aperture_fstop = max(Float32(0.7), a.max_aperture_fstop + (b.max_aperture_fstop - a.max_aperture_fstop) * t)
    out.shutter_s = max(Float32(1.0e-5), a.shutter_s + (b.shutter_s - a.shutter_s) * t)
    out.iso = max(Float32(25.0), a.iso + (b.iso - a.iso) * t)
    out.sensor_width_mm = max(Float32(1.0), a.sensor_width_mm + (b.sensor_width_mm - a.sensor_width_mm) * t)
    out.sensor_height_mm = max(Float32(1.0), a.sensor_height_mm + (b.sensor_height_mm - a.sensor_height_mm) * t)
    out.focus_distance_m = max(Float32(0.05), a.focus_distance_m + (b.focus_distance_m - a.focus_distance_m) * t)
    out.exposure_compensation_ev = a.exposure_compensation_ev + (b.exposure_compensation_ev - a.exposure_compensation_ev) * t
    out.aperture_blades = a.aperture_blades if t < Float32(0.5) else b.aperture_blades
    out.blade_curvature = max(Float32(0.0), min(Float32(1.0), a.blade_curvature + (b.blade_curvature - a.blade_curvature) * t))
    return out


struct VirtualCamera(Copyable, Movable):
    var id: Int
    var priority: Int
    var mode: UInt8
    var enabled: Bool
    var blend_in_time: Float32
    var blend_curve: UInt8
    var fov_deg: Float32
    var use_physical_lens: Bool
    var rig: CameraRig
    var follow_target: Vec3
    var follow_yaw_deg: Float32  # target heading for VCAM_FOLLOW
    var yaw_follow_rate: Float32  # 1/s exponential yaw catch-up
    var lock_target: Vec3
    var has_lock_target: Bool
    var lock_distance: Float32
    var lock_pitch_deg: Float32
    var lock_framing_bias: Float32  # 0 = look at player pivot, 1 = look at lock target
    var fixed_pos: Vec3
    var fixed_look_at_target: Bool
    var fixed_rot: Quat
    var activation_serial: Int
    var pos: Vec3
    var rot: Quat

    def __init__(out self, mode: UInt8 = VCAM_FOLLOW, priority: Int = 0, blend_in_time: Float32 = 0.5):
        self.id = -1
        self.priority = priority
        self.mode = mode
        self.enabled = True
        self.blend_in_time = max(Float32(0.0), blend_in_time)
        self.blend_curve = CAM_BLEND_SMOOTHSTEP
        self.fov_deg = 65.0
        self.use_physical_lens = False
        var rig_mode = (
            CAM_MODE_FIRST_PERSON
            if mode == VCAM_FIRST_PERSON
            else (
                CAM_MODE_RAIL_DOLLY
                if (mode == VCAM_RAIL_DOLLY or mode == VCAM_DRONE_SPLINE)
                else CAM_MODE_ORBIT_FOLLOW
            )
        )
        self.rig = CameraRig(rig_mode)
        self.rig.trauma_decay = 10.0  # shake lives in the brain
        self.follow_target = Vec3()
        self.follow_yaw_deg = 0.0
        self.yaw_follow_rate = 4.0
        self.lock_target = Vec3()
        self.has_lock_target = False
        self.lock_distance = 4.5
        self.lock_pitch_deg = 18.0
        self.lock_framing_bias = 0.4
        self.fixed_pos = Vec3(0.0, 3.0, -6.0)
        self.fixed_look_at_target = True
        self.fixed_rot = Quat()
        self.activation_serial = 0
        self.pos = Vec3()
        self.rot = Quat()

    @staticmethod
    def fixed(pos: Vec3, priority: Int = 0, look_at_target: Bool = True) -> VirtualCamera:
        var v = VirtualCamera(VCAM_FIXED, priority)
        v.fixed_pos = pos
        v.fixed_look_at_target = look_at_target
        return v^

    def set_physical_lens(mut self, lens: PhysicalCameraModel):
        """Configures physical optics on this virtual camera and synchronizes vertical FOV."""
        self.rig.set_physical_lens(lens)
        self.fov_deg = self.rig.lens.fov_y_deg()
        self.use_physical_lens = True

    def set_drone_spline(
        mut self,
        path: DroneSplinePath,
        speed: Float32 = Float32(1.0),
        looping: Bool = True,
    ):
        """Binds a `DroneSplinePath` to this virtual camera (`VCAM_DRONE_SPLINE`)."""
        self.mode = VCAM_DRONE_SPLINE
        self.rig.mode = CAM_MODE_RAIL_DOLLY
        self.rig.set_drone_spline(path, speed=speed, looping=looping)

    def solve(mut self, world: PhysicsWorld, dt: Float32):
        var safe_dt = Float32(0.0) if (not isfinite(dt) or dt < Float32(0.0)) else min(dt, Float32(1.0))
        if self.use_physical_lens:
            self.fov_deg = self.rig.lens.fov_y_deg()
        if self.mode == VCAM_FIXED:
            self.pos = self.fixed_pos
            if self.fixed_look_at_target:
                var look = self.follow_target + self.rig.look_offset
                self.rot = _look_rotation(look - self.pos)
            else:
                self.rot = self.fixed_rot
            return
        if self.mode == VCAM_LOCK_ON and self.has_lock_target:
            var pivot = self.follow_target + self.rig.look_offset
            var to_t = self.lock_target - self.follow_target
            to_t.y = 0.0
            var lt = to_t.length()
            var dir = to_t * (Float32(1.0) / lt) if lt > Float32(1.0e-4) else Vec3(0.0, 0.0, 1.0)
            var pr = self.lock_pitch_deg * _VC_DEG_TO_RAD
            var arm = (-dir * det_cos(pr) + Vec3(0.0, det_sin(pr), 0.0)).normalized()
            self.rig.spring_arm.target_length = max(Float32(0.5), self.lock_distance)
            self.pos = self.rig.spring_arm.resolve(world, pivot, arm, safe_dt, self.rig.ignore_body_id)
            var bias = max(Float32(0.0), min(Float32(1.0), self.lock_framing_bias))
            var look = pivot + (self.lock_target + Vec3(0.0, self.rig.look_offset.y * Float32(0.6), 0.0) - pivot) * bias
            self.rot = _look_rotation(look - self.pos)
            # keep orbit yaw aligned so un-locking does not snap
            self.rig.yaw_deg = _yaw_of(dir)
            return
        if self.mode == VCAM_FOLLOW:
            var diff = self.follow_yaw_deg - self.rig.yaw_deg
            diff -= Float32(360.0) * floor((diff + Float32(180.0)) / Float32(360.0))
            var k = min(Float32(1.0), self.yaw_follow_rate * safe_dt)
            self.rig.rotate_orbit(diff * k, 0.0)
        self.rig.update(world, self.follow_target, safe_dt)
        self.pos = self.rig.unshaken_pos
        self.rot = self.rig.unshaken_rot
        if self.mode == VCAM_DRONE_SPLINE and not self.use_physical_lens:
            self.fov_deg = self.rig.fov_deg


def _yaw_of(dir: Vec3) -> Float32:
    return det_atan2(dir.x, dir.z) * Float32(57.29577951)


@always_inline
def _smoothstep01(t: Float32) -> Float32:
    var x = max(Float32(0.0), min(Float32(1.0), t))
    return x * x * (Float32(3.0) - Float32(2.0) * x)


@fieldwise_init
struct CameraBlendEntry(Copyable, ImplicitlyCopyable, Movable):
    """Single active layer in `CameraBrain.blend_stack` for multi-slot A->B->C optical blends."""
    var from_vcam_id: Int
    var fallback_pos: Vec3
    var fallback_rot: Quat
    var fallback_fov: Float32
    var fallback_lens: PhysicalCameraModel
    var elapsed: Float32
    var duration: Float32
    var curve: UInt8


struct CameraBrain(Copyable, Movable):
    var vcams: List[VirtualCamera]
    var next_id: Int
    var active_id: Int
    var activation_counter: Int
    var blending: Bool
    var blend_t: Float32
    var blend_duration: Float32
    var blend_curve: UInt8
    var blend_from_pos: Vec3
    var blend_from_rot: Quat
    var blend_from_fov: Float32
    var blend_from_lens: PhysicalCameraModel
    var blend_stack: List[CameraBlendEntry]
    var has_output: Bool

    # Event-driven trauma shake
    var trauma: Float32
    var trauma_decay: Float32
    var shake_freq_hz: Float32
    var max_shake_offset: Vec3
    var max_shake_deg: Vec3
    var shake_time: Float32
    var shake_seed: UInt64

    # Output pose & physical optics
    var pos: Vec3
    var rot: Quat
    var fov_deg: Float32
    var lens: PhysicalCameraModel
    var has_physical_lens: Bool
    var unshaken_pos: Vec3
    var unshaken_rot: Quat
    # Live cinematic sequencer cut vcam bridge
    var sequencer_vcam_id: Int
    var sequencer_active: Bool
    var sequencer_cuts_applied: Int

    def __init__(out self):
        self.vcams = List[VirtualCamera]()
        self.next_id = 1
        self.active_id = -1
        self.activation_counter = 0
        self.blending = False
        self.blend_t = 0.0
        self.blend_duration = 0.0
        self.blend_curve = CAM_BLEND_SMOOTHSTEP
        self.blend_from_pos = Vec3()
        self.blend_from_rot = Quat()
        self.blend_from_fov = 65.0
        self.blend_from_lens = PhysicalCameraModel()
        self.blend_stack = List[CameraBlendEntry]()
        self.has_output = False
        self.trauma = 0.0
        self.trauma_decay = 1.2
        self.shake_freq_hz = 18.0
        self.max_shake_offset = Vec3(0.18, 0.18, 0.10)
        self.max_shake_deg = Vec3(4.5, 4.5, 3.0)
        self.shake_time = 0.0
        self.shake_seed = 0x2545F4914F6CDD1D
        self.pos = Vec3()
        self.rot = Quat()
        self.fov_deg = 65.0
        self.lens = PhysicalCameraModel()
        self.has_physical_lens = False
        self.unshaken_pos = Vec3()
        self.unshaken_rot = Quat()
        self.sequencer_vcam_id = -1
        self.sequencer_active = False
        self.sequencer_cuts_applied = 0

    def apply_sequencer_cut(
        mut self,
        eye: Vec3,
        target: Vec3,
        fov_deg: Float32,
        blend_time: Float32 = Float32(0.0),
        priority: Int = 1000,
        blend_curve: UInt8 = CAM_BLEND_SMOOTHSTEP,
    ) -> Int:
        """Registers or updates the dedicated high-priority cinematic sequencer vcam so
        `SequencePlayerComponent` `SEQ_TRACK_CAMERA_CUT` outputs actively drive `CameraBrain`."""
        var idx = self.index_of(self.sequencer_vcam_id) if self.sequencer_vcam_id >= 0 else -1
        if idx < 0:
            var svc = VirtualCamera(VCAM_FIXED, priority, max(Float32(0.0), blend_time))
            svc.enabled = True
            self.sequencer_vcam_id = self.add_vcam(svc^)
            idx = self.index_of(self.sequencer_vcam_id)
        var safe_fov = fov_deg if (isfinite(fov_deg) and fov_deg > Float32(5.0)) else Float32(52.0)
        var look_dir = target - eye
        var rot = (
            _look_rotation(look_dir)
            if look_dir.length_squared() > Float32(1.0e-6)
            else Quat.identity()
        )
        self.set_priority(self.sequencer_vcam_id, priority)
        self.set_enabled(self.sequencer_vcam_id, True)
        ref cam = self.vcams[idx]
        cam.mode = VCAM_FIXED
        cam.fixed_pos = eye
        cam.fixed_rot = rot
        cam.follow_target = target
        cam.fixed_look_at_target = True
        cam.fov_deg = safe_fov
        cam.blend_in_time = max(Float32(0.0), blend_time)
        cam.blend_curve = blend_curve
        self.sequencer_active = True
        self.sequencer_cuts_applied += 1
        return self.sequencer_vcam_id

    def clear_sequencer_cut(mut self):
        """Disables the cinematic sequencer vcam so `CameraBrain` blends back to gameplay vcams."""
        if self.sequencer_vcam_id >= 0:
            self.set_enabled(self.sequencer_vcam_id, False)
        self.sequencer_active = False

    def apply_optics_curve_channel(mut self, channel: String, value: Float32) -> Bool:
        """Applies a single `.flseq` v3 physical-optics curve channel live onto `self.lens`
        (and active sequencer vcam when active), returning True if the channel matched (#096)."""
        if not isfinite(value):
            return False
        var matched = False
        if channel == "focus_distance_m":
            self.lens.focus_distance_m = max(Float32(0.05), value)
            matched = True
        elif channel == "focal_length_mm":
            self.lens.focal_length_mm = max(Float32(4.0), value)
            self.fov_deg = self.lens.fov_y_deg()
            matched = True
        elif channel == "fstop":
            self.lens.fstop = max(Float32(0.7), value)
            matched = True
        elif channel == "shutter_s":
            self.lens.shutter_s = max(Float32(1.0e-5), value)
            matched = True
        elif channel == "iso":
            self.lens.iso = max(Float32(25.0), value)
            matched = True
        elif channel == "exposure_compensation" or channel == "exposure_compensation_ev":
            self.lens.exposure_compensation_ev = max(Float32(-12.0), min(Float32(12.0), value))
            matched = True
        elif channel == "aperture_blades":
            self.lens.aperture_blades = max(5, min(12, Int(value + Float32(0.5))))
            matched = True
        elif channel == "blade_curvature":
            self.lens.blade_curvature = max(Float32(0.0), min(Float32(1.0), value))
            matched = True
        if matched:
            self.has_physical_lens = True
            if self.sequencer_active and self.sequencer_vcam_id >= 0:
                var sidx = self.index_of(self.sequencer_vcam_id)
                if sidx >= 0:
                    self.vcams[sidx].rig.lens = self.lens
                    self.vcams[sidx].use_physical_lens = True
                    if channel == "focal_length_mm":
                        self.vcams[sidx].fov_deg = self.fov_deg
        return matched

    def apply_sequencer_optics_curves(
        mut self, channels: List[String], values: List[Float32]
    ) -> Int:
        """Applies evaluated `.flseq` v3 optics curve channels onto `self.lens`, returning count applied (#096)."""
        var n = min(len(channels), len(values))
        var applied = 0
        for i in range(n):
            if self.apply_optics_curve_channel(channels[i], values[i]):
                applied += 1
        return applied

    def add_vcam(mut self, var vc: VirtualCamera) -> Int:
        vc.id = self.next_id
        self.next_id += 1
        self.activation_counter += 1
        vc.activation_serial = self.activation_counter
        self.vcams.append(vc^)
        return self.next_id - 1

    def index_of(self, id: Int) -> Int:
        for i in range(len(self.vcams)):
            if self.vcams[i].id == id:
                return i
        return -1

    def remove_vcam(mut self, id: Int):
        var i = self.index_of(id)
        if i >= 0:
            _ = self.vcams.pop(i)

    def set_priority(mut self, id: Int, priority: Int):
        var i = self.index_of(id)
        if i >= 0 and self.vcams[i].priority != priority:
            self.vcams[i].priority = priority
            self.activation_counter += 1
            self.vcams[i].activation_serial = self.activation_counter

    def set_enabled(mut self, id: Int, enabled: Bool):
        var i = self.index_of(id)
        if i >= 0 and self.vcams[i].enabled != enabled:
            self.vcams[i].enabled = enabled
            if enabled:
                self.activation_counter += 1
                self.vcams[i].activation_serial = self.activation_counter

    def set_follow_target(mut self, id: Int, target: Vec3, yaw_deg: Float32 = 0.0):
        var i = self.index_of(id)
        if i >= 0:
            self.vcams[i].follow_target = target
            self.vcams[i].follow_yaw_deg = yaw_deg

    def set_lock_target(mut self, id: Int, target: Vec3, has_target: Bool = True):
        var i = self.index_of(id)
        if i >= 0:
            self.vcams[i].lock_target = target
            self.vcams[i].has_lock_target = has_target

    def add_trauma(mut self, amount: Float32):
        if isfinite(amount):
            self.trauma = max(Float32(0.0), min(Float32(1.0), self.trauma + amount))

    def shake_event(mut self, pos: Vec3, strength: Float32, radius: Float32):
        """Positional impulse (explosion, landing): trauma falls off linearly to 0 at `radius`."""
        if not isfinite(strength) or radius <= Float32(0.0):
            return
        var d = (pos - self.unshaken_pos).length()
        if d >= radius:
            return
        self.add_trauma(strength * (Float32(1.0) - d / radius))

    def _select(self) -> Int:
        var best = -1
        for i in range(len(self.vcams)):
            if not self.vcams[i].enabled:
                continue
            if best < 0 or self.vcams[i].priority > self.vcams[best].priority or (
                self.vcams[i].priority == self.vcams[best].priority and self.vcams[i].activation_serial > self.vcams[best].activation_serial
            ):
                best = i
        return best

    def active_blend_count(self) -> Int:
        """Number of concurrently active layers in the multi-slot optical blend stack."""
        return len(self.blend_stack)

    def blend_weight(self) -> Float32:
        """Weight of the active vcam in the top blend layer (1 when not blending)."""
        if len(self.blend_stack) == 0:
            return Float32(1.0)
        ref top = self.blend_stack[len(self.blend_stack) - 1]
        if top.duration <= Float32(0.0):
            return Float32(1.0)
        return eval_camera_blend_curve(top.elapsed / top.duration, top.curve)

    def update(mut self, world: PhysicsWorld, dt: Float32):
        var safe_dt = Float32(0.0) if (not isfinite(dt) or dt < Float32(0.0)) else min(dt, Float32(1.0))
        for i in range(len(self.vcams)):
            if self.vcams[i].enabled:
                self.vcams[i].solve(world, safe_dt)
        var sel = self._select()
        if sel < 0:
            return
        var sel_id = self.vcams[sel].id
        if sel_id != self.active_id:
            if self.has_output and self.vcams[sel].blend_in_time > Float32(0.0) and self.vcams[sel].blend_curve != CAM_BLEND_CUT:
                var prev_idx = self.index_of(self.active_id) if self.active_id >= 0 else -1
                var entry_pos = self.vcams[prev_idx].pos if prev_idx >= 0 else self.unshaken_pos
                var entry_rot = self.vcams[prev_idx].rot if prev_idx >= 0 else self.unshaken_rot
                var entry_fov = self.vcams[prev_idx].fov_deg if prev_idx >= 0 else self.fov_deg
                var entry_lens = self.vcams[prev_idx].rig.lens if prev_idx >= 0 else self.lens
                self.blend_stack.append(
                    CameraBlendEntry(
                        self.active_id,
                        entry_pos,
                        entry_rot,
                        entry_fov,
                        entry_lens,
                        Float32(0.0),
                        self.vcams[sel].blend_in_time,
                        self.vcams[sel].blend_curve,
                    )
                )
                # Cap stack depth to 8 concurrent nested transitions
                if len(self.blend_stack) > 8:
                    _ = self.blend_stack.pop(0)
                self.blending = True
                self.blend_t = 0.0
                self.blend_duration = self.vcams[sel].blend_in_time
                self.blend_curve = self.vcams[sel].blend_curve
                self.blend_from_pos = self.unshaken_pos
                self.blend_from_rot = self.unshaken_rot
                self.blend_from_fov = self.fov_deg
                self.blend_from_lens = self.lens
            else:
                self.blend_stack.clear()
                self.blending = False
                self.blend_curve = self.vcams[sel].blend_curve
            self.active_id = sel_id

        var tgt_pos = self.vcams[sel].pos
        var tgt_rot = self.vcams[sel].rot
        var tgt_fov = self.vcams[sel].fov_deg
        var tgt_lens = self.vcams[sel].rig.lens
        var any_phys = self.vcams[sel].use_physical_lens

        if len(self.blend_stack) > 0:
            # Advance all stack timers first
            for bi in range(len(self.blend_stack)):
                self.blend_stack[bi].elapsed += safe_dt

            # Recursively evaluate multi-slot optical blend stack bottom-to-top
            var cur_pos = self.blend_stack[0].fallback_pos
            var cur_rot = self.blend_stack[0].fallback_rot
            var cur_fov = self.blend_stack[0].fallback_fov
            var cur_lens = self.blend_stack[0].fallback_lens
            var idx0 = self.index_of(self.blend_stack[0].from_vcam_id)
            if idx0 >= 0 and self.vcams[idx0].enabled:
                cur_pos = self.vcams[idx0].pos
                cur_rot = self.vcams[idx0].rot
                cur_fov = self.vcams[idx0].fov_deg
                cur_lens = self.vcams[idx0].rig.lens
                any_phys = any_phys or self.vcams[idx0].use_physical_lens

            var n_stack = len(self.blend_stack)
            for bi in range(n_stack):
                var next_pos: Vec3
                var next_rot: Quat
                var next_fov: Float32
                var next_lens: PhysicalCameraModel
                if bi + 1 < n_stack:
                    var nid = self.blend_stack[bi + 1].from_vcam_id
                    var nidx = self.index_of(nid)
                    if nidx >= 0 and self.vcams[nidx].enabled:
                        next_pos = self.vcams[nidx].pos
                        next_rot = self.vcams[nidx].rot
                        next_fov = self.vcams[nidx].fov_deg
                        next_lens = self.vcams[nidx].rig.lens
                        any_phys = any_phys or self.vcams[nidx].use_physical_lens
                    else:
                        next_pos = self.blend_stack[bi + 1].fallback_pos
                        next_rot = self.blend_stack[bi + 1].fallback_rot
                        next_fov = self.blend_stack[bi + 1].fallback_fov
                        next_lens = self.blend_stack[bi + 1].fallback_lens
                else:
                    next_pos = tgt_pos
                    next_rot = tgt_rot
                    next_fov = tgt_fov
                    next_lens = tgt_lens

                var dur = max(Float32(1.0e-5), self.blend_stack[bi].duration)
                var w = eval_camera_blend_curve(
                    self.blend_stack[bi].elapsed / dur, self.blend_stack[bi].curve
                )
                cur_pos = cur_pos + (next_pos - cur_pos) * w
                cur_rot = cur_rot.slerp(next_rot, w).normalized()
                cur_fov = cur_fov + (next_fov - cur_fov) * w
                cur_lens = _lerp_physical_lens(cur_lens, next_lens, w)

            self.unshaken_pos = cur_pos
            self.unshaken_rot = cur_rot
            self.fov_deg = cur_fov
            self.lens = cur_lens
            self.has_physical_lens = any_phys or self.has_physical_lens

            # Prune completed layers; if the newest layer finishes, all earlier layers are superseded
            var kept = List[CameraBlendEntry]()
            var top_done = (
                self.blend_stack[n_stack - 1].elapsed
                >= self.blend_stack[n_stack - 1].duration
            )
            if not top_done:
                for bi in range(n_stack):
                    if self.blend_stack[bi].elapsed < self.blend_stack[bi].duration:
                        kept.append(self.blend_stack[bi])
            self.blend_stack = kept^
            if len(self.blend_stack) > 0:
                ref top = self.blend_stack[len(self.blend_stack) - 1]
                self.blending = True
                self.blend_t = top.elapsed
                self.blend_duration = top.duration
                self.blend_curve = top.curve
            else:
                self.blending = False
        else:
            self.unshaken_pos = tgt_pos
            self.unshaken_rot = tgt_rot
            self.fov_deg = tgt_fov
            self.lens = tgt_lens
            self.has_physical_lens = any_phys
        self.has_output = True

        # Deterministic trauma^2 shake (offset + rotation), decays linearly
        if self.trauma > Float32(1.0e-5) and safe_dt > Float32(0.0):
            self.shake_time += safe_dt
            if self.shake_time >= Float32(65536.0):
                self.shake_time -= Float32(65536.0)
            var shake = self.trauma * self.trauma
            var phase = self.shake_time * self.shake_freq_hz
            var ox = _det_perlin_1d(self.shake_seed ^ 0x1111, phase) * self.max_shake_offset.x * shake
            var oy = _det_perlin_1d(self.shake_seed ^ 0x2222, phase + Float32(13.7)) * self.max_shake_offset.y * shake
            var oz = _det_perlin_1d(self.shake_seed ^ 0x3333, phase + Float32(29.3)) * self.max_shake_offset.z * shake
            var ap = _det_perlin_1d(self.shake_seed ^ 0x4444, phase + Float32(47.1)) * self.max_shake_deg.x * _VC_DEG_TO_RAD * shake
            var ay = _det_perlin_1d(self.shake_seed ^ 0x5555, phase + Float32(61.9)) * self.max_shake_deg.y * _VC_DEG_TO_RAD * shake
            var ar = _det_perlin_1d(self.shake_seed ^ 0x6666, phase + Float32(83.5)) * self.max_shake_deg.z * _VC_DEG_TO_RAD * shake
            var shake_delta = self.unshaken_rot.rotate(Vec3(ox, oy, oz))
            var shake_len = shake_delta.length()
            if shake_len > Float32(1.0e-5) and len(world.bodies) > 0:
                var hit = world.shapecast_sphere(
                    self.unshaken_pos,
                    Float32(0.18),
                    shake_delta,
                    CollisionFilter(CAT_STATIC | CAT_TERRAIN, CAT_STATIC | CAT_TERRAIN),
                    -1,
                )
                if hit.hit:
                    shake_delta = shake_delta * max(Float32(0.0), hit.fraction * Float32(0.9))
            self.pos = self.unshaken_pos + shake_delta
            self.rot = (self.unshaken_rot * Quat.from_euler(ap, ay, ar)).normalized()
            self.trauma = max(Float32(0.0), self.trauma - self.trauma_decay * safe_dt)
        else:
            self.pos = self.unshaken_pos
            self.rot = self.unshaken_rot

    def forward(self) -> Vec3:
        return self.rot.rotate(Vec3(0.0, 0.0, 1.0)).normalized()

    def world_matrix(self) -> Mat4:
        return trs(self.pos, self.rot, Vec3(1.0, 1.0, 1.0))
