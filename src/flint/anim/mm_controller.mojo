"""Motion-matching / learned-motion-matching character controller (`flint.anim.mm_controller`).

The update loop of Holden's reference controller (https://github.com/orangeduck/Motion-Matching,
`controller.cpp`, MIT) on Flint types:

1. Input (`MmInput`, or `mm_input_from_map` reading an `InputMap`): left stick -> desired
   velocity (forward / side / back speeds, walk-run gait spring), facing from the stick or,
   when strafing, from the right stick / camera.
2. The *simulation object* follows the desired velocity and facing with critically damped
   springs; its future positions and facings 20/40/60 frames ahead form the trajectory part
   of the query. With `update_kcc` the simulation object is moved by a
   `flint.physics.character.CharacterController`, so walls and steps act on it.
3. Every `search_time` seconds (or when the input changes sharply, or a clip ends) the query
   (current foot/hip features + desired trajectory) is matched against the database
   (`MmDatabase.search`, AABB tree) or projected with the learned projector. A better frame
   starts an inertialized transition (`MmInertializer`).
4. Playback advances the frame index (database mode, fixed 60 Hz) or runs the stepper and the
   decompressor (learned mode).
5. The shown root is pulled toward the simulation object (velocity-limited damping, then a
   distance / angle clamp), as in the reference.

The output is an `MmPose` (`pose()`); `write_model_pose` / `placement` turn it into a
`flint.anim.pose.Pose` for `mm_stick_biped_model(db)` plus a `Placement`, which is exactly what
`PhysicalAnimator.update` takes, so physics-driven hit reactions and falls compose on top.

`mm_stick_biped_skeleton` is the 21-joint humanoid (identity rest rotations, mirror-symmetric
offsets) that `tools/learned_mm/build_database.mojo` retargets 100STYLE onto.
"""
from std.math import sqrt, abs
from flint.core.math import Vec3
from flint.core.transform import Quat
from flint.core.detmath import det_atan2
from flint.assets.model import NativeModel, NativeNode
from flint.anim.pose import Pose, SkeletonInstance
from flint.anim.procedural import Placement
from flint.anim.retarget import RetargetSkeleton
from flint.input.input_map import InputMap
from flint.physics.character import CharacterController
from flint.physics.world import PhysicsWorld
from flint.anim.mm_springs import (
    MmPose, MmInertializer, mm_quat_abs, mm_quat_mul, mm_quat_mul_inv, mm_quat_inv_mul_vec, mm_quat_mul_vec,
    mm_quat_to_scaled_angle_axis, mm_quat_from_scaled_angle_axis, mm_yaw_quat, mm_quat_yaw,
    mm_simple_spring_scalar, mm_simple_spring_quat, mm_spring_character_update, mm_damp_adjustment_vec,
    mm_damp_adjustment_quat,
)
from flint.anim.mm_database import MmDatabase, MmSearchScratch, MM_BIG, MM_LANES
from flint.anim.lmm import LmmNetworks

comptime _RAD2DEG: Float32 = 57.29577951308232


# ----------------------------------------------------------------------------- stick biped

def mm_stick_biped_skeleton() -> RetargetSkeleton:
    """21 humanoid joints with retarget role names; +Y up, facing +Z, left = +X."""
    var s = RetargetSkeleton()
    var hips = s.add("Hips", -1, Vec3(0, 0.95, 0))
    var spine = s.add("Spine", hips, Vec3(0, 0.13, 0))
    var chest = s.add("Chest", spine, Vec3(0, 0.20, 0))
    var neck = s.add("Neck", chest, Vec3(0, 0.22, 0))
    _ = s.add("Head", neck, Vec3(0, 0.10, 0))
    for side in range(2):
        var sx: Float32 = 1 if side == 0 else -1
        var pre = String("Left") if side == 0 else String("Right")
        var sh = s.add(pre + "Shoulder", chest, Vec3(0.04 * sx, 0.17, 0))
        var ua = s.add(pre + "UpperArm", sh, Vec3(0.15 * sx, 0, 0))
        var la = s.add(pre + "LowerArm", ua, Vec3(0.29 * sx, 0, 0))
        _ = s.add(pre + "Hand", la, Vec3(0.25 * sx, 0, 0))
    for side in range(2):
        var sx: Float32 = 1 if side == 0 else -1
        var pre = String("Left") if side == 0 else String("Right")
        var ul = s.add(pre + "UpperLeg", hips, Vec3(0.10 * sx, 0, 0))
        var ll = s.add(pre + "LowerLeg", ul, Vec3(0, -0.43, 0))
        var ft = s.add(pre + "Foot", ll, Vec3(0, -0.43, 0))
        _ = s.add(pre + "Toes", ft, Vec3(0, -0.07, 0.14))
    return s^


def mm_stick_biped_model(db: MmDatabase) -> NativeModel:
    """A `NativeModel` whose node i is database bone i (node 0 = simulation bone), with the
    first frame as the rest pose."""
    var m = NativeModel()
    for i in range(db.nbones):
        var nd = NativeNode()
        nd.name = db.names[i]
        var t = Vec3() if i == 0 else db.pos[i]
        var r = Quat() if i == 0 else db.rot[i]
        nd.translation = t
        nd.base_translation = t
        nd.rotation = r
        nd.base_rotation = r
        nd.scale = Vec3(1, 1, 1)
        nd.base_scale = Vec3(1, 1, 1)
        m.nodes.append(nd^)
        var p = db.parents[i]
        if p >= 0:
            m.nodes[p].children.append(i)
        else:
            m.roots.append(i)
    return m^


# ----------------------------------------------------------------------------- input

@fieldwise_init
struct MmInput(Copyable, ImplicitlyCopyable, Movable):
    var move: Vec3            # left stick in camera space: x = left, z = forward, |move| <= 1
    var look: Vec3            # right stick, same frame (strafe facing)
    var walk: Bool            # held = walk gait, else run
    var strafe: Bool
    var camera_azimuth: Float32

    @staticmethod
    def idle() -> Self:
        return Self(Vec3(), Vec3(), False, False, 0)


def mm_input_from_map(imap: InputMap, camera_azimuth: Float32 = 0, move: String = "Move", look: String = "Look",
                      walk: String = "Walk", strafe: String = "Strafe") -> MmInput:
    """Reads an `InputMap`: `Move` / `Look` 2D axes (x right, y forward), `Walk` and `Strafe`
    buttons. Unregistered actions read as zero / released."""
    var m = imap.axis_2d(move)
    var l = imap.axis_2d(look)
    var mv = Vec3(-m[0], 0, m[1])
    var ml = mv.length()
    if ml > 1:
        mv = mv * (Float32(1) / ml)
    return MmInput(mv, Vec3(-l[0], 0, l[1]), imap.is_down(walk), imap.is_down(strafe), camera_azimuth)


# ----------------------------------------------------------------------------- config

struct MmControllerConfig(Copyable, ImplicitlyCopyable, Movable):
    var run_fwrd_speed: Float32
    var run_side_speed: Float32
    var run_back_speed: Float32
    var walk_fwrd_speed: Float32
    var walk_side_speed: Float32
    var walk_back_speed: Float32
    var velocity_halflife: Float32
    var rotation_halflife: Float32
    var gait_halflife: Float32
    var search_time: Float32
    var inertialize_halflife: Float32
    var transition_cost: Float32
    var ignore_range_end: Int
    var ignore_surrounding: Int
    var velocity_change_threshold: Float32
    var rotation_change_threshold: Float32
    var adjustment: Bool
    var adjustment_by_velocity: Bool
    var adjust_position_halflife: Float32
    var adjust_rotation_halflife: Float32
    var adjust_position_max_ratio: Float32
    var adjust_rotation_max_ratio: Float32
    var clamping: Bool
    var clamp_max_distance: Float32
    var clamp_max_angle: Float32
    var stance_mismatch_cost: Float32

    def __init__(out self):
        self.run_fwrd_speed = 4.0
        self.run_side_speed = 3.0
        self.run_back_speed = 2.5
        self.walk_fwrd_speed = 1.75
        self.walk_side_speed = 1.5
        self.walk_back_speed = 1.25
        self.velocity_halflife = 0.27
        self.rotation_halflife = 0.27
        self.gait_halflife = 0.1
        self.search_time = 0.1
        self.inertialize_halflife = 0.1
        self.transition_cost = 0.0
        self.ignore_range_end = 20
        self.ignore_surrounding = 20
        self.velocity_change_threshold = 50.0
        self.rotation_change_threshold = 50.0
        self.adjustment = True
        self.adjustment_by_velocity = True
        self.adjust_position_halflife = 0.1
        self.adjust_rotation_halflife = 0.2
        self.adjust_position_max_ratio = 0.5
        self.adjust_rotation_max_ratio = 0.5
        self.clamping = True
        self.clamp_max_distance = 0.15
        self.clamp_max_angle = 0.5 * 3.14159265
        self.stance_mismatch_cost = 100.0

    @staticmethod
    def for_100style() -> Self:
        """Speeds that the 100STYLE Neutral clips cover (p90 of the simulation-bone speed:
        walk ~0.9 m/s, run ~1.5 m/s); the defaults above are the reference's LaFAN-era ones."""
        var c = Self()
        c.run_fwrd_speed = 1.5
        c.run_side_speed = 1.3
        c.run_back_speed = 1.1
        c.walk_fwrd_speed = 0.85
        c.walk_side_speed = 0.8
        c.walk_back_speed = 0.7
        return c


def _adjust_position_by_velocity(p: Vec3, v: Vec3, sim: Vec3, max_ratio: Float32, halflife: Float32, dt: Float32) -> Vec3:
    var adj = mm_damp_adjustment_vec(sim - p, halflife, dt)
    var max_len = max_ratio * v.length() * dt
    var l = adj.length()
    if l > max_len:
        adj = adj * (max_len / l) if l > Float32(1.0e-12) else Vec3()
    return adj + p


def _adjust_rotation_by_velocity(r: Quat, w: Vec3, sim: Quat, max_ratio: Float32, halflife: Float32, dt: Float32) -> Quat:
    var adj = mm_damp_adjustment_quat(mm_quat_abs(mm_quat_mul_inv(sim, r).normalized()), halflife, dt)
    var max_len = max_ratio * w.length() * dt
    var sa = mm_quat_to_scaled_angle_axis(adj)
    var l = sa.length()
    if l > max_len:
        adj = mm_quat_from_scaled_angle_axis(sa * (max_len / l)) if l > Float32(1.0e-12) else Quat()
    return mm_quat_mul(adj, r).normalized()


def _clamp_position(p: Vec3, sim: Vec3, max_distance: Float32) -> Vec3:
    var d = p - sim
    var l = d.length()
    if l > max_distance:
        return d * (max_distance / l) + sim
    return p


def _clamp_rotation(r: Quat, sim: Quat, max_angle: Float32) -> Quat:
    var diff = mm_quat_abs(mm_quat_mul_inv(r, sim).normalized())
    var sa = mm_quat_to_scaled_angle_axis(diff)
    var a = sa.length()
    if a > max_angle:
        return mm_quat_mul(mm_quat_from_scaled_angle_axis(sa * (max_angle / a)), sim).normalized()
    return r


# ----------------------------------------------------------------------------- foot lock


@fieldwise_init
struct MotionMatchFootLock(Copyable, ImplicitlyCopyable, Movable):
    """Per-leg world-space contact-tagged foot lock state for `MmController` (#048)."""
    var hip_node: Int
    var knee_node: Int
    var ankle_node: Int
    var toe_node: Int
    var locked: Bool
    var locked_pos_model: Vec3
    var locked_pos_world: Vec3
    var lock_weight: Float32
    var prev_pos_model: Vec3
    var prev_pos_world: Vec3
    var has_prev: Bool

    @staticmethod
    def make(hip: Int, knee: Int, ankle: Int, toe: Int = -1) -> Self:
        return Self(
            hip_node=hip,
            knee_node=knee,
            ankle_node=ankle,
            toe_node=toe,
            locked=False,
            locked_pos_model=Vec3(),
            locked_pos_world=Vec3(),
            lock_weight=Float32(0.0),
            prev_pos_model=Vec3(),
            prev_pos_world=Vec3(),
            has_prev=False,
        )


# ----------------------------------------------------------------------------- controller

struct MmController(Copyable, Movable):
    var db: MmDatabase
    var cfg: MmControllerConfig
    var nets: List[LmmNetworks]   # empty, or one set of learned networks
    var lmm_enabled: Bool
    var frame_index: Int
    var curr: MmPose              # playing animation pose (animation space)
    var trns: MmPose              # transition destination
    var out: MmPose               # shown pose (root in world space)
    var curr_contacts: List[Bool]
    var _trns_contacts: List[Bool]  # persistent transition scratch (zero per-transition heap alloc)
    var inert: MmInertializer
    var search_timer: Float32
    var force_search_timer: Float32
    var desired_velocity: Vec3
    var desired_rotation: Quat
    var dvel_change_curr: Vec3
    var dvel_change_prev: Vec3
    var drot_change_curr: Vec3
    var drot_change_prev: Vec3
    var desired_gait: Float32
    var desired_gait_velocity: Float32
    var sim_position: Vec3
    var sim_velocity: Vec3
    var sim_acceleration: Vec3
    var sim_rotation: Quat
    var sim_angular_velocity: Vec3
    var traj_desired_vel: List[Vec3]
    var traj_desired_rot: List[Quat]
    var traj_pos: List[Vec3]
    var traj_vel: List[Vec3]
    var traj_acc: List[Vec3]
    var traj_rot: List[Quat]
    var traj_ang: List[Vec3]
    var features_curr: List[Float32]
    var latent_curr: List[Float32]
    var features_proj: List[Float32]
    var latent_proj: List[Float32]
    var query: List[Float32]
    var search_scratch: MmSearchScratch
    var searches: Int
    var transitions: Int
    var last_cost: Float32
    var just_transitioned: Bool
    var query_stance: Int
    # Foot locking & spatial stride-warp state (#048)
    var hip_node: Int
    var left_foot_node: Int
    var right_foot_node: Int
    var left_leg: MotionMatchFootLock
    var right_leg: MotionMatchFootLock
    var enable_foot_lock: Bool
    var foot_lock_speed_thresh: Float32
    var foot_lock_max_height: Float32
    var stride_warp_scale: Float32

    def __init__(out self, var db: MmDatabase, cfg: MmControllerConfig = MmControllerConfig()):
        var nb = db.nbones
        self.cfg = cfg
        self.nets = List[LmmNetworks]()
        self.lmm_enabled = False
        self.frame_index = db.range_starts[0] if len(db.range_starts) > 0 else 0
        self.curr = MmPose(nb)
        self.trns = MmPose(nb)
        self.out = MmPose(nb)
        self.curr_contacts = List[Bool](length=2, fill=False)
        self._trns_contacts = List[Bool](length=2, fill=False)
        self.inert = MmInertializer(nb)
        self.search_timer = cfg.search_time
        self.force_search_timer = cfg.search_time
        self.desired_velocity = Vec3()
        self.desired_rotation = Quat()
        self.dvel_change_curr = Vec3()
        self.dvel_change_prev = Vec3()
        self.drot_change_curr = Vec3()
        self.drot_change_prev = Vec3()
        self.desired_gait = 0
        self.desired_gait_velocity = 0
        self.sim_position = Vec3()
        self.sim_rotation = Quat()
        self.sim_velocity = Vec3()
        self.sim_acceleration = Vec3()
        self.sim_angular_velocity = Vec3()
        self.traj_desired_vel = List[Vec3](length=4, fill=Vec3())
        self.traj_desired_rot = List[Quat](length=4, fill=Quat())
        self.traj_pos = List[Vec3](length=4, fill=Vec3())
        self.traj_vel = List[Vec3](length=4, fill=Vec3())
        self.traj_acc = List[Vec3](length=4, fill=Vec3())
        self.traj_rot = List[Quat](length=4, fill=Quat())
        self.traj_ang = List[Vec3](length=4, fill=Vec3())
        self.features_curr = List[Float32](length=db.nfeatures, fill=0)
        self.latent_curr = List[Float32]()
        self.features_proj = List[Float32](length=db.nfeatures, fill=0)
        self.latent_proj = List[Float32]()
        self.query = List[Float32](length=db.nfeatures, fill=0)
        self.search_scratch = MmSearchScratch(db.nfeatures)
        self.searches = 0
        self.transitions = 0
        self.last_cost = 0
        self.just_transitioned = False
        self.query_stance = -1
        self.hip_node = 0
        self.left_foot_node = -1
        self.right_foot_node = -1
        self.left_leg = MotionMatchFootLock.make(-1, -1, -1)
        self.right_leg = MotionMatchFootLock.make(-1, -1, -1)
        self.enable_foot_lock = True
        self.foot_lock_speed_thresh = Float32(0.35)
        self.foot_lock_max_height = Float32(0.16)
        self.stride_warp_scale = Float32(1.0)
        self.db = db^
        self.reset(Vec3(), Quat())

    def configure_legs(
        mut self,
        l_hip: Int,
        l_knee: Int,
        l_ankle: Int,
        r_hip: Int,
        r_knee: Int,
        r_ankle: Int,
        l_toe: Int = -1,
        r_toe: Int = -1,
    ):
        """Configures left and right leg chains for world-space foot locking and spatial stride warping."""
        self.left_foot_node = l_ankle
        self.right_foot_node = r_ankle
        self.left_leg = MotionMatchFootLock.make(l_hip, l_knee, l_ankle, l_toe)
        self.right_leg = MotionMatchFootLock.make(r_hip, r_knee, r_ankle, r_toe)

    def set_stance(mut self, stance: Int):
        """Sets the discrete `query_stance` tag forwarded into `MmDatabase.search_unified_scratch` (`-1` = any)."""
        self.query_stance = stance

    def attach_networks(mut self, var nets: LmmNetworks) raises:
        if nets.nfeatures != self.db.nfeatures:
            raise Error("lmm: networks expect " + String(nets.nfeatures) + " features, database has " + String(self.db.nfeatures))
        self.latent_curr = List[Float32](length=nets.nlatent, fill=0)
        self.latent_proj = List[Float32](length=nets.nlatent, fill=0)
        self.nets.clear()
        self.nets.append(nets^)

    def has_networks(self) -> Bool:
        return len(self.nets) > 0

    def reset(mut self, position: Vec3, rotation: Quat, frame: Int = -1):
        """Starts playing `frame` (default: the first frame) at `position` / `rotation`."""
        self.frame_index = frame if frame >= 0 else (self.db.range_starts[0] if len(self.db.range_starts) > 0 else 0)
        self.db.pose_at(self.frame_index, self.curr)
        self.db.pose_at(self.frame_index, self.out)
        self.curr_contacts[0] = self.db.contact(self.frame_index, 0)
        self.curr_contacts[1] = self.db.contact(self.frame_index, 1)
        for j in range(self.db.nfeatures):
            self.features_curr[j] = self.db.feature(self.frame_index, j)
        for j in range(len(self.latent_curr)):
            self.latent_curr[j] = 0
        self.inert = MmInertializer(self.db.nbones)
        self.inert.reset(self.curr.pos[0], self.curr.rot[0])
        # place the animation's root frame at the requested transform
        self.inert.src_pos = self.curr.pos[0]
        self.inert.src_rot = self.curr.rot[0]
        self.inert.dst_pos = position
        self.inert.dst_rot = rotation
        self.inert.update(self.out, self.curr, self.cfg.inertialize_halflife, 0)
        self.sim_position = position
        self.sim_rotation = rotation
        self.sim_velocity = Vec3()
        self.sim_acceleration = Vec3()
        self.sim_angular_velocity = Vec3()
        self.desired_rotation = rotation
        self.desired_velocity = Vec3()
        self.search_timer = self.cfg.search_time
        self.force_search_timer = self.cfg.search_time

    # ------------------------------------------------------------------ desired motion

    def _desired_velocity(self, stick: Vec3, azimuth: Float32, facing: Quat, fwrd: Float32, side: Float32, back: Float32) -> Vec3:
        var g = mm_yaw_quat(azimuth).rotate(stick)
        var l = mm_quat_inv_mul_vec(facing, g)
        var lv = Vec3(side * l.x, 0, (fwrd if l.z > 0 else back) * l.z)
        return facing.rotate(lv)

    def _desired_rotation(self, current: Quat, inp: MmInput, desired_velocity: Vec3) -> Quat:
        if inp.strafe:
            var d = mm_yaw_quat(inp.camera_azimuth).rotate(Vec3(0, 0, 1))
            if inp.look.length() > Float32(0.01):
                d = mm_yaw_quat(inp.camera_azimuth).rotate(inp.look.normalized())
            return mm_yaw_quat(det_atan2(d.x, d.z))
        if inp.move.length() > Float32(0.01) and desired_velocity.length() > Float32(1.0e-6):
            var d = desired_velocity.normalized()
            return mm_yaw_quat(det_atan2(d.x, d.z))
        return current

    def _speeds(self) -> Tuple[Float32, Float32, Float32]:
        var g = self.desired_gait
        var c = self.cfg
        return (
            c.run_fwrd_speed + (c.walk_fwrd_speed - c.run_fwrd_speed) * g,
            c.run_side_speed + (c.walk_side_speed - c.run_side_speed) * g,
            c.run_back_speed + (c.walk_back_speed - c.run_back_speed) * g,
        )

    def _predict(mut self, inp: MmInput):
        var step = Float32(20.0) / Float32(60.0)
        var sp = self._speeds()
        self.traj_desired_rot[0] = self.desired_rotation
        self.traj_desired_vel[0] = self.desired_velocity
        self.traj_rot[0] = self.sim_rotation
        self.traj_ang[0] = self.sim_angular_velocity
        self.traj_pos[0] = self.sim_position
        self.traj_vel[0] = self.sim_velocity
        self.traj_acc[0] = self.sim_acceleration
        for i in range(1, 4):
            # Evaluate fresh desired velocity from predicted heading BEFORE computing desired rotation (no 1-tick stale read)
            var dv_est = self._desired_velocity(inp.move, inp.camera_azimuth, self.traj_rot[i - 1], sp[0], sp[1], sp[2])
            self.traj_desired_rot[i] = self._desired_rotation(self.traj_desired_rot[i - 1], inp, dv_est)
            self.traj_rot[i] = self.sim_rotation
            self.traj_ang[i] = self.sim_angular_velocity
            mm_simple_spring_quat(
                self.traj_rot[i], self.traj_ang[i], self.traj_desired_rot[i], self.cfg.rotation_halflife, Float32(i) * step
            )
            var updated_value = self._desired_velocity(inp.move, inp.camera_azimuth, self.traj_rot[i], sp[0], sp[1], sp[2])
            self.traj_desired_vel[i] = updated_value^
            self.traj_pos[i] = self.traj_pos[i - 1]
            self.traj_vel[i] = self.traj_vel[i - 1]
            self.traj_acc[i] = self.traj_acc[i - 1]
            mm_spring_character_update(
                self.traj_pos[i], self.traj_vel[i], self.traj_acc[i], self.traj_desired_vel[i], self.cfg.velocity_halflife, step
            )

    def _build_query(mut self):
        var nf = self.db.nfeatures
        if nf >= 15 and len(self.db.features_scale) >= 15 and len(self.db.features_offset) >= 15:
            var q_out = self.query.unsafe_ptr()
            var sc_p = self.db.features_scale.unsafe_ptr()
            var of_p = self.db.features_offset.unsafe_ptr()
            var src_p = (
                self.features_curr.unsafe_ptr()
                if self.lmm_enabled
                else self.db.features.unsafe_ptr().unsafe_offset(self.frame_index * nf)
            )
            # SIMD8 denormalize first 8 channels + scalar tail for channels 8..14
            var v8 = (
                src_p.unsafe_load[width=MM_LANES](0) * sc_p.unsafe_load[width=MM_LANES](0)
                + of_p.unsafe_load[width=MM_LANES](0)
            )
            q_out.unsafe_store[width=MM_LANES](0, v8)
            for j in range(MM_LANES, 15):
                q_out[unsafe_offset=j] = src_p[unsafe_offset=j] * sc_p[unsafe_offset=j] + of_p[unsafe_offset=j]
        else:
            for j in range(min(15, nf)):
                if self.lmm_enabled:
                    self.query[j] = self.features_curr[j] * self.db.features_scale[j] + self.db.features_offset[j]
                else:
                    self.query[j] = self.db.denormalized_feature(self.frame_index, j)
        var rp = self.out.pos[0]
        var rr = self.out.rot[0]
        var k = 15
        for i in range(1, 4):
            var t = mm_quat_inv_mul_vec(rr, self.traj_pos[i] - rp)
            self.query[k] = t.x
            self.query[k + 1] = t.z
            k += 2
        for i in range(1, 4):
            var d = mm_quat_inv_mul_vec(rr, self.traj_rot[i].rotate(Vec3(0, 0, 1)))
            self.query[k] = d.x
            self.query[k + 1] = d.z
            k += 2

    def evaluate_feature_cost_simd8(mut self, frame: Int) -> Float32:
        """Evaluates SIMD8 feature distance between the current normalized query and `frame`."""
        if frame < 0 or frame >= self.db.nframes or self.db.nfeatures <= 0:
            return MM_BIG
        self.db.normalize_query_into(self.query, self.search_scratch)
        return self.db.frame_cost_simd8_ptr(self.search_scratch.ptr(), frame)

    # ------------------------------------------------------------------ per frame

    def _animate(mut self, inp: MmInput, dt: Float32):
        """Everything up to (and including) the inertializer update; the simulation object is
        advanced by the caller."""
        mm_simple_spring_scalar(self.desired_gait, self.desired_gait_velocity, Float32(1) if inp.walk else Float32(0), self.cfg.gait_halflife, dt)
        var sp = self._speeds()
        var dv = self._desired_velocity(inp.move, inp.camera_azimuth, self.sim_rotation, sp[0], sp[1], sp[2])
        var dr = self._desired_rotation(self.desired_rotation, inp, dv)
        var inv_dt = Float32(1) / max(dt, Float32(1.0e-6))
        self.dvel_change_prev = self.dvel_change_curr
        self.dvel_change_curr = (dv - self.desired_velocity) * inv_dt
        self.desired_velocity = dv
        self.drot_change_prev = self.drot_change_curr
        self.drot_change_curr = mm_quat_to_scaled_angle_axis(mm_quat_abs(mm_quat_mul_inv(dr, self.desired_rotation))) * inv_dt
        self.desired_rotation = dr
        var force = False
        var vt = self.cfg.velocity_change_threshold
        var rt = self.cfg.rotation_change_threshold
        if self.force_search_timer <= 0 and (
            (self.dvel_change_prev.length() >= vt and self.dvel_change_curr.length() < vt)
            or (self.drot_change_prev.length() >= rt and self.drot_change_curr.length() < rt)
        ):
            force = True
            self.force_search_timer = self.cfg.search_time
        elif self.force_search_timer > 0:
            self.force_search_timer -= dt

        self._predict(inp)
        self._build_query()

        self.just_transitioned = False
        var end_of_anim = self.db.trajectory_index_clamp(self.frame_index, 1) == self.frame_index
        var curr_stance_mismatch = (
            self.query_stance >= 0
            and self.frame_index >= 0
            and self.frame_index < len(self.db.frame_stances)
            and self.db.frame_stances[self.frame_index] != self.query_stance
        )
        if force or self.search_timer <= 0 or end_of_anim or curr_stance_mismatch:
            self.searches += 1
            self.db.normalize_query_into(self.query, self.search_scratch)
            if self.lmm_enabled and len(self.nets) > 0:
                var res = self.nets[0].project(self.features_proj, self.latent_proj, self.search_scratch.q_norm, self.features_curr, self.cfg.transition_cost)
                self.last_cost = res[1]
                if res[0]:
                    var root_p = self.curr.pos[0]
                    var root_r = self.curr.rot[0]
                    if len(self._trns_contacts) < 2:
                        self._trns_contacts = List[Bool](length=2, fill=False)
                    else:
                        self._trns_contacts[0] = False
                        self._trns_contacts[1] = False
                    self.nets[0].decompress(
                        self.trns, self._trns_contacts, self.features_proj, self.latent_proj, root_p, root_r, dt
                    )
                    self.inert.transition(self.out, self.curr, self.trns)
                    for j in range(len(self.features_curr)):
                        self.features_curr[j] = self.features_proj[j]
                    for j in range(len(self.latent_curr)):
                        self.latent_curr[j] = self.latent_proj[j]
                    self.transitions += 1
                    self.just_transitioned = True
            else:
                var curr_idx = -1 if (end_of_anim or curr_stance_mismatch) else self.frame_index
                var res = self.db.search_unified_scratch(
                    self.search_scratch,
                    query_stance=self.query_stance,
                    cont_idx=-1,
                    continuing_bias=Float32(0.0),
                    cur_clip=-1,
                    cur_time=Float32(0.0),
                    exclude_window=Float32(0.0),
                    stance_mismatch_cost=self.cfg.stance_mismatch_cost,
                    transition_cost=self.cfg.transition_cost,
                    curr_ignore_idx=curr_idx,
                    ignore_range_end=self.cfg.ignore_range_end,
                    ignore_surrounding=self.cfg.ignore_surrounding,
                    respect_ranges=True,
                )
                var best = res[0]
                var cost = res[1]
                self.last_cost = cost
                if best != self.frame_index and best >= 0:
                    self.db.pose_at(best, self.trns)
                    self.inert.transition(self.out, self.curr, self.trns)
                    self.frame_index = best
                    self.transitions += 1
                    self.just_transitioned = True
            self.search_timer = self.cfg.search_time
        self.search_timer -= dt

        if self.lmm_enabled and len(self.nets) > 0:
            self.nets[0].step(self.features_curr, self.latent_curr, dt)
            var root_p = self.curr.pos[0]
            var root_r = self.curr.rot[0]
            self.nets[0].decompress(self.curr, self.curr_contacts, self.features_curr, self.latent_curr, root_p, root_r, dt)
        else:
            self.frame_index = self.db.trajectory_index_clamp(self.frame_index, 1)
            self.db.pose_at(self.frame_index, self.curr)
            self.curr_contacts[0] = self.db.contact(self.frame_index, 0)
            self.curr_contacts[1] = self.db.contact(self.frame_index, 1)
        self.inert.update(self.out, self.curr, self.cfg.inertialize_halflife, dt)

    def _adjust(mut self, dt: Float32):
        if self.cfg.adjustment:
            var ap = self.out.pos[0]
            var ar = self.out.rot[0]
            if self.cfg.adjustment_by_velocity:
                ap = _adjust_position_by_velocity(self.out.pos[0], self.out.vel[0], self.sim_position, self.cfg.adjust_position_max_ratio, self.cfg.adjust_position_halflife, dt)
                ar = _adjust_rotation_by_velocity(self.out.rot[0], self.out.ang[0], self.sim_rotation, self.cfg.adjust_rotation_max_ratio, self.cfg.adjust_rotation_halflife, dt)
            else:
                ap = mm_damp_adjustment_vec(self.sim_position - ap, self.cfg.adjust_position_halflife, dt) + ap
                ar = mm_quat_mul(mm_damp_adjustment_quat(mm_quat_abs(mm_quat_mul_inv(self.sim_rotation, ar).normalized()), self.cfg.adjust_rotation_halflife, dt), ar).normalized()
            self.inert.root_adjust(self.out.pos[0], self.out.rot[0], ap, ar)
        if self.cfg.clamping:
            var cp = _clamp_position(self.out.pos[0], self.sim_position, self.cfg.clamp_max_distance)
            var cr = _clamp_rotation(self.out.rot[0], self.sim_rotation, self.cfg.clamp_max_angle)
            self.inert.root_adjust(self.out.pos[0], self.out.rot[0], cp, cr)

    def update(mut self, inp: MmInput, dt: Float32 = 1.0 / 60.0):
        """One 60 Hz tick with a free-moving simulation object."""
        self._animate(inp, dt)
        mm_spring_character_update(self.sim_position, self.sim_velocity, self.sim_acceleration, self.desired_velocity, self.cfg.velocity_halflife, dt)
        mm_simple_spring_quat(self.sim_rotation, self.sim_angular_velocity, self.desired_rotation, self.cfg.rotation_halflife, dt)
        self._adjust(dt)

    def update_kcc(mut self, inp: MmInput, mut kcc: CharacterController, mut world: PhysicsWorld, dt: Float32 = 1.0 / 60.0):
        """One tick where the simulation object is a kinematic `CharacterController`: the
        spring proposes the move, the controller collides it, and the result (its foot point)
        becomes the simulation position the animation is pulled toward."""
        self._animate(inp, dt)
        var prev = self.sim_position
        var p = prev
        mm_spring_character_update(p, self.sim_velocity, self.sim_acceleration, self.desired_velocity, self.cfg.velocity_halflife, dt)
        var move = (p - prev) * (Float32(1) / max(dt, Float32(1.0e-6)))
        _ = kcc.move_and_slide(world, Vec3(move.x, 0, move.z), dt)
        var foot = kcc.foot_position()
        self.sim_position = foot
        mm_simple_spring_quat(self.sim_rotation, self.sim_angular_velocity, self.desired_rotation, self.cfg.rotation_halflife, dt)
        kcc.yaw = mm_quat_yaw(self.sim_rotation) * _RAD2DEG
        self._adjust(dt)

    def update_kcc(mut self, inp: MmInput, kcc: CharacterController, dt: Float32 = 1.0 / 60.0):
        """One tick clamped to an already-stepped ECS `CharacterController`: synchronizes
        `sim_position`/`sim_velocity`/`sim_rotation` to the live KCC foot point and facing
        without double-stepping physics."""
        self._animate(inp, dt)
        self.sim_position = kcc.foot_position()
        self.sim_velocity = Vec3(kcc.velocity.x, Float32(0.0), kcc.velocity.z)
        self.sim_acceleration = Vec3()
        mm_simple_spring_quat(self.sim_rotation, self.sim_angular_velocity, self.desired_rotation, self.cfg.rotation_halflife, dt)
        var kcc_rot = mm_yaw_quat(kcc.yaw / _RAD2DEG)
        if self.cfg.clamping:
            self.sim_rotation = _clamp_rotation(self.sim_rotation, kcc_rot, self.cfg.clamp_max_angle)
        self._adjust(dt)

    def update_from_input(mut self, imap: InputMap, camera_azimuth: Float32 = 0, dt: Float32 = 1.0 / 60.0):
        self.update(mm_input_from_map(imap, camera_azimuth), dt)

    # ------------------------------------------------------------------ output

    def pose(self) -> ref [self.out] MmPose:
        return self.out

    def placement(self) -> Placement:
        """Root position and heading (degrees) for drawing / `PhysicalAnimator`."""
        return Placement(self.out.pos[0], Vec3(1, 1, 1), mm_quat_yaw(self.out.rot[0]) * _RAD2DEG)

    def write_model_pose(self, mut pose: Pose):
        """Local node transforms for `mm_stick_biped_model(db)` under `placement()`."""
        var n = self.db.nbones
        pose.resize(n)
        var yaw = mm_yaw_quat(mm_quat_yaw(self.out.rot[0]))
        pose.t[0] = Vec3()
        pose.r[0] = yaw.conjugate().multiply(self.out.rot[0]).normalized()
        pose.s[0] = Vec3(1, 1, 1)
        for i in range(1, n):
            pose.t[i] = self.out.pos[i]
            pose.r[i] = self.out.rot[i]
            pose.s[i] = Vec3(1, 1, 1)

    def global_positions(self) -> List[Vec3]:
        var gp = List[Vec3](length=self.db.nbones, fill=Vec3())
        var gr = List[Quat](length=self.db.nbones, fill=Quat())
        for i in range(self.db.nbones):
            var p = self.db.parents[i]
            if p < 0:
                gp[i] = self.out.pos[i]
                gr[i] = self.out.rot[i]
            else:
                gp[i] = gr[p].rotate(self.out.pos[i]) + gp[p]
                gr[i] = gr[p].multiply(self.out.rot[i]).normalized()
        return gp^

    # ------------------------------------------------------------------ foot locking & stride warp (#048)

    @staticmethod
    def _apply_foot_lock(
        mut leg: MotionMatchFootLock,
        speed_thresh: Float32,
        max_height: Float32,
        mut skel: SkeletonInstance,
        model: NativeModel,
        dt: Float32,
        ground_y_model: Float32,
        root_pos_world: Vec3 = Vec3(),
        root_rot_world: Quat = Quat.identity(),
        contact_hint: Int = -1,
    ):
        """World-space contact-tagged foot lock with root-heading-aligned knee pole."""
        if leg.ankle_node < 0 or leg.ankle_node >= skel.node_count:
            return
        var q_root = root_rot_world.normalized()
        var q_root_inv = q_root.conjugate()
        var ankle_model = skel.global_position(leg.ankle_node)
        var ankle_world = root_pos_world + q_root.rotate(ankle_model)
        var pin_model = ankle_model
        if leg.toe_node >= 0 and leg.toe_node < skel.node_count:
            var toe_model = skel.global_position(leg.toe_node)
            if toe_model.y < ankle_model.y:
                pin_model = Vec3(ankle_model.x, toe_model.y, ankle_model.z)
        var speed = Float32(0.0)
        if leg.has_prev and dt > Float32(1.0e-5):
            speed = (ankle_world - leg.prev_pos_world).length() / dt
        var near_ground = pin_model.y <= ground_y_model + max_height
        var want_lock = (contact_hint == 1) if contact_hint >= 0 else (near_ground and speed <= speed_thresh)
        if want_lock and not leg.locked:
            leg.locked = True
            var lock_m = Vec3(ankle_model.x, max(ground_y_model, ankle_model.y), ankle_model.z)
            leg.locked_pos_model = lock_m
            leg.locked_pos_world = root_pos_world + q_root.rotate(lock_m)
        elif not want_lock:
            leg.locked = False

        var target_w = Float32(1.0) if leg.locked else Float32(0.0)
        var step_w = min(Float32(1.0), dt / Float32(0.06))
        if leg.lock_weight < target_w:
            leg.lock_weight = min(target_w, leg.lock_weight + step_w)
        else:
            leg.lock_weight = max(target_w, leg.lock_weight - step_w)

        if leg.lock_weight > Float32(0.01) and leg.hip_node >= 0 and leg.knee_node >= 0:
            # Project world-space pinned foot back into current model frame so moving root stays planted
            var target_model = q_root_inv.rotate(leg.locked_pos_world - root_pos_world)
            leg.locked_pos_model = target_model
            var hip_q = skel.global_rotation(leg.hip_node)
            var knee_fwd = hip_q.rotate(Vec3(Float32(0.0), Float32(0.0), Float32(1.0)))
            if knee_fwd.length_squared() < Float32(1.0e-5):
                knee_fwd = Vec3(Float32(0.0), Float32(0.0), Float32(1.0))
            else:
                knee_fwd = knee_fwd.normalized()
            var pole = skel.global_position(leg.knee_node) + knee_fwd * Float32(0.25)
            skel.solve_two_bone(
                leg.hip_node,
                leg.knee_node,
                leg.ankle_node,
                target_model,
                pole,
                model,
                leg.lock_weight,
            )
        var post_model = skel.global_position(leg.ankle_node)
        leg.prev_pos_model = post_model
        leg.prev_pos_world = root_pos_world + q_root.rotate(post_model)
        leg.has_prev = True

    @staticmethod
    def _raycast_leg_ground_y(
        leg: MotionMatchFootLock,
        skel: SkeletonInstance,
        root_pos_world: Vec3,
        root_rot_world: Quat,
        fallback_ground_y_model: Float32,
        phys_addr: Int,
        ignore_body_id: Int = -1,
    ) -> Float32:
        """Casts a world-space vertical terrain ray above the foot ankle and converts the
        hit height back into model-space Y."""
        if phys_addr == 0 or leg.ankle_node < 0 or leg.ankle_node >= skel.node_count:
            return fallback_ground_y_model
        ref phys = Pointer[PhysicsWorld, ImmAnyOrigin](unsafe_from_address=phys_addr)[unsafe_offset=0]
        var q_root = root_rot_world.normalized()
        var ankle_m = skel.global_position(leg.ankle_node)
        var ankle_w = root_pos_world + q_root.rotate(ankle_m)
        var ray_orig = Vec3(ankle_w.x, ankle_w.y + Float32(0.55), ankle_w.z)
        var hit = phys.raycast(
            ray_orig, Vec3(Float32(0.0), Float32(-1.0), Float32(0.0)), Float32(1.8), ignore_body_id=ignore_body_id
        )
        if hit.hit:
            var local_hit = q_root.conjugate().rotate(hit.point - root_pos_world)
            return local_hit.y
        return fallback_ground_y_model

    @staticmethod
    def _apply_spatial_stride_warp(
        leg: MotionMatchFootLock,
        hip_node: Int,
        stride_scale: Float32,
        travel_dir_model: Vec3,
        in_contact: Bool,
        mut skel: SkeletonInstance,
        model: NativeModel,
    ):
        """Warps horizontal foot stride offset along `travel_dir_model` relative to `hip_node`
        via analytic 2-bone IK so foot displacement physically matches KCC velocity."""
        if (
            in_contact
            or abs(stride_scale - Float32(1.0)) <= Float32(0.02)
            or leg.hip_node < 0
            or leg.knee_node < 0
            or leg.ankle_node < 0
            or leg.ankle_node >= skel.node_count
        ):
            return
        var dir_len2 = travel_dir_model.x * travel_dir_model.x + travel_dir_model.z * travel_dir_model.z
        if dir_len2 < Float32(1.0e-5):
            return
        var inv_dl = Float32(1.0) / sqrt(dir_len2)
        var dir_h = Vec3(travel_dir_model.x * inv_dl, Float32(0.0), travel_dir_model.z * inv_dl)
        var pivot_idx = hip_node if (hip_node >= 0 and hip_node < skel.node_count) else leg.hip_node
        var p_hip = skel.global_position(pivot_idx)
        var p_ank = skel.global_position(leg.ankle_node)
        var rel = p_ank - p_hip
        var along = rel.x * dir_h.x + rel.z * dir_h.z
        var delta_along = along * (stride_scale - Float32(1.0))
        if abs(delta_along) <= Float32(1.0e-4):
            return
        var target = Vec3(p_ank.x + dir_h.x * delta_along, p_ank.y, p_ank.z + dir_h.z * delta_along)
        var hip_q = skel.global_rotation(leg.hip_node)
        var knee_fwd = hip_q.rotate(Vec3(Float32(0.0), Float32(0.0), Float32(1.0)))
        if knee_fwd.length_squared() < Float32(1.0e-5):
            knee_fwd = Vec3(Float32(0.0), Float32(0.0), Float32(1.0))
        else:
            knee_fwd = knee_fwd.normalized()
        var pole = skel.global_position(leg.knee_node) + knee_fwd * Float32(0.25)
        skel.solve_two_bone(
            leg.hip_node,
            leg.knee_node,
            leg.ankle_node,
            target,
            pole,
            model,
            Float32(1.0),
        )

    def apply_pose_and_contacts(
        mut self,
        mut skel: SkeletonInstance,
        model: NativeModel,
        bone_to_node: List[Int],
        dt: Float32,
        eff_vel_world: Vec3,
        root_pos_world: Vec3,
        root_rot_world: Quat,
        ground_y_model: Float32 = Float32(0.0),
        clamp_to_kcc: Bool = True,
        apply_stride_warp: Bool = True,
        phys_addr: Int = 0,
        ignore_body_id: Int = -1,
    ) -> Tuple[Array[Bool, 2], Array[Float32, 2]]:
        """Writes `self.out` to `skel`, applies spatial stride warping, terrain-raycast ground
        probing, and world-space contact-tagged foot locking directly on `MmController` (#048).
        Returns `(contacts[2], leg_ground_y[2])`."""
        skel.ensure_topology(model)
        var nb = self.out.count()
        var n_map = len(bone_to_node)
        var q_root = root_rot_world.normalized()
        var root_res_t = Vec3()
        var root_res_r = Quat.identity()
        var has_sim_node = False
        if nb > 0:
            var root_node = bone_to_node[0] if n_map > 0 else 0
            var root_ref_rot = q_root if clamp_to_kcc else mm_yaw_quat(mm_quat_yaw(self.out.rot[0]))
            root_res_t = q_root.conjugate().rotate(self.out.pos[0] - root_pos_world)
            root_res_r = root_ref_rot.conjugate().multiply(self.out.rot[0]).normalized()
            if root_node >= 0 and root_node < skel.pose.count():
                skel.pose.t[root_node] = root_res_t
                skel.pose.r[root_node] = root_res_r
                has_sim_node = True
        for bi in range(1, nb):
            var node_i = bone_to_node[bi] if bi < n_map else bi
            if node_i >= 0 and node_i < skel.pose.count():
                if not has_sim_node and bi < len(self.db.parents) and self.db.parents[bi] == 0:
                    skel.pose.t[node_i] = root_res_t + root_res_r.rotate(self.out.pos[bi])
                    skel.pose.r[node_i] = root_res_r.multiply(self.out.rot[bi]).normalized()
                else:
                    skel.pose.t[node_i] = self.out.pos[bi]
                    skel.pose.r[node_i] = self.out.rot[bi]
        skel.update_matrices(model)

        var lc = self.curr_contacts[0] if len(self.curr_contacts) > 0 else False
        var rc = self.curr_contacts[1] if len(self.curr_contacts) > 1 else False
        var out_contacts: Array[Bool, 2] = [lc, rc]

        # Compute stride-warp ratio from actual/desired world speed vs MmController root speed
        var des_spd = sqrt(eff_vel_world.x * eff_vel_world.x + eff_vel_world.z * eff_vel_world.z)
        var clip_spd = (
            sqrt(self.out.vel[0].x * self.out.vel[0].x + self.out.vel[0].z * self.out.vel[0].z)
            if nb > 0
            else Float32(0.0)
        )
        if clip_spd > Float32(0.15) and des_spd > Float32(0.10):
            self.stride_warp_scale = max(Float32(0.65), min(Float32(1.45), des_spd / clip_spd))
        else:
            self.stride_warp_scale = Float32(1.0)

        # Auto-resolve hip & leg chain indices from MmDatabase bone map if not configured yet
        if self.hip_node <= 0 and self.db.bone_hips > 0:
            var hn = bone_to_node[self.db.bone_hips] if self.db.bone_hips < n_map else self.db.bone_hips
            if hn >= 0 and hn < skel.node_count:
                self.hip_node = hn
        if self.left_leg.ankle_node < 0 and self.db.bone_left_foot > 0:
            var la = bone_to_node[self.db.bone_left_foot] if self.db.bone_left_foot < n_map else self.db.bone_left_foot
            var ltoe = (
                (bone_to_node[self.db.bone_left_toe] if self.db.bone_left_toe < n_map else self.db.bone_left_toe)
                if self.db.bone_left_toe > 0
                else -1
            )
            var lk = skel.parents[la] if (la >= 0 and la < len(skel.parents)) else -1
            var lh = skel.parents[lk] if (lk >= 0 and lk < len(skel.parents)) else -1
            if lh >= 0 and lk >= 0 and la >= 0:
                self.left_leg = MotionMatchFootLock.make(lh, lk, la, ltoe)
                self.left_foot_node = la
        if self.right_leg.ankle_node < 0 and self.db.bone_right_foot > 0:
            var ra = bone_to_node[self.db.bone_right_foot] if self.db.bone_right_foot < n_map else self.db.bone_right_foot
            var rtoe = (
                (bone_to_node[self.db.bone_right_toe] if self.db.bone_right_toe < n_map else self.db.bone_right_toe)
                if self.db.bone_right_toe > 0
                else -1
            )
            var rk = skel.parents[ra] if (ra >= 0 and ra < len(skel.parents)) else -1
            var rh = skel.parents[rk] if (rk >= 0 and rk < len(skel.parents)) else -1
            if rh >= 0 and rk >= 0 and ra >= 0:
                self.right_leg = MotionMatchFootLock.make(rh, rk, ra, rtoe)
                self.right_foot_node = ra

        if apply_stride_warp and abs(self.stride_warp_scale - Float32(1.0)) > Float32(0.02):
            var travel_m = q_root.conjugate().rotate(eff_vel_world)
            Self._apply_spatial_stride_warp(
                self.left_leg,
                self.hip_node,
                self.stride_warp_scale,
                travel_m,
                lc,
                skel,
                model,
            )
            Self._apply_spatial_stride_warp(
                self.right_leg,
                self.hip_node,
                self.stride_warp_scale,
                travel_m,
                rc,
                skel,
                model,
            )

        var safe_dt = max(Float32(1.0e-5), dt)
        var l_gy = Self._raycast_leg_ground_y(
            self.left_leg, skel, root_pos_world, q_root, ground_y_model, phys_addr, ignore_body_id
        )
        var r_gy = Self._raycast_leg_ground_y(
            self.right_leg, skel, root_pos_world, q_root, ground_y_model, phys_addr, ignore_body_id
        )
        var out_gy: Array[Float32, 2] = [l_gy, r_gy]
        if self.enable_foot_lock:
            Self._apply_foot_lock(
                self.left_leg,
                self.foot_lock_speed_thresh,
                self.foot_lock_max_height,
                skel,
                model,
                safe_dt,
                l_gy,
                root_pos_world,
                q_root,
                1 if lc else 0,
            )
            Self._apply_foot_lock(
                self.right_leg,
                self.foot_lock_speed_thresh,
                self.foot_lock_max_height,
                skel,
                model,
                safe_dt,
                r_gy,
                root_pos_world,
                q_root,
                1 if rc else 0,
            )
        return (out_contacts^, out_gy^)
