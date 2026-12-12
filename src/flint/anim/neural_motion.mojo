"""Pure animation-side Neural Motion Inbetweening & Active-PD Ragdoll Node (`flint.anim.neural_motion`).

Strictly decoupled from `flint.ml` (zero ML/GPU imports in `flint.anim.*`):
- `NeuralMotionClip` & `NeuralTargetRequest`: pure-anim SOMA motion buffers and transition requests.
- `NeuralInbetweenComponent` (`SerializableComponent`):
  1. 4-frame SOMA context ring buffer (`push_context_pose`, `ordered_context`).
  2. Priority target-pose request queue (`enqueue_target`, `pop_request`).
  3. Double-buffered 30 Hz playback cursor (`commit_back_buffer`, `swap_buffers_if_ready`,
     `sample_current`, `needs_refill`).
  4. 4-channel foot-contact lock hook for `FootPlantSolver` (`foot_stance_mask`,
     `apply_foot_locks`).
  5. Active-PD `ArticulatedRagdoll` target-pose blending (`drive_active_pd_ragdoll`).
  6. Graceful zero-pop fallback to `Inertializer` when neural clips are unavailable or
     weights are absent (`evaluate_with_fallback`).

Connect to live inference or procedural synthesis via `flint.ml.neural_motion_bridge.MotionBricksWorker`.
"""

from std.collections import Dict, List
from std.math import abs, floor, isfinite, max, min, sqrt
from flint.anim.mocap_types import (
    MbQuat,
    MbVec3,
    MbXform,
    _lerp3,
    quat_slerp,
    soma_joint_names,
)
from flint.anim.pose import Inertializer, Pose, SkeletonInstance, blend_into
from flint.anim.procedural import FootPlantSolver, Placement
from flint.anim.ragdoll import ArticulatedRagdoll
from flint.anim.soma_retarget import mapped_bone
from flint.assets.model import NativeModel
from flint.assets.json import JsonDocument
from flint.core.math import Quat, Vec3
from flint.core.serial import BlobReader, BlobWriter, fourcc
from flint.ecs.world import STORAGE_TABLE, comp_hash64
from flint.scene.transform_hierarchy import SerializableComponent

comptime NEURAL_CONTEXT_FRAMES: Int = 4
comptime NEURAL_SAMPLE_RATE: Float32 = 30.0
comptime NEURAL_FOOT_CHANNELS: Int = 4
comptime NEURAL_MAX_PENDING_REQUESTS: Int = 8


@always_inline
def _clamp01(v: Float32) -> Float32:
    if not isfinite(v):
        return Float32(0.0)
    return max(Float32(0.0), min(Float32(1.0), v))


@always_inline
def _mb_vec3_finite(v: MbVec3) -> Bool:
    return isfinite(v.x) and isfinite(v.y) and isfinite(v.z)


@always_inline
def _mb_vec3_to_vec3(v: MbVec3, fallback: Vec3 = Vec3()) -> Vec3:
    if not _mb_vec3_finite(v):
        return fallback
    return Vec3(v.x, v.y, v.z)


@always_inline
def _mb_quat_unit(q: MbQuat) -> MbQuat:
    if not (isfinite(q.x) and isfinite(q.y) and isfinite(q.z) and isfinite(q.w)):
        return MbQuat.identity()
    var l2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w
    if not isfinite(l2) or l2 < Float32(1.0e-12):
        return MbQuat.identity()
    var inv = Float32(1.0) / sqrt(l2)
    var n = MbQuat(q.x * inv, q.y * inv, q.z * inv, q.w * inv)
    if not (isfinite(n.x) and isfinite(n.y) and isfinite(n.z) and isfinite(n.w)):
        return MbQuat.identity()
    return n


@always_inline
def _mb_quat_canonical(q: MbQuat) -> MbQuat:
    var u = _mb_quat_unit(q)
    if u.w < Float32(0.0):
        return MbQuat(-u.x, -u.y, -u.z, -u.w)
    return u


@always_inline
def _mb_quat_align(q: MbQuat, ref_q: MbQuat) -> MbQuat:
    var u = _mb_quat_unit(q)
    var r = _mb_quat_unit(ref_q)
    if u.x * r.x + u.y * r.y + u.z * r.z + u.w * r.w < Float32(0.0):
        return MbQuat(-u.x, -u.y, -u.z, -u.w)
    return u


@always_inline
def _quat_unit(q: Quat) -> Quat:
    if not (isfinite(q.x) and isfinite(q.y) and isfinite(q.z) and isfinite(q.w)):
        return Quat()
    var l2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w
    if not isfinite(l2) or l2 < Float32(1.0e-12):
        return Quat()
    var inv = Float32(1.0) / sqrt(l2)
    var n = Quat(q.x * inv, q.y * inv, q.z * inv, q.w * inv)
    if not (isfinite(n.x) and isfinite(n.y) and isfinite(n.z) and isfinite(n.w)):
        return Quat()
    return n


@always_inline
def _quat_align(q: Quat, ref_q: Quat) -> Quat:
    var u = _quat_unit(q)
    var r = _quat_unit(ref_q)
    if u.dot(r) < Float32(0.0):
        return Quat(-u.x, -u.y, -u.z, -u.w)
    return u


@always_inline
def _mb_quat_to_quat(q: MbQuat) -> Quat:
    var n = _mb_quat_unit(q)
    return Quat(n.x, n.y, n.z, n.w)


@always_inline
def _mb_quat_to_quat_aligned(q: MbQuat, ref_q: Quat) -> Quat:
    return _quat_align(_mb_quat_to_quat(q), ref_q)


@always_inline
def _clamp_contacts(c: SIMD[DType.float32, 4]) -> SIMD[DType.float32, 4]:
    return SIMD[DType.float32, 4](
        _clamp01(c[0]),
        _clamp01(c[1]),
        _clamp01(c[2]),
        _clamp01(c[3]),
    )


@always_inline
def _lerp_contacts(
    a: SIMD[DType.float32, 4],
    b: SIMD[DType.float32, 4],
    t: Float32,
) -> SIMD[DType.float32, 4]:
    var u = _clamp01(t)
    return _clamp_contacts(a) * (Float32(1.0) - u) + _clamp_contacts(b) * u


def _sanitize_mb_pose(pose: List[MbXform], ref_pose: List[MbXform]) -> List[MbXform]:
    """Normalize all quaternions in `pose`, guard non-finite positions, and hemisphere-align to `ref_pose`."""
    var nj = len(pose)
    var n_ref = len(ref_pose)
    var out = List[MbXform](capacity=nj)
    for j in range(nj):
        var p = pose[j].p
        if not _mb_vec3_finite(p):
            p = ref_pose[j].p if (j < n_ref and _mb_vec3_finite(ref_pose[j].p)) else MbVec3(0.0, 0.0, 0.0)
        var q = _mb_quat_align(pose[j].q, ref_pose[j].q) if j < n_ref else _mb_quat_canonical(pose[j].q)
        out.append(MbXform(p, q))
    return out^


def _align_anim_pose(mut pose: Pose, ref_pose: Pose):
    """Normalize all quaternions in `pose` and hemisphere-align to `ref_pose` (or positive-w if sizes differ)."""
    var n = pose.count()
    var has_ref = ref_pose.count() == n
    for i in range(n):
        if has_ref:
            pose.r[i] = _quat_align(pose.r[i], ref_pose.r[i])
        else:
            var u = _quat_unit(pose.r[i])
            if u.w < Float32(0.0):
                u = Quat(-u.x, -u.y, -u.z, -u.w)
            pose.r[i] = u


def _poses_discontinuous(a: List[MbXform], b: List[MbXform]) -> Bool:
    """True if switching from SOMA pose `a` to `b` has a noticeable root or joint jump."""
    var nj = min(len(a), len(b))
    if nj == 0:
        return False
    if _mb_vec3_finite(a[0].p) and _mb_vec3_finite(b[0].p):
        if (b[0].p - a[0].p).length() > Float32(0.02):
            return True
    for j in range(nj):
        var qa = _mb_quat_unit(a[j].q)
        var qb = _mb_quat_unit(b[j].q)
        var d = abs(qa.x * qb.x + qa.y * qb.y + qa.z * qb.z + qa.w * qb.w)
        if Float32(1.0) - d > Float32(0.0005):
            return True
    return False


# ---------------------------------------------------------------------------
# Pure-Anim SOMA Motion Buffers & Requests
# ---------------------------------------------------------------------------


@fieldwise_init
struct NeuralPoseSample(Copyable, Movable):
    """Interpolated SOMA pose + 4-channel foot contact probabilities."""

    var pose: List[MbXform]
    var contacts: SIMD[DType.float32, 4]
    var used_neural: Bool


struct NeuralMotionClip(Copyable, Movable):
    """Double-bufferable 30 Hz SOMA motion window with 4-channel foot contact curves.

    Channels of `contacts[f]`: `[LeftFoot, LeftToeBase, RightFoot, RightToeBase]` in `[0, 1]`.
    """

    var poses: List[List[MbXform]]
    var contacts: List[SIMD[DType.float32, 4]]
    var sample_rate: Float32
    var generation_id: UInt64
    var from_neural_model: Bool

    def __init__(out self, sample_rate: Float32 = NEURAL_SAMPLE_RATE):
        self.poses = List[List[MbXform]]()
        self.contacts = List[SIMD[DType.float32, 4]]()
        self.sample_rate = sample_rate if (isfinite(sample_rate) and sample_rate > Float32(0.0)) else NEURAL_SAMPLE_RATE
        self.generation_id = 0
        self.from_neural_model = False

    def num_frames(self) -> Int:
        return len(self.poses)

    def duration_seconds(self) -> Float32:
        var n = len(self.poses)
        if n <= 1:
            return Float32(0.0)
        return Float32(n - 1) / self.sample_rate

    def is_empty(self) -> Bool:
        return len(self.poses) == 0

    def sanitize_quaternions(mut self, ref_pose: List[MbXform] = List[MbXform]()):
        """Normalize all joint quaternions and enforce frame-to-frame hemisphere continuity."""
        var n = len(self.poses)
        for f in range(n):
            if f == 0:
                self.poses[0] = _sanitize_mb_pose(self.poses[0], ref_pose)
            else:
                self.poses[f] = _sanitize_mb_pose(self.poses[f], self.poses[f - 1])
            if f < len(self.contacts):
                self.contacts[f] = _clamp_contacts(self.contacts[f])

    def sample(self, time_seconds: Float32) -> NeuralPoseSample:
        """Sample interpolated local joint transforms and 4-channel foot contacts at `time_seconds`."""
        var n = len(self.poses)
        if n == 0:
            return NeuralPoseSample(List[MbXform](), SIMD[DType.float32, 4](0.0), False)
        var dur = self.duration_seconds()
        var t = max(Float32(0.0), min(dur, time_seconds)) if isfinite(time_seconds) else Float32(0.0)
        var frame_f = t * self.sample_rate
        var i0 = Int(floor(frame_f))
        if i0 >= n - 1:
            var c_last = _clamp_contacts(self.contacts[n - 1]) if len(self.contacts) >= n else SIMD[DType.float32, 4](0.0)
            if n >= 2:
                return NeuralPoseSample(_sanitize_mb_pose(self.poses[n - 1], self.poses[n - 2]), c_last, True)
            return NeuralPoseSample(_sanitize_mb_pose(self.poses[n - 1], List[MbXform]()), c_last, True)
        var i1 = i0 + 1
        var alpha = _clamp01(frame_f - Float32(i0))
        var nj = len(self.poses[i0])
        var out_pose = List[MbXform](capacity=nj)
        for j in range(nj):
            var x0 = self.poses[i0][j]
            var x1 = self.poses[i1][j] if j < len(self.poses[i1]) else x0
            var p0 = x0.p if _mb_vec3_finite(x0.p) else MbVec3(0.0, 0.0, 0.0)
            var p1 = x1.p if _mb_vec3_finite(x1.p) else p0
            var q0 = _mb_quat_unit(x0.q)
            var q1 = _mb_quat_align(x1.q, q0)
            var q = _mb_quat_align(quat_slerp(q0, q1, alpha), q0)
            out_pose.append(MbXform(_lerp3(p0, p1, alpha), q))
        var c0 = self.contacts[i0] if i0 < len(self.contacts) else SIMD[DType.float32, 4](0.0)
        var c1 = self.contacts[i1] if i1 < len(self.contacts) else c0
        return NeuralPoseSample(out_pose^, _lerp_contacts(c0, c1, alpha), True)


struct NeuralTargetRequest(Copyable, Movable):
    """Queued transition target for neural motion inbetweening."""

    var target_poses: List[List[MbXform]]
    var desired_heading_x: Float32
    var desired_heading_z: Float32
    var priority: Int
    var request_id: UInt64
    var preserve_endpoints: Bool

    def __init__(
        out self,
        var target_poses: List[List[MbXform]],
        desired_heading_x: Float32 = 1.0,
        desired_heading_z: Float32 = 0.0,
        priority: Int = 0,
        request_id: UInt64 = 0,
        preserve_endpoints: Bool = True,
    ):
        self.target_poses = target_poses^
        self.desired_heading_x = desired_heading_x if isfinite(desired_heading_x) else Float32(1.0)
        self.desired_heading_z = desired_heading_z if isfinite(desired_heading_z) else Float32(0.0)
        self.priority = priority
        self.request_id = request_id
        self.preserve_endpoints = preserve_endpoints


# ---------------------------------------------------------------------------
# Pose Mapping Helper (SOMA MbXform -> Flint Pose)
# ---------------------------------------------------------------------------


def mb_pose_to_anim_pose(
    mb_pose: List[MbXform],
    base_pose: Pose,
    joint_to_node: List[Int],
) -> Pose:
    """Project SOMA `MbXform` joint transforms onto a Flint `Pose` using `joint_to_node`.

    Preserves target rig bone offsets (`base_pose.t[node]`) for all non-root joints (`j > 0`)
    while transferring animated root translation on SOMA joint 0 (`Hips`), and guarantees all
    output quaternions are unit-length and hemisphere-aligned to `base_pose.r[node]`.
    """
    var out = base_pose.copy()
    var node_count = out.count()
    for i in range(node_count):
        out.r[i] = _quat_unit(out.r[i])
    var written = List[Bool](length=node_count, fill=False)
    var n_map = min(len(mb_pose), len(joint_to_node))
    for j in range(n_map):
        var node = joint_to_node[j]
        if node >= 0 and node < node_count and not written[node]:
            written[node] = True
            if j == 0:
                out.t[node] = _mb_vec3_to_vec3(mb_pose[j].p, out.t[node])
            out.r[node] = _mb_quat_to_quat_aligned(mb_pose[j].q, out.r[node])
    return out^


# ---------------------------------------------------------------------------
# NeuralInbetweenComponent (ECS SerializableComponent)
# ---------------------------------------------------------------------------


struct NeuralInbetweenComponent(SerializableComponent):
    """Real-time neural locomotion & active-PD ragdoll playback component (pure `flint.anim`)."""

    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.anim.NeuralInbetweenComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "NeuralInbetweenComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("ANMB")
    comptime SCHEMA_VERSION: Int = 2

    # 1. 4-frame SOMA context ring buffer
    var context_ring: List[List[MbXform]]
    var context_head: Int
    var context_count: Int

    # 2. Target-pose request queue
    var pending_requests: List[NeuralTargetRequest]
    var next_request_id: UInt64

    # 3. Double-buffered playback cursor
    var front_clip: NeuralMotionClip
    var back_clip: NeuralMotionClip
    var back_ready: Bool
    var playback_time: Float32
    var low_water_seconds: Float32
    var enabled: Bool

    # 4. Foot-contact lock parameters (for FootPlantSolver)
    var contact_threshold: Float32
    var last_contacts: SIMD[DType.float32, 4]

    # 5. Active-PD ArticulatedRagdoll & Parkour IK contact targets
    var ragdoll_blend_weight: Float32
    var active_pd_motor_scale: Float32
    var hand_ik_target_l: Vec3
    var hand_ik_target_r: Vec3
    var foot_ik_target: Vec3
    var hand_ik_weight: Float32
    var foot_ik_weight: Float32

    # 6. Graceful Inertializer fallback state & cached SOMA -> NativeModel node mapping
    var fallback_inertializer: Inertializer
    var fallback_halflife: Float32
    var fallback_active: Bool
    var last_used_neural: Bool
    var pending_swap_blend: Bool
    var completed_swaps: Int
    var joint_to_node: List[Int]
    var joint_map_model_id: UInt64
    var last_mb_pose: List[MbXform]
    var last_out_pose: Pose

    def __init__(
        out self,
        enabled: Bool = True,
        low_water_seconds: Float32 = 0.25,
        contact_threshold: Float32 = 0.55,
        ragdoll_blend_weight: Float32 = 1.0,
        active_pd_motor_scale: Float32 = 1.0,
        fallback_halflife: Float32 = 0.12,
    ):
        self.context_ring = List[List[MbXform]](capacity=NEURAL_CONTEXT_FRAMES)
        for _ in range(NEURAL_CONTEXT_FRAMES):
            self.context_ring.append(List[MbXform]())
        self.context_head = 0
        self.context_count = 0

        self.pending_requests = List[NeuralTargetRequest]()
        self.next_request_id = 1

        self.front_clip = NeuralMotionClip()
        self.back_clip = NeuralMotionClip()
        self.back_ready = False
        self.playback_time = Float32(0.0)
        self.low_water_seconds = max(Float32(0.03), low_water_seconds) if isfinite(low_water_seconds) else Float32(0.25)
        self.enabled = enabled

        self.contact_threshold = _clamp01(contact_threshold)
        self.last_contacts = SIMD[DType.float32, 4](0.0)

        self.ragdoll_blend_weight = _clamp01(ragdoll_blend_weight)
        self.active_pd_motor_scale = max(Float32(0.0), active_pd_motor_scale) if isfinite(active_pd_motor_scale) else Float32(1.0)
        self.hand_ik_target_l = Vec3()
        self.hand_ik_target_r = Vec3()
        self.foot_ik_target = Vec3()
        self.hand_ik_weight = Float32(0.0)
        self.foot_ik_weight = Float32(0.0)

        self.fallback_inertializer = Inertializer()
        self.fallback_halflife = max(Float32(0.01), fallback_halflife) if isfinite(fallback_halflife) else Float32(0.12)
        self.fallback_active = True
        self.last_used_neural = False
        self.pending_swap_blend = False
        self.completed_swaps = 0
        self.joint_to_node = List[Int]()
        self.joint_map_model_id = 0
        self.last_mb_pose = List[MbXform]()
        self.last_out_pose = Pose()

    def resolve_joint_map(mut self, model: NativeModel, model_id: UInt64 = 0):
        """Resolve and cache SOMA-30 joint -> `NativeModel` node indices (pure `flint.anim`)."""
        if len(self.joint_to_node) > 0 and self.joint_map_model_id == model_id and model_id != 0:
            return
        var names = soma_joint_names()
        var aliases = Dict[String, String]()
        var mapped = List[Int](capacity=len(names))
        var used = List[Bool](length=len(model.nodes), fill=False)
        var hits = 0
        for j in range(len(names)):
            var idx = -1
            try:
                idx = mapped_bone(model, names[j], aliases)
            except:
                # Direct node name match fallback for non-Mixamo skeletons
                for ni in range(len(model.nodes)):
                    if model.nodes[ni].name == names[j]:
                        idx = ni
                        break
            if idx >= 0 and idx < len(used):
                if used[idx]:
                    idx = -1
                else:
                    used[idx] = True
                    hits += 1
            else:
                idx = -1
            mapped.append(idx)
        if hits == 0:
            # Synthetic/unnamed rig fallback: 1:1 joint-to-node index mapping
            mapped.clear()
            var n = min(len(names), len(model.nodes))
            for j in range(n):
                mapped.append(j)
        self.joint_to_node = mapped^
        self.joint_map_model_id = model_id

    # --- 4-frame SOMA context ring buffer ---

    def _latest_context_pose(self) -> List[MbXform]:
        if self.context_count == 0:
            return List[MbXform]()
        var last_slot = (self.context_head + self.context_count - 1) % NEURAL_CONTEXT_FRAMES
        return self.context_ring[last_slot].copy()

    def push_context_pose(mut self, pose: List[MbXform]):
        """Append the character's latest 30 Hz SOMA pose into the 4-frame ring buffer."""
        var ref_prev = self._latest_context_pose()
        var clean = _sanitize_mb_pose(pose, ref_prev)
        var slot = (self.context_head + self.context_count) % NEURAL_CONTEXT_FRAMES
        if self.context_count == NEURAL_CONTEXT_FRAMES:
            slot = self.context_head
            self.context_head = (self.context_head + 1) % NEURAL_CONTEXT_FRAMES
        else:
            self.context_count += 1
        self.context_ring[slot] = clean^

    def seed_context_pose(mut self, pose: List[MbXform]):
        """Fill all 4 context slots with `pose` (cold start / teleport)."""
        var clean = _sanitize_mb_pose(pose, List[MbXform]())
        self.context_head = 0
        self.context_count = NEURAL_CONTEXT_FRAMES
        for i in range(NEURAL_CONTEXT_FRAMES):
            self.context_ring[i] = clean.copy()

    def has_full_context(self) -> Bool:
        return self.context_count == NEURAL_CONTEXT_FRAMES

    def ordered_context(self) -> List[List[MbXform]]:
        """Return context poses oldest-first (4 poses when full, padded by repeating oldest if partial)."""
        var out = List[List[MbXform]](capacity=NEURAL_CONTEXT_FRAMES)
        if self.context_count == 0:
            return out^
        var oldest = _sanitize_mb_pose(self.context_ring[self.context_head], List[MbXform]())
        var pad = NEURAL_CONTEXT_FRAMES - self.context_count
        for _ in range(pad):
            out.append(oldest.copy())
        for i in range(self.context_count):
            var idx = (self.context_head + i) % NEURAL_CONTEXT_FRAMES
            if len(out) > 0:
                out.append(_sanitize_mb_pose(self.context_ring[idx], out[len(out) - 1]))
            else:
                out.append(_sanitize_mb_pose(self.context_ring[idx], List[MbXform]()))
        return out^

    def refill_context(self) -> List[List[MbXform]]:
        """Return the 4-frame 30 Hz SOMA context window anchoring the next generated clip.

        When `front_clip` is active, anchors on the tail of `front_clip` so the incoming
        `back_clip` chains directly off `front_clip`'s final pose and exit root velocity
        with zero position/velocity discontinuity across the double-buffer swap.
        """
        var nf = self.front_clip.num_frames()
        if nf == 0:
            return self.ordered_context()
        var out = List[List[MbXform]](capacity=NEURAL_CONTEXT_FRAMES)
        if nf >= NEURAL_CONTEXT_FRAMES:
            var start = nf - NEURAL_CONTEXT_FRAMES
            for i in range(NEURAL_CONTEXT_FRAMES):
                if len(out) > 0:
                    out.append(_sanitize_mb_pose(self.front_clip.poses[start + i], out[len(out) - 1]))
                else:
                    out.append(_sanitize_mb_pose(self.front_clip.poses[start + i], List[MbXform]()))
            return out^
        var pad = NEURAL_CONTEXT_FRAMES - nf
        var ctx = self.ordered_context()
        if len(ctx) >= pad:
            var ctx_start = len(ctx) - pad
            for i in range(pad):
                if len(out) > 0:
                    out.append(_sanitize_mb_pose(ctx[ctx_start + i], out[len(out) - 1]))
                else:
                    out.append(_sanitize_mb_pose(ctx[ctx_start + i], List[MbXform]()))
        else:
            var first = _sanitize_mb_pose(self.front_clip.poses[0], List[MbXform]())
            for _ in range(pad):
                out.append(first.copy())
        for i in range(nf):
            if len(out) > 0:
                out.append(_sanitize_mb_pose(self.front_clip.poses[i], out[len(out) - 1]))
            else:
                out.append(_sanitize_mb_pose(self.front_clip.poses[i], List[MbXform]()))
        return out^

    # --- Target-pose request queue ---

    def enqueue_target(
        mut self,
        var target_poses: List[List[MbXform]],
        desired_heading_x: Float32 = 1.0,
        desired_heading_z: Float32 = 0.0,
        priority: Int = 0,
        preserve_endpoints: Bool = True,
    ) -> UInt64:
        """Queue a target transition (1..4 target poses) for the async motion worker."""
        var rid = self.next_request_id
        self.next_request_id += 1
        if len(self.pending_requests) >= NEURAL_MAX_PENDING_REQUESTS:
            # Drop lowest-priority oldest entry
            var drop_idx = 0
            for i in range(1, len(self.pending_requests)):
                if self.pending_requests[i].priority < self.pending_requests[drop_idx].priority:
                    drop_idx = i
            _ = self.pending_requests.pop(drop_idx)
        self.pending_requests.append(
            NeuralTargetRequest(
                target_poses^,
                desired_heading_x,
                desired_heading_z,
                priority,
                rid,
                preserve_endpoints,
            )
        )
        return rid

    def has_pending_request(self) -> Bool:
        return len(self.pending_requests) > 0

    def pop_highest_priority_request(mut self) -> Optional[NeuralTargetRequest]:
        """Dequeue the highest-priority pending target request (FIFO on ties)."""
        if len(self.pending_requests) == 0:
            return None
        var best = 0
        for i in range(1, len(self.pending_requests)):
            if self.pending_requests[i].priority > self.pending_requests[best].priority:
                best = i
        return self.pending_requests.pop(best)

    # --- Double-buffered playback cursor ---

    def remaining_seconds(self) -> Float32:
        if self.front_clip.is_empty():
            return Float32(0.0)
        return max(Float32(0.0), self.front_clip.duration_seconds() - self.playback_time)

    def needs_refill(self) -> Bool:
        """True when remaining front-buffer duration is below low-water mark and back buffer is free."""
        if not self.enabled or self.back_ready:
            return False
        var has_ctx = self.has_full_context() or self.front_clip.num_frames() >= NEURAL_CONTEXT_FRAMES
        if not has_ctx or not self.has_pending_request():
            return False
        return self.front_clip.is_empty() or self.remaining_seconds() <= self.low_water_seconds

    def commit_back_buffer(mut self, var clip: NeuralMotionClip):
        """Stage a completed generation into the back buffer for lock-free swap."""
        var ref_pose = List[MbXform]()
        if not self.front_clip.is_empty():
            ref_pose = self.front_clip.poses[self.front_clip.num_frames() - 1].copy()
        elif len(self.last_mb_pose) > 0:
            ref_pose = self.last_mb_pose.copy()
        elif self.context_count > 0:
            ref_pose = self._latest_context_pose()
        clip.sanitize_quaternions(ref_pose)
        self.back_clip = clip^
        self.back_ready = not self.back_clip.is_empty()

    def swap_buffers_if_ready(mut self, force: Bool = False) -> Bool:
        """Swap back buffer into active front playback when front expires or `force` is set."""
        if not self.back_ready:
            return False
        var front_dur = self.front_clip.duration_seconds()
        var front_done = self.front_clip.is_empty() or self.playback_time >= front_dur
        if not force and not front_done:
            return False

        var boundary_pose = List[MbXform]()
        if not self.front_clip.is_empty():
            if not front_done and len(self.last_mb_pose) > 0:
                boundary_pose = self.last_mb_pose.copy()
            else:
                boundary_pose = self.front_clip.poses[self.front_clip.num_frames() - 1].copy()
        elif len(self.last_mb_pose) > 0:
            boundary_pose = self.last_mb_pose.copy()
        elif self.context_count > 0:
            boundary_pose = self._latest_context_pose()

        self.back_clip.sanitize_quaternions(boundary_pose)
        if len(boundary_pose) > 0 and not self.back_clip.is_empty():
            self.pending_swap_blend = _poses_discontinuous(boundary_pose, self.back_clip.poses[0])
        else:
            self.pending_swap_blend = False

        self.front_clip = self.back_clip^
        self.back_clip = NeuralMotionClip()
        self.back_ready = False
        self.playback_time = Float32(0.0)
        self.completed_swaps += 1
        return True

    def sample_current(mut self, dt: Float32) -> NeuralPoseSample:
        """Advance playback cursor by `dt` and sample current SOMA pose + 4-channel contacts."""
        if not self.enabled:
            self.last_used_neural = False
            self.fallback_active = True
            self.last_mb_pose.clear()
            return NeuralPoseSample(List[MbXform](), SIMD[DType.float32, 4](0.0), False)

        if self.front_clip.is_empty() and self.back_ready:
            _ = self.swap_buffers_if_ready(force=True)

        if self.front_clip.is_empty():
            self.last_used_neural = False
            self.fallback_active = True
            self.last_mb_pose.clear()
            return NeuralPoseSample(List[MbXform](), SIMD[DType.float32, 4](0.0), False)

        var prev_ref = self.last_mb_pose.copy() if len(self.last_mb_pose) > 0 else self._latest_context_pose()
        var safe_dt = max(Float32(0.0), dt) if isfinite(dt) else Float32(0.0)
        self.playback_time += safe_dt
        var dur = self.front_clip.duration_seconds()
        if self.playback_time > dur:
            if self.back_ready:
                var overshoot = self.playback_time - dur
                _ = self.swap_buffers_if_ready(force=True)
                self.playback_time = min(overshoot, self.front_clip.duration_seconds())
            else:
                # Clip exhausted and no replacement ready: transition cleanly to fallback
                self.front_clip = NeuralMotionClip()
                self.playback_time = Float32(0.0)
                self.last_used_neural = False
                self.fallback_active = True
                self.last_mb_pose.clear()
                return NeuralPoseSample(List[MbXform](), SIMD[DType.float32, 4](0.0), False)

        var sampled = self.front_clip.sample(self.playback_time)
        sampled.pose = _sanitize_mb_pose(sampled.pose, prev_ref)
        sampled.contacts = _clamp_contacts(sampled.contacts)
        self.last_contacts = sampled.contacts
        self.last_mb_pose = sampled.pose.copy()
        self.push_context_pose(sampled.pose)
        self.last_used_neural = True
        self.fallback_active = False
        return sampled^

    # --- 4-channel foot-contact lock hook for FootPlantSolver ---

    def foot_stance_mask(self, contacts: SIMD[DType.float32, 4]) -> List[Bool]:
        """Convert 4-channel contacts `[LFoot, LToe, RFoot, RToe]` into 2-leg stance booleans."""
        var mask = List[Bool](capacity=2)
        var left_prob = max(contacts[0], contacts[1])
        var right_prob = max(contacts[2], contacts[3])
        mask.append(left_prob >= self.contact_threshold)
        mask.append(right_prob >= self.contact_threshold)
        return mask^

    def apply_foot_locks(
        self,
        mut solver: FootPlantSolver,
        mut skel: SkeletonInstance,
        model: NativeModel,
        placement: Placement,
        contacts: SIMD[DType.float32, 4],
        hit_heights: List[Float32],
        hit_normals: List[Vec3],
        dt: Float32,
    ):
        """Feed neural 4-channel foot contact probabilities directly into `FootPlantSolver`."""
        var stance = self.foot_stance_mask(contacts)
        solver.apply_to_skeleton(skel, model, placement, stance, hit_heights, hit_normals, dt)

    # --- Active-PD ArticulatedRagdoll target-pose blending ---

    def drive_active_pd_ragdoll(
        self,
        mut ragdoll: ArticulatedRagdoll,
        mb_pose: List[MbXform],
        base_pose: Pose,
        joint_to_node: List[Int],
        root_world_yaw_rad: Float32 = 0.0,
    ):
        """Blend neural target pose with `base_pose` and drive `ArticulatedRagdoll` active-PD motors."""
        var target = base_pose.copy()
        _align_anim_pose(target, base_pose)
        if len(mb_pose) > 0 and self.ragdoll_blend_weight > Float32(0.0):
            var neural_pose = mb_pose_to_anim_pose(mb_pose, target, joint_to_node)
            blend_into(target, neural_pose, self.ragdoll_blend_weight)
            _align_anim_pose(target, base_pose)
        ragdoll.set_active_pd(self.active_pd_motor_scale)
        ragdoll.set_target_pose(target, root_world_yaw_rad)

    # --- Graceful Inertializer fallback ---

    def _sample_ahead_mb_pose(self, curr_pose: List[MbXform], safe_dt: Float32) -> List[MbXform]:
        """Sample a 1-step look-ahead SOMA pose for C1 velocity matching in `Inertializer`."""
        if self.front_clip.is_empty():
            return curr_pose.copy()
        var dur = self.front_clip.duration_seconds()
        var ahead_t = self.playback_time + safe_dt
        if ahead_t <= dur:
            return _sanitize_mb_pose(self.front_clip.sample(ahead_t).pose, curr_pose)
        if self.back_ready and not self.back_clip.is_empty():
            return _sanitize_mb_pose(self.back_clip.sample(ahead_t - dur).pose, curr_pose)
        # Near clip end without back clip: extrapolate root velocity from final two frames
        var out = curr_pose.copy()
        var nf = self.front_clip.num_frames()
        if nf >= 2 and len(out) > 0 and len(self.front_clip.poses[nf - 1]) > 0 and len(self.front_clip.poses[nf - 2]) > 0:
            var p_last = self.front_clip.poses[nf - 1][0].p
            var p_prev = self.front_clip.poses[nf - 2][0].p
            if _mb_vec3_finite(p_last) and _mb_vec3_finite(p_prev):
                var root_vel = (p_last - p_prev) * self.front_clip.sample_rate
                out[0].p = out[0].p + root_vel * safe_dt
        return out^

    def evaluate_with_fallback(
        mut self,
        dt: Float32,
        fallback_target: Pose,
        fallback_ahead: Pose,
        joint_to_node: List[Int],
        mut out_pose: Pose,
    ) -> Tuple[SIMD[DType.float32, 4], Bool]:
        """Evaluate neural motion if available, else seamlessly cross-fade via `Inertializer`.

        Returns `(contacts4, used_neural)`.
        """
        var was_neural = self.last_used_neural
        var sampled = self.sample_current(dt)
        var safe_dt = max(Float32(1.0e-4), dt) if isfinite(dt) else Float32(1.0 / 30.0)

        if sampled.used_neural:
            var neural_pose = mb_pose_to_anim_pose(sampled.pose, fallback_target, joint_to_node)
            var has_prev = self.last_out_pose.count() == neural_pose.count()
            if has_prev:
                _align_anim_pose(neural_pose, self.last_out_pose)

            var ahead_mb = self._sample_ahead_mb_pose(sampled.pose, safe_dt)
            var neural_ahead = mb_pose_to_anim_pose(ahead_mb, fallback_ahead, joint_to_node)
            _align_anim_pose(neural_ahead, neural_pose)

            var swap_blend = self.pending_swap_blend
            self.pending_swap_blend = False
            var switching = (not was_neural) or swap_blend
            out_pose.assign(neural_pose)
            self.fallback_inertializer.apply(
                out_pose,
                neural_ahead,
                switching,
                self.fallback_halflife,
                dt,
            )
            if has_prev:
                _align_anim_pose(out_pose, self.last_out_pose)
            else:
                _align_anim_pose(out_pose, neural_pose)
            self.last_out_pose = out_pose.copy()
            return sampled.contacts, True

        # Graceful fallback to Inertializer with zero discontinuity
        self.pending_swap_blend = False
        var switching_to_fallback = was_neural
        out_pose.assign(fallback_target)
        var aligned_ahead = fallback_ahead.copy()
        var has_prev_fb = self.last_out_pose.count() == out_pose.count()
        if has_prev_fb:
            _align_anim_pose(out_pose, self.last_out_pose)
        else:
            _align_anim_pose(out_pose, Pose())
        _align_anim_pose(aligned_ahead, out_pose)
        self.fallback_inertializer.apply(
            out_pose,
            aligned_ahead,
            switching_to_fallback,
            self.fallback_halflife,
            dt,
        )
        if has_prev_fb:
            _align_anim_pose(out_pose, self.last_out_pose)
        else:
            _align_anim_pose(out_pose, Pose())
        self.last_out_pose = out_pose.copy()
        return SIMD[DType.float32, 4](0.0), False

    # --- SerializableComponent Codec ---

    def write_bin(self, mut out: BlobWriter):
        out.boolean(self.enabled)
        out.f32(self.low_water_seconds)
        out.f32(self.contact_threshold)
        out.f32(self.ragdoll_blend_weight)
        out.f32(self.active_pd_motor_scale)
        out.f32(self.fallback_halflife)
        out.f32(self.playback_time)
        out.integer(len(self.joint_to_node))
        for i in range(len(self.joint_to_node)):
            out.integer(self.joint_to_node[i])

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        var en = reader.boolean()
        var lw = reader.f32()
        var ct = reader.f32()
        var rw = reader.f32()
        var ms = reader.f32()
        var hl = reader.f32()
        var pt = reader.f32()
        if reader.failed:
            raise Error("NeuralInbetweenComponent: truncated blob")
        var comp = Self(en, lw, ct, rw, ms, hl)
        comp.playback_time = max(Float32(0.0), pt) if isfinite(pt) else Float32(0.0)
        if version >= 2:
            var map_len = reader.integer()
            if reader.failed or map_len < 0 or map_len > 256:
                raise Error("NeuralInbetweenComponent: invalid joint_to_node length")
            for _ in range(map_len):
                comp.joint_to_node.append(reader.integer())
            if reader.failed:
                raise Error("NeuralInbetweenComponent: truncated joint_to_node")
        return comp^

    def write_json(self) -> String:
        var s = (
            "{\"enabled\": "
            + ("true" if self.enabled else "false")
            + ", \"low_water_seconds\": "
            + String(Float64(self.low_water_seconds))
            + ", \"contact_threshold\": "
            + String(Float64(self.contact_threshold))
            + ", \"ragdoll_blend_weight\": "
            + String(Float64(self.ragdoll_blend_weight))
            + ", \"active_pd_motor_scale\": "
            + String(Float64(self.active_pd_motor_scale))
            + ", \"fallback_halflife\": "
            + String(Float64(self.fallback_halflife))
            + ", \"joint_to_node\": ["
        )
        for i in range(len(self.joint_to_node)):
            if i > 0:
                s += ", "
            s += String(self.joint_to_node[i])
        s += "]}"
        return s^

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var en_n = doc.object_get(node, "enabled")
        var lw_n = doc.object_get(node, "low_water_seconds")
        var ct_n = doc.object_get(node, "contact_threshold")
        var rw_n = doc.object_get(node, "ragdoll_blend_weight")
        var ms_n = doc.object_get(node, "active_pd_motor_scale")
        var hl_n = doc.object_get(node, "fallback_halflife")
        var en = doc.boolean(en_n, True) if en_n >= 0 else True
        var lw = Float32(doc.number(lw_n, 0.25)) if lw_n >= 0 else Float32(0.25)
        var ct = Float32(doc.number(ct_n, 0.55)) if ct_n >= 0 else Float32(0.55)
        var rw = Float32(doc.number(rw_n, 1.0)) if rw_n >= 0 else Float32(1.0)
        var ms = Float32(doc.number(ms_n, 1.0)) if ms_n >= 0 else Float32(1.0)
        var hl = Float32(doc.number(hl_n, 0.12)) if hl_n >= 0 else Float32(0.12)
        var comp = Self(en, lw, ct, rw, ms, hl)
        var map_n = doc.object_get(node, "joint_to_node")
        if map_n >= 0:
            var n = doc.array_size(map_n)
            for i in range(n):
                comp.joint_to_node.append(doc.integer(doc.at(map_n, i), -1))
        return comp^
