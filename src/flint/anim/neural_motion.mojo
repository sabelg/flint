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
from std.math import floor, isfinite, max, min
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
def _mb_vec3_to_vec3(v: MbVec3) -> Vec3:
    return Vec3(v.x, v.y, v.z)


@always_inline
def _mb_quat_to_quat(q: MbQuat) -> Quat:
    var n = q.normalized()
    if n.x == 0 and n.y == 0 and n.z == 0 and n.w == 0:
        return Quat()
    return Quat(n.x, n.y, n.z, n.w)


@always_inline
def _lerp_contacts(
    a: SIMD[DType.float32, 4],
    b: SIMD[DType.float32, 4],
    t: Float32,
) -> SIMD[DType.float32, 4]:
    var u = _clamp01(t)
    return a * (Float32(1.0) - u) + b * u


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

    def sample(self, time_seconds: Float32) -> NeuralPoseSample:
        """Sample interpolated local joint transforms and 4-channel foot contacts at `time_seconds`."""
        var n = len(self.poses)
        if n == 0:
            return NeuralPoseSample(List[MbXform](), SIMD[DType.float32, 4](0.0), False)
        var t = max(Float32(0.0), time_seconds) if isfinite(time_seconds) else Float32(0.0)
        var frame_f = t * self.sample_rate
        var i0 = Int(floor(frame_f))
        if i0 >= n - 1:
            var c_last = self.contacts[n - 1] if len(self.contacts) >= n else SIMD[DType.float32, 4](0.0)
            return NeuralPoseSample(self.poses[n - 1].copy(), c_last, True)
        var i1 = i0 + 1
        var alpha = _clamp01(frame_f - Float32(i0))
        var nj = len(self.poses[i0])
        var out_pose = List[MbXform](capacity=nj)
        for j in range(nj):
            var x0 = self.poses[i0][j]
            var x1 = self.poses[i1][j] if j < len(self.poses[i1]) else x0
            out_pose.append(MbXform(_lerp3(x0.p, x1.p, alpha), quat_slerp(x0.q, x1.q, alpha)))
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
    """Project SOMA `MbXform` joint transforms onto a Flint `Pose` using `joint_to_node`."""
    var out = base_pose.copy()
    var n_map = min(len(mb_pose), len(joint_to_node))
    var node_count = out.count()
    for j in range(n_map):
        var node = joint_to_node[j]
        if node >= 0 and node < node_count:
            out.t[node] = _mb_vec3_to_vec3(mb_pose[j].p)
            out.r[node] = _mb_quat_to_quat(mb_pose[j].q)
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

    # 5. Active-PD ArticulatedRagdoll blending parameters
    var ragdoll_blend_weight: Float32
    var active_pd_motor_scale: Float32

    # 6. Graceful Inertializer fallback state & cached SOMA -> NativeModel node mapping
    var fallback_inertializer: Inertializer
    var fallback_halflife: Float32
    var fallback_active: Bool
    var last_used_neural: Bool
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

        self.fallback_inertializer = Inertializer()
        self.fallback_halflife = max(Float32(0.01), fallback_halflife) if isfinite(fallback_halflife) else Float32(0.12)
        self.fallback_active = True
        self.last_used_neural = False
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
            if idx >= 0:
                hits += 1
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

    def push_context_pose(mut self, pose: List[MbXform]):
        """Append the character's latest 30 Hz SOMA pose into the 4-frame ring buffer."""
        var slot = (self.context_head + self.context_count) % NEURAL_CONTEXT_FRAMES
        if self.context_count == NEURAL_CONTEXT_FRAMES:
            slot = self.context_head
            self.context_head = (self.context_head + 1) % NEURAL_CONTEXT_FRAMES
        else:
            self.context_count += 1
        self.context_ring[slot] = pose.copy()

    def seed_context_pose(mut self, pose: List[MbXform]):
        """Fill all 4 context slots with `pose` (cold start / teleport)."""
        self.context_head = 0
        self.context_count = NEURAL_CONTEXT_FRAMES
        for i in range(NEURAL_CONTEXT_FRAMES):
            self.context_ring[i] = pose.copy()

    def has_full_context(self) -> Bool:
        return self.context_count == NEURAL_CONTEXT_FRAMES

    def ordered_context(self) -> List[List[MbXform]]:
        """Return context poses oldest-first (4 poses when full, padded by repeating latest if partial)."""
        var out = List[List[MbXform]](capacity=NEURAL_CONTEXT_FRAMES)
        if self.context_count == 0:
            return out^
        var oldest = self.context_ring[self.context_head].copy()
        var pad = NEURAL_CONTEXT_FRAMES - self.context_count
        for _ in range(pad):
            out.append(oldest.copy())
        for i in range(self.context_count):
            var idx = (self.context_head + i) % NEURAL_CONTEXT_FRAMES
            out.append(self.context_ring[idx].copy())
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
        if not self.has_full_context() or not self.has_pending_request():
            return False
        return self.front_clip.is_empty() or self.remaining_seconds() <= self.low_water_seconds

    def commit_back_buffer(mut self, var clip: NeuralMotionClip):
        """Stage a completed generation into the back buffer for lock-free swap."""
        self.back_clip = clip^
        self.back_ready = not self.back_clip.is_empty()

    def swap_buffers_if_ready(mut self, force: Bool = False) -> Bool:
        """Swap back buffer into active front playback when front expires or `force` is set."""
        if not self.back_ready:
            return False
        var front_done = self.front_clip.is_empty() or self.playback_time >= self.front_clip.duration_seconds()
        if not force and not front_done:
            return False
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
            return NeuralPoseSample(List[MbXform](), SIMD[DType.float32, 4](0.0), False)

        if self.front_clip.is_empty() and self.back_ready:
            _ = self.swap_buffers_if_ready(force=True)

        if self.front_clip.is_empty():
            self.last_used_neural = False
            self.fallback_active = True
            return NeuralPoseSample(List[MbXform](), SIMD[DType.float32, 4](0.0), False)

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
                return NeuralPoseSample(List[MbXform](), SIMD[DType.float32, 4](0.0), False)

        var sampled = self.front_clip.sample(self.playback_time)
        self.last_contacts = sampled.contacts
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
        if len(mb_pose) > 0 and self.ragdoll_blend_weight > Float32(0.0):
            var neural_pose = mb_pose_to_anim_pose(mb_pose, base_pose, joint_to_node)
            blend_into(target, neural_pose, self.ragdoll_blend_weight)
        ragdoll.set_active_pd(self.active_pd_motor_scale)
        ragdoll.set_target_pose(target, root_world_yaw_rad)

    # --- Graceful Inertializer fallback ---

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
        if sampled.used_neural:
            self.last_mb_pose = sampled.pose.copy()
            var neural_pose = mb_pose_to_anim_pose(sampled.pose, fallback_target, joint_to_node)
            var switching = not was_neural
            out_pose.assign(neural_pose)
            self.fallback_inertializer.apply(
                out_pose,
                neural_pose,
                switching,
                self.fallback_halflife,
                dt,
            )
            self.last_out_pose = out_pose.copy()
            return sampled.contacts, True

        # Graceful fallback to Inertializer with zero discontinuity
        self.last_mb_pose.clear()
        var switching_to_fallback = was_neural
        out_pose.assign(fallback_target)
        self.fallback_inertializer.apply(
            out_pose,
            fallback_ahead,
            switching_to_fallback,
            self.fallback_halflife,
            dt,
        )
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
