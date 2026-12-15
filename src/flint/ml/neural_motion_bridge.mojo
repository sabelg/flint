"""Async MotionBricks Bridge into `flint.anim.neural_motion` (`flint.ml.neural_motion_bridge`).

Connects `flint.ml.motionbricks.MotionBricks` to the pure-anim `NeuralInbetweenComponent` without
leaking any `flint.ml` dependency into `src/flint/anim/`:
- Heap-pins `MotionBricks` in a fixed-capacity 1-slot heap box (`model_box`) and pre-allocates
  an N-slot fixed-capacity `_AsyncJobBox` ring (`box_store`) so moving `MotionBricksWorker` NEVER
  invalidates raw pointers passed to background `JobPool` workers.
- Uses real `MotionBricks` ONNX inference when `mmm_v6_soma_fp32.onnx` weights are present.
- Automatically falls back to deterministic procedural SOMA inbetweening (cubic Hermite root
  trajectory + `quat_slerp` joint interpolation + physically plausible 4-channel heel/toe
  contact curves) when weights are absent so headless / CI / WebGL2 environments work seamlessly.
- Supports multi-entity concurrent non-blocking execution on Flint's `JobPool` (`submit_async`,
  `poll_and_commit`, `wait_and_commit`, `submit_for_entity`, `poll_for_entity`), deterministic
  synchronous stepping (`pump_sync`), and `MotionBricksBridgeResource` for ECS world pumping.
"""

from std.atomic import Atomic, Ordering
from std.collections import List
from std.math import abs, cos, isfinite, max, min, sin, sqrt
from flint.anim.mocap_types import (
    MbClip,
    MbQuat,
    MbSkeleton,
    MbVec3,
    MbXform,
    _lerp3,
    quat_slerp,
    soma_joint_names,
)
from flint.anim.neural_motion import (
    NEURAL_CONTEXT_FRAMES,
    NEURAL_SAMPLE_RATE,
    NeuralInbetweenComponent,
    NeuralMotionClip,
    NeuralTargetRequest,
)
from flint.app.engine_app import Resource
from flint.core.jobs import JOB_PRIO_LOW, NO_JOB, JobPool
from flint.ecs.world import Entity, World, comp_hash64
from flint.ml.kimodo import (
    KIMODO_CHAIN_OVERLAP,
    KIMODO_FEATURES,
    KIMODO_MAX_CHAINED_FRAMES,
    KIMODO_MAX_TOKENS,
    KIMODO_WINDOW_MAX_FRAMES,
    Kimodo,
    KimodoConditioner,
)
from flint.ml.kimodo_text import KimodoTextEncoder, KimodoTokenizer
from flint.ml.motionbricks import (
    MB_MAX_TOKENS,
    MB_MIN_TOKENS,
    MB_POSES_PER_TOKEN,
    MB_SAMPLE_RATE,
    MbConfig,
    MbMotion,
    MotionBricks,
)
from flint.platform.os import env_now, file_size

comptime WORKER_IDLE: Int64 = 0
comptime WORKER_RUNNING: Int64 = 1
comptime WORKER_READY: Int64 = 2
comptime WORKER_ERROR: Int64 = 3
comptime DEFAULT_WORKER_SLOTS: Int = 8
comptime MAX_ROOT_STEP_PER_FRAME: Float32 = 1.0


@always_inline
def _smoothstep(t: Float32) -> Float32:
    var u = max(Float32(0.0), min(Float32(1.0), t))
    return u * u * (Float32(3.0) - Float32(2.0) * u)


@always_inline
def _mb_vec3_finite(v: MbVec3) -> Bool:
    return isfinite(v.x) and isfinite(v.y) and isfinite(v.z)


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
def _slerp_q(a: MbQuat, b: MbQuat, t: Float32) -> MbQuat:
    var qa = _mb_quat_unit(a)
    var qb = _mb_quat_align(b, qa)
    var inv = Float32(1.0) - t
    return _mb_quat_unit(
        MbQuat(
            qa.x * inv + qb.x * t,
            qa.y * inv + qb.y * t,
            qa.z * inv + qb.z * t,
            qa.w * inv + qb.w * t,
        )
    )


@always_inline
def _clamp_root_step(dp: MbVec3) -> MbVec3:
    if not _mb_vec3_finite(dp):
        return MbVec3(0.0, 0.0, 0.0)
    var mag = dp.length()
    if not isfinite(mag) or mag <= MAX_ROOT_STEP_PER_FRAME:
        return dp
    return dp * (MAX_ROOT_STEP_PER_FRAME / mag)


def _sanitize_target_sequence(
    targets: List[List[MbXform]],
    ref_pose: List[MbXform],
) -> List[List[MbXform]]:
    """Normalize and hemisphere-align a target pose sequence sequentially from `ref_pose`."""
    var out = List[List[MbXform]](capacity=len(targets))
    for f in range(len(targets)):
        var prev = out[f - 1].copy() if f > 0 else ref_pose.copy()
        var nj = len(targets[f])
        var n_prev = len(prev)
        var clean = List[MbXform](capacity=nj)
        for j in range(nj):
            var p = targets[f][j].p
            if not _mb_vec3_finite(p):
                p = prev[j].p if (j < n_prev and _mb_vec3_finite(prev[j].p)) else MbVec3(0.0, 0.0, 0.0)
            var q = _mb_quat_align(targets[f][j].q, prev[j].q) if j < n_prev else _mb_quat_canonical(targets[f][j].q)
            clean.append(MbXform(p, q))
        out.append(clean^)
    return out^


def make_default_soma_skeleton() -> MbSkeleton:
    """Build a canonical 30-joint SOMA `MbSkeleton` with anatomical rest offsets (Y-up, metres)."""
    var names = soma_joint_names()
    var skel = MbSkeleton()
    var n = len(names)
    # Parent indices matching canonical 30-joint SOMA hierarchy
    var parents: List[Int] = [
        -1,  # 0 Hips
        0,   # 1 Spine1
        1,   # 2 Spine2
        2,   # 3 Chest
        3,   # 4 Neck1
        4,   # 5 Neck2
        5,   # 6 Head
        6,   # 7 Jaw
        6,   # 8 LeftEye
        6,   # 9 RightEye
        3,   # 10 LeftShoulder
        10,  # 11 LeftArm
        11,  # 12 LeftForeArm
        12,  # 13 LeftHand
        13,  # 14 LeftHandThumbEnd
        13,  # 15 LeftHandMiddleEnd
        3,   # 16 RightShoulder
        16,  # 17 RightArm
        17,  # 18 RightForeArm
        18,  # 19 RightHand
        19,  # 20 RightHandThumbEnd
        19,  # 21 RightHandMiddleEnd
        0,   # 22 LeftLeg
        22,  # 23 LeftShin
        23,  # 24 LeftFoot
        24,  # 25 LeftToeBase
        0,   # 26 RightLeg
        26,  # 27 RightShin
        27,  # 28 RightFoot
        28,  # 29 RightToeBase
    ]
    for i in range(n):
        skel.names.append(names[i])
        skel.parents.append(parents[i])
        var offset = MbVec3(0.0, 0.12, 0.0)
        if i == 0:
            offset = MbVec3(0.0, 0.92, 0.0)
        elif i == 22:
            offset = MbVec3(-0.10, -0.05, 0.0)
        elif i == 26:
            offset = MbVec3(0.10, -0.05, 0.0)
        elif i == 23 or i == 27:
            offset = MbVec3(0.0, -0.42, 0.0)
        elif i == 24 or i == 28:
            offset = MbVec3(0.0, -0.40, 0.0)
        elif i == 25 or i == 29:
            offset = MbVec3(0.0, -0.05, 0.12)
        elif i == 10:
            offset = MbVec3(-0.14, 0.08, 0.0)
        elif i == 16:
            offset = MbVec3(0.14, 0.08, 0.0)
        skel.reference.append(MbXform(offset, MbQuat.identity()))
    return skel^


def mb_motion_to_neural_clip(
    motion: MbMotion,
    generation_id: UInt64,
    from_neural_model: Bool = True,
) -> NeuralMotionClip:
    """Convert `flint.ml.motionbricks.MbMotion` into a pure-anim `NeuralMotionClip`.

    Normalizes all quaternions and enforces temporal hemisphere continuity across frames.
    """
    var clip = NeuralMotionClip(MB_SAMPLE_RATE)
    clip.generation_id = generation_id
    clip.from_neural_model = from_neural_model
    var nf = motion.num_frames()
    for f in range(nf):
        clip.poses.append(motion.poses[f].copy())
        if f < len(motion.contacts):
            clip.contacts.append(motion.contacts[f])
        else:
            clip.contacts.append(SIMD[DType.float32, 4](0.0))
    clip.sanitize_quaternions()
    return clip^


def synthesize_procedural_inbetween(
    context: List[List[MbXform]],
    target: List[List[MbXform]],
    num_frames: Int = 26,
    generation_id: UInt64 = 0,
) -> NeuralMotionClip:
    """Deterministic procedural SOMA inbetweening fallback when ONNX weights are absent.

    Produces a smooth 30 Hz motion window bridging `context[-1]` -> `target[0]` with
    exact C1 velocity-matched Hermite root translation, normalized & hemisphere-aligned
    `quat_slerp` joint rotations, and gait-phase 4-channel foot contact curves
    `[LeftFoot, LeftToeBase, RightFoot, RightToeBase]`.
    """
    var clip = NeuralMotionClip(NEURAL_SAMPLE_RATE)
    clip.generation_id = generation_id
    clip.from_neural_model = False
    if len(context) == 0 or len(target) == 0:
        return clip^

    ref raw_start = context[len(context) - 1]
    ref raw_end = target[0]
    var nj = len(raw_start)
    if nj == 0:
        return clip^
    var frames = max(6, min(58, num_frames))

    # Normalize start & end poses and align end quaternions to start's hemisphere
    var start_pose = List[MbXform](capacity=nj)
    var end_pose = List[MbXform](capacity=nj)
    for j in range(nj):
        var sp = raw_start[j].p if _mb_vec3_finite(raw_start[j].p) else MbVec3(0.0, 0.0, 0.0)
        var sq = _mb_quat_unit(raw_start[j].q)
        start_pose.append(MbXform(sp, sq))
        if j < len(raw_end):
            var ep = raw_end[j].p if _mb_vec3_finite(raw_end[j].p) else sp
            var eq = _mb_quat_align(raw_end[j].q, sq)
            end_pose.append(MbXform(ep, eq))
        else:
            end_pose.append(MbXform(sp, sq))

    # Exact C1 Hermite root tangents: P'(0) = dp_in * (frames - 1), P'(1) = dp_out * (frames - 1)
    var dt_frames = Float32(frames - 1)
    var v0 = MbVec3(0.0, 0.0, 0.0)
    if len(context) >= 2 and len(context[len(context) - 2]) > 0:
        var prev_p = context[len(context) - 2][0].p
        if _mb_vec3_finite(prev_p):
            v0 = _clamp_root_step(start_pose[0].p - prev_p) * dt_frames
    var v1 = MbVec3(0.0, 0.0, 0.0)
    if len(target) >= 2 and len(target[1]) > 0:
        var next_p = target[1][0].p
        if _mb_vec3_finite(next_p):
            v1 = _clamp_root_step(next_p - end_pose[0].p) * dt_frames

    var p0 = start_pose[0].p
    var p1 = end_pose[0].p
    var travel = (p1 - p0).length()
    var bob_scale = _smoothstep((travel - Float32(0.05)) / Float32(0.15))

    for f in range(frames):
        var t = Float32(f) / dt_frames
        var s = _smoothstep(t)
        # Cubic Hermite basis for root position (exact C1 velocity continuity at t=0 and t=1)
        var t2 = t * t
        var t3 = t2 * t
        var h00 = Float32(2.0) * t3 - Float32(3.0) * t2 + Float32(1.0)
        var h10 = t3 - Float32(2.0) * t2 + t
        var h01 = Float32(-2.0) * t3 + Float32(3.0) * t2
        var h11 = t3 - t2
        var root_p = p0 * h00 + v0 * h10 + p1 * h01 + v1 * h11
        # C1-smooth locomotion vertical bob (zero value & zero slope at t=0, 0.5, 1.0)
        if bob_scale > Float32(0.0):
            var sp_bob = sin(t * Float32(6.2831853))
            root_p.y += Float32(0.025) * bob_scale * (sp_bob * sp_bob)

        var frame_pose = List[MbXform](capacity=nj)
        for j in range(nj):
            var a = start_pose[j]
            var b = end_pose[j]
            var pos = root_p if j == 0 else _lerp3(a.p, b.p, s)
            var ref_q = clip.poses[f - 1][j].q if f > 0 else a.q
            var rot = _mb_quat_align(quat_slerp(a.q, b.q, s), ref_q)
            frame_pose.append(MbXform(pos, rot))
        clip.poses.append(frame_pose^)

        # Alternating gait foot-contact probabilities when moving, double-support when stationary
        var contacts: SIMD[DType.float32, 4]
        if travel < Float32(0.05):
            contacts = SIMD[DType.float32, 4](0.95, 0.90, 0.95, 0.90)
        else:
            var phase = t * Float32(6.2831853)
            var left_stance = max(Float32(0.0), min(Float32(1.0), Float32(0.5) + Float32(0.5) * cos(phase)))
            var left_toe = max(Float32(0.0), min(Float32(1.0), Float32(0.5) + Float32(0.5) * cos(phase - Float32(0.35))))
            var right_stance = max(Float32(0.0), min(Float32(1.0), Float32(0.5) - Float32(0.5) * cos(phase)))
            var right_toe = max(Float32(0.0), min(Float32(1.0), Float32(0.5) - Float32(0.5) * cos(phase - Float32(0.35))))
            contacts = SIMD[DType.float32, 4](left_stance, left_toe, right_stance, right_toe)
        clip.contacts.append(contacts)

    return clip^


# ---------------------------------------------------------------------------
# Move-Safe Heap Job State for Async JobPool Execution
# ---------------------------------------------------------------------------


struct _AtomicMutexBox(Movable):
    """Heap-pinned atomic spinlock serializing shared ONNX / text-encoder execution across worker slots."""

    var locked: Atomic[Int64]
    var acquisitions: Atomic[Int64]
    var active_holders: Atomic[Int64]
    var peak_concurrent_holders: Atomic[Int64]

    def __init__(out self):
        self.locked = Atomic[Int64](0)
        self.acquisitions = Atomic[Int64](0)
        self.active_holders = Atomic[Int64](0)
        self.peak_concurrent_holders = Atomic[Int64](0)

    def lock(mut self):
        while True:
            var expected = Int64(0)
            if self.locked.compare_exchange[
                success_ordering=Ordering.ACQUIRE,
                failure_ordering=Ordering.RELAXED,
            ](expected, Int64(1)):
                break
        _ = self.acquisitions.fetch_add(Int64(1))
        var cur = self.active_holders.fetch_add(Int64(1)) + Int64(1)
        while True:
            var peak = self.peak_concurrent_holders.load[ordering=Ordering.RELAXED]()
            if cur <= peak:
                break
            if self.peak_concurrent_holders.compare_exchange(peak, cur):
                break

    def unlock(mut self):
        _ = self.active_holders.fetch_add(Int64(-1))
        self.locked.store[ordering=Ordering.RELEASE](Int64(0))


struct _AsyncJobBox(Movable):
    """Heap-pinned job state shared between main thread and low-priority `JobPool` worker."""

    var status: Atomic[Int64]
    var owner_entity_bits: UInt64
    var active_job: Int
    var context_poses: List[List[MbXform]]
    var target_poses: List[List[MbXform]]
    var cfg: MbConfig
    var generation_id: UInt64
    var fallback_frames: Int
    var use_neural: Bool
    var model_ptr: Int  # stable heap-pinned address of MotionBricks in `model_box[0]`
    var model_lock_ptr: Int  # stable heap-pinned address of `_AtomicMutexBox` serializing ONNX execution
    var result_clip: NeuralMotionClip
    var last_error: String

    def __init__(out self):
        self.status = Atomic[Int64](WORKER_IDLE)
        self.owner_entity_bits = 0
        self.active_job = NO_JOB
        self.context_poses = List[List[MbXform]]()
        self.target_poses = List[List[MbXform]]()
        self.cfg = MbConfig()
        self.generation_id = 0
        self.fallback_frames = 26
        self.use_neural = False
        self.model_ptr = 0
        self.model_lock_ptr = 0
        self.result_clip = NeuralMotionClip()
        self.last_error = String()


def _run_motionbricks_job(ctx_addr: Int, _chunk: Int):
    """Low-priority `JobPool` body executing MotionBricks ONNX inference or procedural fallback."""
    ref box = Pointer[_AsyncJobBox, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    if box.use_neural and box.model_ptr != 0:
        if box.model_lock_ptr != 0:
            Pointer[_AtomicMutexBox, MutAnyOrigin](unsafe_from_address=box.model_lock_ptr)[unsafe_offset=0].lock()
        try:
            ref mb = Pointer[MotionBricks, MutAnyOrigin](unsafe_from_address=box.model_ptr)[unsafe_offset=0]
            var motion = mb.generate(box.context_poses, box.target_poses, box.cfg)
            if motion.num_frames() > 0:
                box.result_clip = mb_motion_to_neural_clip(motion, box.generation_id, True)
                if len(box.context_poses) > 0:
                    box.result_clip.sanitize_quaternions(box.context_poses[len(box.context_poses) - 1])
                box.last_error = String()
                box.status.store[ordering=Ordering.RELEASE](WORKER_READY)
                return
            box.last_error = String("MotionBricks.generate returned 0 frames; falling back to procedural synthesis")
        except err:
            # Never crash live gameplay: fall back to deterministic procedural inbetween
            box.last_error = String(err)
        finally:
            if box.model_lock_ptr != 0:
                Pointer[_AtomicMutexBox, MutAnyOrigin](unsafe_from_address=box.model_lock_ptr)[unsafe_offset=0].unlock()

    box.result_clip = synthesize_procedural_inbetween(
        box.context_poses,
        box.target_poses,
        box.fallback_frames,
        box.generation_id,
    )
    box.result_clip.from_neural_model = False
    box.status.store[ordering=Ordering.RELEASE](WORKER_READY)


# ---------------------------------------------------------------------------
# MotionBricksWorker: Move-Safe Multi-Slot Async Bridge
# ---------------------------------------------------------------------------


struct MotionBricksWorker(Movable):
    """Move-safe async bridge from `MotionBricks` into `NeuralInbetweenComponent`.

    Both `model_box` (1-slot fixed heap storage for `MotionBricks`) and `box_store` (N-slot fixed
    heap storage for `_AsyncJobBox`) are heap-pinned at construction and never reallocated, so
    moving `MotionBricksWorker` never dangles pointers held by in-flight `JobPool` workers.
    """

    var skeleton: MbSkeleton
    var model_box: List[MotionBricks]  # Heap-pinned 0-or-1-element box (address invariant across moves!)
    var model_lock_box: List[_AtomicMutexBox]  # Heap-pinned 1-element spinlock serializing ONNX runs
    var has_weights: Bool
    var using_gpu: Bool
    var default_fallback_frames: Int
    var max_slots: Int
    var box_store: List[_AsyncJobBox]  # Fixed-capacity N-slot ring (never resized after __init__)
    var next_generation_id: UInt64
    var jobs_submitted: Int
    var jobs_completed: Int
    var neural_generations: Int
    var fallback_generations: Int
    var last_from_neural_model: Bool

    def __init__(
        out self,
        skeleton: MbSkeleton,
        fallback_frames: Int = 26,
        max_slots: Int = DEFAULT_WORKER_SLOTS,
    ):
        self.skeleton = skeleton.copy()
        self.model_box = List[MotionBricks](capacity=1)
        self.model_lock_box = List[_AtomicMutexBox](capacity=1)
        self.model_lock_box.append(_AtomicMutexBox())
        self.has_weights = False
        self.using_gpu = False
        self.default_fallback_frames = max(6, min(58, fallback_frames))
        var slots = max(1, min(64, max_slots))
        self.max_slots = slots
        self.box_store = List[_AsyncJobBox](capacity=slots)
        for _ in range(slots):
            self.box_store.append(_AsyncJobBox())
        self.next_generation_id = 1
        self.jobs_submitted = 0
        self.jobs_completed = 0
        self.neural_generations = 0
        self.fallback_generations = 0
        self.last_from_neural_model = False

    def model_addr(self) -> Int:
        """Stable heap address of the pinned `MotionBricks` instance (0 when weights are absent)."""
        return Int(self.model_box.unsafe_ptr()) if len(self.model_box) > 0 else 0

    def box_addr(self, slot: Int = 0) -> Int:
        """Stable heap address of `_AsyncJobBox[slot]` (invariant across moves of `MotionBricksWorker`)."""
        if slot < 0 or slot >= len(self.box_store):
            return 0
        return Int(Pointer(to=self.box_store[slot]))

    @staticmethod
    def procedural(
        skeleton: MbSkeleton,
        fallback_frames: Int = 26,
        max_slots: Int = DEFAULT_WORKER_SLOTS,
    ) -> MotionBricksWorker:
        """Create a deterministic procedural-fallback worker (zero external weights required)."""
        return MotionBricksWorker(skeleton, fallback_frames, max_slots)

    @staticmethod
    def auto_load(
        skeleton: MbSkeleton,
        preferred_path: String = "",
        use_gpu: Bool = True,
        fallback_frames: Int = 26,
        max_slots: Int = DEFAULT_WORKER_SLOTS,
    ) -> MotionBricksWorker:
        """Loads ONNX MotionBricks weights if present (`preferred_path`, `FLINT_MOTIONBRICKS_ONNX`,
        or `models/mmm_v6_soma_fp32.onnx`), otherwise falls back cleanly to deterministic procedural."""
        var cand = preferred_path
        if cand.byte_length() == 0:
            cand = env_now("FLINT_MOTIONBRICKS_ONNX")
        if cand.byte_length() == 0 and file_size("models/mmm_v6_soma_fp32.onnx") > 0:
            cand = String("models/mmm_v6_soma_fp32.onnx")
        if cand.byte_length() > 0 and file_size(cand) > 0:
            return Self.load(cand, skeleton, use_gpu, fallback_frames, max_slots)
        return Self.procedural(skeleton, fallback_frames, max_slots)

    @staticmethod
    def load(
        onnx_path: String,
        skeleton: MbSkeleton,
        use_gpu: Bool = True,
        fallback_frames: Int = 26,
        max_slots: Int = DEFAULT_WORKER_SLOTS,
    ) -> MotionBricksWorker:
        """Load `MotionBricks` ONNX weights into heap-pinned storage; gracefully fall back if absent."""
        var worker = MotionBricksWorker(skeleton, fallback_frames, max_slots)
        if onnx_path.byte_length() > 0 and file_size(onnx_path) > 0:
            try:
                var mb = MotionBricks.load(onnx_path, skeleton, gpu=use_gpu)
                var dev_name = mb.device()
                worker.using_gpu = dev_name.byte_length() > 0 and dev_name != "cpu"
                worker.model_box.append(mb^)
                worker.has_weights = True
                return worker^
            except:
                worker.has_weights = False
                worker.using_gpu = False
        return worker^

    def is_slot_busy(self, slot: Int) -> Bool:
        if slot < 0 or slot >= len(self.box_store):
            return False
        return self.box_store[slot].status.load[ordering=Ordering.ACQUIRE]() == WORKER_RUNNING

    def is_slot_ready(self, slot: Int) -> Bool:
        if slot < 0 or slot >= len(self.box_store):
            return False
        return self.box_store[slot].status.load[ordering=Ordering.ACQUIRE]() == WORKER_READY

    def is_busy(self) -> Bool:
        return self.is_slot_busy(0)

    def is_ready(self) -> Bool:
        return self.is_slot_ready(0)

    def _find_entity_slot(self, entity_bits: UInt64) -> Int:
        for s in range(len(self.box_store)):
            var st = self.box_store[s].status.load[ordering=Ordering.ACQUIRE]()
            if st != WORKER_IDLE and self.box_store[s].owner_entity_bits == entity_bits:
                return s
        return -1

    def _find_free_slot(self) -> Int:
        for s in range(len(self.box_store)):
            if self.box_store[s].status.load[ordering=Ordering.ACQUIRE]() == WORKER_IDLE:
                return s
        return -1

    def _prepare_slot(mut self, slot: Int, entity_bits: UInt64, mut comp: NeuralInbetweenComponent) -> Bool:
        if slot < 0 or slot >= len(self.box_store):
            return False
        if self.is_slot_busy(slot) or self.is_slot_ready(slot):
            return False
        if not comp.needs_refill():
            return False
        var req_opt = comp.pop_highest_priority_request()
        if not req_opt:
            return False
        var req = req_opt.take()
        var pinned_model = self.model_addr()
        ref box = self.box_store[slot]
        box.owner_entity_bits = entity_bits
        box.context_poses = comp.refill_context()
        if len(box.context_poses) > 0:
            box.target_poses = _sanitize_target_sequence(req.target_poses, box.context_poses[len(box.context_poses) - 1])
        else:
            box.target_poses = _sanitize_target_sequence(req.target_poses, List[MbXform]())
        box.cfg = MbConfig()
        box.cfg.correct_endpoints = req.preserve_endpoints
        box.cfg.heading_x = req.desired_heading_x
        box.cfg.heading_z = req.desired_heading_z
        box.generation_id = self.next_generation_id
        self.next_generation_id += 1
        box.fallback_frames = self.default_fallback_frames
        box.use_neural = self.has_weights and pinned_model != 0
        box.model_ptr = pinned_model if box.use_neural else 0
        box.model_lock_ptr = Int(self.model_lock_box.unsafe_ptr()) if len(self.model_lock_box) > 0 else 0
        box.status.store[ordering=Ordering.RELEASE](WORKER_RUNNING)
        self.jobs_submitted += 1
        return True

    def _finish_slot_commit(mut self, slot: Int, mut comp: NeuralInbetweenComponent) -> Bool:
        if slot < 0 or slot >= len(self.box_store):
            return False
        ref box = self.box_store[slot]
        var clip = box.result_clip.copy()
        box.result_clip = NeuralMotionClip()
        box.owner_entity_bits = 0
        box.status.store[ordering=Ordering.RELEASE](WORKER_IDLE)
        self.jobs_completed += 1
        self.last_from_neural_model = clip.from_neural_model
        if clip.from_neural_model:
            self.neural_generations += 1
        else:
            self.fallback_generations += 1
        comp.commit_back_buffer(clip^)
        return True

    # --- Single-character convenience API (slot 0) ---

    def submit_async(mut self, mut pool: JobPool, mut comp: NeuralInbetweenComponent) -> Bool:
        """If `comp.needs_refill()`, dispatch an async low-priority `JobPool` task on slot 0."""
        if pool.address == 0 or pool.workers <= 0:
            return False
        if not self._prepare_slot(0, 0, comp):
            return False
        var handle = pool.create(_run_motionbricks_job, self.box_addr(0), chunks=1)
        if handle == NO_JOB:
            self.box_store[0].status.store[ordering=Ordering.RELEASE](WORKER_IDLE)
            self.box_store[0].owner_entity_bits = 0
            return False
        self.box_store[0].active_job = handle
        pool.submit(handle, priority=JOB_PRIO_LOW)
        return True

    def poll_and_commit(mut self, mut pool: JobPool, mut comp: NeuralInbetweenComponent) -> Bool:
        """Non-blocking poll on slot 0: when async generation completes, commit to `comp` back buffer."""
        if len(self.box_store) == 0 or not self.is_slot_ready(0):
            return False
        if self.box_store[0].active_job != NO_JOB:
            pool.wait(self.box_store[0].active_job)
            self.box_store[0].active_job = NO_JOB
        return self._finish_slot_commit(0, comp)

    def wait_and_commit(mut self, mut pool: JobPool, mut comp: NeuralInbetweenComponent) -> Bool:
        """Block until slot 0's in-flight async job finishes and commit its clip to `comp`."""
        if len(self.box_store) == 0:
            return False
        if self.box_store[0].active_job != NO_JOB:
            pool.wait(self.box_store[0].active_job)
            self.box_store[0].active_job = NO_JOB
        if not self.is_slot_ready(0):
            return False
        return self._finish_slot_commit(0, comp)

    def pump_sync(mut self, mut comp: NeuralInbetweenComponent) -> Bool:
        """Synchronous refill helper (ideal for headless deterministic testing)."""
        if not self._prepare_slot(0, 0, comp):
            return False
        _run_motionbricks_job(self.box_addr(0), 0)
        return self._finish_slot_commit(0, comp)

    # --- Multi-entity N-slot concurrent API ---

    def submit_for_entity(
        mut self,
        mut pool: JobPool,
        entity_bits: UInt64,
        mut comp: NeuralInbetweenComponent,
    ) -> Bool:
        """Dispatch an async generation job for `entity_bits` into any free slot."""
        if pool.address == 0 or pool.workers <= 0:
            return False
        if self._find_entity_slot(entity_bits) >= 0:
            return False
        var slot = self._find_free_slot()
        if slot < 0:
            return False
        if not self._prepare_slot(slot, entity_bits, comp):
            return False
        var handle = pool.create(_run_motionbricks_job, self.box_addr(slot), chunks=1)
        if handle == NO_JOB:
            self.box_store[slot].status.store[ordering=Ordering.RELEASE](WORKER_IDLE)
            self.box_store[slot].owner_entity_bits = 0
            return False
        self.box_store[slot].active_job = handle
        pool.submit(handle, priority=JOB_PRIO_LOW)
        return True

    def poll_for_entity(
        mut self,
        mut pool: JobPool,
        entity_bits: UInt64,
        mut comp: NeuralInbetweenComponent,
    ) -> Bool:
        """Non-blocking commit of a completed generation belonging to `entity_bits`."""
        var slot = self._find_entity_slot(entity_bits)
        if slot < 0 or not self.is_slot_ready(slot):
            return False
        if self.box_store[slot].active_job != NO_JOB:
            pool.wait(self.box_store[slot].active_job)
            self.box_store[slot].active_job = NO_JOB
        return self._finish_slot_commit(slot, comp)

    def wait_for_entity(
        mut self,
        mut pool: JobPool,
        entity_bits: UInt64,
        mut comp: NeuralInbetweenComponent,
    ) -> Bool:
        """Block until `entity_bits`'s in-flight generation finishes and commit its clip."""
        var slot = self._find_entity_slot(entity_bits)
        if slot < 0:
            return False
        if self.box_store[slot].active_job != NO_JOB:
            pool.wait(self.box_store[slot].active_job)
            self.box_store[slot].active_job = NO_JOB
        if not self.is_slot_ready(slot):
            return False
        return self._finish_slot_commit(slot, comp)

    def wait_all(mut self, mut pool: JobPool):
        """Drain all in-flight `JobPool` jobs cleanly before shutdown."""
        for s in range(len(self.box_store)):
            if self.box_store[s].active_job != NO_JOB:
                pool.wait(self.box_store[s].active_job)
                self.box_store[s].active_job = NO_JOB


# ---------------------------------------------------------------------------
# ECS Resource Wrapper (Opt-In ML Bridge; keeps flint.anim 100% ML-free)
# ---------------------------------------------------------------------------


def pump_worker(mut worker: MotionBricksWorker, mut world: World, mut pool: JobPool) -> Int:
    """Non-blocking per-frame pump: commits completed async clips and submits new refills when needed."""
    var mask = world.bit_for[NeuralInbetweenComponent]()
    var entities = world.query_entities(mask)
    var committed = 0
    for i in range(len(entities)):
        var e = entities[i]
        if not world.is_alive(e):
            continue
        var bits = e.to_bits()
        var nm_opt = world.get_ptr_mut[NeuralInbetweenComponent](e)
        if not nm_opt:
            continue
        ref nm = nm_opt.value()[unsafe_offset=0]
        if not nm.enabled:
            continue
        if worker.poll_for_entity(pool, bits, nm):
            committed += 1
        if nm.needs_refill() and pool.workers > 0 and pool.address != 0:
            _ = worker.submit_for_entity(pool, bits, nm)
    return committed


struct MotionBricksBridgeResource(Resource):
    """ECS `Resource` pumping all `NeuralInbetweenComponent` entities via `MotionBricksWorker`."""

    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.ml.MotionBricksBridgeResource")
    var worker: MotionBricksWorker

    def __init__(out self, var worker: MotionBricksWorker):
        self.worker = worker^

    def pump_worker(mut self, mut world: World, mut pool: JobPool) -> Int:
        """Non-blocking frame pump: polls completed async jobs without blocking and submits new refills."""
        return pump_worker(self.worker, world, pool)

    def pump_world(mut self, mut world: World, mut pool: JobPool, sync_fallback: Bool = False) -> Int:
        """Poll ready clips and submit new async refills for all `NeuralInbetweenComponent` entities."""
        var mask = world.bit_for[NeuralInbetweenComponent]()
        var entities = world.query_entities(mask)
        var committed = 0
        for i in range(len(entities)):
            var e = entities[i]
            if not world.is_alive(e):
                continue
            var bits = e.to_bits()
            var nm_opt = world.get_ptr_mut[NeuralInbetweenComponent](e)
            if not nm_opt:
                continue
            ref nm = nm_opt.value()[unsafe_offset=0]
            if not nm.enabled:
                continue
            if self.worker.poll_for_entity(pool, bits, nm):
                committed += 1
            if nm.needs_refill():
                if sync_fallback or pool.workers <= 0:
                    if self.worker.pump_sync(nm):
                        committed += 1
                else:
                    _ = self.worker.submit_for_entity(pool, bits, nm)
        return committed


# ---------------------------------------------------------------------------
# Async & Sync Kimodo Text/Spatial-Conditioned Diffusion Worker
# ---------------------------------------------------------------------------


def _hash_token_ids(ids: List[Int]) -> UInt64:
    """Deterministic FNV-1a 64-bit hash over LLM2Vec token IDs (`0` when empty)."""
    if len(ids) == 0:
        return UInt64(0)
    var h: UInt64 = UInt64(14695981039346656037)
    h ^= UInt64(len(ids))
    h *= UInt64(1099511628211)
    for i in range(len(ids)):
        h ^= UInt64(ids[i]) + UInt64(0x9E3779B97F4A7C15)
        h *= UInt64(1099511628211)
    return h


struct _PromptCacheEntry(Copyable, Movable):
    """Single cached `[T, 4096]` prompt embedding entry inside `KimodoWorker`'s LRU cache."""

    var prompt: String
    var token_ids_hash: UInt64
    var num_tokens: Int
    var embeddings: List[Float32]
    var used_neural_encoder: Bool
    var last_used_tick: UInt64

    def __init__(
        out self,
        prompt: String,
        token_ids_hash: UInt64,
        num_tokens: Int,
        var embeddings: List[Float32],
        used_neural_encoder: Bool,
        last_used_tick: UInt64,
    ):
        self.prompt = prompt
        self.token_ids_hash = token_ids_hash
        self.num_tokens = num_tokens
        self.embeddings = embeddings^
        self.used_neural_encoder = used_neural_encoder
        self.last_used_tick = last_used_tick

    def __init__(out self, *, copy: Self):
        self.prompt = copy.prompt
        self.token_ids_hash = copy.token_ids_hash
        self.num_tokens = copy.num_tokens
        self.embeddings = copy.embeddings.copy()
        self.used_neural_encoder = copy.used_neural_encoder
        self.last_used_tick = copy.last_used_tick


struct _PromptEmbeddingLruCache(Movable):
    """Bounded LRU `[T, 4096]` prompt-embedding cache keyed by `(prompt, token_ids_hash)`.

    Heap-pinned inside `KimodoWorker.prompt_cache_box` and serialized via `cache_lock_box`
    so repeated or spatially-edited prompts with unchanged text skip the 32-layer Llama-3
    text encoder completely across both sync and async worker slots."""

    var max_entries: Int
    var entries: List[_PromptCacheEntry]
    var tick: UInt64
    var hits: Int
    var misses: Int
    var evictions: Int

    def __init__(out self, max_entries: Int = 16):
        self.max_entries = max(0, max_entries)
        self.entries = List[_PromptCacheEntry](capacity=max(1, self.max_entries))
        self.tick = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def set_max_entries(mut self, max_entries: Int):
        self.max_entries = max(0, max_entries)
        while len(self.entries) > self.max_entries:
            var victim = self._find_lru_victim()
            _ = self.entries.pop(victim)
            self.evictions += 1

    def clear(mut self):
        self.entries.clear()

    def _find_lru_victim(self) -> Int:
        var victim = 0
        var min_tick = self.entries[0].last_used_tick
        for i in range(1, len(self.entries)):
            if self.entries[i].last_used_tick < min_tick:
                min_tick = self.entries[i].last_used_tick
                victim = i
        return victim

    def lookup_into(
        mut self,
        prompt: String,
        token_ids_hash: UInt64,
        mut cond: KimodoConditioner,
    ) raises -> Bool:
        if self.max_entries <= 0:
            self.misses += 1
            return False
        for i in range(len(self.entries)):
            if self.entries[i].token_ids_hash == token_ids_hash and self.entries[i].prompt == prompt:
                self.tick += 1
                self.entries[i].last_used_tick = self.tick
                self.hits += 1
                cond.set_token_embeddings(self.entries[i].embeddings)
                cond.used_neural_encoder = self.entries[i].used_neural_encoder
                return True
        self.misses += 1
        return False

    def insert(
        mut self,
        prompt: String,
        token_ids_hash: UInt64,
        embeddings: List[Float32],
        num_tokens: Int,
        used_neural_encoder: Bool,
    ):
        if self.max_entries <= 0 or num_tokens <= 0 or len(embeddings) == 0:
            return
        self.tick += 1
        for i in range(len(self.entries)):
            if self.entries[i].token_ids_hash == token_ids_hash and self.entries[i].prompt == prompt:
                self.entries[i].embeddings = embeddings.copy()
                self.entries[i].num_tokens = num_tokens
                self.entries[i].used_neural_encoder = used_neural_encoder
                self.entries[i].last_used_tick = self.tick
                return
        var entry = _PromptCacheEntry(
            prompt,
            token_ids_hash,
            num_tokens,
            embeddings.copy(),
            used_neural_encoder,
            self.tick,
        )
        if len(self.entries) >= self.max_entries:
            var victim = self._find_lru_victim()
            self.entries[victim] = entry^
            self.evictions += 1
        else:
            self.entries.append(entry^)


struct _KimodoJobBox(Movable):
    """Heap-pinned single-slot job state for background `KimodoWorker` sampling."""

    var state: Atomic[Int64]
    var entity_bits: UInt64
    var generation_id: UInt64
    var model_addr: Int
    var model_lock_addr: Int
    var encoder_addr: Int
    var tokenizer_addr: Int
    var encoder_lock_addr: Int
    var cache_addr: Int
    var cache_lock_addr: Int
    var has_model: Bool
    var conditioner: KimodoConditioner
    var pending_prompt: String
    var pending_token_ids: List[Int]
    var encode_prompt_off_thread: Bool
    var encoded_off_thread: Bool
    var used_neural_encoder: Bool
    var prompt_cache_hit: Bool
    var frames: Int
    var steps: Int
    var seed: UInt32
    var text_guidance: Float32
    var spatial_guidance: Float32
    var windows_executed: Int
    var output: NeuralMotionClip
    var error_msg: String

    def __init__(out self):
        self.state = Atomic[Int64](WORKER_IDLE)
        self.entity_bits = 0
        self.generation_id = 0
        self.model_addr = 0
        self.model_lock_addr = 0
        self.encoder_addr = 0
        self.tokenizer_addr = 0
        self.encoder_lock_addr = 0
        self.cache_addr = 0
        self.cache_lock_addr = 0
        self.has_model = False
        self.conditioner = KimodoConditioner()
        self.pending_prompt = String()
        self.pending_token_ids = List[Int]()
        self.encode_prompt_off_thread = False
        self.encoded_off_thread = False
        self.used_neural_encoder = False
        self.prompt_cache_hit = False
        self.frames = 30
        self.steps = 20
        self.seed = 0
        self.text_guidance = Float32(3.5)
        self.spatial_guidance = Float32(2.0)
        self.windows_executed = 0
        self.output = NeuralMotionClip(NEURAL_SAMPLE_RATE)
        self.error_msg = String()


def _encode_pose_to_kimodo_feature(
    pose: List[MbXform],
    contacts: SIMD[DType.float32, 4],
    heading: Float32,
) -> List[Float32]:
    """Packs a SOMA-30 pose + foot contacts into a raw 369-dim Kimodo feature frame for
    `KimodoConditioner.set_prefix_features` sliding-window chaining."""
    var feat = List[Float32](length=KIMODO_FEATURES, fill=Float32(0.0))
    if len(pose) > 0:
        feat[0] = pose[0].p.x
        feat[1] = Float32(0.0)
        feat[2] = pose[0].p.z
        feat[6] = pose[0].p.y
    feat[3] = cos(heading)
    feat[4] = sin(heading)
    var nj = min(30, len(pose))
    for j in range(nj):
        var q = pose[j].q.normalized()
        var ax = q.rotate(MbVec3(Float32(1.0), Float32(0.0), Float32(0.0)))
        var ay = q.rotate(MbVec3(Float32(0.0), Float32(1.0), Float32(0.0)))
        var roff = 95 + j * 6
        feat[roff + 0] = ax.x
        feat[roff + 1] = ax.y
        feat[roff + 2] = ax.z
        feat[roff + 3] = ay.x
        feat[roff + 4] = ay.y
        feat[roff + 5] = ay.z
    feat[365] = contacts[0]
    feat[366] = contacts[1]
    feat[367] = contacts[2]
    feat[368] = contacts[3]
    return feat^


def _synthesize_procedural_kimodo_window(
    conditioner: KimodoConditioner,
    num_frames: Int,
    generation_id: UInt64,
    seed: UInt32 = 0,
    text_guidance: Float32 = 3.5,
    spatial_guidance: Float32 = 2.0,
    frame_offset: Int = 0,
) -> NeuralMotionClip:
    """Deterministic procedural SOMA-30 single-window synthesis honoring heading, root waypoints,
    `prefix_frames`, guidance weights, and seed when `denoiser.onnx` weights are absent."""
    var skel = make_default_soma_skeleton()
    var nj = skel.num_joints()
    var nf = max(6, min(KIMODO_WINDOW_MAX_FRAMES, num_frames))
    var clip = NeuralMotionClip(NEURAL_SAMPLE_RATE)
    clip.generation_id = generation_id
    clip.from_neural_model = False
    var heading = conditioner.first_heading_angle
    var fwd_x = sin(heading)
    var fwd_z = cos(heading)
    var start_root = MbVec3(Float32(0.0), Float32(0.92), Float32(0.0))
    if len(conditioner.prefix_frames) > 0 and len(conditioner.prefix_frames[0]) == KIMODO_FEATURES:
        ref pf0 = conditioner.prefix_frames[0]
        start_root = MbVec3(pf0[0] + pf0[5], pf0[6], pf0[2] + pf0[7])
    var tg_scale = max(Float32(0.25), min(Float32(3.0), text_guidance / Float32(3.5)))
    var sg_scale = max(Float32(0.0), min(Float32(2.0), spatial_guidance / Float32(2.0)))
    var seed_jitter = Float32(Int(seed & UInt32(0xFF))) * Float32(0.00008)
    var stride_gain = Float32(0.035) + seed_jitter
    if len(conditioner.token_embeddings) >= 16:
        var emb_energy = Float32(0.0)
        for k in range(min(32, len(conditioner.token_embeddings))):
            emb_energy += abs(conditioner.token_embeddings[k])
        stride_gain = Float32(0.028) + min(Float32(0.045), emb_energy * Float32(0.004) * tg_scale) + seed_jitter
    var end_root = MbVec3(
        start_root.x + fwd_x * Float32(nf - 1) * stride_gain,
        start_root.y,
        start_root.z + fwd_z * Float32(nf - 1) * stride_gain,
    )
    if len(conditioner.spatial_constraints) > 0 and sg_scale > Float32(0.0):
        for ci in range(len(conditioner.spatial_constraints)):
            ref c = conditioner.spatial_constraints[ci]
            if c.has_root_pos:
                if c.frame == 0 and len(conditioner.prefix_frames) == 0:
                    start_root = c.root_pos
                elif c.frame >= nf - 1 or ci == len(conditioner.spatial_constraints) - 1:
                    end_root = _lerp3(end_root, c.root_pos, min(Float32(1.0), sg_scale))
    var half_h = heading * Float32(0.5)
    var root_q = MbQuat(Float32(0.0), sin(half_h), Float32(0.0), cos(half_h))
    var use_linear_u = len(conditioner.prefix_frames) > 0
    for f in range(nf):
        var u = Float32(f) / Float32(max(1, nf - 1))
        var pose = skel.reference.copy()
        var phase = Float32(frame_offset + f) * Float32(0.28)
        var bob = Float32(0.025) * abs(sin(phase))
        var rp = _lerp3(start_root, end_root, u if use_linear_u else _smoothstep(u))
        pose[0] = MbXform(MbVec3(rp.x, rp.y + bob, rp.z), root_q)
        # Mild deterministic limb swing
        var sw = Float32(0.22) * sin(phase)
        var s2 = sin(sw * Float32(0.5))
        var c2 = cos(sw * Float32(0.5))
        if nj > 26:
            pose[22].q = MbQuat(s2, Float32(0.0), Float32(0.0), c2)
            pose[26].q = MbQuat(-s2, Float32(0.0), Float32(0.0), c2)
        clip.poses.append(pose^)
        var l_c = Float32(1.0) if sin(phase) <= Float32(0.0) else Float32(0.0)
        var r_c = Float32(1.0) if sin(phase) > Float32(0.0) else Float32(0.0)
        clip.contacts.append(SIMD[DType.float32, 4](l_c, l_c, r_c, r_c))
    clip.sanitize_quaternions()
    return clip^


def _synthesize_procedural_kimodo_clip(
    conditioner: KimodoConditioner,
    num_frames: Int,
    generation_id: UInt64,
    seed: UInt32 = 0,
    text_guidance: Float32 = 3.5,
    spatial_guidance: Float32 = 2.0,
) -> NeuralMotionClip:
    """Deterministic procedural SOMA-30 synthesis (`6..600` frames) with sliding-window
    `KimodoConditioner.set_prefix_features` chaining for `301..600`-frame clips."""
    var dummy_wins = 0
    return _synthesize_procedural_kimodo_clip_chained(
        conditioner, num_frames, generation_id, seed, text_guidance, spatial_guidance, dummy_wins
    )


def _synthesize_procedural_kimodo_clip_chained(
    conditioner: KimodoConditioner,
    num_frames: Int,
    generation_id: UInt64,
    seed: UInt32,
    text_guidance: Float32,
    spatial_guidance: Float32,
    mut windows_executed: Int,
) -> NeuralMotionClip:
    """Chained sliding-window procedural SOMA-30 fallback supporting `6..600` frames seamlessly."""
    var nf = max(6, min(KIMODO_MAX_CHAINED_FRAMES, num_frames))
    if nf <= KIMODO_WINDOW_MAX_FRAMES:
        windows_executed = 1
        return _synthesize_procedural_kimodo_window(
            conditioner, nf, generation_id, seed, text_guidance, spatial_guidance, 0
        )

    var w0 = min(KIMODO_WINDOW_MAX_FRAMES, nf)
    var w0_cond = conditioner.window_slice(0, w0)
    if len(conditioner.prefix_frames) > 0:
        try:
            w0_cond.set_prefix_features(conditioner.prefix_frames)
        except:
            pass
    var out = _synthesize_procedural_kimodo_window(
        w0_cond, w0, generation_id, seed, text_guidance, spatial_guidance, 0
    )
    var win_idx = 1
    var heading = conditioner.first_heading_angle

    while len(out.poses) < nf:
        var emitted = len(out.poses)
        var ov = max(2, min(KIMODO_CHAIN_OVERLAP, min(emitted, KIMODO_WINDOW_MAX_FRAMES // 2)))
        var remaining = nf - emitted
        var win_len = min(KIMODO_WINDOW_MAX_FRAMES, ov + remaining)
        var win_start = emitted - ov

        var prefix = List[List[Float32]](capacity=ov)
        for k in range(ov):
            var fi = emitted - ov + k
            prefix.append(_encode_pose_to_kimodo_feature(out.poses[fi], out.contacts[fi], heading))

        var w_cond = conditioner.window_slice(win_start, win_len)
        try:
            w_cond.set_prefix_features(prefix)
        except:
            pass
        var next_clip = _synthesize_procedural_kimodo_window(
            w_cond, win_len, generation_id, seed, text_guidance, spatial_guidance, win_start
        )

        # Align seam root position `next_clip.poses[ov - 1][0].p` <-> `out.poses[emitted - 1][0].p`
        var p_prev = out.poses[emitted - 1][0].p
        var p_next = next_clip.poses[ov - 1][0].p
        var d_root = MbVec3(p_prev.x - p_next.x, p_prev.y - p_next.y, p_prev.z - p_next.z)
        for f in range(len(next_clip.poses)):
            var rp = next_clip.poses[f][0].p
            next_clip.poses[f][0].p = MbVec3(rp.x + d_root.x, rp.y + d_root.y, rp.z + d_root.z)

        # Hermite cross-fade across the `ov`-frame overlap region
        for k in range(ov):
            var u = Float32(k + 1) / Float32(ov + 1)
            var alpha = _smoothstep(u)
            var dst_i = emitted - ov + k
            var nj_b = min(len(out.poses[dst_i]), len(next_clip.poses[k]))
            for j in range(nj_b):
                out.poses[dst_i][j].p = _lerp3(out.poses[dst_i][j].p, next_clip.poses[k][j].p, alpha)
                out.poses[dst_i][j].q = _slerp_q(out.poses[dst_i][j].q, next_clip.poses[k][j].q, alpha)
            if alpha >= Float32(0.5):
                out.contacts[dst_i] = next_clip.contacts[k]

        # Append post-overlap frames `[ov .. win_len - 1]`
        for f in range(ov, len(next_clip.poses)):
            out.poses.append(next_clip.poses[f].copy())
            out.contacts.append(next_clip.contacts[f])
        win_idx += 1

    windows_executed = win_idx
    out.sanitize_quaternions()
    return out^


def _kimodo_clip_from_mb(clip_in: MbClip, generation_id: UInt64) -> NeuralMotionClip:
    var out = NeuralMotionClip(clip_in.sample_rate if clip_in.sample_rate > Float32(0.0) else NEURAL_SAMPLE_RATE)
    out.generation_id = generation_id
    out.from_neural_model = True
    var nf = clip_in.num_frames()
    for f in range(nf):
        out.poses.append(clip_in.frames[f].copy())
        var lc = Float32(1.0) if (f < len(clip_in.left_foot_contacts) and clip_in.left_foot_contacts[f]) else Float32(0.0)
        var rc = Float32(1.0) if (f < len(clip_in.right_foot_contacts) and clip_in.right_foot_contacts[f]) else Float32(0.0)
        out.contacts.append(SIMD[DType.float32, 4](lc, lc, rc, rc))
    out.sanitize_quaternions()
    return out^


def _kimodo_worker_entry(box_addr: Int, _job_idx: Int):
    ref box = Pointer[_KimodoJobBox, origin=MutAnyOrigin](unsafe_from_address=box_addr)[unsafe_offset=0]
    try:
        # 1. Off-thread prompt encoding with bounded LRU `[T, 4096]` cache so repeated or
        #    spatially-edited prompts with unchanged text skip the 32-layer Llama-3 encoder (#054)
        if box.encode_prompt_off_thread:
            var tok_hash = _hash_token_ids(box.pending_token_ids)
            var cache_hit = False
            if box.cache_addr != 0:
                if box.cache_lock_addr != 0:
                    Pointer[_AtomicMutexBox, MutAnyOrigin](unsafe_from_address=box.cache_lock_addr)[unsafe_offset=0].lock()
                try:
                    ref pcache = Pointer[_PromptEmbeddingLruCache, MutAnyOrigin](unsafe_from_address=box.cache_addr)[unsafe_offset=0]
                    cache_hit = pcache.lookup_into(box.pending_prompt, tok_hash, box.conditioner)
                finally:
                    if box.cache_lock_addr != 0:
                        Pointer[_AtomicMutexBox, MutAnyOrigin](unsafe_from_address=box.cache_lock_addr)[unsafe_offset=0].unlock()

            if cache_hit:
                box.prompt_cache_hit = True
            else:
                box.prompt_cache_hit = False
                if box.encoder_addr != 0:
                    if box.encoder_lock_addr != 0:
                        Pointer[_AtomicMutexBox, MutAnyOrigin](unsafe_from_address=box.encoder_lock_addr)[unsafe_offset=0].lock()
                    try:
                        ref enc = Pointer[KimodoTextEncoder, MutAnyOrigin](unsafe_from_address=box.encoder_addr)[unsafe_offset=0]
                        if enc.is_loaded():
                            if len(box.pending_token_ids) >= 2:
                                box.conditioner.encode_prompt_ids_with_encoder(
                                    box.pending_token_ids, enc, box.pending_prompt
                                )
                            elif box.tokenizer_addr != 0:
                                ref tok = Pointer[KimodoTokenizer, ImmutAnyOrigin](unsafe_from_address=box.tokenizer_addr)[unsafe_offset=0]
                                if tok.is_loaded():
                                    box.conditioner.encode_prompt_with_encoder(box.pending_prompt, tok, enc)
                                else:
                                    box.conditioner.encode_prompt(box.pending_prompt)
                            else:
                                box.conditioner.encode_prompt(box.pending_prompt)
                        else:
                            box.conditioner.encode_prompt(box.pending_prompt)
                    finally:
                        if box.encoder_lock_addr != 0:
                            Pointer[_AtomicMutexBox, MutAnyOrigin](unsafe_from_address=box.encoder_lock_addr)[unsafe_offset=0].unlock()
                else:
                    box.conditioner.encode_prompt(box.pending_prompt)

                if box.cache_addr != 0 and box.conditioner.num_tokens > 0:
                    if box.cache_lock_addr != 0:
                        Pointer[_AtomicMutexBox, MutAnyOrigin](unsafe_from_address=box.cache_lock_addr)[unsafe_offset=0].lock()
                    try:
                        ref pcache = Pointer[_PromptEmbeddingLruCache, MutAnyOrigin](unsafe_from_address=box.cache_addr)[unsafe_offset=0]
                        pcache.insert(
                            box.pending_prompt,
                            tok_hash,
                            box.conditioner.token_embeddings,
                            box.conditioner.num_tokens,
                            box.conditioner.used_neural_encoder,
                        )
                    finally:
                        if box.cache_lock_addr != 0:
                            Pointer[_AtomicMutexBox, MutAnyOrigin](unsafe_from_address=box.cache_lock_addr)[unsafe_offset=0].unlock()

            box.used_neural_encoder = box.conditioner.used_neural_encoder
            box.encoded_off_thread = True

        # 2. Strictly serialized ONNX/GPU Kimodo sampling (with automatic 301..600f sliding-window
        #    `set_prefix_features` chaining) across all worker slots (#054)
        if box.has_model and box.model_addr != 0:
            if box.model_lock_addr != 0:
                Pointer[_AtomicMutexBox, MutAnyOrigin](unsafe_from_address=box.model_lock_addr)[unsafe_offset=0].lock()
            try:
                ref mdl = Pointer[Kimodo, origin=MutAnyOrigin](unsafe_from_address=box.model_addr)[unsafe_offset=0]
                var mb = mdl.sample_conditioned(
                    box.conditioner,
                    box.frames,
                    box.steps,
                    box.seed,
                    box.text_guidance,
                    box.spatial_guidance,
                )
                box.windows_executed = mdl.last_windows_chained
                box.output = _kimodo_clip_from_mb(mb, box.generation_id)
            finally:
                if box.model_lock_addr != 0:
                    Pointer[_AtomicMutexBox, MutAnyOrigin](unsafe_from_address=box.model_lock_addr)[unsafe_offset=0].unlock()
        else:
            box.output = _synthesize_procedural_kimodo_clip_chained(
                box.conditioner,
                box.frames,
                box.generation_id,
                box.seed,
                box.text_guidance,
                box.spatial_guidance,
                box.windows_executed,
            )
        box.error_msg = String()
        box.state.store[ordering=Ordering.RELEASE](WORKER_READY)
    except e:
        box.output = _synthesize_procedural_kimodo_clip_chained(
            box.conditioner,
            box.frames,
            box.generation_id,
            box.seed,
            box.text_guidance,
            box.spatial_guidance,
            box.windows_executed,
        )
        box.error_msg = String(e)
        box.state.store[ordering=Ordering.RELEASE](WORKER_READY)


struct KimodoWorker(Movable):
    """Non-blocking `JobPool` + synchronous worker bridging `flint.ml.kimodo.Kimodo`
    (`KimodoConditioner`) into `NeuralInbetweenComponent` / `NeuralMotionClip`.

    Serializes shared `OnnxModel` execution, off-thread `KimodoTextEncoder` runs, and a
    bounded LRU `[T, 4096]` prompt-embedding cache (`max_cache_entries: Int = 16`, keyed by
    `(prompt, token_ids_hash)`) via heap-pinned atomic spinlocks (`model_lock_box`,
    `encoder_lock_box`, `cache_lock_box`) so concurrent multi-slot async submissions never
    race on ONNX tensors or re-run the 32-layer Llama-3 text encoder on unchanged prompts."""

    var model_box: List[Kimodo]
    var model_lock_box: List[_AtomicMutexBox]
    var encoder_box: List[KimodoTextEncoder]
    var tokenizer_box: List[KimodoTokenizer]
    var encoder_lock_box: List[_AtomicMutexBox]
    var prompt_cache_box: List[_PromptEmbeddingLruCache]
    var cache_lock_box: List[_AtomicMutexBox]
    var max_cache_entries: Int
    var has_model: Bool
    var box_store: List[_KimodoJobBox]
    var job_handles: List[Int]
    var next_gen_id: UInt64
    var completions: Int

    def __init__(out self, slots: Int = DEFAULT_WORKER_SLOTS, max_cache_entries: Int = 16):
        self.model_box = List[Kimodo](capacity=1)
        self.model_lock_box = List[_AtomicMutexBox](capacity=1)
        self.model_lock_box.append(_AtomicMutexBox())
        self.encoder_box = List[KimodoTextEncoder](capacity=1)
        self.tokenizer_box = List[KimodoTokenizer](capacity=1)
        self.encoder_lock_box = List[_AtomicMutexBox](capacity=1)
        self.encoder_lock_box.append(_AtomicMutexBox())
        self.max_cache_entries = max(0, max_cache_entries)
        self.prompt_cache_box = List[_PromptEmbeddingLruCache](capacity=1)
        self.prompt_cache_box.append(_PromptEmbeddingLruCache(self.max_cache_entries))
        self.cache_lock_box = List[_AtomicMutexBox](capacity=1)
        self.cache_lock_box.append(_AtomicMutexBox())
        self.has_model = False
        var n_slots = max(1, slots)
        self.box_store = List[_KimodoJobBox](capacity=n_slots)
        self.job_handles = List[Int](length=n_slots, fill=NO_JOB)
        for _ in range(n_slots):
            self.box_store.append(_KimodoJobBox())
        self.next_gen_id = 1
        self.completions = 0

    @staticmethod
    def from_kimodo(
        var model: Kimodo, slots: Int = DEFAULT_WORKER_SLOTS, max_cache_entries: Int = 16
    ) -> Self:
        """Wraps a pre-constructed `Kimodo` model in a thread-safe, move-safe `KimodoWorker`."""
        var w = Self(slots, max_cache_entries)
        w.model_box.append(model^)
        w.has_model = True
        return w^

    @staticmethod
    def load_or_fallback(
        model_dir: String = "",
        gpu: Bool = True,
        slots: Int = DEFAULT_WORKER_SLOTS,
        max_cache_entries: Int = 16,
    ) -> Self:
        var w = Self(slots, max_cache_entries)
        if model_dir.byte_length() > 0 and file_size(model_dir + "/denoiser.onnx") > 0:
            try:
                var k = Kimodo(model_dir, gpu=gpu)
                w.model_box.append(k^)
                w.has_model = True
            except:
                w.has_model = False
        return w^

    def attach_text_encoder(mut self, var encoder: KimodoTextEncoder, var tokenizer: KimodoTokenizer):
        """Attaches heap-pinned `KimodoTextEncoder` + `KimodoTokenizer` for off-thread prompt encoding."""
        self.encoder_box.clear()
        self.tokenizer_box.clear()
        self.encoder_box.append(encoder^)
        self.tokenizer_box.append(tokenizer^)

    def load_text_encoder(mut self, text_path: String, tok_path: String) -> Bool:
        """Loads `KimodoTextEncoder` + `KimodoTokenizer` into heap-pinned storage for off-thread encoding."""
        if (
            text_path.byte_length() == 0
            or tok_path.byte_length() == 0
            or file_size(text_path) <= 0
            or file_size(tok_path) <= 0
        ):
            return False
        try:
            var tok = KimodoTokenizer(tok_path)
            var enc = KimodoTextEncoder(text_path)
            self.attach_text_encoder(enc^, tok^)
            return True
        except:
            return False

    def has_text_encoder(self) -> Bool:
        return len(self.encoder_box) > 0 and self.encoder_box[0].is_loaded()

    def model_lock_acquisitions(self) -> Int64:
        if len(self.model_lock_box) == 0:
            return 0
        return self.model_lock_box[0].acquisitions.load[ordering=Ordering.ACQUIRE]()

    def model_lock_peak_concurrent(self) -> Int64:
        if len(self.model_lock_box) == 0:
            return 0
        return self.model_lock_box[0].peak_concurrent_holders.load[ordering=Ordering.ACQUIRE]()

    def encoder_lock_acquisitions(self) -> Int64:
        if len(self.encoder_lock_box) == 0:
            return 0
        return self.encoder_lock_box[0].acquisitions.load[ordering=Ordering.ACQUIRE]()

    def encoder_lock_peak_concurrent(self) -> Int64:
        if len(self.encoder_lock_box) == 0:
            return 0
        return self.encoder_lock_box[0].peak_concurrent_holders.load[ordering=Ordering.ACQUIRE]()

    def last_slot_encoded_off_thread(self, slot: Int) -> Bool:
        if slot < 0 or slot >= len(self.box_store):
            return False
        return self.box_store[slot].encoded_off_thread

    def last_slot_used_neural_encoder(self, slot: Int) -> Bool:
        if slot < 0 or slot >= len(self.box_store):
            return False
        return self.box_store[slot].used_neural_encoder

    def last_slot_windows(self, slot: Int) -> Int:
        """Returns the number of chained Kimodo windows executed for `slot` (`>=2` for `301..600` frames)."""
        if slot < 0 or slot >= len(self.box_store):
            return 0
        return self.box_store[slot].windows_executed

    def last_slot_prompt_cache_hit(self, slot: Int) -> Bool:
        """Returns True if `slot`'s last async submission hit the bounded LRU prompt-embedding cache."""
        if slot < 0 or slot >= len(self.box_store):
            return False
        return self.box_store[slot].prompt_cache_hit

    def prompt_cache_hits(self) -> Int:
        if len(self.prompt_cache_box) == 0:
            return 0
        return self.prompt_cache_box[0].hits

    def prompt_cache_misses(self) -> Int:
        if len(self.prompt_cache_box) == 0:
            return 0
        return self.prompt_cache_box[0].misses

    def prompt_cache_evictions(self) -> Int:
        if len(self.prompt_cache_box) == 0:
            return 0
        return self.prompt_cache_box[0].evictions

    def prompt_cache_size(self) -> Int:
        if len(self.prompt_cache_box) == 0:
            return 0
        return len(self.prompt_cache_box[0].entries)

    def clear_prompt_cache(mut self):
        if len(self.prompt_cache_box) == 0:
            return
        self.cache_lock_box[0].lock()
        self.prompt_cache_box[0].clear()
        self.cache_lock_box[0].unlock()

    def set_max_cache_entries(mut self, max_entries: Int):
        self.max_cache_entries = max(0, max_entries)
        if len(self.prompt_cache_box) == 0:
            return
        self.cache_lock_box[0].lock()
        self.prompt_cache_box[0].set_max_entries(self.max_cache_entries)
        self.cache_lock_box[0].unlock()

    def sample_sync(
        mut self,
        conditioner: KimodoConditioner,
        frames: Int = 30,
        steps: Int = 20,
        seed: UInt32 = 0,
        text_guidance: Float32 = 3.5,
        spatial_guidance: Float32 = 2.0,
    ) -> NeuralMotionClip:
        var gen = self.next_gen_id
        self.next_gen_id += 1
        self.completions += 1
        var eff_frames = max(6, min(KIMODO_MAX_CHAINED_FRAMES, frames))
        var eff_steps = conditioner.steps if (steps == 20 and conditioner.steps != 20) else steps
        var eff_tg = conditioner.text_guidance if (text_guidance == Float32(3.5) and conditioner.text_guidance != Float32(3.5)) else text_guidance
        var eff_sg = conditioner.spatial_guidance if (spatial_guidance == Float32(2.0) and conditioner.spatial_guidance != Float32(2.0)) else spatial_guidance
        var eff_seed = UInt32(conditioner.seed) if (seed == 0 and conditioner.seed != 0) else seed
        var eff_cond = conditioner.copy()
        if eff_cond.num_tokens == 0 and eff_cond.pending_prompt.byte_length() > 0:
            var prompt_key = eff_cond.pending_prompt
            var tok_hash = UInt64(0)
            var cache_hit = False
            if len(self.prompt_cache_box) > 0:
                self.cache_lock_box[0].lock()
                try:
                    cache_hit = self.prompt_cache_box[0].lookup_into(prompt_key, tok_hash, eff_cond)
                except:
                    cache_hit = False
                finally:
                    self.cache_lock_box[0].unlock()
            if not cache_hit:
                if self.has_text_encoder() and len(self.tokenizer_box) > 0 and self.tokenizer_box[0].is_loaded():
                    self.encoder_lock_box[0].lock()
                    try:
                        eff_cond.encode_prompt_with_encoder(
                            prompt_key, self.tokenizer_box[0], self.encoder_box[0]
                        )
                    except:
                        eff_cond.encode_prompt(prompt_key)
                    finally:
                        self.encoder_lock_box[0].unlock()
                else:
                    eff_cond.encode_prompt(prompt_key)
                if len(self.prompt_cache_box) > 0 and eff_cond.num_tokens > 0:
                    self.cache_lock_box[0].lock()
                    self.prompt_cache_box[0].insert(
                        prompt_key,
                        tok_hash,
                        eff_cond.token_embeddings,
                        eff_cond.num_tokens,
                        eff_cond.used_neural_encoder,
                    )
                    self.cache_lock_box[0].unlock()
        if self.has_model and len(self.model_box) > 0:
            self.model_lock_box[0].lock()
            try:
                var mb = self.model_box[0].sample_conditioned(
                    eff_cond, eff_frames, eff_steps, eff_seed, eff_tg, eff_sg
                )
                return _kimodo_clip_from_mb(mb, gen)
            except:
                pass
            finally:
                self.model_lock_box[0].unlock()
        var wins = 0
        return _synthesize_procedural_kimodo_clip_chained(eff_cond, eff_frames, gen, eff_seed, eff_tg, eff_sg, wins)

    def sample_sync(
        mut self,
        conditioner: KimodoConditioner,
        frames: Int = 30,
        steps: Int = 20,
        *,
        seed: Int,
        text_guidance: Float32 = 3.5,
        spatial_guidance: Float32 = 2.0,
    ) -> NeuralMotionClip:
        return self.sample_sync(conditioner, frames, steps, UInt32(seed), text_guidance, spatial_guidance)

    def submit_async(
        mut self,
        mut pool: JobPool,
        entity_bits: UInt64,
        conditioner: KimodoConditioner,
        frames: Int = 30,
        steps: Int = 20,
        seed: UInt32 = 0,
        text_guidance: Float32 = 3.5,
        spatial_guidance: Float32 = 2.0,
        pending_prompt: String = "",
        pending_token_ids: List[Int] = List[Int](),
        encoder_addr: Int = 0,
        tokenizer_addr: Int = 0,
    ) -> Int:
        """Submits an async Kimodo conditioned generation job (`6..600` frames with sliding-window
        `set_prefix_features` chaining above 300 frames) on `pool`; returns slot index or -1.

        When `pending_prompt` / `conditioner.pending_prompt` or `pending_token_ids` are supplied,
        text encoding (including 32-layer `KimodoTextEncoder.encode_sequence`) runs off-thread
        inside the background `JobPool` worker rather than blocking the UI/caller thread.
        """
        var slot = -1
        for i in range(len(self.box_store)):
            if self.box_store[i].state.load[ordering=Ordering.ACQUIRE]() == WORKER_IDLE:
                slot = i
                break
        if slot < 0:
            return -1
        var gen = self.next_gen_id
        self.next_gen_id += 1
        var eff_prompt = pending_prompt if pending_prompt.byte_length() > 0 else conditioner.pending_prompt
        var do_off_thread_encode = eff_prompt.byte_length() > 0 or len(pending_token_ids) >= 2
        var eff_enc_addr = encoder_addr
        var eff_tok_addr = tokenizer_addr
        if do_off_thread_encode and eff_enc_addr == 0 and len(self.encoder_box) > 0:
            eff_enc_addr = Int(self.encoder_box.unsafe_ptr())
        if do_off_thread_encode and eff_tok_addr == 0 and len(self.tokenizer_box) > 0:
            eff_tok_addr = Int(self.tokenizer_box.unsafe_ptr())

        var eff_steps = conditioner.steps if (steps == 20 and conditioner.steps != 20) else steps
        var eff_tg = conditioner.text_guidance if (text_guidance == Float32(3.5) and conditioner.text_guidance != Float32(3.5)) else text_guidance
        var eff_sg = conditioner.spatial_guidance if (spatial_guidance == Float32(2.0) and conditioner.spatial_guidance != Float32(2.0)) else spatial_guidance
        var eff_seed = UInt32(conditioner.seed) if (seed == 0 and conditioner.seed != 0) else seed

        ref box = self.box_store[slot]
        box.entity_bits = entity_bits
        box.generation_id = gen
        box.has_model = self.has_model
        box.model_addr = Int(self.model_box.unsafe_ptr()) if self.has_model else 0
        box.model_lock_addr = Int(self.model_lock_box.unsafe_ptr()) if len(self.model_lock_box) > 0 else 0
        box.encoder_addr = eff_enc_addr
        box.tokenizer_addr = eff_tok_addr
        box.encoder_lock_addr = Int(self.encoder_lock_box.unsafe_ptr()) if len(self.encoder_lock_box) > 0 else 0
        box.cache_addr = Int(self.prompt_cache_box.unsafe_ptr()) if len(self.prompt_cache_box) > 0 else 0
        box.cache_lock_addr = Int(self.cache_lock_box.unsafe_ptr()) if len(self.cache_lock_box) > 0 else 0
        box.conditioner = conditioner.copy()
        box.pending_prompt = eff_prompt
        box.pending_token_ids = pending_token_ids.copy()
        box.encode_prompt_off_thread = do_off_thread_encode
        box.encoded_off_thread = False
        box.used_neural_encoder = False
        box.prompt_cache_hit = False
        box.windows_executed = 0
        box.frames = max(6, min(KIMODO_MAX_CHAINED_FRAMES, frames))
        box.steps = max(2, min(1000, eff_steps))
        box.seed = eff_seed
        box.text_guidance = eff_tg
        box.spatial_guidance = eff_sg
        box.state.store[ordering=Ordering.RELEASE](WORKER_RUNNING)
        var box_addr = Int(Pointer(to=self.box_store[slot]))
        if pool.workers > 0 and pool.address != 0:
            var handle = pool.create(_kimodo_worker_entry, box_addr, chunks=1)
            if handle == NO_JOB:
                box.state.store[ordering=Ordering.RELEASE](WORKER_IDLE)
                return -1
            self.job_handles[slot] = handle
            pool.submit(handle, priority=JOB_PRIO_LOW)
        else:
            _kimodo_worker_entry(box_addr, 0)
            self.job_handles[slot] = NO_JOB
        return slot

    def submit_async(
        mut self,
        mut pool: JobPool,
        entity_bits: UInt64,
        conditioner: KimodoConditioner,
        frames: Int = 30,
        steps: Int = 20,
        *,
        seed: Int,
        text_guidance: Float32 = 3.5,
        spatial_guidance: Float32 = 2.0,
        pending_prompt: String = "",
        pending_token_ids: List[Int] = List[Int](),
        encoder_addr: Int = 0,
        tokenizer_addr: Int = 0,
    ) -> Int:
        return self.submit_async(
            pool,
            entity_bits,
            conditioner,
            frames,
            steps,
            UInt32(seed),
            text_guidance,
            spatial_guidance,
            pending_prompt,
            pending_token_ids,
            encoder_addr,
            tokenizer_addr,
        )

    def submit_prompt_async(
        mut self,
        mut pool: JobPool,
        entity_bits: UInt64,
        prompt: String,
        tokenizer: KimodoTokenizer,
        mut encoder: KimodoTextEncoder,
        frames: Int = 30,
        steps: Int = 20,
        seed: UInt32 = 0,
        text_guidance: Float32 = 3.5,
        spatial_guidance: Float32 = 2.0,
        heading_rad: Float32 = 0.0,
    ) raises -> Int:
        """Dispatches off-thread `KimodoTextEncoder.encode_sequence` + Kimodo diffusion (`6..600` frames)
        on `pool` so 32-layer text encoding never blocks Studio's UI thread."""
        var cond = KimodoConditioner(
            steps=steps, text_guidance=text_guidance, spatial_guidance=spatial_guidance, seed=Int(seed)
        )
        cond.first_heading_angle = heading_rad
        var tok_ids = List[Int]()
        var enc_addr = 0
        if encoder.is_loaded():
            enc_addr = Int(Pointer(to=encoder))
            if tokenizer.is_loaded():
                tok_ids = tokenizer.encode(prompt)
                if len(tok_ids) > KIMODO_MAX_TOKENS + 1:
                    var trimmed = List[Int](capacity=KIMODO_MAX_TOKENS + 1)
                    for i in range(KIMODO_MAX_TOKENS + 1):
                        trimmed.append(tok_ids[i])
                    tok_ids = trimmed^
        return self.submit_async(
            pool,
            entity_bits,
            cond,
            frames,
            steps,
            seed,
            text_guidance,
            spatial_guidance,
            pending_prompt=prompt,
            pending_token_ids=tok_ids,
            encoder_addr=enc_addr,
        )

    def submit_prompt_async(
        mut self,
        mut pool: JobPool,
        entity_bits: UInt64,
        prompt: String,
        tokenizer: KimodoTokenizer,
        mut encoder: KimodoTextEncoder,
        frames: Int = 30,
        steps: Int = 20,
        *,
        seed: Int,
        text_guidance: Float32 = 3.5,
        spatial_guidance: Float32 = 2.0,
        heading_rad: Float32 = 0.0,
    ) raises -> Int:
        return self.submit_prompt_async(
            pool,
            entity_bits,
            prompt,
            tokenizer,
            encoder,
            frames,
            steps,
            UInt32(seed),
            text_guidance,
            spatial_guidance,
            heading_rad,
        )

    def submit_prompt_ids_async(
        mut self,
        mut pool: JobPool,
        entity_bits: UInt64,
        token_ids: List[Int],
        prompt: String,
        mut encoder: KimodoTextEncoder,
        frames: Int = 30,
        steps: Int = 20,
        seed: UInt32 = 0,
        text_guidance: Float32 = 3.5,
        spatial_guidance: Float32 = 2.0,
        heading_rad: Float32 = 0.0,
    ) raises -> Int:
        """Dispatches off-thread `KimodoTextEncoder.encode_sequence(token_ids)` + Kimodo diffusion
        on `pool` (falling back off-thread to deterministic semantic embeddings when weights are unloaded)."""
        var cond = KimodoConditioner(
            steps=steps, text_guidance=text_guidance, spatial_guidance=spatial_guidance, seed=Int(seed)
        )
        cond.first_heading_angle = heading_rad
        var enc_addr = Int(Pointer(to=encoder)) if encoder.is_loaded() else 0
        return self.submit_async(
            pool,
            entity_bits,
            cond,
            frames,
            steps,
            seed,
            text_guidance,
            spatial_guidance,
            pending_prompt=prompt,
            pending_token_ids=token_ids,
            encoder_addr=enc_addr,
        )

    def sample_prompt_sync(
        mut self,
        prompt: String,
        tokenizer: KimodoTokenizer,
        mut encoder: KimodoTextEncoder,
        frames: Int = 30,
        steps: Int = 20,
        seed: UInt32 = 0,
        text_guidance: Float32 = 3.5,
        spatial_guidance: Float32 = 2.0,
        heading_rad: Float32 = 0.0,
    ) raises -> NeuralMotionClip:
        """Synchronously encodes `prompt` via the bounded LRU prompt cache + `KimodoTextEncoder.encode_sequence`
        and produces a live `NeuralMotionClip` ready for `NeuralInbetweenComponent` or Studio timeline pose buffers."""
        var cond = KimodoConditioner(
            steps=steps, text_guidance=text_guidance, spatial_guidance=spatial_guidance, seed=Int(seed)
        )
        cond.first_heading_angle = heading_rad
        var tok_ids = List[Int]()
        if encoder.is_loaded() and tokenizer.is_loaded():
            tok_ids = tokenizer.encode(prompt)
            if len(tok_ids) > KIMODO_MAX_TOKENS + 1:
                var trimmed = List[Int](capacity=KIMODO_MAX_TOKENS + 1)
                for i in range(KIMODO_MAX_TOKENS + 1):
                    trimmed.append(tok_ids[i])
                tok_ids = trimmed^
        var tok_hash = _hash_token_ids(tok_ids)
        var cache_hit = False
        if len(self.prompt_cache_box) > 0:
            self.cache_lock_box[0].lock()
            try:
                cache_hit = self.prompt_cache_box[0].lookup_into(prompt, tok_hash, cond)
            finally:
                self.cache_lock_box[0].unlock()
        if not cache_hit:
            if encoder.is_loaded() and len(tok_ids) >= 2:
                cond.encode_prompt_ids_with_encoder(tok_ids, encoder, prompt)
            else:
                cond.encode_prompt_with_encoder(prompt, tokenizer, encoder)
            if len(self.prompt_cache_box) > 0 and cond.num_tokens > 0:
                self.cache_lock_box[0].lock()
                self.prompt_cache_box[0].insert(
                    prompt,
                    tok_hash,
                    cond.token_embeddings,
                    cond.num_tokens,
                    cond.used_neural_encoder,
                )
                self.cache_lock_box[0].unlock()
        return self.sample_sync(cond, frames, steps, seed, text_guidance, spatial_guidance)

    def poll_slot(mut self, mut pool: JobPool, slot: Int) -> Optional[NeuralMotionClip]:
        if slot < 0 or slot >= len(self.box_store):
            return None
        var st = self.box_store[slot].state.load[ordering=Ordering.ACQUIRE]()
        if st != WORKER_READY:
            return None
        var h = self.job_handles[slot]
        if h != NO_JOB and pool.address != 0:
            pool.wait(h)
        self.job_handles[slot] = NO_JOB
        var out = self.box_store[slot].output.copy()
        self.box_store[slot].state.store[ordering=Ordering.RELEASE](WORKER_IDLE)
        self.completions += 1
        return out^

    def wait_slot(mut self, mut pool: JobPool, slot: Int) -> Optional[NeuralMotionClip]:
        if slot < 0 or slot >= len(self.box_store):
            return None
        var h = self.job_handles[slot]
        if h != NO_JOB and pool.address != 0:
            pool.wait(h)
        return self.poll_slot(pool, slot)

    def poll_and_commit(
        mut self, mut pool: JobPool, slot: Int, mut comp: NeuralInbetweenComponent
    ) -> Bool:
        """Non-blocking poll: when ready, commits the generated `NeuralMotionClip` into `comp`."""
        var res = self.poll_slot(pool, slot)
        if not res:
            return False
        var clip = res.take()
        comp.commit_back_buffer(clip^)
        return True

    def wait_and_commit(
        mut self, mut pool: JobPool, slot: Int, mut comp: NeuralInbetweenComponent
    ) -> Bool:
        """Waits for `slot` to finish and commits the generated `NeuralMotionClip` into `comp`."""
        var res = self.wait_slot(pool, slot)
        if not res:
            return False
        var clip = res.take()
        comp.commit_back_buffer(clip^)
        return True

    def wait_all(mut self, mut pool: JobPool):
        for s in range(len(self.job_handles)):
            if self.job_handles[s] != NO_JOB and pool.address != 0:
                pool.wait(self.job_handles[s])
                self.job_handles[s] = NO_JOB
