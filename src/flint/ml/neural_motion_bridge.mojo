"""Async MotionBricks + MAX GPU Bridge into `flint.anim.neural_motion` (`flint.ml.neural_motion_bridge`).

Connects `flint.ml.motionbricks.MotionBricks` (and optional resident `GpuMatmul` stream)
to the pure-anim `NeuralInbetweenComponent` without leaking any `flint.ml` dependency into
`src/flint/anim/`:
- Uses real `MotionBricks` ONNX inference when `mmm_v6_soma_fp32.onnx` weights are present.
- Automatically falls back to deterministic procedural SOMA inbetweening (cubic Hermite root
  trajectory + `quat_slerp` joint interpolation + physically plausible 4-channel heel/toe
  contact curves) when weights are absent so headless / CI / WebGL2 environments work seamlessly.
- Supports both non-blocking background execution on Flint's `JobPool` (`submit_async`,
  `poll_and_commit`, `wait_and_commit`) and deterministic synchronous stepping (`pump_sync`).
"""

from std.atomic import Atomic, Ordering
from std.collections import List
from std.math import abs, cos, max, min, sin, sqrt
from flint.anim.mocap_types import (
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
from flint.core.jobs import JOB_PRIO_LOW, NO_JOB, JobPool
from flint.ml.gpu import GpuMatmul
from flint.ml.motionbricks import (
    MB_MAX_TOKENS,
    MB_MIN_TOKENS,
    MB_POSES_PER_TOKEN,
    MB_SAMPLE_RATE,
    MbConfig,
    MbMotion,
    MotionBricks,
)
from flint.platform.os import file_size

comptime WORKER_IDLE: Int64 = 0
comptime WORKER_RUNNING: Int64 = 1
comptime WORKER_READY: Int64 = 2
comptime WORKER_ERROR: Int64 = 3


@always_inline
def _smoothstep(t: Float32) -> Float32:
    var u = max(Float32(0.0), min(Float32(1.0), t))
    return u * u * (Float32(3.0) - Float32(2.0) * u)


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
    """Convert `flint.ml.motionbricks.MbMotion` into a pure-anim `NeuralMotionClip`."""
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
    return clip^


def synthesize_procedural_inbetween(
    context: List[List[MbXform]],
    target: List[List[MbXform]],
    num_frames: Int = 26,
    generation_id: UInt64 = 0,
) -> NeuralMotionClip:
    """Deterministic procedural SOMA inbetweening fallback when ONNX weights are absent.

    Produces a smooth 30 Hz motion window bridging `context[-1]` -> `target[0]` with
    C1 velocity-matched Hermite root translation, `quat_slerp` joint rotations, and
    gait-phase 4-channel foot contact curves `[LeftFoot, LeftToeBase, RightFoot, RightToeBase]`.
    """
    var clip = NeuralMotionClip(NEURAL_SAMPLE_RATE)
    clip.generation_id = generation_id
    clip.from_neural_model = False
    if len(context) == 0 or len(target) == 0:
        return clip^

    var start_pose = context[len(context) - 1].copy()
    var end_pose = target[0].copy()
    var nj = len(start_pose)
    var frames = max(6, min(58, num_frames))

    # Estimate entry root velocity from last two context poses (for C1 Hermite continuity)
    var v0 = MbVec3(0.0, 0.0, 0.0)
    if len(context) >= 2 and len(context[len(context) - 2]) > 0 and nj > 0:
        var prev_p = context[len(context) - 2][0].p
        v0 = (start_pose[0].p - prev_p) * Float32(frames - 1)
    var v1 = MbVec3(0.0, 0.0, 0.0)
    if len(target) >= 2 and len(target[1]) > 0 and len(end_pose) > 0:
        v1 = (target[1][0].p - end_pose[0].p) * Float32(frames - 1)

    var p0 = start_pose[0].p if nj > 0 else MbVec3(0.0, 0.0, 0.0)
    var p1 = end_pose[0].p if len(end_pose) > 0 else p0
    var travel = (p1 - p0).length()

    for f in range(frames):
        var t = Float32(f) / Float32(frames - 1)
        var s = _smoothstep(t)
        # Cubic Hermite basis for root position
        var t2 = t * t
        var t3 = t2 * t
        var h00 = Float32(2.0) * t3 - Float32(3.0) * t2 + Float32(1.0)
        var h10 = t3 - Float32(2.0) * t2 + t
        var h01 = Float32(-2.0) * t3 + Float32(3.0) * t2
        var h11 = t3 - t2
        var root_p = p0 * h00 + v0 * (h10 * Float32(0.25)) + p1 * h01 + v1 * (h11 * Float32(0.25))
        # Subtle locomotion vertical bob proportional to horizontal stride
        if travel > Float32(0.05):
            root_p.y += Float32(0.025) * abs(sin(t * Float32(6.2831853)))

        var frame_pose = List[MbXform](capacity=nj)
        for j in range(nj):
            var a = start_pose[j]
            var b = end_pose[j] if j < len(end_pose) else a
            var pos = root_p if j == 0 else _lerp3(a.p, b.p, s)
            var rot = quat_slerp(a.q, b.q, s)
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


struct _AsyncJobBox(Movable):
    """Heap-allocated state shared between main thread and low-priority `JobPool` worker."""

    var status: Atomic[Int64]
    var context_poses: List[List[MbXform]]
    var target_poses: List[List[MbXform]]
    var cfg: MbConfig
    var generation_id: UInt64
    var fallback_frames: Int
    var use_neural: Bool
    var model_ptr: Int  # raw address of MotionBricks when `use_neural == True`
    var result_clip: NeuralMotionClip
    var last_error: String

    def __init__(out self):
        self.status = Atomic[Int64](WORKER_IDLE)
        self.context_poses = List[List[MbXform]]()
        self.target_poses = List[List[MbXform]]()
        self.cfg = MbConfig()
        self.generation_id = 0
        self.fallback_frames = 26
        self.use_neural = False
        self.model_ptr = 0
        self.result_clip = NeuralMotionClip()
        self.last_error = String()


def _run_motionbricks_job(ctx_addr: Int, _chunk: Int):
    """Low-priority `JobPool` body executing MotionBricks or procedural fallback."""
    ref box = Pointer[_AsyncJobBox, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    if box.use_neural and box.model_ptr != 0:
        try:
            ref mb = Pointer[MotionBricks, MutAnyOrigin](unsafe_from_address=box.model_ptr)[unsafe_offset=0]
            var motion = mb.generate(box.context_poses, box.target_poses, box.cfg)
            box.result_clip = mb_motion_to_neural_clip(motion, box.generation_id, True)
            box.last_error = String()
            box.status.store[ordering=Ordering.RELEASE](WORKER_READY)
            return
        except err:
            # Never crash live gameplay: fall back to deterministic procedural inbetween
            box.last_error = String(err)

    box.result_clip = synthesize_procedural_inbetween(
        box.context_poses,
        box.target_poses,
        box.fallback_frames,
        box.generation_id,
    )
    box.status.store[ordering=Ordering.RELEASE](WORKER_READY)


# ---------------------------------------------------------------------------
# MotionBricksWorker: Async Bridge into NeuralInbetweenComponent
# ---------------------------------------------------------------------------


struct MotionBricksWorker(Movable):
    """Bridges `MotionBricks` (+ optional MAX GPU `GpuMatmul`) into `NeuralInbetweenComponent`."""

    var skeleton: MbSkeleton
    var model: Optional[MotionBricks]
    var gpu_stream: Optional[GpuMatmul]
    var has_weights: Bool
    var using_gpu: Bool
    var default_fallback_frames: Int
    var box_store: List[_AsyncJobBox]
    var active_job: Int
    var next_generation_id: UInt64
    var jobs_submitted: Int
    var jobs_completed: Int
    var neural_generations: Int
    var fallback_generations: Int

    def __init__(out self, skeleton: MbSkeleton, fallback_frames: Int = 26):
        self.skeleton = skeleton.copy()
        self.model = None
        self.gpu_stream = None
        self.has_weights = False
        self.using_gpu = False
        self.default_fallback_frames = max(6, min(58, fallback_frames))
        self.box_store = List[_AsyncJobBox](capacity=1)
        self.box_store.append(_AsyncJobBox())
        self.active_job = NO_JOB
        self.next_generation_id = 1
        self.jobs_submitted = 0
        self.jobs_completed = 0
        self.neural_generations = 0
        self.fallback_generations = 0

    def _box_addr(self) -> Int:
        return Int(self.box_store.unsafe_ptr()) if len(self.box_store) > 0 else 0

    @staticmethod
    def procedural(skeleton: MbSkeleton, fallback_frames: Int = 26) -> MotionBricksWorker:
        """Create a deterministic procedural-fallback worker (zero external weights required)."""
        return MotionBricksWorker(skeleton, fallback_frames)

    @staticmethod
    def load(
        onnx_path: String,
        skeleton: MbSkeleton,
        use_gpu: Bool = True,
        fallback_frames: Int = 26,
    ) -> MotionBricksWorker:
        """Load `MotionBricks` ONNX weights if present; gracefully fall back to procedural mode if absent."""
        var worker = MotionBricksWorker(skeleton, fallback_frames)
        if onnx_path.byte_length() > 0 and file_size(onnx_path) > 0:
            try:
                var mb = MotionBricks.load(onnx_path, skeleton, gpu=use_gpu)
                var dev_name = mb.device()
                worker.using_gpu = dev_name.byte_length() > 0 and dev_name != "cpu"
                worker.model = mb^
                worker.has_weights = True
                return worker^
            except:
                worker.model = None
                worker.has_weights = False
                worker.using_gpu = False
        if use_gpu:
            try:
                worker.gpu_stream = GpuMatmul()
                worker.using_gpu = True
            except:
                worker.gpu_stream = None
                worker.using_gpu = False
        return worker^

    def is_busy(self) -> Bool:
        if len(self.box_store) == 0:
            return False
        return self.box_store[0].status.load[ordering=Ordering.ACQUIRE]() == WORKER_RUNNING

    def is_ready(self) -> Bool:
        if len(self.box_store) == 0:
            return False
        return self.box_store[0].status.load[ordering=Ordering.ACQUIRE]() == WORKER_READY

    def _prepare_job(mut self, mut comp: NeuralInbetweenComponent) -> Bool:
        if len(self.box_store) == 0 or self.is_busy() or self.is_ready():
            return False
        if not comp.needs_refill():
            return False
        var req_opt = comp.pop_highest_priority_request()
        if not req_opt:
            return False
        var req = req_opt.take()
        ref box = self.box_store[0]
        box.context_poses = comp.ordered_context()
        box.target_poses = req.target_poses.copy()
        box.cfg = MbConfig()
        box.cfg.correct_endpoints = req.preserve_endpoints
        box.cfg.heading_x = req.desired_heading_x
        box.cfg.heading_z = req.desired_heading_z
        box.generation_id = self.next_generation_id
        self.next_generation_id += 1
        box.fallback_frames = self.default_fallback_frames
        box.use_neural = self.has_weights and Bool(self.model)
        if box.use_neural:
            box.model_ptr = Int(Pointer(to=self.model.value()))
        else:
            box.model_ptr = 0
        box.status.store[ordering=Ordering.RELEASE](WORKER_RUNNING)
        self.jobs_submitted += 1
        return True

    def submit_async(mut self, mut pool: JobPool, mut comp: NeuralInbetweenComponent) -> Bool:
        """If `comp.needs_refill()`, dispatch an async low-priority `JobPool` task."""
        if not self._prepare_job(comp):
            return False
        var handle = pool.create(_run_motionbricks_job, self._box_addr(), chunks=1)
        self.active_job = handle
        pool.submit(handle, priority=JOB_PRIO_LOW)
        return True

    def poll_and_commit(mut self, mut pool: JobPool, mut comp: NeuralInbetweenComponent) -> Bool:
        """Non-blocking poll: when async generation completes, commit to `comp` back buffer."""
        if len(self.box_store) == 0 or not self.is_ready():
            return False
        if self.active_job != NO_JOB:
            pool.wait(self.active_job)
            self.active_job = NO_JOB
        return self._finish_commit(comp)

    def wait_and_commit(mut self, mut pool: JobPool, mut comp: NeuralInbetweenComponent) -> Bool:
        """Block until any in-flight async job finishes and commit its clip to `comp`."""
        if self.active_job != NO_JOB:
            pool.wait(self.active_job)
            self.active_job = NO_JOB
        if not self.is_ready():
            return False
        return self._finish_commit(comp)

    def pump_sync(mut self, mut comp: NeuralInbetweenComponent) -> Bool:
        """Synchronous refill helper (ideal for headless deterministic testing)."""
        if not self._prepare_job(comp):
            return False
        _run_motionbricks_job(self._box_addr(), 0)
        return self._finish_commit(comp)

    def _finish_commit(mut self, mut comp: NeuralInbetweenComponent) -> Bool:
        ref box = self.box_store[0]
        var clip = box.result_clip.copy()
        box.result_clip = NeuralMotionClip()
        box.status.store[ordering=Ordering.RELEASE](WORKER_IDLE)
        self.jobs_completed += 1
        if clip.from_neural_model:
            self.neural_generations += 1
        else:
            self.fallback_generations += 1
        comp.commit_back_buffer(clip^)
        return True
