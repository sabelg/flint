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
from std.math import abs, cos, max, min, sin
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
from flint.app.engine_app import Resource
from flint.core.jobs import JOB_PRIO_LOW, NO_JOB, JobPool
from flint.ecs.world import Entity, World, comp_hash64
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
comptime DEFAULT_WORKER_SLOTS: Int = 8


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
        self.result_clip = NeuralMotionClip()
        self.last_error = String()


def _run_motionbricks_job(ctx_addr: Int, _chunk: Int):
    """Low-priority `JobPool` body executing MotionBricks ONNX inference or procedural fallback."""
    ref box = Pointer[_AsyncJobBox, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    if box.use_neural and box.model_ptr != 0:
        try:
            ref mb = Pointer[MotionBricks, MutAnyOrigin](unsafe_from_address=box.model_ptr)[unsafe_offset=0]
            var motion = mb.generate(box.context_poses, box.target_poses, box.cfg)
            if motion.num_frames() > 0:
                box.result_clip = mb_motion_to_neural_clip(motion, box.generation_id, True)
                box.last_error = String()
                box.status.store[ordering=Ordering.RELEASE](WORKER_READY)
                return
            box.last_error = String("MotionBricks.generate returned 0 frames; falling back to procedural synthesis")
        except err:
            # Never crash live gameplay: fall back to deterministic procedural inbetween
            box.last_error = String(err)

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
        box.context_poses = comp.ordered_context()
        box.target_poses = req.target_poses.copy()
        box.cfg = MbConfig()
        box.cfg.correct_endpoints = req.preserve_endpoints
        box.cfg.heading_x = req.desired_heading_x
        box.cfg.heading_z = req.desired_heading_z
        box.generation_id = self.next_generation_id
        self.next_generation_id += 1
        box.fallback_frames = self.default_fallback_frames
        box.use_neural = self.has_weights and pinned_model != 0
        box.model_ptr = pinned_model if box.use_neural else 0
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
