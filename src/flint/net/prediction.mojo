"""Client-Side Input Prediction, Authoritative Reconciliation & Visual Smoothing (`flint.net.prediction`).

Implements:
- `PredictedState`: position, velocity, orientation, state flags, and deterministic 64-bit hash
- `PredictedInputEntry[InputT]`: circular-ring entry pairing a sequenced `RollbackInput`
  command with its predicted post-step state and relative motion delta
- `trait PredictionStepper`: optional deterministic single-input re-simulation hook
- `ClientPredictionBuffer[InputT]` (aliased as `PredictionBuffer`): bounded input history ring
  supporting monotonic ACK trimming, misprediction detection, rewind + replay, and
  `VisualSmoother` error absorption.
"""
from std.collections import List
from std.math import abs, max, min, sqrt
from flint.core.detmath import f32_bits
from flint.core.detsort import mix64
from flint.core.math import Quat, Vec3
from flint.net.bitpack import quat_angular_error_deg
from flint.net.rollback import RollbackInput, VisualSmoother
from flint.physics.world import (
    BODY_MOTION_STATIC,
    BODY_SHAPE_CAPSULE,
    BODY_SHAPE_SPHERE,
    PhysicsWorld,
)


struct PredictedState(Copyable, ImplicitlyCopyable, Movable):
    """Client-predicted entity/player kinematic + combat/stance state."""
    var pos: Vec3
    var vel: Vec3
    var rot: Quat
    var state_flags: UInt32
    var state_hash: UInt64
    var hp: Float32
    var max_hp: Float32
    var poise: Float32
    var team: Int
    var stance_flags: UInt32
    var hitstop_ticks: Int

    def __init__(
        out self,
        pos: Vec3 = Vec3(),
        vel: Vec3 = Vec3(),
        rot: Quat = Quat.identity(),
        state_flags: UInt32 = 0,
        state_hash: UInt64 = 0,
        hp: Float32 = Float32(100.0),
        max_hp: Float32 = Float32(100.0),
        poise: Float32 = Float32(50.0),
        team: Int = 0,
        stance_flags: UInt32 = 0,
        hitstop_ticks: Int = 0,
    ):
        self.pos = pos
        self.vel = vel
        self.rot = rot.normalized()
        self.state_flags = state_flags
        self.state_hash = state_hash
        self.hp = hp
        self.max_hp = max_hp
        self.poise = poise
        self.team = team
        self.stance_flags = stance_flags
        self.hitstop_ticks = hitstop_ticks

    def compute_hash(self) -> UInt64:
        var h = mix64(
            UInt64(f32_bits(self.pos.x)) | (UInt64(f32_bits(self.pos.y)) << 32)
        )
        h = mix64(
            h
            ^ (
                UInt64(f32_bits(self.pos.z))
                | (UInt64(f32_bits(self.vel.x)) << 32)
            )
        )
        h = mix64(
            h
            ^ (
                UInt64(f32_bits(self.vel.y))
                | (UInt64(f32_bits(self.vel.z)) << 32)
            )
        )
        h = mix64(
            h
            ^ (
                UInt64(f32_bits(self.rot.x))
                | (UInt64(f32_bits(self.rot.y)) << 32)
            )
        )
        h = mix64(
            h
            ^ (
                UInt64(f32_bits(self.rot.z))
                | (UInt64(f32_bits(self.rot.w)) << 32)
            )
        )
        h = mix64(
            h
            ^ (
                UInt64(f32_bits(self.hp))
                | (UInt64(f32_bits(self.poise)) << 32)
            )
        )
        h = mix64(
            h
            ^ (
                UInt64(self.state_flags)
                | (UInt64(self.stance_flags) << 32)
            )
        )
        return mix64(h ^ (UInt64(self.team) ^ (UInt64(self.hitstop_ticks) << 32)))


@fieldwise_init
struct PredictedInputEntry[InputT: RollbackInput](
    Copyable, ImplicitlyCopyable, Movable
):
    """Single sequenced input command and resulting predicted state in the client ring."""
    var valid: Bool
    var input_seq: Int
    var tick: Int
    var dt: Float32
    var input: Self.InputT
    var predicted_state: PredictedState
    var state_hash: UInt64
    var delta_pos: Vec3
    var delta_vel: Vec3
    var delta_rot: Quat

    def __init__(out self):
        self.valid = False
        self.input_seq = -1
        self.tick = -1
        self.dt = Float32(0.0)
        self.input = Self.InputT()
        self.predicted_state = PredictedState()
        self.state_hash = 0
        self.delta_pos = Vec3()
        self.delta_vel = Vec3()
        self.delta_rot = Quat.identity()


trait PredictionStepper(Movable):
    """Deterministic single-input simulation callback for client reconciliation replay."""
    def step_prediction(
        mut self,
        mut state: PredictedState,
        input_ptr: Int,
        input_seq: Int,
        tick: Int,
        dt: Float32,
    ): ...


@always_inline
def _pred_is_finite32(v: Float32) -> Bool:
    return (v - v) == Float32(0.0)


@always_inline
def _pred_vec3_finite(v: Vec3) -> Bool:
    return (
        _pred_is_finite32(v.x)
        and _pred_is_finite32(v.y)
        and _pred_is_finite32(v.z)
    )


@always_inline
def _pred_quat_finite(q: Quat) -> Bool:
    return (
        _pred_is_finite32(q.x)
        and _pred_is_finite32(q.y)
        and _pred_is_finite32(q.z)
        and _pred_is_finite32(q.w)
    )


@always_inline
def _pred_state_finite(s: PredictedState) -> Bool:
    return (
        _pred_vec3_finite(s.pos)
        and _pred_vec3_finite(s.vel)
        and _pred_quat_finite(s.rot)
        and _pred_is_finite32(s.hp)
        and _pred_is_finite32(s.max_hp)
        and _pred_is_finite32(s.poise)
    )


struct ClientPredictionBuffer[InputT: RollbackInput](Movable):
    """Circular client-side input prediction & authoritative reconciliation ring buffer."""
    var capacity: Int
    var entries: List[PredictedInputEntry[Self.InputT]]
    var head: Int
    var count: Int
    var has_acked: Bool
    var last_acked_input_seq: Int
    var latest_state: PredictedState
    var has_latest_state: Bool
    var pos_epsilon: Float32
    var vel_epsilon: Float32
    var rot_epsilon_deg: Float32
    var reconciliations: Int
    var mispredictions: Int
    var replayed_inputs: Int
    var overflow_evictions: Int

    def __init__(
        out self,
        capacity: Int = 64,
        pos_epsilon: Float32 = 0.005,
        vel_epsilon: Float32 = 0.01,
        rot_epsilon_deg: Float32 = 0.15,
    ):
        self.capacity = max(1, capacity)
        self.entries = List[PredictedInputEntry[Self.InputT]](
            capacity=self.capacity
        )
        for _ in range(self.capacity):
            self.entries.append(PredictedInputEntry[Self.InputT]())
        self.head = 0
        self.count = 0
        self.has_acked = False
        self.last_acked_input_seq = 0
        self.latest_state = PredictedState()
        self.has_latest_state = False
        self.pos_epsilon = max(Float32(0.0), pos_epsilon)
        self.vel_epsilon = max(Float32(0.0), vel_epsilon)
        self.rot_epsilon_deg = max(Float32(0.0), rot_epsilon_deg)
        self.reconciliations = 0
        self.mispredictions = 0
        self.replayed_inputs = 0
        self.overflow_evictions = 0

    def _clear_pending(mut self):
        for i in range(self.capacity):
            self.entries[i].valid = False
        self.head = 0
        self.count = 0

    def clear(mut self):
        self._clear_pending()
        self.has_acked = False
        self.last_acked_input_seq = 0
        self.latest_state = PredictedState()
        self.has_latest_state = False
        self.reconciliations = 0
        self.mispredictions = 0
        self.replayed_inputs = 0
        self.overflow_evictions = 0

    @always_inline
    def pending_count(self) -> Int:
        return self.count

    @always_inline
    def latest_predicted_state(self) -> PredictedState:
        return self.latest_state

    @always_inline
    def latest_input_seq(self) -> Int:
        """Returns the newest pending input sequence from `entries` tail, or `last_acked_input_seq` if empty."""
        if self.count > 0:
            var tail = (self.head + self.count - 1) % self.capacity
            return self.entries[tail].input_seq
        return self.last_acked_input_seq

    def push_predicted(
        mut self,
        input_seq: Int,
        input: Self.InputT,
        predicted_state: PredictedState,
        tick: Int = -1,
        dt: Float32 = Float32(0.0),
    ):
        """Appends a locally predicted `(input_seq, input, predicted_state)` entry."""
        if input_seq < 0:
            return
        if not _pred_state_finite(predicted_state):
            return
        if self.has_acked and input_seq <= self.last_acked_input_seq:
            return

        var prev_state = PredictedState()
        if self.count > 0:
            var tail = (self.head + self.count - 1) % self.capacity
            if input_seq <= self.entries[tail].input_seq:
                return
            prev_state = self.entries[tail].predicted_state
        elif self.has_latest_state:
            prev_state = self.latest_state

        if self.count == self.capacity:
            self.entries[self.head].valid = False
            self.head = (self.head + 1) % self.capacity
            self.count -= 1
            self.overflow_evictions += 1

        var slot = (self.head + self.count) % self.capacity
        var state_copy = predicted_state
        state_copy.rot = state_copy.rot.normalized()
        if state_copy.state_hash == 0:
            state_copy.state_hash = state_copy.compute_hash()

        var entry = PredictedInputEntry[Self.InputT]()
        entry.valid = True
        entry.input_seq = input_seq
        entry.tick = tick
        entry.dt = dt
        entry.input = input
        entry.predicted_state = state_copy
        entry.state_hash = state_copy.state_hash
        var d_pos = state_copy.pos - prev_state.pos
        var d_vel = state_copy.vel - prev_state.vel
        var d_rot = (state_copy.rot * prev_state.rot.conjugate()).normalized()
        entry.delta_pos = d_pos if _pred_vec3_finite(d_pos) else Vec3()
        entry.delta_vel = d_vel if _pred_vec3_finite(d_vel) else Vec3()
        entry.delta_rot = d_rot if _pred_quat_finite(d_rot) else Quat.identity()

        self.entries[slot] = entry
        self.count += 1
        self.latest_state = state_copy
        self.has_latest_state = True

    def _states_match(self, a: PredictedState, b: PredictedState) -> Bool:
        if not _pred_state_finite(a) or not _pred_state_finite(b):
            return False
        var dist_sq = (a.pos - b.pos).length_squared()
        if not (dist_sq <= self.pos_epsilon * self.pos_epsilon):
            return False
        var vel_sq = (a.vel - b.vel).length_squared()
        if not (vel_sq <= self.vel_epsilon * self.vel_epsilon):
            return False
        var ang = quat_angular_error_deg(a.rot, b.rot)
        if not (ang <= self.rot_epsilon_deg):
            return False
        if a.state_flags != b.state_flags:
            return False
        if a.stance_flags != b.stance_flags:
            return False
        if a.team != b.team or a.hitstop_ticks != b.hitstop_ticks:
            return False
        if abs(a.hp - b.hp) > Float32(0.05) or abs(a.poise - b.poise) > Float32(0.05):
            return False
        return True

    def _trim_up_to(mut self, seq: Int):
        while self.count > 0 and self.entries[self.head].input_seq <= seq:
            self.entries[self.head].valid = False
            self.head = (self.head + 1) % self.capacity
            self.count -= 1

    def reconcile(
        mut self, acked_seq: Int, auth_state: PredictedState
    ) -> PredictedState:
        """Reconciles against authoritative `auth_state` at `acked_seq`, replaying unacked deltas on mismatch."""
        if acked_seq < 0 or (
            self.has_acked and acked_seq <= self.last_acked_input_seq
        ):
            if self.has_latest_state:
                return self.latest_state
            return auth_state if _pred_state_finite(auth_state) else PredictedState()

        if not _pred_state_finite(auth_state):
            self.reconciliations += 1
            self.mispredictions += 1
            return self.latest_state if self.has_latest_state else PredictedState()

        var auth = auth_state
        auth.rot = auth.rot.normalized()
        if auth.state_hash == 0:
            auth.state_hash = auth.compute_hash()

        var found_offset = -1
        for k in range(self.count):
            var slot = (self.head + k) % self.capacity
            if self.entries[slot].input_seq == acked_seq:
                found_offset = k
                break

        self.has_acked = True
        self.last_acked_input_seq = acked_seq
        self.reconciliations += 1

        if found_offset < 0:
            if (
                self.count > 0
                and acked_seq < self.entries[self.head].input_seq
            ):
                return self.latest_state if self.has_latest_state else auth
            if self.count > 0:
                var newest_seq = self.entries[
                    (self.head + self.count - 1) % self.capacity
                ].input_seq
                if acked_seq < newest_seq:
                    var prev_tail = self.latest_state
                    self._trim_up_to(acked_seq)
                    var cur = auth
                    for i in range(self.count):
                        var idx = (self.head + i) % self.capacity
                        var next_cur = cur
                        next_cur.pos = cur.pos + self.entries[idx].delta_pos
                        next_cur.vel = cur.vel + self.entries[idx].delta_vel
                        next_cur.rot = (
                            self.entries[idx].delta_rot * cur.rot
                        ).normalized()
                        next_cur.state_flags = (
                            self.entries[idx].predicted_state.state_flags
                        )
                        if not _pred_state_finite(next_cur):
                            if _pred_state_finite(self.entries[idx].predicted_state):
                                next_cur = self.entries[idx].predicted_state
                            else:
                                next_cur = cur
                        next_cur.state_hash = next_cur.compute_hash()
                        cur = next_cur
                        self.entries[idx].predicted_state = cur
                        self.entries[idx].state_hash = cur.state_hash
                        self.replayed_inputs += 1
                    if self.has_latest_state and not self._states_match(
                        prev_tail, cur
                    ):
                        self.mispredictions += 1
                    self.latest_state = cur
                    self.has_latest_state = True
                    return cur
            self._clear_pending()
            self.latest_state = auth
            self.has_latest_state = True
            return auth

        var matched_slot = (self.head + found_offset) % self.capacity
        var matched = self._states_match(
            self.entries[matched_slot].predicted_state, auth
        )
        self._trim_up_to(acked_seq)

        if matched:
            if self.count == 0:
                self.latest_state = auth
                self.has_latest_state = True
            return self.latest_state

        self.mispredictions += 1
        var cur = auth
        for i in range(self.count):
            var idx = (self.head + i) % self.capacity
            var next_cur = cur
            next_cur.pos = cur.pos + self.entries[idx].delta_pos
            next_cur.vel = cur.vel + self.entries[idx].delta_vel
            next_cur.rot = (self.entries[idx].delta_rot * cur.rot).normalized()
            next_cur.state_flags = self.entries[idx].predicted_state.state_flags
            if not _pred_state_finite(next_cur):
                if _pred_state_finite(self.entries[idx].predicted_state):
                    next_cur = self.entries[idx].predicted_state
                else:
                    next_cur = cur
            next_cur.state_hash = next_cur.compute_hash()
            cur = next_cur
            self.entries[idx].predicted_state = cur
            self.entries[idx].state_hash = cur.state_hash
            self.replayed_inputs += 1

        self.latest_state = cur
        self.has_latest_state = True
        return cur

    def reconcile_with[
        StepperT: PredictionStepper
    ](
        mut self,
        acked_seq: Int,
        auth_state: PredictedState,
        mut stepper: StepperT,
        default_dt: Float32 = Float32(1.0 / 60.0),
    ) -> PredictedState:
        """Reconciles against `auth_state` and replays unacked inputs via deterministic `stepper`."""
        if acked_seq < 0 or (
            self.has_acked and acked_seq <= self.last_acked_input_seq
        ):
            if self.has_latest_state:
                return self.latest_state
            return auth_state if _pred_state_finite(auth_state) else PredictedState()

        if not _pred_state_finite(auth_state):
            self.reconciliations += 1
            self.mispredictions += 1
            return self.latest_state if self.has_latest_state else PredictedState()

        var auth = auth_state
        auth.rot = auth.rot.normalized()
        if auth.state_hash == 0:
            auth.state_hash = auth.compute_hash()

        var found_offset = -1
        for k in range(self.count):
            var slot = (self.head + k) % self.capacity
            if self.entries[slot].input_seq == acked_seq:
                found_offset = k
                break

        self.has_acked = True
        self.last_acked_input_seq = acked_seq
        self.reconciliations += 1

        if found_offset < 0:
            if (
                self.count > 0
                and acked_seq < self.entries[self.head].input_seq
            ):
                return self.latest_state if self.has_latest_state else auth
            if self.count > 0:
                var newest_seq = self.entries[
                    (self.head + self.count - 1) % self.capacity
                ].input_seq
                if acked_seq < newest_seq:
                    var prev_tail = self.latest_state
                    self._trim_up_to(acked_seq)
                    var cur = auth
                    var stepper_failed = False
                    for i in range(self.count):
                        var idx = (self.head + i) % self.capacity
                        var prev_cur = cur
                        var inp = self.entries[idx].input
                        var dt = (
                            self.entries[idx].dt
                            if self.entries[idx].dt > Float32(0.0)
                            else default_dt
                        )
                        stepper.step_prediction(
                            cur,
                            Int(Pointer(to=inp)),
                            self.entries[idx].input_seq,
                            self.entries[idx].tick,
                            dt,
                        )
                        _ = inp.same_input(inp)
                        if not _pred_state_finite(cur):
                            cur = prev_cur
                            stepper_failed = True
                            break
                        cur.rot = cur.rot.normalized()
                        if not _pred_state_finite(cur):
                            cur = prev_cur
                            stepper_failed = True
                            break
                        cur.state_hash = cur.compute_hash()
                        self.entries[idx].predicted_state = cur
                        self.entries[idx].state_hash = cur.state_hash
                        var d_pos = cur.pos - prev_cur.pos
                        var d_vel = cur.vel - prev_cur.vel
                        var d_rot = (cur.rot * prev_cur.rot.conjugate()).normalized()
                        self.entries[idx].delta_pos = (
                            d_pos if _pred_vec3_finite(d_pos) else Vec3()
                        )
                        self.entries[idx].delta_vel = (
                            d_vel if _pred_vec3_finite(d_vel) else Vec3()
                        )
                        self.entries[idx].delta_rot = (
                            d_rot if _pred_quat_finite(d_rot) else Quat.identity()
                        )
                        self.replayed_inputs += 1
                    if stepper_failed or (
                        self.has_latest_state and not self._states_match(prev_tail, cur)
                    ):
                        self.mispredictions += 1
                    self.latest_state = cur
                    self.has_latest_state = True
                    return cur
            self._clear_pending()
            self.latest_state = auth
            self.has_latest_state = True
            return auth

        var matched_slot = (self.head + found_offset) % self.capacity
        var matched = self._states_match(
            self.entries[matched_slot].predicted_state, auth
        )
        self._trim_up_to(acked_seq)

        if matched:
            if self.count == 0:
                self.latest_state = auth
                self.has_latest_state = True
            return self.latest_state

        self.mispredictions += 1
        var cur = auth
        for i in range(self.count):
            var idx = (self.head + i) % self.capacity
            var prev_cur = cur
            var inp = self.entries[idx].input
            var dt = (
                self.entries[idx].dt
                if self.entries[idx].dt > Float32(0.0)
                else default_dt
            )
            stepper.step_prediction(
                cur,
                Int(Pointer(to=inp)),
                self.entries[idx].input_seq,
                self.entries[idx].tick,
                dt,
            )
            _ = inp.same_input(inp)
            if not _pred_state_finite(cur):
                cur = prev_cur
                break
            cur.rot = cur.rot.normalized()
            if not _pred_state_finite(cur):
                cur = prev_cur
                break
            cur.state_hash = cur.compute_hash()
            self.entries[idx].predicted_state = cur
            self.entries[idx].state_hash = cur.state_hash
            var d_pos = cur.pos - prev_cur.pos
            var d_vel = cur.vel - prev_cur.vel
            var d_rot = (cur.rot * prev_cur.rot.conjugate()).normalized()
            self.entries[idx].delta_pos = (
                d_pos if _pred_vec3_finite(d_pos) else Vec3()
            )
            self.entries[idx].delta_vel = (
                d_vel if _pred_vec3_finite(d_vel) else Vec3()
            )
            self.entries[idx].delta_rot = (
                d_rot if _pred_quat_finite(d_rot) else Quat.identity()
            )
            self.replayed_inputs += 1

        self.latest_state = cur
        self.has_latest_state = True
        return cur

    def reconcile_smoothed(
        mut self,
        acked_seq: Int,
        auth_state: PredictedState,
        mut smoother: VisualSmoother,
        snap_threshold: Float32 = Float32(-1.0),
    ) -> PredictedState:
        """Reconciles state and feeds any correction delta into `VisualSmoother`."""
        if not _pred_state_finite(auth_state):
            smoother.pos_offset = Vec3(0.0, 0.0, 0.0)
            smoother.rot_offset = Quat.identity()
            return self.reconcile(acked_seq, auth_state)
        var had_prev = self.has_latest_state
        var prev_state = self.latest_state
        var prev_vis_pos = (
            smoother.smooth_pos(prev_state.pos)
            if had_prev
            else auth_state.pos
        )
        var prev_vis_rot = (
            smoother.smooth_rot(prev_state.rot)
            if had_prev
            else auth_state.rot
        )
        var prev_mis = self.mispredictions
        var new_state = self.reconcile(acked_seq, auth_state)
        if not _pred_state_finite(new_state):
            smoother.pos_offset = Vec3(0.0, 0.0, 0.0)
            smoother.rot_offset = Quat.identity()
            return new_state
        if had_prev and (
            self.mispredictions > prev_mis
            or not self._states_match(prev_state, new_state)
        ):
            smoother.record_correction(
                prev_vis_pos,
                new_state.pos,
                prev_vis_rot,
                new_state.rot,
                snap_threshold=snap_threshold,
            )
        return new_state


comptime PredictionBuffer = ClientPredictionBuffer


# ============================================================================
# Collision-Aware Swept AABB/Capsule Prediction World (`PredictionCollisionWorld`)
# ============================================================================


@fieldwise_init
struct StaticCollisionBox(Copyable, ImplicitlyCopyable, Movable):
    """Axis-aligned static wall/floor collider used during client prediction & replay."""
    var min_p: Vec3
    var max_p: Vec3

    def __init__(out self):
        self.min_p = Vec3()
        self.max_p = Vec3()


@fieldwise_init
struct StaticCollisionCapsule(Copyable, ImplicitlyCopyable, Movable):
    """Static pillar/post capsule collider used during client prediction & replay."""
    var a: Vec3
    var b: Vec3
    var radius: Float32

    def __init__(out self):
        self.a = Vec3()
        self.b = Vec3(0.0, 1.0, 0.0)
        self.radius = Float32(0.5)


struct PredictionCollisionWorld(Copyable, Movable):
    """Deterministic static collision world for live client prediction & reconciliation replay."""
    var boxes: List[StaticCollisionBox]
    var capsules: List[StaticCollisionCapsule]

    def __init__(out self):
        self.boxes = List[StaticCollisionBox]()
        self.capsules = List[StaticCollisionCapsule]()

    def clear(mut self):
        self.boxes.clear()
        self.capsules.clear()

    def add_box(mut self, min_p: Vec3, max_p: Vec3):
        var lo = Vec3(
            min(min_p.x, max_p.x),
            min(min_p.y, max_p.y),
            min(min_p.z, max_p.z),
        )
        var hi = Vec3(
            max(min_p.x, max_p.x),
            max(min_p.y, max_p.y),
            max(min_p.z, max_p.z),
        )
        self.boxes.append(StaticCollisionBox(lo, hi))

    def add_capsule(mut self, a: Vec3, b: Vec3, radius: Float32):
        self.capsules.append(
            StaticCollisionCapsule(a, b, max(Float32(0.01), abs(radius)))
        )

    @always_inline
    def is_empty(self) -> Bool:
        return len(self.boxes) == 0 and len(self.capsules) == 0

    def sync_static_colliders_from_physics(mut self, pw: PhysicsWorld) -> Int:
        """Synchronizes static rigid-body boxes/capsules/spheres directly from `PhysicsWorld`."""
        self.clear()
        var synced = 0
        for i in range(len(pw.bodies)):
            ref b = pw.bodies[i]
            if not b.active or (not b.is_static and b.motion_mode != BODY_MOTION_STATIC):
                continue
            if b.shape == BODY_SHAPE_CAPSULE:
                var q = b.rot.normalized()
                var axis = q.rotate(Vec3(0.0, max(Float32(0.0), b.half_height), 0.0))
                self.add_capsule(b.pos - axis, b.pos + axis, max(Float32(0.01), b.radius))
                synced += 1
            elif b.shape == BODY_SHAPE_SPHERE:
                self.add_capsule(b.pos, b.pos, max(Float32(0.01), b.radius))
                synced += 1
            else:
                var q = b.rot.normalized()
                var ux = q.rotate(Vec3(1.0, 0.0, 0.0))
                var uy = q.rotate(Vec3(0.0, 1.0, 0.0))
                var uz = q.rotate(Vec3(0.0, 0.0, 1.0))
                var he = b.half_extents
                var hx = abs(ux.x) * abs(he.x) + abs(uy.x) * abs(he.y) + abs(uz.x) * abs(he.z)
                var hy = abs(ux.y) * abs(he.x) + abs(uy.y) * abs(he.y) + abs(uz.y) * abs(he.z)
                var hz = abs(ux.z) * abs(he.x) + abs(uy.z) * abs(he.y) + abs(uz.z) * abs(he.z)
                var wh = Vec3(hx, hy, hz)
                self.add_box(b.pos - wh, b.pos + wh)
                synced += 1
        return synced


def _ray_aabb_slab(
    orig: Vec3,
    delta: Vec3,
    lo: Vec3,
    hi: Vec3,
) -> Tuple[Bool, Float32, Vec3]:
    """Sweeps segment `orig + t * delta` (`t in [0, 1]`) against AABB `[lo, hi]`."""
    var tmin = Float32(0.0)
    var tmax = Float32(1.0)
    var hit_axis = -1
    var hit_sign = Float32(1.0)

    # X
    if abs(delta.x) < Float32(1.0e-8):
        if orig.x < lo.x or orig.x > hi.x:
            return (False, Float32(1.0), Vec3(0.0, 1.0, 0.0))
    else:
        var inv = Float32(1.0) / delta.x
        var t1 = (lo.x - orig.x) * inv
        var t2 = (hi.x - orig.x) * inv
        var s = Float32(-1.0)
        if t1 > t2:
            var tmp = t1
            t1 = t2
            t2 = tmp
            s = Float32(1.0)
        if t1 > tmin:
            tmin = t1
            hit_axis = 0
            hit_sign = s
        if t2 < tmax:
            tmax = t2
        if tmin > tmax:
            return (False, Float32(1.0), Vec3(0.0, 1.0, 0.0))

    # Y
    if abs(delta.y) < Float32(1.0e-8):
        if orig.y < lo.y or orig.y > hi.y:
            return (False, Float32(1.0), Vec3(0.0, 1.0, 0.0))
    else:
        var inv = Float32(1.0) / delta.y
        var t1 = (lo.y - orig.y) * inv
        var t2 = (hi.y - orig.y) * inv
        var s = Float32(-1.0)
        if t1 > t2:
            var tmp = t1
            t1 = t2
            t2 = tmp
            s = Float32(1.0)
        if t1 > tmin:
            tmin = t1
            hit_axis = 1
            hit_sign = s
        if t2 < tmax:
            tmax = t2
        if tmin > tmax:
            return (False, Float32(1.0), Vec3(0.0, 1.0, 0.0))

    # Z
    if abs(delta.z) < Float32(1.0e-8):
        if orig.z < lo.z or orig.z > hi.z:
            return (False, Float32(1.0), Vec3(0.0, 1.0, 0.0))
    else:
        var inv = Float32(1.0) / delta.z
        var t1 = (lo.z - orig.z) * inv
        var t2 = (hi.z - orig.z) * inv
        var s = Float32(-1.0)
        if t1 > t2:
            var tmp = t1
            t1 = t2
            t2 = tmp
            s = Float32(1.0)
        if t1 > tmin:
            tmin = t1
            hit_axis = 2
            hit_sign = s
        if t2 < tmax:
            tmax = t2
        if tmin > tmax:
            return (False, Float32(1.0), Vec3(0.0, 1.0, 0.0))

    if tmin < Float32(0.0) or tmin > Float32(1.0):
        return (False, Float32(1.0), Vec3(0.0, 1.0, 0.0))

    var n: Vec3
    if hit_axis == 0:
        n = Vec3(hit_sign, 0.0, 0.0)
    elif hit_axis == 1:
        n = Vec3(0.0, hit_sign, 0.0)
    elif hit_axis == 2:
        n = Vec3(0.0, 0.0, hit_sign)
    else:
        # Already overlapping: push out along smallest penetration axis
        var dx_l = abs(orig.x - lo.x)
        var dx_h = abs(hi.x - orig.x)
        var dy_l = abs(orig.y - lo.y)
        var dy_h = abs(hi.y - orig.y)
        var dz_l = abs(orig.z - lo.z)
        var dz_h = abs(hi.z - orig.z)
        var best_d = dx_l
        n = Vec3(-1.0, 0.0, 0.0)
        if dx_h < best_d:
            best_d = dx_h
            n = Vec3(1.0, 0.0, 0.0)
        if dy_l < best_d:
            best_d = dy_l
            n = Vec3(0.0, -1.0, 0.0)
        if dy_h < best_d:
            best_d = dy_h
            n = Vec3(0.0, 1.0, 0.0)
        if dz_l < best_d:
            best_d = dz_l
            n = Vec3(0.0, 0.0, -1.0)
        if dz_h < best_d:
            n = Vec3(0.0, 0.0, 1.0)
    return (True, tmin, n)


def sweep_capsule_world(
    world: PredictionCollisionWorld,
    start_pos: Vec3,
    delta: Vec3,
    radius: Float32 = Float32(0.4),
    half_height: Float32 = Float32(0.9),
) -> Tuple[Vec3, Vec3, Bool]:
    """Sweeps a vertical player capsule (`radius`, `half_height`) across `world` using Minkowski-inflated
    AABB sweeps + static capsule depenetration and slide projection. Returns `(final_pos, last_normal, collided)`."""
    if world.is_empty():
        return (start_pos + delta, Vec3(0.0, 1.0, 0.0), False)

    var r = max(Float32(0.05), radius)
    var hh = max(Float32(0.0), half_height)
    var inflate = Vec3(r, hh + r, r)
    var cur_pos = start_pos
    var rem = delta
    var collided = False
    var last_n = Vec3(0.0, 1.0, 0.0)
    comptime SKIN: Float32 = Float32(1.0e-3)

    # Up to 3 slide iterations for corners/walls
    for _ in range(3):
        if rem.length_squared() <= Float32(1.0e-10):
            break
        var best_t = Float32(1.0)
        var best_n = Vec3(0.0, 1.0, 0.0)
        var hit_any = False

        for i in range(len(world.boxes)):
            ref b = world.boxes[i]
            var lo = b.min_p - inflate
            var hi = b.max_p + inflate
            var res = _ray_aabb_slab(cur_pos, rem, lo, hi)
            if res[0] and res[1] < best_t:
                best_t = res[1]
                best_n = res[2]
                hit_any = True

        if not hit_any:
            cur_pos = cur_pos + rem
            break

        collided = True
        last_n = best_n
        var safe_t = max(Float32(0.0), best_t - SKIN)
        cur_pos = cur_pos + rem * safe_t + best_n * SKIN
        var left = rem * (Float32(1.0) - safe_t)
        var vn = left.dot(best_n)
        if vn < Float32(0.0):
            rem = left - best_n * vn
        else:
            rem = left

    # Depenetrate against static capsules (horizontal pillar / pole collisions)
    for i in range(len(world.capsules)):
        ref cap = world.capsules[i]
        var ab = cap.b - cap.a
        var ab_len2 = ab.length_squared()
        var u = Float32(0.0)
        if ab_len2 > Float32(1.0e-8):
            u = max(Float32(0.0), min(Float32(1.0), (cur_pos - cap.a).dot(ab) / ab_len2))
        var closest = cap.a + ab * u
        var diff = Vec3(cur_pos.x - closest.x, Float32(0.0), cur_pos.z - closest.z)
        var d2 = diff.length_squared()
        var sum_r = r + cap.radius
        if d2 < sum_r * sum_r:
            collided = True
            var d = sqrt(d2)
            var n = (
                diff * (Float32(1.0) / d)
                if d > Float32(1.0e-6)
                else Vec3(1.0, 0.0, 0.0)
            )
            cur_pos = cur_pos + n * (sum_r - d + SKIN)
            last_n = n

    return (cur_pos, last_n, collided)


def step_kinematic_colliding(
    mut state: PredictedState,
    desired_vel: Vec3,
    dt: Float32,
    world: PredictionCollisionWorld,
    radius: Float32 = Float32(0.4),
    half_height: Float32 = Float32(0.9),
) -> Bool:
    """Integrates `state` with swept AABB/capsule collision resolution and slides velocity along hit normals."""
    var safe_dt = max(Float32(0.0001), min(Float32(0.1), dt))
    state.vel = desired_vel
    var sw = sweep_capsule_world(
        world, state.pos, desired_vel * safe_dt, radius=radius, half_height=half_height
    )
    state.pos = sw[0]
    if sw[2]:
        var vn = state.vel.dot(sw[1])
        if vn < Float32(0.0):
            state.vel = state.vel - sw[1] * vn
    state.state_hash = state.compute_hash()
    return sw[2]
