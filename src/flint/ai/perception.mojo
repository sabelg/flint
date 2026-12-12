"""Perception System: Sight Cones with Physics LOS, Hearing from Noise Events & Memory
(`flint.ai.perception`, v5).

- `PerceptionSystem.register_stimulus(entity, pos, team, body_id)`: things that can be seen.
- `PerceptionSystem.report_noise(pos, radius, source, team)`: one-shot (or `ttl`) noise events.
- `Perceiver`: eye pose, field of view, sight range, hearing scale, awareness gain/decay and
  `memory_duration`; owns `PerceptionMemory` records (last-known position, last-sensed time,
  awareness, which senses currently report it).
- `PerceptionSystem.update(world, dt)`: sight = range + cone + `PhysicsWorld.raycast` line of sight
  (the stimulus' own body and the perceiver's body never occlude); hearing = noise within
  `radius * hearing_scale`; memories not refreshed decay and are forgotten after `memory_duration`.
  Emits `PerceptionEvent`s (`PERCEPT_EVT_SIGHTED`, `PERCEPT_EVT_LOST_SIGHT`, `PERCEPT_EVT_HEARD`,
  `PERCEPT_EVT_FORGOT`).
"""
from std.collections import Dict, List
from std.math import sqrt, min, max, isfinite
from flint.ai.behavior_tree import Blackboard
from flint.core.math import Vec3
from flint.core.detmath import det_cos
from flint.core.jobs import JobPool
from flint.core.ecs import run_parallel_ctx
from flint.physics.filter import CollisionFilter, CAT_ALL
from flint.physics.world import PhysicsWorld

comptime _PERC_LANES: Int = 8
comptime _PERC_F8 = SIMD[DType.float32, _PERC_LANES]

comptime SENSE_SIGHT: UInt8 = 1
comptime SENSE_HEARING: UInt8 = 2

comptime PERCEPT_EVT_SIGHTED: Int = 0
comptime PERCEPT_EVT_LOST_SIGHT: Int = 1
comptime PERCEPT_EVT_HEARD: Int = 2
comptime PERCEPT_EVT_FORGOT: Int = 3

comptime _P_DEG_TO_RAD: Float32 = 0.01745329252


@fieldwise_init
struct PerceptionStimulus(Copyable, ImplicitlyCopyable, Movable):
    var entity: UInt64
    var pos: Vec3
    var team: Int
    var body_id: Int  # physics body of the stimulus (never occludes itself), -1 if none
    var active: Bool


@fieldwise_init
struct NoiseEvent(Copyable, ImplicitlyCopyable, Movable):
    var pos: Vec3
    var radius: Float32  # audible distance at hearing_scale 1
    var source: UInt64
    var team: Int
    var ttl: Float32  # seconds remaining (0 = this update only)


@fieldwise_init
struct PerceptionMemory(Copyable, ImplicitlyCopyable, Movable):
    var entity: UInt64
    var team: Int
    var last_known_pos: Vec3
    var first_sensed_time: Float32
    var last_sensed_time: Float32
    var awareness: Float32  # [0, 1]
    var visible: Bool
    var heard: Bool
    var senses: UInt8  # SENSE_* mask of the last refresh


@fieldwise_init
struct PerceptionEvent(Copyable, ImplicitlyCopyable, Movable):
    var kind: Int
    var perceiver: Int
    var entity: UInt64
    var pos: Vec3


struct Perceiver(Copyable, Movable):
    var entity: UInt64
    var team: Int
    var body_id: Int
    var eye_pos: Vec3
    var forward: Vec3
    var fov_deg: Float32
    var sight_range: Float32
    var near_sense_radius: Float32  # 360-degree proximity sense (still needs LOS)
    var hearing_scale: Float32
    var memory_duration: Float32
    var sight_gain: Float32  # awareness per second at point-blank range
    var awareness_decay: Float32  # awareness lost per second when unsensed
    var ignore_same_team: Bool
    var enabled: Bool
    var memories: List[PerceptionMemory]

    def __init__(
        out self,
        entity: UInt64 = 0,
        team: Int = 0,
        fov_deg: Float32 = 110.0,
        sight_range: Float32 = 25.0,
        memory_duration: Float32 = 5.0,
    ):
        self.entity = entity
        self.team = team
        self.body_id = -1
        self.eye_pos = Vec3()
        self.forward = Vec3(0.0, 0.0, 1.0)
        self.fov_deg = fov_deg
        self.sight_range = sight_range
        self.near_sense_radius = 1.0
        self.hearing_scale = 1.0
        self.memory_duration = memory_duration
        self.sight_gain = 4.0
        self.awareness_decay = 0.25
        self.ignore_same_team = True
        self.enabled = True
        self.memories = List[PerceptionMemory]()

    def find_memory(self, entity: UInt64) -> Int:
        for i in range(len(self.memories)):
            if self.memories[i].entity == entity:
                return i
        return -1

    def knows(self, entity: UInt64) -> Bool:
        return self.find_memory(entity) >= 0

    def can_see(self, entity: UInt64) -> Bool:
        var i = self.find_memory(entity)
        return i >= 0 and self.memories[i].visible

    def best_target(self) -> Int:
        """Memory index with the highest awareness (visible wins ties), or -1."""
        var best = -1
        var best_s = Float32(-1.0)
        for i in range(len(self.memories)):
            var s = self.memories[i].awareness + (Float32(0.5) if self.memories[i].visible else Float32(0.0))
            if s > best_s:
                best_s = s
                best = i
        return best


struct PerceptionSystem(Copyable, Movable):
    var stimuli: List[PerceptionStimulus]
    var entity_to_stimulus: Dict[UInt64, Int]
    var noises: List[NoiseEvent]
    var perceivers: List[Perceiver]
    var events: List[PerceptionEvent]
    var time: Float32
    var occlude_filter: CollisionFilter
    var los_tolerance: Float32
    # Flint v6 per-frame time-sliced perception budget (0 => all perceivers; >0 => round-robin budget)
    var max_perceivers_per_frame: Int
    var perceiver_cursor: Int
    var perceivers_updated_last_tick: Int
    # Flint v7 SIMD8 SoA stimulus cache for vectorized 8-wide sight-cone culling
    var _soa_x: List[Float32]
    var _soa_y: List[Float32]
    var _soa_z: List[Float32]
    var _soa_active: List[Float32]

    def __init__(out self):
        self.stimuli = List[PerceptionStimulus]()
        self.entity_to_stimulus = Dict[UInt64, Int]()
        self.noises = List[NoiseEvent]()
        self.perceivers = List[Perceiver]()
        self.events = List[PerceptionEvent]()
        self.time = 0.0
        self.occlude_filter = CollisionFilter(CAT_ALL, CAT_ALL, 0)
        self.los_tolerance = 0.05
        self.max_perceivers_per_frame = 0
        self.perceiver_cursor = 0
        self.perceivers_updated_last_tick = 0
        self._soa_x = List[Float32]()
        self._soa_y = List[Float32]()
        self._soa_z = List[Float32]()
        self._soa_active = List[Float32]()

    # ---- stimuli (O(1) entity_to_stimulus map) ----
    def register_stimulus(mut self, entity: UInt64, pos: Vec3, team: Int = 0, body_id: Int = -1) -> Int:
        var found = self.entity_to_stimulus.get(entity)
        if found:
            var idx = found.value()
            if idx >= 0 and idx < len(self.stimuli) and self.stimuli[idx].entity == entity:
                self.stimuli[idx] = PerceptionStimulus(entity, pos, team, body_id, True)
                return idx
        var new_idx = len(self.stimuli)
        self.stimuli.append(PerceptionStimulus(entity, pos, team, body_id, True))
        self.entity_to_stimulus[entity] = new_idx
        return new_idx

    def update_stimulus(mut self, idx: Int, pos: Vec3):
        if idx >= 0 and idx < len(self.stimuli):
            self.stimuli[idx].pos = pos

    def set_stimulus_active(mut self, idx: Int, active: Bool):
        if idx >= 0 and idx < len(self.stimuli):
            self.stimuli[idx].active = active

    def unregister_stimulus(mut self, entity: UInt64):
        var found = self.entity_to_stimulus.get(entity)
        if not found:
            return
        var idx = found.value()
        if idx >= 0 and idx < len(self.stimuli) and self.stimuli[idx].entity == entity:
            var last = len(self.stimuli) - 1
            if idx != last:
                self.stimuli[idx] = self.stimuli[last]
                self.entity_to_stimulus[self.stimuli[idx].entity] = idx
            _ = self.stimuli.pop()
        try:
            _ = self.entity_to_stimulus.pop(entity)
        except:
            pass

    def _rebuild_stimulus_soa(mut self):
        var n = len(self.stimuli)
        var padded = ((n + _PERC_LANES - 1) // _PERC_LANES) * _PERC_LANES
        self._soa_x.resize(padded, Float32(1.0e6))
        self._soa_y.resize(padded, Float32(1.0e6))
        self._soa_z.resize(padded, Float32(1.0e6))
        self._soa_active.resize(padded, Float32(0.0))
        for i in range(n):
            ref st = self.stimuli[i]
            self._soa_x[i] = st.pos.x
            self._soa_y[i] = st.pos.y
            self._soa_z[i] = st.pos.z
            self._soa_active[i] = Float32(1.0) if st.active else Float32(0.0)
        for i in range(n, padded):
            self._soa_x[i] = Float32(1.0e6)
            self._soa_y[i] = Float32(1.0e6)
            self._soa_z[i] = Float32(1.0e6)
            self._soa_active[i] = Float32(0.0)

    def report_noise(mut self, pos: Vec3, radius: Float32, source: UInt64 = 0, team: Int = -1, ttl: Float32 = 0.0):
        if not isfinite(radius) or radius <= Float32(0.0):
            return
        self.noises.append(NoiseEvent(pos, radius, source, team, max(Float32(0.0), ttl)))

    # ---- perceivers ----
    def add_perceiver(mut self, var p: Perceiver) -> Int:
        self.perceivers.append(p^)
        return len(self.perceivers) - 1

    def set_perceiver_pose(mut self, idx: Int, eye_pos: Vec3, forward: Vec3):
        if idx < 0 or idx >= len(self.perceivers):
            return
        self.perceivers[idx].eye_pos = eye_pos
        var f = forward.normalized()
        self.perceivers[idx].forward = f if f.length_squared() > Float32(0.5) else Vec3(0.0, 0.0, 1.0)

    def take_events(mut self) -> List[PerceptionEvent]:
        var out = self.events^
        self.events = List[PerceptionEvent]()
        return out^

    def _has_los(self, world: PhysicsWorld, eye: Vec3, target: Vec3, ignore_body: Int, target_body: Int) -> Bool:
        var d = target - eye
        var dist = d.length()
        if dist <= Float32(1.0e-4):
            return True
        var dir = d * (Float32(1.0) / dist)
        var hit = world.raycast(eye, dir, dist, self.occlude_filter, ignore_body)
        if not hit.hit:
            return True
        if target_body >= 0 and hit.body_id == target_body:
            return True
        return hit.distance >= dist - self.los_tolerance

    def _touch(mut self, pi: Int, entity: UInt64, team: Int, pos: Vec3, sense: UInt8, gain: Float32):
        var mi = self.perceivers[pi].find_memory(entity)
        if mi < 0:
            self.perceivers[pi].memories.append(PerceptionMemory(entity, team, pos, self.time, self.time, Float32(0.0), False, False, 0))
            mi = len(self.perceivers[pi].memories) - 1
        ref m = self.perceivers[pi].memories[mi]
        m.last_known_pos = pos
        m.last_sensed_time = self.time
        m.awareness = min(Float32(1.0), m.awareness + gain)
        m.senses = m.senses | sense
        if sense == SENSE_SIGHT:
            m.visible = True
        else:
            m.heard = True

    def _update_single_perceiver(
        mut self,
        pi: Int,
        world: PhysicsWorld,
        safe_dt: Float32,
        mut out_events: List[PerceptionEvent],
    ):
        var was_visible = List[Bool](capacity=len(self.perceivers[pi].memories))
        for mi in range(len(self.perceivers[pi].memories)):
            was_visible.append(self.perceivers[pi].memories[mi].visible)
            self.perceivers[pi].memories[mi].visible = False
            self.perceivers[pi].memories[mi].heard = False
            self.perceivers[pi].memories[mi].senses = 0
        var n_prev = len(was_visible)

        var eye = self.perceivers[pi].eye_pos
        var fwd = self.perceivers[pi].forward
        var cos_half = det_cos(self.perceivers[pi].fov_deg * Float32(0.5) * _P_DEG_TO_RAD)
        var rng = self.perceivers[pi].sight_range
        var rng2 = rng * rng
        var near_r = self.perceivers[pi].near_sense_radius
        var near_r2 = near_r * near_r
        var my_ent = self.perceivers[pi].entity
        var my_team = self.perceivers[pi].team
        var my_body = self.perceivers[pi].body_id
        var same_team_ignored = self.perceivers[pi].ignore_same_team
        var gain_rate = self.perceivers[pi].sight_gain

        # 1. Vectorized SIMD8 sight range + frustum culling over SoA stimulus blocks
        var n_stim = len(self.stimuli)
        var ex8 = _PERC_F8(eye.x)
        var ey8 = _PERC_F8(eye.y)
        var ez8 = _PERC_F8(eye.z)
        var fx8 = _PERC_F8(fwd.x)
        var fy8 = _PERC_F8(fwd.y)
        var fz8 = _PERC_F8(fwd.z)
        var rng2_8 = _PERC_F8(rng2)
        var near2_8 = _PERC_F8(near_r2)
        var cos8 = _PERC_F8(cos_half)
        var eps8 = _PERC_F8(1.0e-10)
        var px_ptr = self._soa_x.unsafe_ptr()
        var py_ptr = self._soa_y.unsafe_ptr()
        var pz_ptr = self._soa_z.unsafe_ptr()
        var pa_ptr = self._soa_active.unsafe_ptr()

        var g = 0
        while g < n_stim:
            var dx = px_ptr.unsafe_load[width=_PERC_LANES](g) - ex8
            var dy = py_ptr.unsafe_load[width=_PERC_LANES](g) - ey8
            var dz = pz_ptr.unsafe_load[width=_PERC_LANES](g) - ez8
            var act = pa_ptr.unsafe_load[width=_PERC_LANES](g)
            var d2 = dx * dx + dy * dy + dz * dz
            var dist8 = sqrt(max(d2, eps8))
            var dot8 = dx * fx8 + dy * fy8 + dz * fz8
            var in_range = act.gt(_PERC_F8(0.5)) & d2.le(rng2_8)
            var in_cone = d2.le(near2_8) | dot8.ge(cos8 * dist8)
            var cand_mask = in_range & in_cone
            if cand_mask.reduce_or():
                comptime for lane in range(_PERC_LANES):
                    if cand_mask[lane]:
                        var si = g + lane
                        if si < n_stim:
                            var st = self.stimuli[si]
                            if st.active and st.entity != my_ent and not (same_team_ignored and st.team == my_team):
                                if self._has_los(world, eye, st.pos, my_body, st.body_id):
                                    var dist = dist8[lane]
                                    var closeness = Float32(1.0) - dist / max(Float32(0.01), rng)
                                    self._touch(
                                        pi,
                                        st.entity,
                                        st.team,
                                        st.pos,
                                        SENSE_SIGHT,
                                        gain_rate * safe_dt * (Float32(0.25) + Float32(0.75) * closeness) + Float32(1.0e-3),
                                    )
            g += _PERC_LANES

        # 2. Hearing
        var hs = self.perceivers[pi].hearing_scale
        for ni in range(len(self.noises)):
            var nz = self.noises[ni]
            if nz.source == my_ent and nz.source != 0:
                continue
            if same_team_ignored and nz.team == my_team:
                continue
            var r = nz.radius * hs
            var dist = (nz.pos - eye).length()
            if dist > r:
                continue
            self._touch(pi, nz.source, nz.team, nz.pos, SENSE_HEARING, Float32(0.5) * (Float32(1.0) - dist / max(Float32(0.01), r)) + Float32(0.05))
            out_events.append(PerceptionEvent(PERCEPT_EVT_HEARD, pi, nz.source, nz.pos))

        # 3. Edge events, decay & forgetting
        var mem_dur = self.perceivers[pi].memory_duration
        var decay = self.perceivers[pi].awareness_decay
        var mi = 0
        var orig_i = 0
        while mi < len(self.perceivers[pi].memories):
            var m = self.perceivers[pi].memories[mi]
            var prev_vis = was_visible[orig_i] if orig_i < n_prev else False
            if m.visible and not prev_vis:
                out_events.append(PerceptionEvent(PERCEPT_EVT_SIGHTED, pi, m.entity, m.last_known_pos))
            elif prev_vis and not m.visible:
                out_events.append(PerceptionEvent(PERCEPT_EVT_LOST_SIGHT, pi, m.entity, m.last_known_pos))
            orig_i += 1
            if m.senses == 0:
                self.perceivers[pi].memories[mi].awareness = max(Float32(0.0), m.awareness - decay * safe_dt)
                if self.time - m.last_sensed_time > mem_dur:
                    out_events.append(PerceptionEvent(PERCEPT_EVT_FORGOT, pi, m.entity, m.last_known_pos))
                    _ = self.perceivers[pi].memories.pop(mi)
                    continue
            mi += 1

    def _expire_noises(mut self, safe_dt: Float32):
        var k = 0
        while k < len(self.noises):
            if self.noises[k].ttl <= safe_dt:
                _ = self.noises.pop(k)
            else:
                self.noises[k].ttl -= safe_dt
                k += 1

    def update(mut self, world: PhysicsWorld, dt: Float32, pool_address: Int = 0):
        var safe_dt = dt if (isfinite(dt) and dt > Float32(0.0)) else Float32(0.0)
        self.time += safe_dt
        self.perceivers_updated_last_tick = 0
        var n_perc = len(self.perceivers)
        if n_perc == 0:
            self._expire_noises(safe_dt)
            return
        self._rebuild_stimulus_soa()

        var budget = self.max_perceivers_per_frame if self.max_perceivers_per_frame > 0 else n_perc
        var start_p = self.perceiver_cursor % n_perc
        var active_indices = List[Int](capacity=min(budget, n_perc))
        for step_p in range(n_perc):
            if len(active_indices) >= budget:
                break
            var pi = (start_p + step_p) % n_perc
            self.perceiver_cursor = (pi + 1) % n_perc
            if not self.perceivers[pi].enabled:
                continue
            active_indices.append(pi)
        self.perceivers_updated_last_tick = len(active_indices)

        var n_act = len(active_indices)
        if pool_address != 0 and n_act >= 16:
            ref pool = Pointer[JobPool, MutAnyOrigin](unsafe_from_address=pool_address)[unsafe_offset=0]
            if pool.workers > 0:
                comptime _PERC_PER_JOB: Int = 4
                var n_jobs = (n_act + _PERC_PER_JOB - 1) // _PERC_PER_JOB
                var job_events = List[List[PerceptionEvent]](capacity=n_jobs)
                for _ in range(n_jobs):
                    job_events.append(List[PerceptionEvent]())
                var shared = _PerceptionParallelShared(
                    Int(Pointer(to=self)),
                    Int(Pointer(to=world)),
                    Int(Pointer(to=active_indices)),
                    Int(Pointer(to=job_events)),
                    n_act,
                    safe_dt,
                )
                run_parallel_ctx(pool, n_jobs, shared, _run_perception_parallel_job)
                _ = shared.count
                for ji in range(n_jobs):
                    for ei in range(len(job_events[ji])):
                        self.events.append(job_events[ji][ei])
                self._expire_noises(safe_dt)
                return

        var local_events = List[PerceptionEvent]()
        for k in range(n_act):
            self._update_single_perceiver(active_indices[k], world, safe_dt, local_events)
        for ei in range(len(local_events)):
            self.events.append(local_events[ei])
        self._expire_noises(safe_dt)

    def sync_to_blackboard(self, perceiver_idx: Int, mut bb: Blackboard):
        """Synchronizes perceived threat memory from `perceivers[perceiver_idx]` directly into
        a `BehaviorTree` `Blackboard` (`has_threat`, `threat_entity`, `threat_pos`,
        `threat_awareness`, `threat_visible`, `memory_count`)."""
        var k_has = bb.def_bool_key("has_threat", False)
        var k_vis = bb.def_bool_key("threat_visible", False)
        var k_ent = bb.def_entity_key("threat_entity", UInt64(0))
        var k_pos = bb.def_key("threat_pos")
        var k_aw = bb.def_key("threat_awareness")
        var k_cnt = bb.def_key("memory_count")
        if perceiver_idx < 0 or perceiver_idx >= len(self.perceivers):
            bb.set_bool(k_has, False)
            bb.set_bool(k_vis, False)
            bb.set_entity(k_ent, UInt64(0))
            bb.set_float(k_aw, Float32(0.0))
            bb.set_int(k_cnt, 0)
            return
        ref p = self.perceivers[perceiver_idx]
        bb.set_int(k_cnt, len(p.memories))
        var best = p.best_target()
        if best < 0:
            bb.set_bool(k_has, False)
            bb.set_bool(k_vis, False)
            bb.set_entity(k_ent, UInt64(0))
            bb.set_float(k_aw, Float32(0.0))
            return
        ref m = p.memories[best]
        bb.set_bool(k_has, True)
        bb.set_bool(k_vis, m.visible)
        bb.set_entity(k_ent, m.entity)
        bb.set_vec3(k_pos, m.last_known_pos)
        bb.set_float(k_aw, m.awareness)

    def find_perceiver_by_entity(self, entity: UInt64) -> Int:
        for i in range(len(self.perceivers)):
            if self.perceivers[i].entity == entity:
                return i
        return -1


@fieldwise_init
struct _PerceptionParallelShared(Copyable, ImplicitlyCopyable, Movable):
    var sys_addr: Int
    var world_addr: Int
    var active_addr: Int
    var events_addr: Int
    var count: Int
    var safe_dt: Float32


def _run_perception_parallel_job(context: Int, job_idx: Int):
    ref sh = Pointer[_PerceptionParallelShared, MutAnyOrigin](unsafe_from_address=context)[unsafe_offset=0]
    ref sys = Pointer[PerceptionSystem, MutAnyOrigin](unsafe_from_address=sh.sys_addr)[unsafe_offset=0]
    ref world = Pointer[PhysicsWorld, ImmutAnyOrigin](unsafe_from_address=sh.world_addr)[unsafe_offset=0]
    ref active = Pointer[List[Int], ImmutAnyOrigin](unsafe_from_address=sh.active_addr)[unsafe_offset=0]
    ref job_events = Pointer[List[List[PerceptionEvent]], MutAnyOrigin](unsafe_from_address=sh.events_addr)[unsafe_offset=0]
    comptime _PERC_PER_JOB: Int = 4
    var first = job_idx * _PERC_PER_JOB
    var end = min(sh.count, first + _PERC_PER_JOB)
    for k in range(first, end):
        sys._update_single_perceiver(active[k], world, sh.safe_dt, job_events[job_idx])
