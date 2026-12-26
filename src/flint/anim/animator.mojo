"""The animation runtime (package 3.3 / v4): runs an `AnimGraphDef` on a model.

Upgrades in Flint v4:
- Wires 2D Johansen Gradient-Band `blend_spaces_2d` (`st.blend_2d >= 0`) alongside
  1D `blend_spaces` and single-clip states.
- Caches additive layer reference poses at `bind` time (`self.layer_refs`) instead
  of re-sampling `layer.reference_time` every frame.
- Blends `SyncTrack` segment lengths across active sample weights so phase speed
  varies smoothly across locomotion crossfades.
- Exact loop-wrap `extract_root_motion` (`(end - prev) + (cur - start)` when
  `time < prev_time` or `looped > 0`, with zero `0.5m` cutoff or dropped frames)
  plus `root_yaw_delta` extraction.
"""
from std.math import floor, isfinite
from flint.core.detmath import det_atan2, det_sin, det_cos, PI
from flint.core.math import Vec3
from flint.core.transform import Quat
from flint.assets.model import NativeModel
from flint.anim.pose import (
    Pose, SkeletonInstance, Inertializer, sample_pose, blend_into, blend_masked,
    add_additive, full_mask, bone_mask, write_pose,
)
from flint.anim.clip_compress import (
    CompressedAnimClip,
    TRACK_KIND_TRANSLATION,
    TRACK_KIND_ROTATION,
    TRACK_KIND_SCALE,
    TRACK_KIND_WEIGHTS,
    compress_native_animation,
)
from flint.anim.sync import ClipInfo, SyncTrack, FiredEvent, passed_events, wrap_time
from flint.anim.graph import (
    AnimGraphDef,
    all_hold,
    ROOT_STRIP,
    ROOT_EXTRACT,
    BLEND_NODE_CLIP,
    BLEND_NODE_1D,
    BLEND_NODE_2D,
    BLEND_NODE_ADDITIVE,
    BLEND_NODE_LAYERED_MASK,
    BLEND_NODE_LERP,
    BLEND_NODE_STATE_MACHINE,
    TRANS_BLEND_INERTIALIZE,
    TRANS_BLEND_CROSSFADE,
)

comptime CROSSFADE_MAX_SLOTS: Int = 4


struct CrossfadeSlot(Copyable, Movable):
    """Single outgoing state slot inside `CrossfadeStack` for multi-way smooth crossfade blending
    with isolated per-slot blend-node clocks (`node_times`, `node_phases`) and sub-SM states (`sub_sm_*`)."""
    var active: Bool
    var state_idx: Int
    var clip_time: Float32
    var prev_clip_time: Float32
    var phase: Float32
    var prev_phase: Float32
    var leader_clip: Int
    var last_looped: Int
    var elapsed: Float32
    var duration: Float32
    var base_weight: Float32
    var weight: Float32
    var has_node_state: Bool
    var node_times: List[Float32]
    var node_prev_times: List[Float32]
    var node_phases: List[Float32]
    var node_prev_phases: List[Float32]
    var node_looped: List[Int]
    var sub_sm_states: List[Int]
    var sub_sm_times: List[Float32]
    var sub_sm_prev_times: List[Float32]
    var sub_sm_prev_states: List[Int]
    var sub_sm_prev_state_times: List[Float32]
    var sub_sm_prev_state_phases: List[Float32]
    var sub_sm_fade_elapsed: List[Float32]
    var sub_sm_fade_duration: List[Float32]

    def __init__(out self):
        self.active = False
        self.state_idx = -1
        self.clip_time = Float32(0.0)
        self.prev_clip_time = Float32(0.0)
        self.phase = Float32(0.0)
        self.prev_phase = Float32(0.0)
        self.leader_clip = -1
        self.last_looped = 0
        self.elapsed = Float32(0.0)
        self.duration = Float32(0.15)
        self.base_weight = Float32(1.0)
        self.weight = Float32(0.0)
        self.has_node_state = False
        self.node_times = List[Float32]()
        self.node_prev_times = List[Float32]()
        self.node_phases = List[Float32]()
        self.node_prev_phases = List[Float32]()
        self.node_looped = List[Int]()
        self.sub_sm_states = List[Int]()
        self.sub_sm_times = List[Float32]()
        self.sub_sm_prev_times = List[Float32]()
        self.sub_sm_prev_states = List[Int]()
        self.sub_sm_prev_state_times = List[Float32]()
        self.sub_sm_prev_state_phases = List[Float32]()
        self.sub_sm_fade_elapsed = List[Float32]()
        self.sub_sm_fade_duration = List[Float32]()

    def __init__(out self, *, copy: Self):
        self.active = copy.active
        self.state_idx = copy.state_idx
        self.clip_time = copy.clip_time
        self.prev_clip_time = copy.prev_clip_time
        self.phase = copy.phase
        self.prev_phase = copy.prev_phase
        self.leader_clip = copy.leader_clip
        self.last_looped = copy.last_looped
        self.elapsed = copy.elapsed
        self.duration = copy.duration
        self.base_weight = copy.base_weight
        self.weight = copy.weight
        self.has_node_state = copy.has_node_state
        self.node_times = copy.node_times.copy()
        self.node_prev_times = copy.node_prev_times.copy()
        self.node_phases = copy.node_phases.copy()
        self.node_prev_phases = copy.node_prev_phases.copy()
        self.node_looped = copy.node_looped.copy()
        self.sub_sm_states = copy.sub_sm_states.copy()
        self.sub_sm_times = copy.sub_sm_times.copy()
        self.sub_sm_prev_times = copy.sub_sm_prev_times.copy()
        self.sub_sm_prev_states = copy.sub_sm_prev_states.copy()
        self.sub_sm_prev_state_times = copy.sub_sm_prev_state_times.copy()
        self.sub_sm_prev_state_phases = copy.sub_sm_prev_state_phases.copy()
        self.sub_sm_fade_elapsed = copy.sub_sm_fade_elapsed.copy()
        self.sub_sm_fade_duration = copy.sub_sm_fade_duration.copy()


struct CrossfadeStack(Copyable, Movable):
    """Fixed-slot (4-slot) outgoing state crossfade stack evaluating & blending full outgoing
    `StateDef`s (clips, 1D/2D blend spaces, blend nodes) and weighted root motion cleanly
    with normalized weights."""
    var slots: List[CrossfadeSlot]
    var enabled: Bool

    def __init__(out self, enabled: Bool = False):
        self.slots = List[CrossfadeSlot](capacity=CROSSFADE_MAX_SLOTS)
        for _ in range(CROSSFADE_MAX_SLOTS):
            self.slots.append(CrossfadeSlot())
        self.enabled = enabled

    def clear(mut self):
        for i in range(len(self.slots)):
            self.slots[i] = CrossfadeSlot()

    def active_count(self) -> Int:
        var cnt = 0
        for i in range(len(self.slots)):
            if self.slots[i].active and self.slots[i].weight > Float32(1.0e-4):
                cnt += 1
        return cnt

    def push(
        mut self,
        state_idx: Int,
        clip_time: Float32,
        phase: Float32,
        duration: Float32,
        leader_clip: Int = -1,
    ) -> Int:
        if state_idx < 0 or duration <= Float32(1.0e-4):
            return -1
        # Capture the exact pre-hop composite weights so multi-hop rapid transitions
        # preserve C0 pose continuity at t=0+ without popping!
        var nw_before = self.normalized_weights()
        var w_in_before = nw_before[0]
        var sw_before = nw_before[1].copy()
        var had_active = self.active_count() > 0
        if had_active and w_in_before <= Float32(1.0e-4):
            # Outgoing state had negligible weight (same-frame / instant double-hop): keep existing fade
            return -1
        if had_active:
            var n = min(CROSSFADE_MAX_SLOTS, len(self.slots))
            for i in range(n):
                if self.slots[i].active and sw_before[i] > Float32(1.0e-4):
                    var u = min(Float32(1.0), self.slots[i].elapsed / max(Float32(1.0e-4), self.slots[i].duration))
                    var fade = max(Float32(1.0e-4), Float32(1.0) - u * u * (Float32(3.0) - Float32(2.0) * u))
                    self.slots[i].base_weight = sw_before[i] / fade
                    self.slots[i].weight = sw_before[i]
                elif self.slots[i].active:
                    self.slots[i].active = False
                    self.slots[i].weight = Float32(0.0)

        # Find an inactive slot, or evict the slot with smallest remaining weight
        var pick = -1
        var min_w = Float32(2.0)
        for i in range(len(self.slots)):
            if not self.slots[i].active:
                pick = i
                break
            if self.slots[i].weight < min_w:
                min_w = self.slots[i].weight
                pick = i
        if pick < 0:
            pick = 0
        var init_w = w_in_before if had_active else Float32(1.0)
        ref sl = self.slots[pick]
        sl.active = True
        sl.state_idx = state_idx
        sl.clip_time = clip_time
        sl.prev_clip_time = clip_time
        sl.phase = phase
        sl.prev_phase = phase
        sl.leader_clip = leader_clip
        sl.last_looped = 0
        sl.elapsed = Float32(0.0)
        sl.duration = max(Float32(0.02), duration)
        sl.base_weight = init_w
        sl.weight = init_w
        sl.has_node_state = False
        return pick

    def normalized_weights(self) -> Tuple[Float32, Array[Float32, CROSSFADE_MAX_SLOTS]]:
        """Returns `(incoming_weight, slot_weights[4])` summing strictly to `1.0`."""
        var sw = Array[Float32, CROSSFADE_MAX_SLOTS](fill=Float32(0.0))
        var sum_out = Float32(0.0)
        var max_out = Float32(0.0)
        var n = min(CROSSFADE_MAX_SLOTS, len(self.slots))
        for i in range(n):
            if self.slots[i].active and self.slots[i].weight > Float32(1.0e-4):
                sw[i] = self.slots[i].weight
                sum_out += sw[i]
                if sw[i] > max_out:
                    max_out = sw[i]
        if sum_out <= Float32(1.0e-5):
            return (Float32(1.0), sw^)
        if sum_out <= Float32(1.0):
            return (Float32(1.0) - sum_out, sw^)
        var w_in = max(Float32(0.0), Float32(1.0) - max_out)
        var out_budget = Float32(1.0) - w_in
        var scale = out_budget / sum_out
        for i in range(n):
            sw[i] *= scale
        return (w_in, sw^)

    def normalized_weights_ahead(
        self, dt: Float32
    ) -> Tuple[Float32, Array[Float32, CROSSFADE_MAX_SLOTS]]:
        """Non-mutating look-ahead projection of `(incoming_weight, slot_weights[4])` at `elapsed + dt`
        for smooth `CrossfadeStack` ahead compositing into Bollo inertialization."""
        if dt <= Float32(0.0):
            return self.normalized_weights()
        var sw = Array[Float32, CROSSFADE_MAX_SLOTS](fill=Float32(0.0))
        var sum_out = Float32(0.0)
        var max_out = Float32(0.0)
        var n = min(CROSSFADE_MAX_SLOTS, len(self.slots))
        for i in range(n):
            if self.slots[i].active:
                var el = self.slots[i].elapsed + dt
                var u = min(Float32(1.0), el / max(Float32(1.0e-4), self.slots[i].duration))
                var fade = Float32(1.0) - u * u * (Float32(3.0) - Float32(2.0) * u)
                var w = max(Float32(0.0), self.slots[i].base_weight * fade)
                if w > Float32(1.0e-4):
                    sw[i] = w
                    sum_out += w
                    if w > max_out:
                        max_out = w
        if sum_out <= Float32(1.0e-5):
            return (Float32(1.0), sw^)
        if sum_out <= Float32(1.0):
            return (Float32(1.0) - sum_out, sw^)
        var w_in = max(Float32(0.0), Float32(1.0) - max_out)
        var out_budget = Float32(1.0) - w_in
        var scale = out_budget / sum_out
        for i in range(n):
            sw[i] *= scale
        return (w_in, sw^)

    def advance(mut self, dt: Float32):
        for i in range(len(self.slots)):
            if not self.slots[i].active:
                continue
            self.slots[i].prev_clip_time = self.slots[i].clip_time
            self.slots[i].prev_phase = self.slots[i].phase
            self.slots[i].clip_time += dt
            self.slots[i].elapsed += dt
            var u = min(Float32(1.0), self.slots[i].elapsed / max(Float32(1.0e-4), self.slots[i].duration))
            # Smoothstep fade out: base_weight -> 0
            var fade = Float32(1.0) - u * u * (Float32(3.0) - Float32(2.0) * u)
            self.slots[i].weight = max(Float32(0.0), self.slots[i].base_weight * fade)
            if u >= Float32(1.0) or self.slots[i].weight <= Float32(1.0e-4):
                self.slots[i].active = False
                self.slots[i].weight = Float32(0.0)


@always_inline
def _wrap_rad(a: Float32) -> Float32:
    comptime TAU_F32: Float32 = 6.28318530717958647692
    return a - TAU_F32 * floor((a + PI) / TAU_F32)


@always_inline
def _quat_yaw(q: Quat) -> Float32:
    """Extracts horizontal heading yaw (radians about +Y, +Z forward) from `q`."""
    var fwd = q.rotate(Vec3(0.0, 0.0, 1.0))
    if fwd.x * fwd.x + fwd.z * fwd.z < Float32(1.0e-8):
        return Float32(0.0)
    return det_atan2(fwd.x, fwd.z)


def _extract_root_motion_or_compressed(
    compressed_clips: List[CompressedAnimClip],
    compressed_clip_map: List[Int],
    model: NativeModel,
    clip: Int,
    prev_time: Float32,
    cur_time: Float32,
    looped: Int,
    root_node: Int,
    mut scratch_a: Pose,
    mut scratch_b: Pose,
) -> Tuple[Vec3, Float32]:
    """Exact clip root motion `(delta_pos_xyz, delta_yaw_rad)` routed through `_sample_clip_or_compressed`."""
    if root_node < 0 or root_node >= len(model.nodes) or clip < 0:
        return (Vec3(), Float32(0.0))
    var dur = Float32(0.0)
    var has_comp = False
    if clip < len(compressed_clip_map):
        var slot = compressed_clip_map[clip]
        if slot >= 0 and slot < len(compressed_clips):
            dur = compressed_clips[slot].duration
            has_comp = True
    if not has_comp:
        if clip >= len(model.animations):
            return (Vec3(), Float32(0.0))
        dur = model.animations[clip].duration
    if dur <= Float32(0.0):
        return (Vec3(), Float32(0.0))

    _ = _sample_clip_or_compressed(compressed_clips, compressed_clip_map, model, clip, prev_time, scratch_a)
    _ = _sample_clip_or_compressed(compressed_clips, compressed_clip_map, model, clip, cur_time, scratch_b)
    var p_prev = scratch_a.t[root_node]
    var p_cur = scratch_b.t[root_node]
    var y_prev = _quat_yaw(scratch_a.r[root_node])
    var y_cur = _quat_yaw(scratch_b.r[root_node])

    var wrapped_loops = looped
    if wrapped_loops == 0 and cur_time < prev_time - Float32(1.0e-5):
        wrapped_loops = 1

    if wrapped_loops <= 0:
        return (p_cur - p_prev, _wrap_rad(y_cur - y_prev))

    _ = _sample_clip_or_compressed(compressed_clips, compressed_clip_map, model, clip, Float32(0.0), scratch_a)
    _ = _sample_clip_or_compressed(compressed_clips, compressed_clip_map, model, clip, dur, scratch_b)
    var p_start = scratch_a.t[root_node]
    var p_end = scratch_b.t[root_node]
    var y_start = _quat_yaw(scratch_a.r[root_node])
    var y_end = _quat_yaw(scratch_b.r[root_node])

    var cycle_dp = p_end - p_start
    var cycle_dy = _wrap_rad(y_end - y_start)
    var extra_cycles = Float32(max(0, wrapped_loops - 1))
    var dp = (p_end - p_prev) + cycle_dp * extra_cycles + (p_cur - p_start)
    var dy = _wrap_rad(y_end - y_prev) + cycle_dy * extra_cycles + _wrap_rad(y_cur - y_start)
    return (dp, dy)


def extract_root_motion(
    model: NativeModel,
    clip: Int,
    prev_time: Float32,
    cur_time: Float32,
    looped: Int,
    root_node: Int,
    mut scratch_a: Pose,
    mut scratch_b: Pose,
) -> Tuple[Vec3, Float32]:
    """Exact clip root motion `(delta_pos_xyz, delta_yaw_rad)` across `[prev_time, cur_time]`.

    Handles forward and backward loop wraps cleanly via `(end - prev) + (cur - start)`
    without dropping wrap frames or clamping large displacements at `0.5m`.
    """
    var empty_clips = List[CompressedAnimClip]()
    var empty_map = List[Int]()
    return _extract_root_motion_or_compressed(
        empty_clips, empty_map, model, clip, prev_time, cur_time, looped, root_node, scratch_a, scratch_b
    )


def extract_root_motion(
    model: NativeModel,
    clip: Int,
    prev_time: Float32,
    cur_time: Float32,
    root_node: Int,
) -> Tuple[Vec3, Float32]:
    """Convenience overload automatically detecting loop wrap when `cur_time < prev_time`."""
    var sa = Pose()
    var sb = Pose()
    var looped = 1 if cur_time < prev_time - Float32(1.0e-5) else 0
    return extract_root_motion(model, clip, prev_time, cur_time, looped, root_node, sa, sb)


def sample_compressed_pose(
    model: NativeModel, clip: CompressedAnimClip, time_seconds: Float32, mut pose: Pose
):
    """Samples a quantized `CompressedAnimClip` directly into `pose` over `model`'s rest pose."""
    pose.rest(model)
    var dur = clip.duration if (isfinite(clip.duration) and clip.duration >= Float32(0.0)) else Float32(0.0)
    var safe_t = time_seconds if isfinite(time_seconds) else Float32(0.0)
    var t = max(Float32(0.0), min(dur, safe_t))
    var n_nodes = pose.count()
    for ti in range(len(clip.tracks)):
        ref tr = clip.tracks[ti]
        if tr.node < 0 or tr.node >= n_nodes:
            continue
        if tr.kind == TRACK_KIND_TRANSLATION:
            pose.t[tr.node] = tr.sample_vec3(t, dur)
        elif tr.kind == TRACK_KIND_ROTATION:
            pose.r[tr.node] = tr.sample_quat(t, dur)
        elif tr.kind == TRACK_KIND_SCALE:
            pose.s[tr.node] = tr.sample_vec3(t, dur)
        elif tr.kind == TRACK_KIND_WEIGHTS:
            pose.morphs[tr.node] = tr.sample_weights(t, dur)


def _sample_clip_or_compressed(
    compressed_clips: List[CompressedAnimClip],
    compressed_clip_map: List[Int],
    model: NativeModel,
    clip_idx: Int,
    time_seconds: Float32,
    mut out: Pose,
) -> Bool:
    """Samples `clip_idx` from `compressed_clips` if bound (returning True), else falls back to `sample_pose`."""
    if clip_idx >= 0 and clip_idx < len(compressed_clip_map):
        var slot = compressed_clip_map[clip_idx]
        if slot >= 0 and slot < len(compressed_clips):
            sample_compressed_pose(model, compressed_clips[slot], time_seconds, out)
            return True
    sample_pose(model, clip_idx, time_seconds, out)
    return False


struct LayerState(Copyable, ImplicitlyCopyable, Movable):
    var weight: Float32
    var time: Float32
    var on: Bool

    def __init__(out self):
        self.weight = 0
        self.time = 0
        self.on = False


struct Animator(Copyable, Movable):
    var graph: AnimGraphDef
    var clips: List[ClipInfo]
    var compressed_clips: List[CompressedAnimClip]
    var compressed_clip_map: List[Int]
    var compressed_samples_count: Int
    var tracks: List[SyncTrack]
    var params: List[Float32]
    # Bound to one model (one level of detail of a rig).
    var handle: Int
    var signature: UInt64
    var masks: List[List[Float32]]
    var layer_refs: List[Pose]
    var all_nodes: List[Float32]
    var root_node: Int
    # The state machine.
    var state: Int
    var active_state_path: List[Int]
    var last_transition_idx: Int
    var match_clip: Int
    var match_time: Float32
    var override_clip: Int
    var override_time: Float32
    var override_active: Bool
    var override_halflife: Float32
    var manual_state: Int
    var previous: Int
    var state_time: Float32
    var clip_time: Float32
    var prev_clip_time: Float32
    var last_looped: Int
    var phase: Float32
    var prev_phase: Float32
    var switched: Bool
    var layer_switched: Bool
    var switches: Int
    var halflife: Float32
    var layers: List[LayerState]
    # This frame's results.
    var pose: Pose
    var ahead: Pose
    var scratch: Pose
    var reference: Pose
    var root_scratch_a: Pose
    var root_scratch_b: Pose
    var _blend_scratch: List[Pose]
    var node_times: List[Float32]
    var node_prev_times: List[Float32]
    var node_phases: List[Float32]
    var node_prev_phases: List[Float32]
    var node_looped: List[Int]
    var sub_sm_states: List[Int]
    var sub_sm_times: List[Float32]
    var sub_sm_prev_times: List[Float32]
    var sub_sm_prev_states: List[Int]
    var sub_sm_prev_state_times: List[Float32]
    var sub_sm_prev_state_phases: List[Float32]
    var sub_sm_fade_elapsed: List[Float32]
    var sub_sm_fade_duration: List[Float32]
    var crossfade: CrossfadeStack
    var _cf_pose: Pose
    var last_transition_blend_mode: Int
    var inertial: Inertializer
    var events: List[FiredEvent]
    var weights: List[Float32]
    var leader: Int
    var leader_time: Float32
    var rate: Float32
    var stride_scale: Float32
    var root_delta: Vec3
    var root_yaw_delta: Float32
    var extract_root_yaw: Bool
    var extract_vertical_root_motion: Bool
    var root_travel: Vec3
    var last_root: Vec3
    var last_root_yaw: Float32
    # Inputs besides the params: ground speed for ground-rate blend spaces,
    # and distance left to a stop (0: not stopping).
    var ground_speed: Float32
    var stop_distance: Float32
    var stop_active: Bool
    var stop_from: Float32
    var stop_target: Float32
    var stop_total: Float32

    def __init__(out self):
        self.graph = AnimGraphDef()
        self.clips = List[ClipInfo]()
        self.compressed_clips = List[CompressedAnimClip]()
        self.compressed_clip_map = List[Int]()
        self.compressed_samples_count = 0
        self.tracks = List[SyncTrack]()
        self.params = List[Float32]()
        self.handle = -1
        self.signature = 0
        self.masks = List[List[Float32]]()
        self.layer_refs = List[Pose]()
        self.all_nodes = List[Float32]()
        self.root_node = -1
        self.state = -1
        self.active_state_path = List[Int]()
        self.last_transition_idx = -1
        self.match_clip = -1
        self.match_time = 0
        self.override_clip = -1
        self.override_time = 0
        self.override_active = False
        self.override_halflife = 0.08
        self.manual_state = -1
        self.previous = -1
        self.state_time = 0
        self.clip_time = 0
        self.prev_clip_time = 0
        self.last_looped = 0
        self.phase = 0
        self.prev_phase = 0
        self.switched = False
        self.layer_switched = False
        self.switches = 0
        self.halflife = 0.08
        self.layers = List[LayerState]()
        self.pose = Pose()
        self.ahead = Pose()
        self.scratch = Pose()
        self.reference = Pose()
        self.root_scratch_a = Pose()
        self.root_scratch_b = Pose()
        self._blend_scratch = List[Pose]()
        self.node_times = List[Float32]()
        self.node_prev_times = List[Float32]()
        self.node_phases = List[Float32]()
        self.node_prev_phases = List[Float32]()
        self.node_looped = List[Int]()
        self.sub_sm_states = List[Int]()
        self.sub_sm_times = List[Float32]()
        self.sub_sm_prev_times = List[Float32]()
        self.sub_sm_prev_states = List[Int]()
        self.sub_sm_prev_state_times = List[Float32]()
        self.sub_sm_prev_state_phases = List[Float32]()
        self.sub_sm_fade_elapsed = List[Float32]()
        self.sub_sm_fade_duration = List[Float32]()
        self.crossfade = CrossfadeStack(enabled=False)
        self._cf_pose = Pose()
        self.last_transition_blend_mode = TRANS_BLEND_INERTIALIZE
        self.inertial = Inertializer()
        self.events = List[FiredEvent]()
        self.weights = List[Float32]()
        self.leader = -1
        self.leader_time = 0
        self.rate = 1
        self.stride_scale = 1
        self.root_delta = Vec3()
        self.root_yaw_delta = 0
        self.extract_root_yaw = False
        self.extract_vertical_root_motion = False
        self.root_travel = Vec3()
        self.last_root = Vec3()
        self.last_root_yaw = 0
        self.ground_speed = 0
        self.stop_distance = 0
        self.stop_active = False
        self.stop_from = 0
        self.stop_target = 0
        self.stop_total = 0

    def configure(mut self, graph: AnimGraphDef, clips: List[ClipInfo]):
        """A new graph or clip table; the animation starts over."""
        self.graph = graph.copy()
        self.clips = clips.copy()
        self.tracks = List[SyncTrack]()
        for clip in self.clips:
            self.tracks.append(SyncTrack(clip))
        if len(self.params) != len(self.graph.params):
            self.params = List[Float32](length=len(self.graph.params), fill=0)
        self.layers = List[LayerState](length=len(self.graph.layers), fill=LayerState())
        self.layer_refs.clear()
        self.handle = -1
        self.reset()
        self.inertial.inertialize_morphs = (
            self.graph.inertialize_morphs
            or self.graph.has_directed_transitions()
            or len(self.graph.blend_nodes) > 0
        )

    def bind_compressed_clip(mut self, clip_index: Int, var clip: CompressedAnimClip):
        """Binds a quantized `CompressedAnimClip` for `clip_index` so `Animator` samples it directly at runtime."""
        if clip_index < 0:
            return
        if clip_index >= len(self.compressed_clip_map):
            self.compressed_clip_map.resize(clip_index + 1, -1)
        var existing = self.compressed_clip_map[clip_index]
        var dur = clip.duration
        if existing >= 0 and existing < len(self.compressed_clips):
            self.compressed_clips[existing] = clip^
        else:
            var slot = len(self.compressed_clips)
            self.compressed_clips.append(clip^)
            self.compressed_clip_map[clip_index] = slot
        if clip_index < len(self.clips) and dur > Float32(0.0) and self.clips[clip_index].duration <= Float32(0.0):
            self.clips[clip_index].duration = dur

    def compress_bound_clips(
        mut self,
        model: NativeModel,
        pos_tol: Float32 = 1.0e-3,
        rot_tol_deg: Float32 = 0.25,
    ) -> Int:
        """Compresses all `model.animations` into live `CompressedAnimClip` slots on this `Animator`."""
        var count = 0
        for i in range(len(model.animations)):
            var cc = compress_native_animation(model.animations[i], pos_tol, rot_tol_deg)
            self.bind_compressed_clip(i, cc^)
            count += 1
        return count

    def has_compressed_clip(self, clip_index: Int) -> Bool:
        if clip_index < 0 or clip_index >= len(self.compressed_clip_map):
            return False
        var slot = self.compressed_clip_map[clip_index]
        return slot >= 0 and slot < len(self.compressed_clips)

    def clear_compressed_clips(mut self):
        self.compressed_clips.clear()
        self.compressed_clip_map.clear()

    def configured(self) -> Bool:
        return self.graph.valid() and len(self.clips) > 0

    def reset(mut self):
        """Start over without blending (a teleport, a seek, a new form)."""
        self.state = -1
        self.active_state_path.clear()
        self.last_transition_idx = -1
        self.match_clip = -1
        self.match_time = 0
        self.override_clip = -1
        self.override_time = 0
        self.override_active = False
        self.override_halflife = 0.08
        self.manual_state = -1
        self.previous = -1
        self.state_time = 0
        self.clip_time = 0
        self.prev_clip_time = 0
        self.last_looped = 0
        self.phase = 0
        self.prev_phase = 0
        self.layer_switched = False
        self.crossfade.clear()
        self.node_times.clear()
        self.node_prev_times.clear()
        self.node_phases.clear()
        self.node_prev_phases.clear()
        self.node_looped.clear()
        self.sub_sm_states.clear()
        self.sub_sm_times.clear()
        self.sub_sm_prev_times.clear()
        self.sub_sm_prev_states.clear()
        self.sub_sm_prev_state_times.clear()
        self.sub_sm_prev_state_phases.clear()
        self.sub_sm_fade_elapsed.clear()
        self.sub_sm_fade_duration.clear()
        self.inertial.reset()
        for index in range(len(self.layers)):
            self.layers[index] = LayerState()
        self.root_travel = Vec3()
        self.root_yaw_delta = 0

    def param(self, name: String) -> Int:
        return self.graph.param(name)

    def set(mut self, index: Int, value: Float32):
        if index >= 0 and index < len(self.params):
            self.params[index] = value

    def set_bool(mut self, index: Int, value: Bool):
        self.set(index, Float32(1) if value else Float32(0))

    def state_name(self) -> String:
        if self.state < 0 or self.state >= len(self.graph.states):
            return ""
        return self.graph.states[self.state].name

    def state_index(self, name: String) -> Int:
        """Resolves a state index by name via `self.graph.state(name)` instead of brittle indices (#047)."""
        return self.graph.state(name)

    def set_manual_state_by_name(mut self, name: String) -> Bool:
        """Sets `manual_state` by state name (`AnimGraphDef.state(name)`), returning True if found (#047)."""
        var idx = self.graph.state(name)
        if idx < 0:
            return False
        self.set_manual_state(idx)
        return True

    def sub_sm_state(self, node_idx: Int) -> Int:
        """Returns the active sub-state index for `BLEND_NODE_STATE_MACHINE` node `node_idx`, or `-1`."""
        if node_idx < 0 or node_idx >= len(self.sub_sm_states):
            return -1
        return self.sub_sm_states[node_idx]

    def sub_sm_state_name(self, node_idx: Int) -> String:
        """Resolves the active sub-state of `BLEND_NODE_STATE_MACHINE` node `node_idx` to its name (#047)."""
        var s = self.sub_sm_state(node_idx)
        if s < 0 or s >= len(self.graph.states):
            return ""
        return self.graph.states[s].name

    def sub_sm_state_name_by_node(self, node_name: String) -> String:
        """Resolves a `BLEND_NODE_STATE_MACHINE` node by name and returns its active sub-state name (#047)."""
        var bn_idx = self.graph.blend_node(node_name)
        if bn_idx < 0:
            return ""
        return self.sub_sm_state_name(bn_idx)

    def _active_leaf_state_from_node(self, node_idx: Int, depth: Int = 0) -> Int:
        if depth > 16 or node_idx < 0 or node_idx >= len(self.graph.blend_nodes):
            return -1
        ref bn = self.graph.blend_nodes[node_idx]
        if bn.kind == BLEND_NODE_STATE_MACHINE:
            var s = self.sub_sm_state(node_idx)
            if s >= 0 and s < len(self.graph.states):
                var child_bn = self.graph.states[s].blend_node
                if child_bn >= 0 and child_bn < len(self.graph.blend_nodes):
                    var deeper = self._active_leaf_state_from_node(child_bn, depth + 1)
                    if deeper >= 0:
                        return deeper
                return s
            return -1
        if bn.kind == BLEND_NODE_LERP:
            var w = self._node_weight(bn.weight, bn.weight_param)
            var dom = bn.child_b if (w > Float32(0.5) and bn.child_b >= 0) else bn.child_a
            return self._active_leaf_state_from_node(dom, depth + 1)
        if bn.kind == BLEND_NODE_ADDITIVE or bn.kind == BLEND_NODE_LAYERED_MASK:
            return self._active_leaf_state_from_node(bn.child_a, depth + 1)
        return -1

    def active_leaf_state(self) -> Int:
        """Resolves the deepest active post-transition state index, descending through any
        active `BLEND_NODE_STATE_MACHINE` blend tree on `self.state` (#047)."""
        if self.state < 0 or self.state >= len(self.graph.states):
            return -1
        var root_bn = self.graph.states[self.state].blend_node
        if root_bn >= 0 and root_bn < len(self.graph.blend_nodes):
            var leaf = self._active_leaf_state_from_node(root_bn, 0)
            if leaf >= 0:
                return leaf
        return self.state

    def active_leaf_state_name(self) -> String:
        """Resolves the active post-transition leaf state name (including `BLEND_NODE_STATE_MACHINE`
        sub-states) accurately by name rather than assuming top-level state indices (#047)."""
        var leaf = self.active_leaf_state()
        if leaf < 0 or leaf >= len(self.graph.states):
            return ""
        return self.graph.states[leaf].name

    def resolve_post_state_name(self, node_name: String = "") -> String:
        """Resolves the active post-transition state name: when `node_name` is non-empty,
        looks up that `BLEND_NODE_STATE_MACHINE` node by name; otherwise returns `active_leaf_state_name()` (#047)."""
        if node_name.byte_length() > 0:
            return self.sub_sm_state_name_by_node(node_name)
        return self.active_leaf_state_name()

    def _state_active_in_node(self, node_idx: Int, target_state: Int, depth: Int = 0) -> Bool:
        if depth > 16 or node_idx < 0 or node_idx >= len(self.graph.blend_nodes):
            return False
        ref bn = self.graph.blend_nodes[node_idx]
        if bn.kind == BLEND_NODE_STATE_MACHINE:
            var s = self.sub_sm_state(node_idx)
            if s == target_state:
                return True
            if s >= 0 and s < len(self.graph.states):
                var child_bn = self.graph.states[s].blend_node
                if child_bn >= 0:
                    return self._state_active_in_node(child_bn, target_state, depth + 1)
            return False
        if bn.kind == BLEND_NODE_LERP or bn.kind == BLEND_NODE_ADDITIVE or bn.kind == BLEND_NODE_LAYERED_MASK:
            if bn.child_a >= 0 and self._state_active_in_node(bn.child_a, target_state, depth + 1):
                return True
            if bn.child_b >= 0 and self._state_active_in_node(bn.child_b, target_state, depth + 1):
                return True
        return False

    def is_in_state(self, name: String) -> Bool:
        """Returns True if `name` (resolved via `graph.state(name)`) matches `self.state`,
        any ancestor in `active_state_path`, or any active `BLEND_NODE_STATE_MACHINE` sub-state (#047)."""
        var target = self.graph.state(name)
        if target < 0:
            return False
        if self.state == target:
            return True
        for i in range(len(self.active_state_path)):
            if self.active_state_path[i] == target:
                return True
        if self.state >= 0 and self.state < len(self.graph.states):
            var root_bn = self.graph.states[self.state].blend_node
            if root_bn >= 0:
                return self._state_active_in_node(root_bn, target, 0)
        return False

    def request_match_frame(mut self, clip: Int, time: Float32):
        """On the next update, enter this point in the selected clip with inertial blending."""
        if clip >= 0 and clip < len(self.clips) and isfinite(time):
            self.match_clip = clip
            self.match_time = max(Float32(0), min(time, self.clips[clip].duration))

    def request_direct_clip_hop(mut self, clip: Int, time: Float32, halflife: Float32 = Float32(0.08)):
        """Bypasses single-clip state-machine locks to jump directly to `(clip, time)`
        with Bollo quintic inertialization (used by `MotionMatchingController`)."""
        if clip >= 0 and clip < len(self.clips) and isfinite(time):
            self.override_clip = clip
            self.override_time = max(Float32(0), min(time, self.clips[clip].duration))
            self.override_active = True
            self.override_halflife = max(Float32(0.005), halflife)
            self.match_clip = clip
            self.match_time = self.override_time

    def clear_direct_clip_hop(mut self):
        self.override_active = False
        self.override_clip = -1

    def _rebuild_state_path(mut self, leaf_state: Int):
        self.active_state_path.clear()
        if leaf_state < 0 or leaf_state >= len(self.graph.states):
            return
        var rev = List[Int]()
        var cur = leaf_state
        var iteration_guard = 0
        while cur >= 0 and cur < len(self.graph.states) and iteration_guard < 16:
            rev.append(cur)
            cur = self.graph.states[cur].parent_state
            iteration_guard += 1
        var i = len(rev) - 1
        while i >= 0:
            self.active_state_path.append(rev[i])
            i -= 1

    def _current_normalized_progress(self) -> Float32:
        if self.state < 0 or self.state >= len(self.graph.states):
            return Float32(0.0)
        ref st = self.graph.states[self.state]
        if st.blend_node >= 0 and st.blend_node < len(self.graph.blend_nodes):
            return self._blend_node_normalized_progress(st.blend_node, 0)
        var cidx = st.clip
        if cidx < 0:
            cidx = self.leader
        if cidx >= 0 and cidx < len(self.clips) and self.clips[cidx].duration > Float32(1.0e-5):
            return max(Float32(0.0), min(Float32(1.0), self.clip_time / self.clips[cidx].duration))
        return Float32(1.0) if self.state_time > Float32(0.0) else Float32(0.0)

    def _select_directed_transition(mut self) -> Int:
        var n_states = len(self.graph.states)
        if n_states == 0:
            return -1
        if self.state < 0 or self.state >= n_states:
            var init_s = 0
            for i in range(n_states):
                if not self._is_sub_sm_or_child_state(i):
                    init_s = i
                    break
            for i in range(n_states):
                if (not self._is_sub_sm_or_child_state(i)) and all_hold(self.graph.states[i].when, self.params):
                    init_s = i
                    break
            self.last_transition_idx = -1
            return self.graph.resolve_entry_state(init_s)

        # Build ancestor chain [leaf, parent, grandparent, ...]
        var chain = List[Int]()
        var cur = self.state
        var iteration_guard = 0
        while cur >= 0 and cur < n_states and iteration_guard < 16:
            chain.append(cur)
            cur = self.graph.states[cur].parent_state
            iteration_guard += 1

        var progress = self._current_normalized_progress()
        var best_tr = -1
        var best_target = -1
        var best_prio = -2147483647

        # Innermost sub-state edges take precedence over parent super-state edges.
        for ci in range(len(chain)):
            var src_s = chain[ci]
            var found_at_level = False
            for ti in range(len(self.graph.transitions)):
                ref tr = self.graph.transitions[ti]
                if not tr.is_directed:
                    continue
                if tr.source >= 0 and tr.source != src_s:
                    continue
                if tr.target < 0 or tr.target >= n_states:
                    continue
                var resolved_tgt = self.graph.resolve_entry_state(tr.target)
                if resolved_tgt == self.state:
                    continue
                if not tr.can_interrupt and not self.inertial.is_settled:
                    continue
                if tr.has_exit_time and progress < tr.exit_time:
                    continue
                if not all_hold(tr.conditions, self.params):
                    continue
                if not found_at_level or tr.priority > best_prio:
                    best_tr = ti
                    best_target = resolved_tgt
                    best_prio = tr.priority
                    found_at_level = True
            if found_at_level:
                break

        if best_tr >= 0:
            self.last_transition_idx = best_tr
            return best_target
        self.last_transition_idx = -1
        return self.state

    def set_manual_state(mut self, state_idx: Int):
        self.manual_state = state_idx
        self.state = state_idx
        self.state_time = 0
        self.clip_time = 0
        self.prev_clip_time = 0
        self.phase = 0
        self.prev_phase = 0
        self.inertial.reset()

    def clear_manual_state(mut self):
        self.manual_state = -1

    def layer_weight(self, name: String) -> Float32:
        var index = self.graph.layer(name)
        return self.layers[index].weight if index >= 0 else Float32(0)

    def clip_of_state(self) -> Int:
        """The clip the state plays (a blend space's leader)."""
        if self.state < 0:
            return -1
        if self.graph.states[self.state].clip >= 0:
            return self.graph.states[self.state].clip
        return self.leader

    def bind(mut self, model: NativeModel, handle: Int):
        """Masks, cached additive layer reference poses, and root node for this model."""
        var hash = UInt64(14695981039346656037)
        for node in model.nodes:
            for byte in node.name.as_bytes():
                hash = (hash ^ UInt64(byte)) * 1099511628211
            hash = (hash ^ 0x2F) * 1099511628211
        if (
            handle == self.handle
            and hash == self.signature
            and len(self.all_nodes) == len(model.nodes)
            and len(self.layer_refs) == len(self.graph.layers)
        ):
            return
        if hash != self.signature:
            self.inertial.reset()
        self.handle = handle
        self.signature = hash
        self.masks = List[List[Float32]]()
        for mask in self.graph.masks:
            self.masks.append(bone_mask(model, mask.bones, mask.weights, mask.children))
        self.all_nodes = full_mask(len(model.nodes))
        self.root_node = model.find_node("Root")
        self.layer_refs = List[Pose]()
        for index in range(len(self.graph.layers)):
            var ref_pose = Pose()
            ref layer = self.graph.layers[index]
            if layer.additive and layer.clip >= 0 and (layer.clip < len(model.animations) or self.has_compressed_clip(layer.clip)):
                if _sample_clip_or_compressed(self.compressed_clips, self.compressed_clip_map, model, layer.clip, layer.reference_time, ref_pose):
                    self.compressed_samples_count += 1
            self.layer_refs.append(ref_pose^)

    def hold_time(self, state: Int) -> Float32:
        ref st = self.graph.states[state]
        if st.clip < 0 or st.clip >= len(self.clips):
            return 0
        if st.hold_event.byte_length() == 0:
            return self.clips[st.clip].duration
        return self.clips[st.clip].event_time(st.hold_event, self.clips[st.clip].duration)

    def holding(self) -> Bool:
        if self.state < 0:
            return False
        ref st = self.graph.states[self.state]
        return st.holds and all_hold(st.hold_while, self.params) and self.clip_time < self.hold_time(self.state)

    def _is_sub_sm_or_child_state(self, state_idx: Int) -> Bool:
        """Returns True when `state_idx` belongs to a composite parent (`parent_state >= 0`)
        or an embedded `BLEND_NODE_STATE_MACHINE` range and must not leak into top-level `select()`."""
        if state_idx < 0 or state_idx >= len(self.graph.states):
            return False
        if self.graph.states[state_idx].parent_state >= 0:
            return True
        for bi in range(len(self.graph.blend_nodes)):
            ref bn = self.graph.blend_nodes[bi]
            if bn.kind == BLEND_NODE_STATE_MACHINE and bn.sub_state_count > 0:
                if state_idx >= bn.sub_state_start and state_idx < bn.sub_state_start + bn.sub_state_count:
                    return True
        return False

    def select(mut self) -> Int:
        if self.manual_state >= 0 and self.manual_state < len(self.graph.states):
            self.last_transition_idx = -1
            return self.graph.resolve_entry_state(self.manual_state)
        if self.graph.has_directed_transitions():
            return self._select_directed_transition()
        self.last_transition_idx = -1
        var n_st = len(self.graph.states)
        if n_st == 0:
            return -1
        var fallback = -1
        for index in range(n_st):
            if not self._is_sub_sm_or_child_state(index):
                fallback = index
        var candidate = fallback if fallback >= 0 else (n_st - 1)
        for index in range(n_st):
            if self._is_sub_sm_or_child_state(index):
                continue
            if all_hold(self.graph.states[index].when, self.params):
                candidate = index
                break
        if self.state >= 0 and candidate > self.state and self.holding():
            return self.state
        return self.graph.resolve_entry_state(candidate)

    def _is_blend_state(self, state_idx: Int) -> Bool:
        if state_idx < 0 or state_idx >= len(self.graph.states):
            return False
        ref st = self.graph.states[state_idx]
        return st.blend >= 0 or st.blend_2d >= 0

    def _node_weight(self, base_w: Float32, weight_param: Int) -> Float32:
        var w = base_w
        if weight_param >= 0 and weight_param < len(self.params):
            w *= max(Float32(0.0), min(Float32(1.0), self.params[weight_param]))
        return max(Float32(0.0), min(Float32(1.0), w))

    def _ensure_blend_scratch(mut self, slot: Int):
        """Ensures reusable `Pose` scratch pool has at least `slot + 1` preallocated entries."""
        while len(self._blend_scratch) <= slot:
            self._blend_scratch.append(Pose())

    def _ensure_node_clocks(mut self):
        var n_bn = len(self.graph.blend_nodes)
        if len(self.node_times) < n_bn:
            self.node_times.resize(n_bn, Float32(0.0))
        if len(self.node_prev_times) < n_bn:
            self.node_prev_times.resize(n_bn, Float32(0.0))
        if len(self.node_phases) < n_bn:
            self.node_phases.resize(n_bn, Float32(0.0))
        if len(self.node_prev_phases) < n_bn:
            self.node_prev_phases.resize(n_bn, Float32(0.0))
        if len(self.node_looped) < n_bn:
            self.node_looped.resize(n_bn, 0)
        if len(self.sub_sm_states) < n_bn:
            self.sub_sm_states.resize(n_bn, -1)
        if len(self.sub_sm_times) < n_bn:
            self.sub_sm_times.resize(n_bn, Float32(0.0))
        if len(self.sub_sm_prev_times) < n_bn:
            self.sub_sm_prev_times.resize(n_bn, Float32(0.0))
        if len(self.sub_sm_prev_states) < n_bn:
            self.sub_sm_prev_states.resize(n_bn, -1)
        if len(self.sub_sm_prev_state_times) < n_bn:
            self.sub_sm_prev_state_times.resize(n_bn, Float32(0.0))
        if len(self.sub_sm_prev_state_phases) < n_bn:
            self.sub_sm_prev_state_phases.resize(n_bn, Float32(0.0))
        if len(self.sub_sm_fade_elapsed) < n_bn:
            self.sub_sm_fade_elapsed.resize(n_bn, Float32(0.0))
        if len(self.sub_sm_fade_duration) < n_bn:
            self.sub_sm_fade_duration.resize(n_bn, Float32(0.0))

    def _blend1d_lead_clip(self, b1d_idx: Int) -> Int:
        if b1d_idx < 0 or b1d_idx >= len(self.graph.blend_spaces):
            return -1
        ref sp = self.graph.blend_spaces[b1d_idx]
        if len(sp.samples) == 0:
            return -1
        var pv = self.params[sp.param] if (sp.param >= 0 and sp.param < len(self.params)) else Float32(0.0)
        var ws = sp.weights(pv)
        var lead_i = 0
        for i in range(len(ws)):
            if ws[i] > ws[lead_i]:
                lead_i = i
        return sp.samples[lead_i].clip

    def _blend2d_lead_clip(self, b2d_idx: Int) -> Int:
        if b2d_idx < 0 or b2d_idx >= len(self.graph.blend_spaces_2d):
            return -1
        ref sp = self.graph.blend_spaces_2d[b2d_idx]
        if len(sp.samples) == 0:
            return -1
        var px = self.params[sp.param_x] if (sp.param_x >= 0 and sp.param_x < len(self.params)) else Float32(0.0)
        var py = self.params[sp.param_y] if (sp.param_y >= 0 and sp.param_y < len(self.params)) else Float32(0.0)
        var ws = sp.weights(px, py)
        var lead_i = 0
        for i in range(len(ws)):
            if ws[i] > ws[lead_i]:
                lead_i = i
        return sp.samples[lead_i].clip

    def _blend1d_normalized_progress(
        self, b1d_idx: Int, clock_node_idx: Int, use_sub_sm_time: Bool = False
    ) -> Float32:
        if clock_node_idx < 0:
            return Float32(0.0)
        if clock_node_idx < len(self.node_looped) and self.node_looped[clock_node_idx] > 0:
            return Float32(1.0)
        var lead_clip = self._blend1d_lead_clip(b1d_idx)
        if lead_clip >= 0 and lead_clip < len(self.tracks):
            ref tr = self.tracks[lead_clip]
            var ph = self.node_phases[clock_node_idx] if clock_node_idx < len(self.node_phases) else Float32(0.0)
            if tr.duration > Float32(1.0e-5):
                return max(Float32(0.0), min(Float32(1.0), tr.time_at(ph) / tr.duration))
            if tr.markers() > 0:
                return max(Float32(0.0), min(Float32(1.0), ph / Float32(tr.markers())))
        if lead_clip >= 0 and lead_clip < len(self.clips) and self.clips[lead_clip].duration > Float32(1.0e-5):
            var t = (
                self.sub_sm_times[clock_node_idx]
                if (use_sub_sm_time and clock_node_idx < len(self.sub_sm_times))
                else (self.node_times[clock_node_idx] if clock_node_idx < len(self.node_times) else Float32(0.0))
            )
            return max(Float32(0.0), min(Float32(1.0), t / self.clips[lead_clip].duration))
        return Float32(0.0)

    def _blend2d_normalized_progress(
        self, b2d_idx: Int, clock_node_idx: Int, use_sub_sm_time: Bool = False
    ) -> Float32:
        if clock_node_idx < 0:
            return Float32(0.0)
        if clock_node_idx < len(self.node_looped) and self.node_looped[clock_node_idx] > 0:
            return Float32(1.0)
        var lead_clip = self._blend2d_lead_clip(b2d_idx)
        if lead_clip >= 0 and lead_clip < len(self.tracks):
            ref tr = self.tracks[lead_clip]
            var ph = self.node_phases[clock_node_idx] if clock_node_idx < len(self.node_phases) else Float32(0.0)
            if tr.duration > Float32(1.0e-5):
                return max(Float32(0.0), min(Float32(1.0), tr.time_at(ph) / tr.duration))
            if tr.markers() > 0:
                return max(Float32(0.0), min(Float32(1.0), ph / Float32(tr.markers())))
        if lead_clip >= 0 and lead_clip < len(self.clips) and self.clips[lead_clip].duration > Float32(1.0e-5):
            var t = (
                self.sub_sm_times[clock_node_idx]
                if (use_sub_sm_time and clock_node_idx < len(self.sub_sm_times))
                else (self.node_times[clock_node_idx] if clock_node_idx < len(self.node_times) else Float32(0.0))
            )
            return max(Float32(0.0), min(Float32(1.0), t / self.clips[lead_clip].duration))
        return Float32(0.0)

    def _blend_node_normalized_progress(self, bn_idx: Int, depth: Int = 0) -> Float32:
        if depth > 16 or bn_idx < 0 or bn_idx >= len(self.graph.blend_nodes):
            return Float32(0.0)
        ref bn = self.graph.blend_nodes[bn_idx]
        if bn.kind == BLEND_NODE_CLIP:
            if bn.clip >= 0 and bn.clip < len(self.clips) and self.clips[bn.clip].duration > Float32(1.0e-5):
                if bn_idx < len(self.node_looped) and self.node_looped[bn_idx] > 0:
                    return Float32(1.0)
                var t = self.node_times[bn_idx] if bn_idx < len(self.node_times) else Float32(0.0)
                return max(Float32(0.0), min(Float32(1.0), t / self.clips[bn.clip].duration))
            return Float32(0.0)
        if bn.kind == BLEND_NODE_1D:
            return self._blend1d_normalized_progress(bn.blend_1d, bn_idx, False)
        if bn.kind == BLEND_NODE_2D:
            return self._blend2d_normalized_progress(bn.blend_2d, bn_idx, False)
        if bn.kind == BLEND_NODE_LERP:
            var w = self._node_weight(bn.weight, bn.weight_param)
            var dom = bn.child_b if (w > Float32(0.5) and bn.child_b >= 0) else bn.child_a
            return self._blend_node_normalized_progress(dom, depth + 1)
        if bn.kind == BLEND_NODE_ADDITIVE or bn.kind == BLEND_NODE_LAYERED_MASK:
            return self._blend_node_normalized_progress(bn.child_a, depth + 1)
        if bn.kind == BLEND_NODE_STATE_MACHINE:
            var inner_s = self.sub_sm_states[bn_idx] if bn_idx < len(self.sub_sm_states) else -1
            if inner_s >= 0 and inner_s < len(self.graph.states):
                return self._sub_sm_normalized_progress(bn_idx, inner_s, depth + 1)
            return Float32(0.0)
        return Float32(0.0)

    def _sub_sm_normalized_progress(self, node_idx: Int, cur: Int, depth: Int = 0) -> Float32:
        """Computes normalized [0, 1] progress for any sub-SM state (clip, 1D/2D blend space,
        or composable `blend_node` tree) so `has_exit_time` transitions fire accurately (#047)."""
        if depth > 16 or node_idx < 0 or cur < 0 or cur >= len(self.graph.states):
            return Float32(0.0)
        ref st = self.graph.states[cur]
        if st.blend_node >= 0 and st.blend_node < len(self.graph.blend_nodes):
            return self._blend_node_normalized_progress(st.blend_node, depth + 1)
        if st.clip >= 0 and st.clip < len(self.clips) and self.clips[st.clip].duration > Float32(1.0e-5):
            if node_idx < len(self.node_looped) and self.node_looped[node_idx] > 0:
                return Float32(1.0)
            var t = self.sub_sm_times[node_idx] if node_idx < len(self.sub_sm_times) else Float32(0.0)
            return max(Float32(0.0), min(Float32(1.0), t / self.clips[st.clip].duration))
        if st.blend_2d >= 0 and st.blend_2d < len(self.graph.blend_spaces_2d):
            return self._blend2d_normalized_progress(st.blend_2d, node_idx, True)
        if st.blend >= 0 and st.blend < len(self.graph.blend_spaces):
            return self._blend1d_normalized_progress(st.blend, node_idx, True)
        return Float32(0.0)

    def _select_sub_sm_state(self, node_idx: Int, start_s: Int, count_s: Int, cur_s: Int) -> Tuple[Int, Float32]:
        var n_st = len(self.graph.states)
        var lo = max(0, start_s)
        var hi = min(n_st, lo + max(0, count_s))
        if lo >= hi:
            return (-1, Float32(0.0))
        var cur = cur_s if (cur_s >= lo and cur_s < hi) else self.graph.resolve_entry_state(lo)
        var cur_norm = self._sub_sm_normalized_progress(node_idx, cur, 0)
        var sub_fading = (
            node_idx >= 0
            and node_idx < len(self.sub_sm_fade_duration)
            and self.sub_sm_fade_duration[node_idx] > Float32(1.0e-4)
            and self.sub_sm_fade_elapsed[node_idx] < self.sub_sm_fade_duration[node_idx]
        )
        # Check directed transitions restricted to [lo, hi), honoring exit_time & can_interrupt
        if self.graph.has_directed_transitions():
            var best_target = -1
            var best_prio = -1000000
            var best_fade = Float32(0.0)
            for ti in range(len(self.graph.transitions)):
                ref tr = self.graph.transitions[ti]
                if not tr.is_directed:
                    continue
                if tr.target < lo or tr.target >= hi:
                    continue
                var resolved_tgt = self.graph.resolve_entry_state(tr.target)
                if resolved_tgt == cur:
                    continue
                if tr.source >= 0 and tr.source != cur:
                    continue
                if sub_fading and not tr.can_interrupt:
                    continue
                if tr.has_exit_time and cur_norm < tr.exit_time:
                    continue
                if tr.priority > best_prio and all_hold(tr.conditions, self.params):
                    best_prio = tr.priority
                    best_target = resolved_tgt
                    best_fade = tr.duration if tr.duration > Float32(0.0) else (tr.blend * Float32(3.5))
            if best_target >= 0:
                return (best_target, best_fade)
            # When directed transitions govern this sub-SM, stay in `cur` until an edge fires
            var has_sub_edges = False
            for ti in range(len(self.graph.transitions)):
                ref tr = self.graph.transitions[ti]
                if tr.is_directed and tr.target >= lo and tr.target < hi:
                    has_sub_edges = True
                    break
            if has_sub_edges:
                return (cur, Float32(0.0))
        # Fallback: first state in [lo, hi) whose conditions hold
        for si in range(lo, hi):
            if all_hold(self.graph.states[si].when, self.params):
                var resolved_si = self.graph.resolve_entry_state(si)
                var fb = self.graph.blend_time(cur, resolved_si) * Float32(3.5) if resolved_si != cur else Float32(0.0)
                return (resolved_si, fb)
        return (cur, Float32(0.0))

    def _advance_blend_node_tree(
        mut self, node_idx: Int, dt: Float32, restarted: Bool, depth: Int = 0, blend_weight: Float32 = Float32(1.0)
    ):
        """Advances per-node runtime clocks/phases (`node_times`, `node_phases`) across a
        `BlendNodeDef` tree, emitting `passed_events` for all child clip/1D/2D/sub-SM leaves."""
        if depth > 16 or node_idx < 0 or node_idx >= len(self.graph.blend_nodes):
            return
        self._ensure_node_clocks()
        ref bn = self.graph.blend_nodes[node_idx]
        if restarted:
            self.node_times[node_idx] = Float32(0.0)
            self.node_prev_times[node_idx] = Float32(0.0)
            self.node_phases[node_idx] = Float32(0.0)
            self.node_prev_phases[node_idx] = Float32(0.0)
            self.node_looped[node_idx] = 0
            if bn.kind == BLEND_NODE_STATE_MACHINE:
                self.sub_sm_states[node_idx] = (
                    self.graph.resolve_entry_state(bn.sub_state_start)
                    if bn.sub_state_start >= 0
                    else -1
                )
                self.sub_sm_times[node_idx] = Float32(0.0)
                self.sub_sm_prev_times[node_idx] = Float32(0.0)
                self.sub_sm_prev_states[node_idx] = -1
                self.sub_sm_prev_state_times[node_idx] = Float32(0.0)
                self.sub_sm_prev_state_phases[node_idx] = Float32(0.0)
                self.sub_sm_fade_elapsed[node_idx] = Float32(0.0)
                self.sub_sm_fade_duration[node_idx] = Float32(0.0)
        var nrate = bn.rate if isfinite(bn.rate) else Float32(1.0)
        var step_t = Float32(0.0) if restarted else (dt * self.rate * nrate)
        if bn.kind == BLEND_NODE_CLIP:
            if bn.clip >= 0 and bn.clip < len(self.clips):
                ref info = self.clips[bn.clip]
                var before = Float32(-1.0) if restarted else self.node_times[node_idx]
                self.node_prev_times[node_idx] = self.node_times[node_idx]
                var t = self.node_times[node_idx] + step_t
                var looped = 0
                if bn.loop and info.duration > Float32(1.0e-5):
                    var q_f = floor(Float64(t) / Float64(info.duration))
                    looped = max(0, Int(q_f))
                    t = wrap_time(t, info.duration)
                else:
                    t = max(Float32(0.0), min(t, info.duration))
                if blend_weight > Float32(0.05):
                    passed_events(info, bn.clip, before, t, looped, blend_weight, self.events)
                self.node_times[node_idx] = t
                self.node_looped[node_idx] = looped
        elif bn.kind == BLEND_NODE_1D:
            if bn.blend_1d >= 0 and bn.blend_1d < len(self.graph.blend_spaces):
                ref space = self.graph.blend_spaces[bn.blend_1d]
                if len(space.samples) > 0:
                    var pv = self.params[space.param] if space.param >= 0 and space.param < len(self.params) else Float32(0.0)
                    var ws = space.weights(pv)
                    var lead_i = 0
                    for i in range(len(ws)):
                        if ws[i] > ws[lead_i]:
                            lead_i = i
                    var lead_clip = space.samples[lead_i].clip
                    self.node_prev_phases[node_idx] = self.node_phases[node_idx]
                    self.node_prev_times[node_idx] = self.node_times[node_idx]
                    if lead_clip >= 0 and lead_clip < len(self.tracks):
                        ref tr = self.tracks[lead_clip]
                        var prev_ph = self.node_phases[node_idx]
                        var sl = max(Float32(1.0e-4), tr.segment_length(Int(prev_ph)))
                        var markers = Float32(max(1, tr.markers()))
                        var raw_ph = prev_ph + step_t / sl
                        var next_ph = wrap_time(raw_ph, markers)
                        var wrapped = (
                            max(0, Int(floor(Float64(raw_ph) / Float64(markers))))
                            if step_t > Float32(0.0)
                            else 0
                        )
                        self.node_phases[node_idx] = next_ph
                        self.node_looped[node_idx] = wrapped
                        if blend_weight > Float32(0.05) and lead_clip < len(self.clips):
                            var t0 = self.sample_time(lead_clip, lead_clip, prev_ph, space.sync)
                            var t1 = self.sample_time(lead_clip, lead_clip, next_ph, space.sync)
                            passed_events(self.clips[lead_clip], lead_clip, Float32(-1.0) if restarted else t0, t1, wrapped, blend_weight * ws[lead_i], self.events)
                    self.node_times[node_idx] += step_t
        elif bn.kind == BLEND_NODE_2D:
            if bn.blend_2d >= 0 and bn.blend_2d < len(self.graph.blend_spaces_2d):
                ref space2 = self.graph.blend_spaces_2d[bn.blend_2d]
                if len(space2.samples) > 0:
                    var px = self.params[space2.param_x] if space2.param_x >= 0 and space2.param_x < len(self.params) else Float32(0.0)
                    var py = self.params[space2.param_y] if space2.param_y >= 0 and space2.param_y < len(self.params) else Float32(0.0)
                    var ws2 = space2.weights(px, py)
                    var lead2 = 0
                    for i in range(len(ws2)):
                        if ws2[i] > ws2[lead2]:
                            lead2 = i
                    var lead_clip2 = space2.samples[lead2].clip
                    self.node_prev_phases[node_idx] = self.node_phases[node_idx]
                    self.node_prev_times[node_idx] = self.node_times[node_idx]
                    if lead_clip2 >= 0 and lead_clip2 < len(self.tracks):
                        ref tr2 = self.tracks[lead_clip2]
                        var prev_ph2 = self.node_phases[node_idx]
                        var sl2 = max(Float32(1.0e-4), tr2.segment_length(Int(prev_ph2)))
                        var markers2 = Float32(max(1, tr2.markers()))
                        var raw_ph2 = prev_ph2 + step_t / sl2
                        var next_ph2 = wrap_time(raw_ph2, markers2)
                        var wrapped2 = (
                            max(0, Int(floor(Float64(raw_ph2) / Float64(markers2))))
                            if step_t > Float32(0.0)
                            else 0
                        )
                        self.node_phases[node_idx] = next_ph2
                        self.node_looped[node_idx] = wrapped2
                        if blend_weight > Float32(0.05) and lead_clip2 < len(self.clips):
                            var t0 = self.sample_time(lead_clip2, lead_clip2, prev_ph2, space2.sync)
                            var t1 = self.sample_time(lead_clip2, lead_clip2, next_ph2, space2.sync)
                            passed_events(self.clips[lead_clip2], lead_clip2, Float32(-1.0) if restarted else t0, t1, wrapped2, blend_weight * ws2[lead2], self.events)
                    self.node_times[node_idx] += step_t
        elif bn.kind == BLEND_NODE_STATE_MACHINE:
            var cur_s = self.sub_sm_states[node_idx]
            var sel_res = self._select_sub_sm_state(node_idx, bn.sub_state_start, bn.sub_state_count, cur_s)
            var next_s = sel_res[0]
            var fade_dur = sel_res[1]
            if (not restarted) and next_s != cur_s and cur_s >= 0 and fade_dur > Float32(1.0e-4):
                self.sub_sm_prev_states[node_idx] = cur_s
                var prev_t = self.sub_sm_times[node_idx]
                var prev_ph = self.node_phases[node_idx]
                var cur_bn = self.graph.states[cur_s].blend_node if cur_s < len(self.graph.states) else -1
                if cur_bn >= 0 and cur_bn < len(self.graph.blend_nodes):
                    prev_t = self.node_times[cur_bn]
                    prev_ph = self.node_phases[cur_bn]
                self.sub_sm_prev_state_times[node_idx] = prev_t
                self.sub_sm_prev_state_phases[node_idx] = prev_ph
                self.sub_sm_fade_elapsed[node_idx] = Float32(0.0)
                self.sub_sm_fade_duration[node_idx] = fade_dur
            var next_bn = (
                self.graph.states[next_s].blend_node
                if (next_s >= 0 and next_s < len(self.graph.states))
                else -1
            )
            if self.sub_sm_prev_states[node_idx] >= 0:
                var ps_idx = self.sub_sm_prev_states[node_idx]
                var ps_rate = (
                    self.graph.states[ps_idx].rate
                    if (ps_idx < len(self.graph.states) and isfinite(self.graph.states[ps_idx].rate))
                    else Float32(1.0)
                )
                var ps_bn = self.graph.states[ps_idx].blend_node if ps_idx < len(self.graph.states) else -1
                if ps_bn >= 0 and ps_bn < len(self.graph.blend_nodes) and ps_bn != next_bn:
                    var u_p = min(
                        Float32(1.0),
                        self.sub_sm_fade_elapsed[node_idx] / max(Float32(1.0e-4), self.sub_sm_fade_duration[node_idx]),
                    )
                    var out_w = blend_weight * (Float32(1.0) - u_p * u_p * (Float32(3.0) - Float32(2.0) * u_p))
                    self._advance_blend_node_tree(ps_bn, dt * nrate * ps_rate, False, depth + 1, out_w)
                    self.sub_sm_prev_state_times[node_idx] = self.node_times[ps_bn]
                    self.sub_sm_prev_state_phases[node_idx] = self.node_phases[ps_bn]
                else:
                    self.sub_sm_prev_state_times[node_idx] += step_t * ps_rate
                    if ps_idx < len(self.graph.states):
                        var ps_b2d = self.graph.states[ps_idx].blend_2d
                        var ps_b1d = self.graph.states[ps_idx].blend
                        if ps_b2d >= 0 and ps_b2d < len(self.graph.blend_spaces_2d):
                            var plc2 = self._blend2d_lead_clip(ps_b2d)
                            if plc2 >= 0 and plc2 < len(self.tracks):
                                ref ptr2 = self.tracks[plc2]
                                var psl2 = max(Float32(1.0e-4), ptr2.segment_length(Int(self.sub_sm_prev_state_phases[node_idx])))
                                self.sub_sm_prev_state_phases[node_idx] = wrap_time(
                                    self.sub_sm_prev_state_phases[node_idx] + step_t * ps_rate / psl2,
                                    Float32(max(1, ptr2.markers())),
                                )
                        elif ps_b1d >= 0 and ps_b1d < len(self.graph.blend_spaces):
                            var plc1 = self._blend1d_lead_clip(ps_b1d)
                            if plc1 >= 0 and plc1 < len(self.tracks):
                                ref ptr1 = self.tracks[plc1]
                                var psl1 = max(Float32(1.0e-4), ptr1.segment_length(Int(self.sub_sm_prev_state_phases[node_idx])))
                                self.sub_sm_prev_state_phases[node_idx] = wrap_time(
                                    self.sub_sm_prev_state_phases[node_idx] + step_t * ps_rate / psl1,
                                    Float32(max(1, ptr1.markers())),
                                )
                self.sub_sm_fade_elapsed[node_idx] += dt
                if self.sub_sm_fade_elapsed[node_idx] >= self.sub_sm_fade_duration[node_idx]:
                    self.sub_sm_prev_states[node_idx] = -1
                    self.sub_sm_fade_duration[node_idx] = Float32(0.0)
            var sub_restarted = restarted or (next_s != cur_s and next_s >= 0 and self.graph.states[next_s].reset_time)
            self.sub_sm_states[node_idx] = next_s
            if next_s >= 0 and next_s < len(self.graph.states):
                var s_clip = self.graph.states[next_s].clip
                var s_bn = self.graph.states[next_s].blend_node
                var s_b2d = self.graph.states[next_s].blend_2d
                var s_b1d = self.graph.states[next_s].blend
                var s_rate = self.graph.states[next_s].rate if isfinite(self.graph.states[next_s].rate) else Float32(1.0)
                var s_step = Float32(0.0) if sub_restarted else (step_t * s_rate)
                var s_loop = self.clips[s_clip].loop if (s_clip >= 0 and s_clip < len(self.clips)) else True
                if sub_restarted:
                    self.sub_sm_times[node_idx] = Float32(0.0)
                    self.sub_sm_prev_times[node_idx] = Float32(0.0)
                    self.node_phases[node_idx] = Float32(0.0)
                    self.node_prev_phases[node_idx] = Float32(0.0)
                    self.node_looped[node_idx] = 0
                if s_bn >= 0:
                    self._advance_blend_node_tree(s_bn, dt * nrate * s_rate, sub_restarted, depth + 1, blend_weight)
                    self.sub_sm_prev_times[node_idx] = self.sub_sm_times[node_idx]
                    self.sub_sm_times[node_idx] += s_step
                elif s_clip >= 0 and s_clip < len(self.clips):
                    ref info = self.clips[s_clip]
                    var before = Float32(-1.0) if sub_restarted else self.sub_sm_times[node_idx]
                    self.sub_sm_prev_times[node_idx] = self.sub_sm_times[node_idx]
                    var t = self.sub_sm_times[node_idx] + s_step
                    var looped = 0
                    if s_loop and info.duration > Float32(1.0e-5):
                        looped = max(0, Int(floor(Float64(t) / Float64(info.duration))))
                        t = wrap_time(t, info.duration)
                    else:
                        t = max(Float32(0.0), min(t, info.duration))
                    if blend_weight > Float32(0.05):
                        passed_events(info, s_clip, before, t, looped, blend_weight, self.events)
                    self.sub_sm_times[node_idx] = t
                    self.node_looped[node_idx] = looped
                elif s_b2d >= 0 and s_b2d < len(self.graph.blend_spaces_2d):
                    ref space2 = self.graph.blend_spaces_2d[s_b2d]
                    self.node_prev_phases[node_idx] = self.node_phases[node_idx]
                    self.sub_sm_prev_times[node_idx] = self.sub_sm_times[node_idx]
                    if len(space2.samples) > 0:
                        var px = self.params[space2.param_x] if space2.param_x >= 0 and space2.param_x < len(self.params) else Float32(0.0)
                        var py = self.params[space2.param_y] if space2.param_y >= 0 and space2.param_y < len(self.params) else Float32(0.0)
                        var ws2 = space2.weights(px, py)
                        var lead2 = 0
                        for i in range(len(ws2)):
                            if ws2[i] > ws2[lead2]:
                                lead2 = i
                        var lead_clip2 = space2.samples[lead2].clip
                        if lead_clip2 >= 0 and lead_clip2 < len(self.tracks):
                            ref tr2 = self.tracks[lead_clip2]
                            var prev_ph2 = self.node_phases[node_idx]
                            var sl2 = max(Float32(1.0e-4), tr2.segment_length(Int(prev_ph2)))
                            var markers2 = Float32(max(1, tr2.markers()))
                            var raw_ph2 = prev_ph2 + s_step / sl2
                            var next_ph2 = wrap_time(raw_ph2, markers2)
                            var wrapped2 = (
                                max(0, Int(floor(Float64(raw_ph2) / Float64(markers2))))
                                if s_step > Float32(0.0)
                                else 0
                            )
                            self.node_phases[node_idx] = next_ph2
                            self.node_looped[node_idx] = wrapped2
                            if blend_weight > Float32(0.05) and lead_clip2 < len(self.clips):
                                var t0 = self.sample_time(lead_clip2, lead_clip2, prev_ph2, space2.sync)
                                var t1 = self.sample_time(lead_clip2, lead_clip2, next_ph2, space2.sync)
                                passed_events(
                                    self.clips[lead_clip2],
                                    lead_clip2,
                                    Float32(-1.0) if sub_restarted else t0,
                                    t1,
                                    wrapped2,
                                    blend_weight * ws2[lead2],
                                    self.events,
                                )
                    self.sub_sm_times[node_idx] += s_step
                elif s_b1d >= 0 and s_b1d < len(self.graph.blend_spaces):
                    ref space1 = self.graph.blend_spaces[s_b1d]
                    self.node_prev_phases[node_idx] = self.node_phases[node_idx]
                    self.sub_sm_prev_times[node_idx] = self.sub_sm_times[node_idx]
                    if len(space1.samples) > 0:
                        var pv1 = self.params[space1.param] if space1.param >= 0 and space1.param < len(self.params) else Float32(0.0)
                        var ws1 = space1.weights(pv1)
                        var lead1 = 0
                        for i in range(len(ws1)):
                            if ws1[i] > ws1[lead1]:
                                lead1 = i
                        var lead_clip1 = space1.samples[lead1].clip
                        if lead_clip1 >= 0 and lead_clip1 < len(self.tracks):
                            ref tr1 = self.tracks[lead_clip1]
                            var prev_ph1 = self.node_phases[node_idx]
                            var sl1 = max(Float32(1.0e-4), tr1.segment_length(Int(prev_ph1)))
                            var markers1 = Float32(max(1, tr1.markers()))
                            var raw_ph1 = prev_ph1 + s_step / sl1
                            var next_ph1 = wrap_time(raw_ph1, markers1)
                            var wrapped1 = (
                                max(0, Int(floor(Float64(raw_ph1) / Float64(markers1))))
                                if s_step > Float32(0.0)
                                else 0
                            )
                            self.node_phases[node_idx] = next_ph1
                            self.node_looped[node_idx] = wrapped1
                            if blend_weight > Float32(0.05) and lead_clip1 < len(self.clips):
                                var t0 = self.sample_time(lead_clip1, lead_clip1, prev_ph1, space1.sync)
                                var t1 = self.sample_time(lead_clip1, lead_clip1, next_ph1, space1.sync)
                                passed_events(
                                    self.clips[lead_clip1],
                                    lead_clip1,
                                    Float32(-1.0) if sub_restarted else t0,
                                    t1,
                                    wrapped1,
                                    blend_weight * ws1[lead1],
                                    self.events,
                                )
                    self.sub_sm_times[node_idx] += s_step
                else:
                    self.sub_sm_prev_times[node_idx] = self.sub_sm_times[node_idx]
                    self.sub_sm_times[node_idx] += s_step
            self.node_times[node_idx] += step_t
        else:
            self.node_prev_times[node_idx] = self.node_times[node_idx]
            self.node_times[node_idx] += step_t
            var ca = bn.child_a
            var cb = bn.child_b
            var w = self._node_weight(bn.weight, bn.weight_param)
            var wa = blend_weight * (Float32(1.0) - w) if bn.kind == BLEND_NODE_LERP else blend_weight
            var wb = blend_weight * w
            if ca >= 0:
                self._advance_blend_node_tree(ca, dt, restarted, depth + 1, wa)
            if cb >= 0:
                self._advance_blend_node_tree(cb, dt, restarted, depth + 1, wb)

    def _evaluate_blend_node(
        mut self,
        model: NativeModel,
        node_idx: Int,
        extra: Float32,
        mut out: Pose,
        depth: Int = 0,
        clock_override: Float32 = Float32(-1.0),
    ):
        """Recursively evaluates a composable `BlendNodeDef` tree (`ClipNode`, `Blend1D`,
        `Blend2D`, `AdditiveNode`, `LayeredMaskNode`, `LerpNode`) using pooled `_blend_scratch`
        buffers (zero per-frame `Pose` heap allocations) and per-node runtime clocks."""
        if depth > 16 or node_idx < 0 or node_idx >= len(self.graph.blend_nodes):
            out.rest(model)
            return
        self._ensure_node_clocks()
        var bn_kind = self.graph.blend_nodes[node_idx].kind
        var bn_clip = self.graph.blend_nodes[node_idx].clip
        var bn_time_param = self.graph.blend_nodes[node_idx].time_param
        var bn_rate = self.graph.blend_nodes[node_idx].rate
        var bn_loop = self.graph.blend_nodes[node_idx].loop
        var bn_b1d = self.graph.blend_nodes[node_idx].blend_1d
        var bn_b2d = self.graph.blend_nodes[node_idx].blend_2d
        var bn_ca = self.graph.blend_nodes[node_idx].child_a
        var bn_cb = self.graph.blend_nodes[node_idx].child_b
        var bn_w = self.graph.blend_nodes[node_idx].weight
        var bn_wp = self.graph.blend_nodes[node_idx].weight_param
        var bn_mask = self.graph.blend_nodes[node_idx].mask
        var bn_ref_t = self.graph.blend_nodes[node_idx].reference_time

        var base_t = (
            clock_override
            if clock_override >= Float32(0.0)
            else self.node_times[node_idx]
        )
        var base_ph = self.node_phases[node_idx]

        if bn_kind == BLEND_NODE_CLIP:
            if bn_clip < 0 or bn_clip >= len(self.clips):
                out.rest(model)
                return
            ref info = self.clips[bn_clip]
            var t: Float32
            if bn_time_param >= 0 and bn_time_param < len(self.params):
                t = max(Float32(0.0), min(Float32(1.0), self.params[bn_time_param])) * info.duration
            else:
                t = (base_t + extra * self.rate) * bn_rate if clock_override >= Float32(0.0) else (base_t + extra * self.rate * bn_rate)
                if bn_loop and info.duration > Float32(1.0e-5):
                    t = wrap_time(t, info.duration)
                else:
                    t = max(Float32(0.0), min(t, info.duration))
            if _sample_clip_or_compressed(self.compressed_clips, self.compressed_clip_map, model, bn_clip, t, out):
                self.compressed_samples_count += 1
            return

        if bn_kind == BLEND_NODE_1D:
            if bn_b1d < 0 or bn_b1d >= len(self.graph.blend_spaces):
                out.rest(model)
                return
            var n_s = len(self.graph.blend_spaces[bn_b1d].samples)
            if n_s == 0:
                out.rest(model)
                return
            var sp_param = self.graph.blend_spaces[bn_b1d].param
            var sp_sync = self.graph.blend_spaces[bn_b1d].sync
            var pv = self.params[sp_param] if sp_param >= 0 and sp_param < len(self.params) else Float32(0.0)
            var ws = self.graph.blend_spaces[bn_b1d].weights(pv)
            var lead_i = 0
            for i in range(len(ws)):
                if ws[i] > ws[lead_i]:
                    lead_i = i
            var lead_clip = self.graph.blend_spaces[bn_b1d].samples[lead_i].clip
            var ph = base_ph
            if clock_override >= Float32(0.0) and lead_clip >= 0 and lead_clip < len(self.tracks):
                ref tr0 = self.tracks[lead_clip]
                var d0 = max(Float32(1.0e-4), self.clips[lead_clip].duration)
                ph = wrap_time(clock_override * bn_rate / d0 * Float32(tr0.markers()), Float32(tr0.markers()))
            if extra > Float32(0.0) and lead_clip >= 0 and lead_clip < len(self.tracks):
                ref tr = self.tracks[lead_clip]
                var sl = tr.segment_length(Int(ph))
                ph = wrap_time(ph + extra * self.rate / max(Float32(1.0e-4), sl), Float32(tr.markers()))
            var total = Float32(0.0)
            var s_idx = depth * 2
            self._ensure_blend_scratch(s_idx)
            var tmp = Pose()
            swap(tmp, self._blend_scratch[s_idx])
            for i in range(n_s):
                var w = ws[i]
                if w <= Float32(0.0001):
                    continue
                var c = self.graph.blend_spaces[bn_b1d].samples[i].clip
                var t = self.sample_time(c, lead_clip, ph, sp_sync)
                if total <= Float32(0.0):
                    if _sample_clip_or_compressed(self.compressed_clips, self.compressed_clip_map, model, c, t, out):
                        self.compressed_samples_count += 1
                else:
                    if _sample_clip_or_compressed(self.compressed_clips, self.compressed_clip_map, model, c, t, tmp):
                        self.compressed_samples_count += 1
                    blend_into(out, tmp, w / (total + w))
                total += w
            swap(tmp, self._blend_scratch[s_idx])
            if total <= Float32(0.0):
                if _sample_clip_or_compressed(self.compressed_clips, self.compressed_clip_map, model, lead_clip, Float32(0.0), out):
                    self.compressed_samples_count += 1
            return

        if bn_kind == BLEND_NODE_2D:
            if bn_b2d < 0 or bn_b2d >= len(self.graph.blend_spaces_2d):
                out.rest(model)
                return
            var n_s2 = len(self.graph.blend_spaces_2d[bn_b2d].samples)
            if n_s2 == 0:
                out.rest(model)
                return
            var sp_px = self.graph.blend_spaces_2d[bn_b2d].param_x
            var sp_py = self.graph.blend_spaces_2d[bn_b2d].param_y
            var sp_sync2 = self.graph.blend_spaces_2d[bn_b2d].sync
            var px = self.params[sp_px] if sp_px >= 0 and sp_px < len(self.params) else Float32(0.0)
            var py = self.params[sp_py] if sp_py >= 0 and sp_py < len(self.params) else Float32(0.0)
            var ws2 = self.graph.blend_spaces_2d[bn_b2d].weights(px, py)
            var lead2 = 0
            for i in range(len(ws2)):
                if ws2[i] > ws2[lead2]:
                    lead2 = i
            var lead_clip2 = self.graph.blend_spaces_2d[bn_b2d].samples[lead2].clip
            var ph2 = base_ph
            if clock_override >= Float32(0.0) and lead_clip2 >= 0 and lead_clip2 < len(self.tracks):
                ref tr02 = self.tracks[lead_clip2]
                var d02 = max(Float32(1.0e-4), self.clips[lead_clip2].duration)
                ph2 = wrap_time(clock_override * bn_rate / d02 * Float32(tr02.markers()), Float32(tr02.markers()))
            if extra > Float32(0.0) and lead_clip2 >= 0 and lead_clip2 < len(self.tracks):
                ref tr2 = self.tracks[lead_clip2]
                var sl2 = tr2.segment_length(Int(ph2))
                ph2 = wrap_time(ph2 + extra * self.rate / max(Float32(1.0e-4), sl2), Float32(tr2.markers()))
            var total2 = Float32(0.0)
            var s_idx2 = depth * 2
            self._ensure_blend_scratch(s_idx2)
            var tmp2 = Pose()
            swap(tmp2, self._blend_scratch[s_idx2])
            for i in range(n_s2):
                var w = ws2[i]
                if w <= Float32(0.0001):
                    continue
                var c = self.graph.blend_spaces_2d[bn_b2d].samples[i].clip
                var t = self.sample_time(c, lead_clip2, ph2, sp_sync2)
                if total2 <= Float32(0.0):
                    if _sample_clip_or_compressed(self.compressed_clips, self.compressed_clip_map, model, c, t, out):
                        self.compressed_samples_count += 1
                else:
                    if _sample_clip_or_compressed(self.compressed_clips, self.compressed_clip_map, model, c, t, tmp2):
                        self.compressed_samples_count += 1
                    blend_into(out, tmp2, w / (total2 + w))
                total2 += w
            swap(tmp2, self._blend_scratch[s_idx2])
            if total2 <= Float32(0.0):
                if _sample_clip_or_compressed(self.compressed_clips, self.compressed_clip_map, model, lead_clip2, Float32(0.0), out):
                    self.compressed_samples_count += 1
            return

        if bn_kind == BLEND_NODE_ADDITIVE:
            self._evaluate_blend_node(model, bn_ca, extra, out, depth + 1, clock_override)
            var w = self._node_weight(bn_w, bn_wp)
            if w <= Float32(0.0001) or bn_cb < 0:
                return
            var s_add = depth * 2
            var s_ref = depth * 2 + 1
            self._ensure_blend_scratch(s_ref)
            var add_pose = Pose()
            var ref_pose = Pose()
            swap(add_pose, self._blend_scratch[s_add])
            swap(ref_pose, self._blend_scratch[s_ref])
            self._evaluate_blend_node(model, bn_cb, extra, add_pose, depth + 1, clock_override)
            var ref_clip = -1
            if bn_cb >= 0 and bn_cb < len(self.graph.blend_nodes):
                ref_clip = self.graph.blend_nodes[bn_cb].clip
            if ref_clip >= 0 and (ref_clip < len(model.animations) or self.has_compressed_clip(ref_clip)):
                if _sample_clip_or_compressed(self.compressed_clips, self.compressed_clip_map, model, ref_clip, bn_ref_t, ref_pose):
                    self.compressed_samples_count += 1
            else:
                ref_pose.rest(model)
            if bn_mask >= 0 and bn_mask < len(self.masks):
                add_additive(out, add_pose, ref_pose, self.masks[bn_mask], w)
            else:
                add_additive(out, add_pose, ref_pose, self.all_nodes, w)
            swap(add_pose, self._blend_scratch[s_add])
            swap(ref_pose, self._blend_scratch[s_ref])
            return

        if bn_kind == BLEND_NODE_LAYERED_MASK:
            self._evaluate_blend_node(model, bn_ca, extra, out, depth + 1, clock_override)
            var w = self._node_weight(bn_w, bn_wp)
            if w <= Float32(0.0001) or bn_cb < 0:
                return
            var s_ov = depth * 2
            self._ensure_blend_scratch(s_ov)
            var ov_pose = Pose()
            swap(ov_pose, self._blend_scratch[s_ov])
            self._evaluate_blend_node(model, bn_cb, extra, ov_pose, depth + 1, clock_override)
            if bn_mask >= 0 and bn_mask < len(self.masks):
                blend_masked(out, ov_pose, self.masks[bn_mask], w)
            else:
                blend_masked(out, ov_pose, self.all_nodes, w)
            swap(ov_pose, self._blend_scratch[s_ov])
            return

        if bn_kind == BLEND_NODE_LERP:
            self._evaluate_blend_node(model, bn_ca, extra, out, depth + 1, clock_override)
            var w = self._node_weight(bn_w, bn_wp)
            if w <= Float32(0.0001) or bn_cb < 0:
                return
            var s_bp = depth * 2
            self._ensure_blend_scratch(s_bp)
            var b_pose = Pose()
            swap(b_pose, self._blend_scratch[s_bp])
            self._evaluate_blend_node(model, bn_cb, extra, b_pose, depth + 1, clock_override)
            blend_into(out, b_pose, w)
            swap(b_pose, self._blend_scratch[s_bp])
            return

        if bn_kind == BLEND_NODE_STATE_MACHINE:
            var cur_s = self.sub_sm_states[node_idx]
            if cur_s < 0 or cur_s >= len(self.graph.states):
                var sel0 = self._select_sub_sm_state(
                    node_idx,
                    self.graph.blend_nodes[node_idx].sub_state_start,
                    self.graph.blend_nodes[node_idx].sub_state_count,
                    cur_s,
                )
                cur_s = sel0[0]
                self.sub_sm_states[node_idx] = cur_s
            if cur_s >= 0 and cur_s < len(self.graph.states):
                var cur_t = self.sub_sm_times[node_idx]
                var cur_ph = self.node_phases[node_idx]
                var cur_bn = self.graph.states[cur_s].blend_node
                self._evaluate_state_def_at(
                    model, cur_s, cur_t, cur_ph, -1, extra * self.rate * bn_rate, out, depth + 1, use_node_clocks=True
                )
                var prev_s = self.sub_sm_prev_states[node_idx]
                var fade_d = self.sub_sm_fade_duration[node_idx]
                if prev_s >= 0 and prev_s < len(self.graph.states) and fade_d > Float32(1.0e-4):
                    var u = min(Float32(1.0), self.sub_sm_fade_elapsed[node_idx] / fade_d)
                    var fade_w = Float32(1.0) - u * u * (Float32(3.0) - Float32(2.0) * u)
                    if fade_w > Float32(1.0e-4):
                        var s_sub = depth * 2
                        self._ensure_blend_scratch(s_sub)
                        var prev_p = Pose()
                        swap(prev_p, self._blend_scratch[s_sub])
                        var pt = self.sub_sm_prev_state_times[node_idx]
                        var pph = self.sub_sm_prev_state_phases[node_idx]
                        var prev_bn = self.graph.states[prev_s].blend_node
                        var prev_use_nc = prev_bn >= 0 and prev_bn != cur_bn
                        self._evaluate_state_def_at(
                            model, prev_s, pt, pph, -1, extra * self.rate * bn_rate, prev_p, depth + 1, use_node_clocks=prev_use_nc
                        )
                        blend_into(out, prev_p, fade_w)
                        swap(prev_p, self._blend_scratch[s_sub])
                return

        out.rest(model)

    def _evaluate_state_def_at(
        mut self,
        model: NativeModel,
        state_idx: Int,
        clip_time: Float32,
        phase_in: Float32,
        leader_hint: Int,
        extra: Float32,
        mut out: Pose,
        depth: Int = 0,
        use_node_clocks: Bool = False,
    ):
        """Evaluates any `StateDef` (clip, 1D blend space, 2D blend space, or composable
        `BlendNodeDef` tree) at an explicit `(clip_time, phase_in)` for `CrossfadeStack`
        and sub-state-machine evaluation. When `use_node_clocks=True`, `BlendNodeDef` trees
        use their preserved per-node `node_times`/`node_phases`/`sub_sm_*` clocks (#047)."""
        if state_idx < 0 or state_idx >= len(self.graph.states):
            out.rest(model)
            return
        var st_bn = self.graph.states[state_idx].blend_node
        var st_clip = self.graph.states[state_idx].clip
        var st_b2d = self.graph.states[state_idx].blend_2d
        var st_b1d = self.graph.states[state_idx].blend
        var st_tp = self.graph.states[state_idx].time_param
        var st_rate = self.graph.states[state_idx].rate

        if st_bn >= 0 and st_bn < len(self.graph.blend_nodes):
            var clk_ov = Float32(-1.0) if use_node_clocks else clip_time
            self._evaluate_blend_node(model, st_bn, extra, out, depth + 1, clk_ov)
            return
        if st_clip >= 0 and st_clip < len(self.clips):
            ref info = self.clips[st_clip]
            var t = clip_time
            if st_tp >= 0 and st_tp < len(self.params):
                t = max(Float32(0.0), min(Float32(1.0), self.params[st_tp])) * info.duration
            else:
                t += extra * st_rate
                if info.loop and info.duration > Float32(1.0e-5):
                    t = wrap_time(t, info.duration)
                else:
                    t = max(Float32(0.0), min(t, info.duration))
            if _sample_clip_or_compressed(self.compressed_clips, self.compressed_clip_map, model, st_clip, t, out):
                self.compressed_samples_count += 1
            return
        if st_b2d >= 0 and st_b2d < len(self.graph.blend_spaces_2d):
            var n_s2 = len(self.graph.blend_spaces_2d[st_b2d].samples)
            if n_s2 == 0:
                out.rest(model)
                return
            var sp_px = self.graph.blend_spaces_2d[st_b2d].param_x
            var sp_py = self.graph.blend_spaces_2d[st_b2d].param_y
            var sp_sync2 = self.graph.blend_spaces_2d[st_b2d].sync
            var px = self.params[sp_px] if sp_px >= 0 and sp_px < len(self.params) else Float32(0.0)
            var py = self.params[sp_py] if sp_py >= 0 and sp_py < len(self.params) else Float32(0.0)
            var ws2 = self.graph.blend_spaces_2d[st_b2d].weights(px, py)
            var lead2 = 0
            for i in range(n_s2):
                if ws2[i] > ws2[lead2]:
                    lead2 = i
            var lead_clip2 = (
                leader_hint
                if (leader_hint >= 0 and leader_hint < len(self.tracks))
                else self.graph.blend_spaces_2d[st_b2d].samples[lead2].clip
            )
            var ph2 = phase_in
            if ph2 < Float32(0.0) and lead_clip2 >= 0 and lead_clip2 < len(self.tracks):
                ref tr02 = self.tracks[lead_clip2]
                var d02 = max(Float32(1.0e-4), self.clips[lead_clip2].duration)
                ph2 = wrap_time(clip_time / d02 * Float32(tr02.markers()), Float32(tr02.markers()))
            if extra > Float32(0.0) and lead_clip2 >= 0 and lead_clip2 < len(self.tracks):
                ref tr2_ex = self.tracks[lead_clip2]
                var sl2_ex = max(Float32(1.0e-4), tr2_ex.segment_length(Int(max(Float32(0.0), ph2))))
                ph2 = wrap_time(max(Float32(0.0), ph2) + extra * st_rate / sl2_ex, Float32(tr2_ex.markers()))
            var total2 = Float32(0.0)
            var s_idx2 = (depth + 1) * 2
            self._ensure_blend_scratch(s_idx2)
            var tmp2 = Pose()
            swap(tmp2, self._blend_scratch[s_idx2])
            for i in range(n_s2):
                var w = ws2[i]
                if w <= Float32(0.0001):
                    continue
                var c = self.graph.blend_spaces_2d[st_b2d].samples[i].clip
                var t = self.sample_time(c, lead_clip2, max(Float32(0.0), ph2), sp_sync2)
                if total2 <= Float32(0.0):
                    if _sample_clip_or_compressed(self.compressed_clips, self.compressed_clip_map, model, c, t, out):
                        self.compressed_samples_count += 1
                else:
                    if _sample_clip_or_compressed(self.compressed_clips, self.compressed_clip_map, model, c, t, tmp2):
                        self.compressed_samples_count += 1
                    blend_into(out, tmp2, w / (total2 + w))
                total2 += w
            swap(tmp2, self._blend_scratch[s_idx2])
            if total2 <= Float32(0.0):
                if _sample_clip_or_compressed(self.compressed_clips, self.compressed_clip_map, model, lead_clip2, Float32(0.0), out):
                    self.compressed_samples_count += 1
            return
        if st_b1d >= 0 and st_b1d < len(self.graph.blend_spaces):
            var n_s = len(self.graph.blend_spaces[st_b1d].samples)
            if n_s == 0:
                out.rest(model)
                return
            var sp_param = self.graph.blend_spaces[st_b1d].param
            var sp_sync = self.graph.blend_spaces[st_b1d].sync
            var pv = self.params[sp_param] if sp_param >= 0 and sp_param < len(self.params) else Float32(0.0)
            var ws = self.graph.blend_spaces[st_b1d].weights(pv)
            var lead_i = 0
            for i in range(n_s):
                if ws[i] > ws[lead_i]:
                    lead_i = i
            var lead_clip = (
                leader_hint
                if (leader_hint >= 0 and leader_hint < len(self.tracks))
                else self.graph.blend_spaces[st_b1d].samples[lead_i].clip
            )
            var ph = phase_in
            if ph < Float32(0.0) and lead_clip >= 0 and lead_clip < len(self.tracks):
                ref tr0 = self.tracks[lead_clip]
                var d0 = max(Float32(1.0e-4), self.clips[lead_clip].duration)
                ph = wrap_time(clip_time / d0 * Float32(tr0.markers()), Float32(tr0.markers()))
            if extra > Float32(0.0) and lead_clip >= 0 and lead_clip < len(self.tracks):
                ref tr1_ex = self.tracks[lead_clip]
                var sl1_ex = max(Float32(1.0e-4), tr1_ex.segment_length(Int(max(Float32(0.0), ph))))
                ph = wrap_time(max(Float32(0.0), ph) + extra * st_rate / sl1_ex, Float32(tr1_ex.markers()))
            var total = Float32(0.0)
            var s_idx = (depth + 1) * 2
            self._ensure_blend_scratch(s_idx)
            var tmp = Pose()
            swap(tmp, self._blend_scratch[s_idx])
            for i in range(n_s):
                var w = ws[i]
                if w <= Float32(0.0001):
                    continue
                var c = self.graph.blend_spaces[st_b1d].samples[i].clip
                var t = self.sample_time(c, lead_clip, max(Float32(0.0), ph), sp_sync)
                if total <= Float32(0.0):
                    if _sample_clip_or_compressed(self.compressed_clips, self.compressed_clip_map, model, c, t, out):
                        self.compressed_samples_count += 1
                else:
                    if _sample_clip_or_compressed(self.compressed_clips, self.compressed_clip_map, model, c, t, tmp):
                        self.compressed_samples_count += 1
                    blend_into(out, tmp, w / (total + w))
                total += w
            swap(tmp, self._blend_scratch[s_idx])
            if total <= Float32(0.0):
                if _sample_clip_or_compressed(self.compressed_clips, self.compressed_clip_map, model, lead_clip, Float32(0.0), out):
                    self.compressed_samples_count += 1
            return
        out.rest(model)

    def _snapshot_node_clocks_to_slot(mut self, slot_idx: Int):
        """Captures current `node_*` and `sub_sm_*` arrays into `crossfade.slots[slot_idx]`."""
        if slot_idx < 0 or slot_idx >= len(self.crossfade.slots):
            return
        self._ensure_node_clocks()
        ref sl = self.crossfade.slots[slot_idx]
        sl.node_times = self.node_times.copy()
        sl.node_prev_times = self.node_prev_times.copy()
        sl.node_phases = self.node_phases.copy()
        sl.node_prev_phases = self.node_prev_phases.copy()
        sl.node_looped = self.node_looped.copy()
        sl.sub_sm_states = self.sub_sm_states.copy()
        sl.sub_sm_times = self.sub_sm_times.copy()
        sl.sub_sm_prev_times = self.sub_sm_prev_times.copy()
        sl.sub_sm_prev_states = self.sub_sm_prev_states.copy()
        sl.sub_sm_prev_state_times = self.sub_sm_prev_state_times.copy()
        sl.sub_sm_prev_state_phases = self.sub_sm_prev_state_phases.copy()
        sl.sub_sm_fade_elapsed = self.sub_sm_fade_elapsed.copy()
        sl.sub_sm_fade_duration = self.sub_sm_fade_duration.copy()
        sl.has_node_state = True

    def _swap_slot_node_clocks(mut self, slot_idx: Int):
        """O(1) zero-allocation swap of `node_*` & `sub_sm_*` between `self` and `crossfade.slots[slot_idx]`."""
        ref sl = self.crossfade.slots[slot_idx]
        swap(self.node_times, sl.node_times)
        swap(self.node_prev_times, sl.node_prev_times)
        swap(self.node_phases, sl.node_phases)
        swap(self.node_prev_phases, sl.node_prev_phases)
        swap(self.node_looped, sl.node_looped)
        swap(self.sub_sm_states, sl.sub_sm_states)
        swap(self.sub_sm_times, sl.sub_sm_times)
        swap(self.sub_sm_prev_times, sl.sub_sm_prev_times)
        swap(self.sub_sm_prev_states, sl.sub_sm_prev_states)
        swap(self.sub_sm_prev_state_times, sl.sub_sm_prev_state_times)
        swap(self.sub_sm_prev_state_phases, sl.sub_sm_prev_state_phases)
        swap(self.sub_sm_fade_elapsed, sl.sub_sm_fade_elapsed)
        swap(self.sub_sm_fade_duration, sl.sub_sm_fade_duration)

    def _advance_crossfade_slots(mut self, dt: Float32):
        """Advances active `CrossfadeStack` slot clocks, phases (for 1D/2D blend spaces),
        isolated per-slot blend-node/sub-SM clocks, and weights."""
        self.crossfade.advance(dt)
        for cfi in range(len(self.crossfade.slots)):
            if not self.crossfade.slots[cfi].active:
                continue
            var s_idx = self.crossfade.slots[cfi].state_idx
            if s_idx < 0 or s_idx >= len(self.graph.states):
                continue
            var st_rate = self.graph.states[s_idx].rate
            var st_bn = self.graph.states[s_idx].blend_node
            var st_clip = self.graph.states[s_idx].clip
            var st_b2d = self.graph.states[s_idx].blend_2d
            var st_b1d = self.graph.states[s_idx].blend
            if st_bn >= 0 and st_bn < len(self.graph.blend_nodes):
                if not self.crossfade.slots[cfi].has_node_state:
                    self._snapshot_node_clocks_to_slot(cfi)
                var sl_w = self.crossfade.slots[cfi].weight
                var eff_st_rate = st_rate if isfinite(st_rate) else Float32(1.0)
                var saved_rate = self.rate
                self.rate = eff_st_rate
                self._swap_slot_node_clocks(cfi)
                self._advance_blend_node_tree(st_bn, dt, False, 0, sl_w)
                self._swap_slot_node_clocks(cfi)
                self.rate = saved_rate
                if st_bn < len(self.crossfade.slots[cfi].node_times):
                    self.crossfade.slots[cfi].clip_time = self.crossfade.slots[cfi].node_times[st_bn]
                if st_bn < len(self.crossfade.slots[cfi].node_phases):
                    self.crossfade.slots[cfi].phase = self.crossfade.slots[cfi].node_phases[st_bn]
            elif st_clip >= 0 and st_clip < len(self.clips):
                ref info = self.clips[st_clip]
                var t_raw = self.crossfade.slots[cfi].prev_clip_time + dt * st_rate
                if info.loop and info.duration > Float32(1.0e-5):
                    var q_f = floor(Float64(t_raw) / Float64(info.duration))
                    self.crossfade.slots[cfi].last_looped = max(0, Int(q_f))
                    self.crossfade.slots[cfi].clip_time = wrap_time(t_raw, info.duration)
                else:
                    self.crossfade.slots[cfi].last_looped = 0
                    self.crossfade.slots[cfi].clip_time = max(Float32(0.0), min(t_raw, info.duration))
            elif st_b2d >= 0 and st_b2d < len(self.graph.blend_spaces_2d):
                ref sp2 = self.graph.blend_spaces_2d[st_b2d]
                var lc = self.crossfade.slots[cfi].leader_clip
                if (lc < 0 or lc >= len(self.tracks)) and len(sp2.samples) > 0:
                    lc = sp2.samples[0].clip
                    self.crossfade.slots[cfi].leader_clip = lc
                if lc >= 0 and lc < len(self.tracks):
                    ref tr = self.tracks[lc]
                    var sl = max(Float32(1.0e-4), tr.segment_length(Int(self.crossfade.slots[cfi].prev_phase)))
                    var next_ph = wrap_time(self.crossfade.slots[cfi].prev_phase + dt * st_rate / sl, Float32(tr.markers()))
                    self.crossfade.slots[cfi].last_looped = 1 if next_ph < self.crossfade.slots[cfi].prev_phase else 0
                    self.crossfade.slots[cfi].phase = next_ph
            elif st_b1d >= 0 and st_b1d < len(self.graph.blend_spaces):
                ref sp1 = self.graph.blend_spaces[st_b1d]
                var lc = self.crossfade.slots[cfi].leader_clip
                if (lc < 0 or lc >= len(self.tracks)) and len(sp1.samples) > 0:
                    lc = sp1.samples[0].clip
                    self.crossfade.slots[cfi].leader_clip = lc
                if lc >= 0 and lc < len(self.tracks):
                    ref tr = self.tracks[lc]
                    var sl = max(Float32(1.0e-4), tr.segment_length(Int(self.crossfade.slots[cfi].prev_phase)))
                    var next_ph = wrap_time(self.crossfade.slots[cfi].prev_phase + dt * st_rate / sl, Float32(tr.markers()))
                    self.crossfade.slots[cfi].last_looped = 1 if next_ph < self.crossfade.slots[cfi].prev_phase else 0
                    self.crossfade.slots[cfi].phase = next_ph

    def _extract_state_slot_root_motion(
        mut self, model: NativeModel, slot_idx: Int
    ) -> Tuple[Vec3, Float32, Bool]:
        """Extracts root motion `(delta_pos, delta_yaw, handled)` for an outgoing `CrossfadeSlot`
        using its isolated per-slot blend-node clocks when active."""
        if slot_idx < 0 or slot_idx >= len(self.crossfade.slots):
            return (Vec3(), Float32(0.0), False)
        var s_idx = self.crossfade.slots[slot_idx].state_idx
        var sl_prev_t = self.crossfade.slots[slot_idx].prev_clip_time
        var sl_cur_t = self.crossfade.slots[slot_idx].clip_time
        var sl_looped = self.crossfade.slots[slot_idx].last_looped
        var sl_leader = self.crossfade.slots[slot_idx].leader_clip
        var sl_prev_ph = self.crossfade.slots[slot_idx].prev_phase
        var sl_ph = self.crossfade.slots[slot_idx].phase
        var sl_has_ns = self.crossfade.slots[slot_idx].has_node_state
        if s_idx < 0 or s_idx >= len(self.graph.states):
            return (Vec3(), Float32(0.0), False)
        var st_mode = self.graph.states[s_idx].root_motion
        if st_mode != ROOT_EXTRACT:
            return (Vec3(), Float32(0.0), True)
        var st_bn = self.graph.states[s_idx].blend_node
        var st_clip = self.graph.states[s_idx].clip
        var st_b2d = self.graph.states[s_idx].blend_2d
        var st_b1d = self.graph.states[s_idx].blend
        if st_bn >= 0 and st_bn < len(self.graph.blend_nodes):
            if sl_has_ns:
                self._swap_slot_node_clocks(slot_idx)
                var res = self._extract_blend_node_root_motion(model, st_bn, 0)
                self._swap_slot_node_clocks(slot_idx)
                return res
            return self._extract_blend_node_root_motion(model, st_bn, 0)
        if st_clip >= 0 and (st_clip < len(model.animations) or st_clip < len(self.compressed_clip_map)):
            var ext = _extract_root_motion_or_compressed(
                self.compressed_clips, self.compressed_clip_map,
                model, st_clip, sl_prev_t, sl_cur_t, sl_looped,
                self.root_node, self.root_scratch_a, self.root_scratch_b,
            )
            return (ext[0], ext[1], True)
        if st_b2d >= 0 and st_b2d < len(self.graph.blend_spaces_2d):
            var n_s2 = len(self.graph.blend_spaces_2d[st_b2d].samples)
            if n_s2 == 0:
                return (Vec3(), Float32(0.0), False)
            var sp_px = self.graph.blend_spaces_2d[st_b2d].param_x
            var sp_py = self.graph.blend_spaces_2d[st_b2d].param_y
            var sp_sync2 = self.graph.blend_spaces_2d[st_b2d].sync
            var px = self.params[sp_px] if sp_px >= 0 and sp_px < len(self.params) else Float32(0.0)
            var py = self.params[sp_py] if sp_py >= 0 and sp_py < len(self.params) else Float32(0.0)
            var ws2 = self.graph.blend_spaces_2d[st_b2d].weights(px, py)
            var lead2 = sl_leader if (sl_leader >= 0 and sl_leader < len(self.tracks)) else self.graph.blend_spaces_2d[st_b2d].samples[0].clip
            var sum_d = Vec3(); var sum_y = Float32(0.0); var sum_w = Float32(0.0)
            for idx in range(n_s2):
                if ws2[idx] <= Float32(0.0001):
                    continue
                var c = self.graph.blend_spaces_2d[st_b2d].samples[idx].clip
                if c < 0 or c >= len(model.animations):
                    continue
                var t0 = self.sample_time(c, lead2, sl_prev_ph, sp_sync2)
                var t1 = self.sample_time(c, lead2, sl_ph, sp_sync2)
                var ext = _extract_root_motion_or_compressed(
                    self.compressed_clips, self.compressed_clip_map,
                    model, c, t0, t1, sl_looped, self.root_node, self.root_scratch_a, self.root_scratch_b,
                )
                sum_d = sum_d + ext[0] * ws2[idx]
                sum_y += ext[1] * ws2[idx]
                sum_w += ws2[idx]
            if sum_w > Float32(1.0e-5):
                return (sum_d * (Float32(1.0) / sum_w), sum_y / sum_w, True)
            return (Vec3(), Float32(0.0), False)
        if st_b1d >= 0 and st_b1d < len(self.graph.blend_spaces):
            var n_s1 = len(self.graph.blend_spaces[st_b1d].samples)
            if n_s1 == 0:
                return (Vec3(), Float32(0.0), False)
            var sp_p = self.graph.blend_spaces[st_b1d].param
            var sp_sync1 = self.graph.blend_spaces[st_b1d].sync
            var pv = self.params[sp_p] if sp_p >= 0 and sp_p < len(self.params) else Float32(0.0)
            var ws1 = self.graph.blend_spaces[st_b1d].weights(pv)
            var lead1 = sl_leader if (sl_leader >= 0 and sl_leader < len(self.tracks)) else self.graph.blend_spaces[st_b1d].samples[0].clip
            var sum_d = Vec3(); var sum_y = Float32(0.0); var sum_w = Float32(0.0)
            for idx in range(n_s1):
                if ws1[idx] <= Float32(0.0001):
                    continue
                var c = self.graph.blend_spaces[st_b1d].samples[idx].clip
                if c < 0 or c >= len(model.animations):
                    continue
                var t0 = self.sample_time(c, lead1, sl_prev_ph, sp_sync1)
                var t1 = self.sample_time(c, lead1, sl_ph, sp_sync1)
                var ext = _extract_root_motion_or_compressed(
                    self.compressed_clips, self.compressed_clip_map,
                    model, c, t0, t1, sl_looped, self.root_node, self.root_scratch_a, self.root_scratch_b,
                )
                sum_d = sum_d + ext[0] * ws1[idx]
                sum_y += ext[1] * ws1[idx]
                sum_w += ws1[idx]
            if sum_w > Float32(1.0e-5):
                return (sum_d * (Float32(1.0) / sum_w), sum_y / sum_w, True)
            return (Vec3(), Float32(0.0), False)
        return (Vec3(), Float32(0.0), False)

    def _extract_blend_node_root_motion(
        mut self, model: NativeModel, node_idx: Int, depth: Int = 0
    ) -> Tuple[Vec3, Float32, Bool]:
        """Recursively extracts blended root motion `(delta_pos, delta_yaw, handled)` from a `BlendNodeDef` tree."""
        if depth > 16 or node_idx < 0 or node_idx >= len(self.graph.blend_nodes):
            return (Vec3(), Float32(0.0), False)
        self._ensure_node_clocks()
        var bn_kind = self.graph.blend_nodes[node_idx].kind
        var bn_clip = self.graph.blend_nodes[node_idx].clip
        var bn_b1d = self.graph.blend_nodes[node_idx].blend_1d
        var bn_b2d = self.graph.blend_nodes[node_idx].blend_2d
        var bn_ca = self.graph.blend_nodes[node_idx].child_a
        var bn_cb = self.graph.blend_nodes[node_idx].child_b
        var bn_w = self.graph.blend_nodes[node_idx].weight
        var bn_wp = self.graph.blend_nodes[node_idx].weight_param

        if bn_kind == BLEND_NODE_CLIP:
            if bn_clip >= 0 and (bn_clip < len(model.animations) or bn_clip < len(self.compressed_clip_map)):
                var ext = _extract_root_motion_or_compressed(
                    self.compressed_clips, self.compressed_clip_map,
                    model, bn_clip, self.node_prev_times[node_idx], self.node_times[node_idx],
                    self.node_looped[node_idx], self.root_node, self.root_scratch_a, self.root_scratch_b,
                )
                return (ext[0], ext[1], True)
            return (Vec3(), Float32(0.0), False)
        if bn_kind == BLEND_NODE_1D and bn_b1d >= 0 and bn_b1d < len(self.graph.blend_spaces):
            var n_s = len(self.graph.blend_spaces[bn_b1d].samples)
            if n_s == 0:
                return (Vec3(), Float32(0.0), False)
            var sp_param = self.graph.blend_spaces[bn_b1d].param
            var sp_sync = self.graph.blend_spaces[bn_b1d].sync
            var pv = self.params[sp_param] if sp_param >= 0 and sp_param < len(self.params) else Float32(0.0)
            var ws = self.graph.blend_spaces[bn_b1d].weights(pv)
            var lead_i = 0
            for i in range(n_s):
                if ws[i] > ws[lead_i]:
                    lead_i = i
            var lead_clip = self.graph.blend_spaces[bn_b1d].samples[lead_i].clip
            var sum_d = Vec3(); var sum_yaw = Float32(0.0); var sum_w = Float32(0.0)
            for i in range(n_s):
                if ws[i] <= Float32(0.0001):
                    continue
                var c = self.graph.blend_spaces[bn_b1d].samples[i].clip
                if c < 0 or c >= len(model.animations):
                    continue
                var t0 = self.sample_time(c, lead_clip, self.node_prev_phases[node_idx], sp_sync)
                var t1 = self.sample_time(c, lead_clip, self.node_phases[node_idx], sp_sync)
                var wrapped = 1 if self.node_phases[node_idx] < self.node_prev_phases[node_idx] else 0
                var ext = _extract_root_motion_or_compressed(
                    self.compressed_clips, self.compressed_clip_map,
                    model, c, t0, t1, wrapped, self.root_node, self.root_scratch_a, self.root_scratch_b,
                )
                sum_d = sum_d + ext[0] * ws[i]
                sum_yaw += ext[1] * ws[i]
                sum_w += ws[i]
            if sum_w > Float32(1.0e-5):
                return (sum_d * (Float32(1.0) / sum_w), sum_yaw / sum_w, True)
            return (Vec3(), Float32(0.0), False)
        if bn_kind == BLEND_NODE_2D and bn_b2d >= 0 and bn_b2d < len(self.graph.blend_spaces_2d):
            var n_s2 = len(self.graph.blend_spaces_2d[bn_b2d].samples)
            if n_s2 == 0:
                return (Vec3(), Float32(0.0), False)
            var sp_px = self.graph.blend_spaces_2d[bn_b2d].param_x
            var sp_py = self.graph.blend_spaces_2d[bn_b2d].param_y
            var sp_sync2 = self.graph.blend_spaces_2d[bn_b2d].sync
            var px = self.params[sp_px] if sp_px >= 0 and sp_px < len(self.params) else Float32(0.0)
            var py = self.params[sp_py] if sp_py >= 0 and sp_py < len(self.params) else Float32(0.0)
            var ws2 = self.graph.blend_spaces_2d[bn_b2d].weights(px, py)
            var lead2 = 0
            for i in range(n_s2):
                if ws2[i] > ws2[lead2]:
                    lead2 = i
            var lead_clip2 = self.graph.blend_spaces_2d[bn_b2d].samples[lead2].clip
            var sum_d = Vec3(); var sum_yaw = Float32(0.0); var sum_w = Float32(0.0)
            for i in range(n_s2):
                if ws2[i] <= Float32(0.0001):
                    continue
                var c = self.graph.blend_spaces_2d[bn_b2d].samples[i].clip
                if c < 0 or c >= len(model.animations):
                    continue
                var t0 = self.sample_time(c, lead_clip2, self.node_prev_phases[node_idx], sp_sync2)
                var t1 = self.sample_time(c, lead_clip2, self.node_phases[node_idx], sp_sync2)
                var wrapped = 1 if self.node_phases[node_idx] < self.node_prev_phases[node_idx] else 0
                var ext = _extract_root_motion_or_compressed(
                    self.compressed_clips, self.compressed_clip_map,
                    model, c, t0, t1, wrapped, self.root_node, self.root_scratch_a, self.root_scratch_b,
                )
                sum_d = sum_d + ext[0] * ws2[i]
                sum_yaw += ext[1] * ws2[i]
                sum_w += ws2[i]
            if sum_w > Float32(1.0e-5):
                return (sum_d * (Float32(1.0) / sum_w), sum_yaw / sum_w, True)
            return (Vec3(), Float32(0.0), False)
        if bn_kind == BLEND_NODE_LERP:
            var ra = self._extract_blend_node_root_motion(model, bn_ca, depth + 1)
            var rb = self._extract_blend_node_root_motion(model, bn_cb, depth + 1)
            var w = self._node_weight(bn_w, bn_wp)
            if ra[2] and rb[2]:
                return (ra[0] * (Float32(1.0) - w) + rb[0] * w, ra[1] * (Float32(1.0) - w) + rb[1] * w, True)
            return ra if ra[2] else rb
        if bn_kind == BLEND_NODE_ADDITIVE or bn_kind == BLEND_NODE_LAYERED_MASK:
            return self._extract_blend_node_root_motion(model, bn_ca, depth + 1)
        if bn_kind == BLEND_NODE_STATE_MACHINE:
            var cur_s = self.sub_sm_states[node_idx]
            if cur_s >= 0 and cur_s < len(self.graph.states):
                var s_bn = self.graph.states[cur_s].blend_node
                var s_clip = self.graph.states[cur_s].clip
                var s_b2d = self.graph.states[cur_s].blend_2d
                var s_b1d = self.graph.states[cur_s].blend
                if s_bn >= 0:
                    return self._extract_blend_node_root_motion(model, s_bn, depth + 1)
                if s_clip >= 0 and (s_clip < len(model.animations) or s_clip < len(self.compressed_clip_map)):
                    var ext = _extract_root_motion_or_compressed(
                        self.compressed_clips, self.compressed_clip_map,
                        model, s_clip, self.sub_sm_prev_times[node_idx], self.sub_sm_times[node_idx],
                        self.node_looped[node_idx], self.root_node, self.root_scratch_a, self.root_scratch_b,
                    )
                    return (ext[0], ext[1], True)
                if s_b2d >= 0 and s_b2d < len(self.graph.blend_spaces_2d):
                    var n_s2 = len(self.graph.blend_spaces_2d[s_b2d].samples)
                    if n_s2 > 0:
                        var sp_px = self.graph.blend_spaces_2d[s_b2d].param_x
                        var sp_py = self.graph.blend_spaces_2d[s_b2d].param_y
                        var sp_sync2 = self.graph.blend_spaces_2d[s_b2d].sync
                        var px = self.params[sp_px] if sp_px >= 0 and sp_px < len(self.params) else Float32(0.0)
                        var py = self.params[sp_py] if sp_py >= 0 and sp_py < len(self.params) else Float32(0.0)
                        var ws2 = self.graph.blend_spaces_2d[s_b2d].weights(px, py)
                        var lead2 = 0
                        for i in range(n_s2):
                            if ws2[i] > ws2[lead2]:
                                lead2 = i
                        var lead_clip2 = self.graph.blend_spaces_2d[s_b2d].samples[lead2].clip
                        var sum_d = Vec3(); var sum_yaw = Float32(0.0); var sum_w = Float32(0.0)
                        for i in range(n_s2):
                            if ws2[i] <= Float32(0.0001):
                                continue
                            var c = self.graph.blend_spaces_2d[s_b2d].samples[i].clip
                            if c < 0 or c >= len(model.animations):
                                continue
                            var t0 = self.sample_time(c, lead_clip2, self.node_prev_phases[node_idx], sp_sync2)
                            var t1 = self.sample_time(c, lead_clip2, self.node_phases[node_idx], sp_sync2)
                            var wrapped = max(self.node_looped[node_idx], 1 if self.node_phases[node_idx] < self.node_prev_phases[node_idx] else 0)
                            var ext = _extract_root_motion_or_compressed(
                    self.compressed_clips, self.compressed_clip_map,
                    model, c, t0, t1, wrapped, self.root_node, self.root_scratch_a, self.root_scratch_b,
                )
                            sum_d = sum_d + ext[0] * ws2[i]
                            sum_yaw += ext[1] * ws2[i]
                            sum_w += ws2[i]
                        if sum_w > Float32(1.0e-5):
                            return (sum_d * (Float32(1.0) / sum_w), sum_yaw / sum_w, True)
                if s_b1d >= 0 and s_b1d < len(self.graph.blend_spaces):
                    var n_s1 = len(self.graph.blend_spaces[s_b1d].samples)
                    if n_s1 > 0:
                        var sp_p = self.graph.blend_spaces[s_b1d].param
                        var sp_sync1 = self.graph.blend_spaces[s_b1d].sync
                        var pv = self.params[sp_p] if sp_p >= 0 and sp_p < len(self.params) else Float32(0.0)
                        var ws1 = self.graph.blend_spaces[s_b1d].weights(pv)
                        var lead1 = 0
                        for i in range(n_s1):
                            if ws1[i] > ws1[lead1]:
                                lead1 = i
                        var lead_clip1 = self.graph.blend_spaces[s_b1d].samples[lead1].clip
                        var sum_d = Vec3(); var sum_yaw = Float32(0.0); var sum_w = Float32(0.0)
                        for i in range(n_s1):
                            if ws1[i] <= Float32(0.0001):
                                continue
                            var c = self.graph.blend_spaces[s_b1d].samples[i].clip
                            if c < 0 or c >= len(model.animations):
                                continue
                            var t0 = self.sample_time(c, lead_clip1, self.node_prev_phases[node_idx], sp_sync1)
                            var t1 = self.sample_time(c, lead_clip1, self.node_phases[node_idx], sp_sync1)
                            var wrapped = max(self.node_looped[node_idx], 1 if self.node_phases[node_idx] < self.node_prev_phases[node_idx] else 0)
                            var ext = _extract_root_motion_or_compressed(
                    self.compressed_clips, self.compressed_clip_map,
                    model, c, t0, t1, wrapped, self.root_node, self.root_scratch_a, self.root_scratch_b,
                )
                            sum_d = sum_d + ext[0] * ws1[i]
                            sum_yaw += ext[1] * ws1[i]
                            sum_w += ws1[i]
                        if sum_w > Float32(1.0e-5):
                            return (sum_d * (Float32(1.0) / sum_w), sum_yaw / sum_w, True)
        return (Vec3(), Float32(0.0), False)

    def _composite_crossfade_into(mut self, model: NativeModel, mut out: Pose, ahead_dt: Float32):
        """Composites all active `CrossfadeStack` outgoing `StateDef`s into `out` using exact
        normalized weights (current when `ahead_dt <= 0`, look-ahead at `elapsed + ahead_dt` otherwise)."""
        if self.crossfade.active_count() <= 0:
            return
        var nw = (
            self.crossfade.normalized_weights_ahead(ahead_dt)
            if ahead_dt > Float32(0.0)
            else self.crossfade.normalized_weights()
        )
        var acc_w = nw[0]
        var slot_ws = nw[1].copy()
        var cf_pose = Pose()
        swap(cf_pose, self._cf_pose)
        for cfi in range(len(self.crossfade.slots)):
            var w_cf = slot_ws[cfi]
            if w_cf <= Float32(1.0e-4):
                continue
            var sl_sidx = self.crossfade.slots[cfi].state_idx
            var sl_ct = self.crossfade.slots[cfi].clip_time
            var sl_ph = self.crossfade.slots[cfi].phase
            var sl_lc = self.crossfade.slots[cfi].leader_clip
            var sl_has_ns = self.crossfade.slots[cfi].has_node_state
            if sl_sidx >= 0 and sl_sidx < len(self.graph.states):
                var saved_rate = self.rate
                var sl_rate = self.graph.states[sl_sidx].rate
                if sl_has_ns:
                    self._swap_slot_node_clocks(cfi)
                    self.rate = sl_rate if isfinite(sl_rate) else Float32(1.0)
                self._evaluate_state_def_at(
                    model, sl_sidx, sl_ct, sl_ph, sl_lc, ahead_dt, cf_pose, 0, use_node_clocks=sl_has_ns
                )
                if sl_has_ns:
                    self.rate = saved_rate
                    self._swap_slot_node_clocks(cfi)
                if acc_w <= Float32(1.0e-5):
                    out.assign(cf_pose)
                else:
                    blend_into(out, cf_pose, w_cf / (acc_w + w_cf))
                acc_w += w_cf
        swap(cf_pose, self._cf_pose)

    def update(mut self, model: NativeModel, handle: Int, dt: Float32):
        """One frame: state, clocks, pose (in self.pose), events."""
        self.events.clear()
        self.switched = False
        self.layer_switched = False
        self.root_delta = Vec3()
        self.root_yaw_delta = Float32(0.0)
        if not self.configured() or len(model.nodes) == 0:
            return
        if not isfinite(dt) or dt <= Float32(0.0):
            return
        var safe_dt = dt
        self.bind(model, handle)
        var chosen = self.select()
        var restart_clock = False
        var switch_uses_crossfade = False
        if chosen != self.state:
            var prev_state = self.state
            var prev_clip_t = self.clip_time
            var prev_ph = self.phase
            var prev_leader = self.leader
            self.previous = self.state
            var was_blend = self._is_blend_state(self.state)
            var fade_dur: Float32
            var tr_bmode = TRANS_BLEND_CROSSFADE if self.crossfade.enabled else TRANS_BLEND_INERTIALIZE
            var tr_idx = self.last_transition_idx
            if tr_idx < 0 or tr_idx >= len(self.graph.transitions):
                tr_idx = self.graph.find_transition(prev_state, chosen)
            if tr_idx >= 0 and tr_idx < len(self.graph.transitions):
                ref tr = self.graph.transitions[tr_idx]
                self.halflife = tr.duration / Float32(3.5) if tr.duration > Float32(0.0) else tr.blend
                fade_dur = tr.duration if tr.duration > Float32(0.0) else (tr.blend * Float32(3.5))
                if tr.blend_mode == TRANS_BLEND_CROSSFADE or self.crossfade.enabled:
                    tr_bmode = TRANS_BLEND_CROSSFADE
                else:
                    tr_bmode = tr.blend_mode
            else:
                self.halflife = self.graph.blend_time(prev_state, chosen)
                fade_dur = self.halflife * Float32(3.5)
            self.last_transition_blend_mode = tr_bmode
            if tr_bmode == TRANS_BLEND_CROSSFADE and prev_state >= 0 and fade_dur > Float32(1.0e-4):
                var pushed_slot = self.crossfade.push(prev_state, prev_clip_t, prev_ph, fade_dur, prev_leader)
                if pushed_slot >= 0 and len(self.graph.blend_nodes) > 0:
                    self._snapshot_node_clocks_to_slot(pushed_slot)
                switch_uses_crossfade = True
            self.state = chosen
            self._rebuild_state_path(chosen)
            self.switched = True
            self.switches += 1
            self.state_time = 0
            ref st = self.graph.states[chosen]
            if st.reset_time:
                self.clip_time = 0
                self.prev_clip_time = 0
                restart_clock = True
            if (st.blend >= 0 or st.blend_2d >= 0) and not (was_blend and not st.reset_time):
                self.phase = 0
                self.prev_phase = 0
                restart_clock = True
        else:
            self.state_time += safe_dt
            if len(self.active_state_path) == 0 and self.state >= 0:
                self._rebuild_state_path(self.state)
        if self.match_clip >= 0:
            if self.override_active:
                self.clip_time = self.override_time
                self.prev_clip_time = self.override_time
                self.halflife = self.override_halflife
                self.switched = True
                switch_uses_crossfade = False
                restart_clock = False
            elif self.graph.states[chosen].clip == self.match_clip:
                self.clip_time = self.match_time
                self.switched = True
                switch_uses_crossfade = False
                # Travel and events begin at the match, skipping the discarded interval.
                restart_clock = False
            self.match_clip = -1
        self.advance(safe_dt, restart_clock)
        self._advance_crossfade_slots(safe_dt)
        var out = Pose()
        swap(out, self.pose)
        self.evaluate_base(model, out, 0)
        # Evaluate full outgoing StateDefs (clips, 1D/2D blend spaces, blend nodes) with normalized weights
        if self.crossfade.active_count() > 0:
            self._composite_crossfade_into(model, out, Float32(0.0))
        swap(out, self.pose)
        self.root_motion(model, restart_clock)
        self.update_layers(safe_dt)
        if self.layer_switched:
            self.switched = True
        swap(out, self.pose)
        self.apply_layers(model, out, Float32(0.0))
        # Avoid Inertializer double-blending when this transition is explicitly handled by CrossfadeStack
        var trigger_inertial = (self.switched and not switch_uses_crossfade) or self.layer_switched
        if trigger_inertial:
            var ahead = Pose()
            swap(ahead, self.ahead)
            self.evaluate_base(model, ahead, safe_dt)
            if self.crossfade.active_count() > 0:
                self._composite_crossfade_into(model, ahead, safe_dt)
            self.apply_layers(model, ahead, safe_dt)
            if self.root_node >= 0 and self.root_node < ahead.count():
                var mode = self.graph.states[self.state].root_motion
                if mode == ROOT_STRIP or mode == ROOT_EXTRACT:
                    var base = model.nodes[self.root_node].base_translation
                    ahead.t[self.root_node] = Vec3(base.x, ahead.t[self.root_node].y, base.z)
                    if self.extract_root_yaw:
                        var base_yaw = _quat_yaw(model.nodes[self.root_node].base_rotation)
                        var cur_yaw = _quat_yaw(ahead.r[self.root_node])
                        var strip_q = Quat(0.0, det_sin((base_yaw - cur_yaw) * Float32(0.5)), 0.0, det_cos((base_yaw - cur_yaw) * Float32(0.5)))
                        ahead.r[self.root_node] = strip_q.multiply(ahead.r[self.root_node]).normalized()
            swap(ahead, self.ahead)
        self.inertial.apply(out, self.ahead, trigger_inertial, self.halflife, safe_dt)
        swap(out, self.pose)

    def evaluate_paused(mut self, model: NativeModel, handle: Int):
        """Evaluates the current state/pose without advancing clocks or firing events."""
        self.events.clear()
        self.switched = False
        self.root_delta = Vec3()
        self.root_yaw_delta = Float32(0.0)
        if not self.configured() or len(model.nodes) == 0:
            return
        self.bind(model, handle)
        if self.manual_state >= 0 and self.manual_state < len(self.graph.states):
            self.state = self.manual_state
        elif self.state < 0 or self.state >= len(self.graph.states):
            self.state = self.select()
        if self.state < 0 or self.state >= len(self.graph.states):
            return
        ref st = self.graph.states[self.state]
        if st.clip >= 0:
            self.weights = List[Float32]()
            self.leader = st.clip
            if st.time_param >= 0 and st.time_param < len(self.params) and st.clip < len(self.clips):
                self.clip_time = max(Float32(0), min(Float32(1), self.params[st.time_param])) * self.clips[st.clip].duration
            self.leader_time = self.clip_time
        elif st.blend_2d >= 0:
            ref space2d = self.graph.blend_spaces_2d[st.blend_2d]
            var px = self.params[space2d.param_x] if space2d.param_x >= 0 and space2d.param_x < len(self.params) else Float32(0.0)
            var py = self.params[space2d.param_y] if space2d.param_y >= 0 and space2d.param_y < len(self.params) else Float32(0.0)
            self.weights = space2d.weights(px, py)
            if len(space2d.samples) > 0:
                var lead2d = 0
                for index in range(len(self.weights)):
                    if self.weights[index] > self.weights[lead2d]:
                        lead2d = index
                self.leader = space2d.samples[lead2d].clip
                self.leader_time = self.tracks[self.leader].time_at(self.phase) if self.leader >= 0 and self.leader < len(self.tracks) else Float32(0.0)
        elif st.blend >= 0:
            ref space = self.graph.blend_spaces[st.blend]
            var pv = self.params[space.param] if space.param >= 0 and space.param < len(self.params) else Float32(0.0)
            self.weights = space.weights(pv)
            if len(space.samples) > 0:
                var lead = 0
                for index in range(len(self.weights)):
                    if self.weights[index] > self.weights[lead]:
                        lead = index
                self.leader = space.samples[lead].clip
                self.leader_time = self.tracks[self.leader].time_at(self.phase) if self.leader >= 0 and self.leader < len(self.tracks) else Float32(0.0)
        var out = Pose()
        swap(out, self.pose)
        self.evaluate_base(model, out, 0)
        if self.crossfade.active_count() > 0:
            self._composite_crossfade_into(model, out, Float32(0.0))
        self.apply_layers(model, out)
        swap(out, self.pose)
        if self.root_node >= 0 and self.root_node < self.pose.count():
            var mode = self.graph.states[self.state].root_motion
            if mode == ROOT_STRIP or mode == ROOT_EXTRACT:
                var base = model.nodes[self.root_node].base_translation
                self.pose.t[self.root_node] = Vec3(base.x, self.pose.t[self.root_node].y, base.z)
                if self.extract_root_yaw:
                    var base_yaw = _quat_yaw(model.nodes[self.root_node].base_rotation)
                    var root_yaw = _quat_yaw(self.pose.r[self.root_node])
                    var strip_q = Quat(0.0, det_sin((base_yaw - root_yaw) * Float32(0.5)), 0.0, det_cos((base_yaw - root_yaw) * Float32(0.5)))
                    self.pose.r[self.root_node] = strip_q.multiply(self.pose.r[self.root_node]).normalized()

    def _blended_segment_length_1d(self, blend_idx: Int, leader_clip: Int, segment: Int) -> Float32:
        ref space = self.graph.blend_spaces[blend_idx]
        ref lead_track = self.tracks[leader_clip]
        if not space.sync:
            return lead_track.segment_length(segment)
        var weighted_len = Float32(0.0)
        var total_w = Float32(0.0)
        for index in range(len(space.samples)):
            var w = self.weights[index] if index < len(self.weights) else Float32(0.0)
            if w <= Float32(0.0001):
                continue
            var clip = space.samples[index].clip
            if clip == leader_clip or self.tracks[clip].matches(lead_track):
                weighted_len += w * self.tracks[clip].segment_length(segment)
                total_w += w
        if total_w > Float32(0.0001):
            return max(Float32(0.0001), weighted_len / total_w)
        return lead_track.segment_length(segment)

    def _blended_segment_length_2d(self, blend2d_idx: Int, leader_clip: Int, segment: Int) -> Float32:
        ref space = self.graph.blend_spaces_2d[blend2d_idx]
        ref lead_track = self.tracks[leader_clip]
        if not space.sync:
            return lead_track.segment_length(segment)
        var weighted_len = Float32(0.0)
        var total_w = Float32(0.0)
        for index in range(len(space.samples)):
            var w = self.weights[index] if index < len(self.weights) else Float32(0.0)
            if w <= Float32(0.0001):
                continue
            var clip = space.samples[index].clip
            if clip == leader_clip or self.tracks[clip].matches(lead_track):
                weighted_len += w * self.tracks[clip].segment_length(segment)
                total_w += w
        if total_w > Float32(0.0001):
            return max(Float32(0.0001), weighted_len / total_w)
        return lead_track.segment_length(segment)

    def _advance_blend_phase(
        mut self,
        dt: Float32,
        restarted: Bool,
        is_2d: Bool,
        space_idx: Int,
        leader_clip: Int,
        lead_weight: Float32,
        rate_in: Float32,
    ):
        ref track = self.tracks[leader_clip]
        var rate = rate_in
        var matched = False
        self.prev_phase = self.phase
        if self.stop_distance > 0 and not restarted:
            if not self.stop_active or self.stop_distance > self.stop_total:
                self.stop_active = True
                self.stop_from = self.phase
                self.stop_target = Float32(Int(self.phase) + 1)
                self.stop_total = self.stop_distance
            var covered = max(Float32(0), min(Float32(1), 1.0 - self.stop_distance / max(Float32(0.0001), self.stop_total)))
            var wanted_phase = self.stop_from + (self.stop_target - self.stop_from) * covered
            var step = max(Float32(0), wanted_phase - self.phase)
            var seg_len = self._blended_segment_length_2d(space_idx, leader_clip, Int(self.phase)) if is_2d else self._blended_segment_length_1d(space_idx, leader_clip, Int(self.phase))
            rate = step * seg_len / max(Float32(0.0001), dt)
            self.stride_scale = 1
            matched = True
        else:
            self.stop_active = False
        self.rate = rate

        var before = track.time_at(self.phase)
        self.prev_clip_time = before
        var remaining_time = Float32(0) if restarted else dt * rate
        var phase_loops = 0
        if matched:
            remaining_time = 0
            var target_phase = self.stop_from + (self.stop_target - self.stop_from) * max(Float32(0), min(Float32(1), 1.0 - self.stop_distance / max(Float32(0.0001), self.stop_total)))
            if target_phase > self.phase:
                self.phase = target_phase
            if self.phase >= Float32(track.markers()):
                self.phase -= Float32(track.markers())
                self.stop_from -= Float32(track.markers())
                self.stop_target -= Float32(track.markers())
                phase_loops += 1
        var markers = track.markers()
        var iteration_guard = 0
        while remaining_time > 0 and iteration_guard < 64:
            var segment = min(markers - 1, Int(self.phase))
            var length = self._blended_segment_length_2d(space_idx, leader_clip, segment) if is_2d else self._blended_segment_length_1d(space_idx, leader_clip, segment)
            var left = (Float32(segment + 1) - self.phase) * length
            if remaining_time < left:
                self.phase += remaining_time / length
                break
            remaining_time -= left
            self.phase = Float32(segment + 1)
            if self.phase >= Float32(markers):
                self.phase -= Float32(markers)
                phase_loops += 1
            iteration_guard += 1
        var after = track.time_at(self.phase)
        var looped = max(phase_loops, 1 if (before >= 0 and after < before) else 0)
        self.last_looped = looped
        passed_events(self.clips[leader_clip], leader_clip, before, after, looped, lead_weight, self.events)
        self.leader = leader_clip
        self.leader_time = after
        self.clip_time = after

    def advance(mut self, dt: Float32, restarted: Bool):
        ref st = self.graph.states[self.state]
        self.stride_scale = 1
        self.last_looped = 0
        self.rate = st.rate * (self.params[st.rate_param] if st.rate_param >= 0 else Float32(1))
        if self.override_active and self.override_clip >= 0 and self.override_clip < len(self.clips):
            self.weights = List[Float32]()
            self.leader = self.override_clip
            ref info = self.clips[self.override_clip]
            self.prev_clip_time = self.clip_time
            var before = self.clip_time
            var t = Float64(self.clip_time) + Float64(dt) * Float64(self.rate)
            var looped = 0
            if info.loop and info.duration > Float32(0.0):
                var d64 = Float64(info.duration)
                var q_f64 = floor(t / d64)
                t = t - q_f64 * d64
                if t < 0.0:
                    t += d64
                looped = max(0, Int(q_f64))
            else:
                t = max(0.0, min(t, Float64(info.duration)))
            var t32 = Float32(t)
            passed_events(info, self.override_clip, before, t32, looped, 1, self.events)
            self.clip_time = t32
            self.override_time = t32
            self.last_looped = looped
            self.leader_time = t32
            return
        if st.blend_node >= 0 and st.blend_node < len(self.graph.blend_nodes):
            var root_bn = st.blend_node
            self.prev_clip_time = Float32(0.0) if restarted else self.clip_time
            self.prev_phase = self.phase
            self._advance_blend_node_tree(root_bn, dt, restarted, 0)
            self.clip_time = self.node_times[root_bn]
            self.phase = self.node_phases[root_bn]
            var bn_clip = self.graph.blend_nodes[root_bn].clip
            if bn_clip >= 0 and bn_clip < len(self.clips):
                self.leader = bn_clip
            self.leader_time = self.clip_time
            return
        if st.clip >= 0:
            self.weights = List[Float32]()
            self.leader = st.clip
            ref info = self.clips[st.clip]
            self.prev_clip_time = Float32(0.0) if restarted else self.clip_time
            var before = Float32(-1) if restarted else self.clip_time
            var looped = 0
            if st.time_param >= 0:
                var target = max(Float32(0), min(Float32(1), self.params[st.time_param])) * info.duration
                if target > self.clip_time or restarted:
                    passed_events(info, st.clip, before, target, 0, 1, self.events)
                self.clip_time = target
            else:
                var safe_dt = dt if isfinite(dt) else Float32(0.0)
                var safe_rate = self.rate if isfinite(self.rate) else Float32(1.0)
                var dur = info.duration
                var t = Float64(self.clip_time) + (0.0 if restarted else Float64(safe_dt) * Float64(safe_rate))
                if not isfinite(t):
                    t = 0.0
                if info.loop and isfinite(dur) and dur > Float32(0.0):
                    var d64 = Float64(dur)
                    var q_f64 = floor(t / d64)
                    if isfinite(q_f64):
                        var wrapped = t - q_f64 * d64
                        if wrapped < 0.0:
                            wrapped += d64
                        if wrapped >= d64:
                            wrapped = 0.0
                        t = wrapped
                        if q_f64 >= 0.0 and q_f64 <= 1.0e9:
                            looped = Int(q_f64)
                        elif q_f64 > 1.0e9:
                            looped = 1_000_000_000
                        else:
                            looped = 0
                    else:
                        t = 0.0
                        looped = 0
                else:
                    var d64 = Float64(dur) if (isfinite(dur) and dur > Float32(0.0)) else 0.0
                    t = max(0.0, min(t, d64))
                var t32 = Float32(t)
                if info.loop and isfinite(dur) and dur > Float32(0.0) and t32 >= dur:
                    t32 = Float32(0.0)
                passed_events(info, st.clip, before, t32, max(0, looped), 1, self.events)
                self.clip_time = t32
            self.last_looped = max(0, looped)
            self.leader_time = self.clip_time
            return

        if st.blend_2d >= 0:
            ref space2d = self.graph.blend_spaces_2d[st.blend_2d]
            var px = self.params[space2d.param_x] if space2d.param_x >= 0 and space2d.param_x < len(self.params) else Float32(0.0)
            var py = self.params[space2d.param_y] if space2d.param_y >= 0 and space2d.param_y < len(self.params) else Float32(0.0)
            self.weights = space2d.weights(px, py)
            var lead2d = 0
            for index in range(len(self.weights)):
                if self.weights[index] > self.weights[lead2d]:
                    lead2d = index
            var leader_clip2d = space2d.samples[lead2d].clip
            var natural2d = Float32(0.0)
            for index in range(len(self.weights)):
                natural2d += self.weights[index] * self.clips[space2d.samples[index].clip].speed
            var rate2d = self.rate
            if space2d.ground_rate and natural2d > 0:
                var wanted2d = self.ground_speed / natural2d
                rate2d = max(space2d.min_rate, min(space2d.max_rate, wanted2d))
                self.stride_scale = max(Float32(0.7), min(Float32(1.4), wanted2d / max(Float32(0.01), rate2d)))
            self._advance_blend_phase(dt, restarted, True, st.blend_2d, leader_clip2d, self.weights[lead2d], rate2d)
            return

        ref space = self.graph.blend_spaces[st.blend]
        self.weights = space.weights(self.params[space.param])
        var lead = 0
        for index in range(len(self.weights)):
            if self.weights[index] > self.weights[lead]:
                lead = index
        var leader_clip = space.samples[lead].clip
        var natural = Float32(0)
        for index in range(len(self.weights)):
            natural += self.weights[index] * self.clips[space.samples[index].clip].speed
        var rate = self.rate
        if space.ground_rate and natural > 0:
            var wanted = self.ground_speed / natural
            rate = max(space.min_rate, min(space.max_rate, wanted))
            self.stride_scale = max(Float32(0.7), min(Float32(1.4), wanted / max(Float32(0.01), rate)))
        self._advance_blend_phase(dt, restarted, False, st.blend, leader_clip, self.weights[lead], rate)

    def sample_time(self, sample_clip: Int, leader_clip: Int, phase: Float32, synced: Bool) -> Float32:
        ref track = self.tracks[sample_clip]
        ref lead = self.tracks[leader_clip]
        if synced and (sample_clip == leader_clip or track.matches(lead)):
            return track.time_at(phase)
        var share = lead.time_at(phase) / max(Float32(0.0001), lead.duration)
        return share * self.clips[sample_clip].duration

    def evaluate_base(mut self, model: NativeModel, mut out: Pose, extra: Float32):
        """The state's pose now, or `extra` seconds ahead (for inertializer velocity)."""
        if self.override_active and self.override_clip >= 0 and self.override_clip < len(self.clips):
            ref info_ov = self.clips[self.override_clip]
            var t_ov = self.clip_time + extra * self.rate
            t_ov = wrap_time(t_ov, info_ov.duration) if info_ov.loop else max(Float32(0), min(t_ov, info_ov.duration))
            if _sample_clip_or_compressed(self.compressed_clips, self.compressed_clip_map, model, self.override_clip, t_ov, out):
                self.compressed_samples_count += 1
            return
        ref st = self.graph.states[self.state]
        if st.blend_node >= 0 and st.blend_node < len(self.graph.blend_nodes):
            self._evaluate_blend_node(model, st.blend_node, extra, out, 0)
            return
        if st.clip >= 0:
            ref info = self.clips[st.clip]
            var t = self.clip_time
            if extra > 0 and st.time_param < 0:
                t += extra * self.rate
                t = wrap_time(t, info.duration) if info.loop else max(Float32(0), min(t, info.duration))
            if _sample_clip_or_compressed(self.compressed_clips, self.compressed_clip_map, model, st.clip, t, out):
                self.compressed_samples_count += 1
            return

        if st.blend_2d >= 0:
            ref space2d = self.graph.blend_spaces_2d[st.blend_2d]
            var lead2d = self.leader if self.leader >= 0 else space2d.samples[0].clip
            var phase2d = self.phase
            if extra > 0:
                ref track2d = self.tracks[lead2d]
                var seg_len2d = self._blended_segment_length_2d(st.blend_2d, lead2d, Int(phase2d))
                phase2d = wrap_time(phase2d + extra * self.rate / seg_len2d, Float32(track2d.markers()))
            var total2d = Float32(0)
            for index in range(len(space2d.samples)):
                var w = self.weights[index] if index < len(self.weights) else Float32(0)
                if w <= 0.0001:
                    continue
                var clip = space2d.samples[index].clip
                var t = self.sample_time(clip, lead2d, phase2d, space2d.sync)
                if total2d <= 0:
                    if _sample_clip_or_compressed(self.compressed_clips, self.compressed_clip_map, model, clip, t, out):
                        self.compressed_samples_count += 1
                else:
                    if _sample_clip_or_compressed(self.compressed_clips, self.compressed_clip_map, model, clip, t, self.scratch):
                        self.compressed_samples_count += 1
                    blend_into(out, self.scratch, w / (total2d + w))
                total2d += w
            if total2d <= 0:
                if _sample_clip_or_compressed(self.compressed_clips, self.compressed_clip_map, model, lead2d, 0, out):
                    self.compressed_samples_count += 1
            return

        ref space = self.graph.blend_spaces[st.blend]
        var lead = self.leader if self.leader >= 0 else space.samples[0].clip
        var phase = self.phase
        if extra > 0:
            ref track = self.tracks[lead]
            var seg_len = self._blended_segment_length_1d(st.blend, lead, Int(phase))
            phase = wrap_time(phase + extra * self.rate / seg_len, Float32(track.markers()))
        var total = Float32(0)
        for index in range(len(space.samples)):
            var w = self.weights[index] if index < len(self.weights) else Float32(0)
            if w <= 0.0001:
                continue
            var clip = space.samples[index].clip
            var t = self.sample_time(clip, lead, phase, space.sync)
            if total <= 0:
                if _sample_clip_or_compressed(self.compressed_clips, self.compressed_clip_map, model, clip, t, out):
                    self.compressed_samples_count += 1
            else:
                if _sample_clip_or_compressed(self.compressed_clips, self.compressed_clip_map, model, clip, t, self.scratch):
                    self.compressed_samples_count += 1
                blend_into(out, self.scratch, w / (total + w))
            total += w
        if total <= 0:
            if _sample_clip_or_compressed(self.compressed_clips, self.compressed_clip_map, model, lead, 0, out):
                self.compressed_samples_count += 1

    def root_motion(mut self, model: NativeModel, restarted: Bool):
        if self.root_node < 0 or self.root_node >= self.pose.count():
            return
        ref st = self.graph.states[self.state]
        var mode = st.root_motion
        var root = self.pose.t[self.root_node]
        var root_yaw = _quat_yaw(self.pose.r[self.root_node])
        if mode == ROOT_EXTRACT and not restarted:
            var active_clip = self.clip_of_state()
            var raw_delta = Vec3()
            var raw_yaw = Float32(0.0)
            var handled = False

            if st.blend_node >= 0 and st.blend_node < len(self.graph.blend_nodes):
                var bn_rm = self._extract_blend_node_root_motion(model, st.blend_node, 0)
                if bn_rm[2]:
                    raw_delta = bn_rm[0]
                    raw_yaw = bn_rm[1]
                    handled = True
            elif active_clip >= 0 and (active_clip < len(model.animations) or active_clip < len(self.compressed_clip_map)) and st.clip >= 0:
                var extracted = _extract_root_motion_or_compressed(
                    self.compressed_clips,
                    self.compressed_clip_map,
                    model,
                    active_clip,
                    self.prev_clip_time,
                    self.clip_time,
                    self.last_looped,
                    self.root_node,
                    self.root_scratch_a,
                    self.root_scratch_b,
                )
                raw_delta = extracted[0]
                raw_yaw = extracted[1]
                handled = True
            elif st.blend_2d >= 0 and st.blend_2d < len(self.graph.blend_spaces_2d):
                ref space2d = self.graph.blend_spaces_2d[st.blend_2d]
                var lead2d = self.leader if self.leader >= 0 else (space2d.samples[0].clip if len(space2d.samples) > 0 else -1)
                if lead2d >= 0 and lead2d < len(self.tracks):
                    var sum_d = Vec3()
                    var sum_yaw = Float32(0.0)
                    var sum_w = Float32(0.0)
                    for idx in range(len(space2d.samples)):
                        var w = self.weights[idx] if idx < len(self.weights) else Float32(0.0)
                        if w <= Float32(0.0001):
                            continue
                        var clip = space2d.samples[idx].clip
                        if clip < 0 or clip >= len(model.animations):
                            continue
                        var t0 = self.sample_time(clip, lead2d, self.prev_phase, space2d.sync)
                        var t1 = self.sample_time(clip, lead2d, self.phase, space2d.sync)
                        var ext = _extract_root_motion_or_compressed(
                            self.compressed_clips, self.compressed_clip_map,
                            model, clip, t0, t1, self.last_looped, self.root_node,
                            self.root_scratch_a, self.root_scratch_b,
                        )
                        sum_d = sum_d + ext[0] * w
                        sum_yaw += ext[1] * w
                        sum_w += w
                    if sum_w > Float32(1.0e-5):
                        var inv_w = Float32(1.0) / sum_w
                        raw_delta = sum_d * inv_w
                        raw_yaw = sum_yaw * inv_w
                        handled = True
            elif st.blend >= 0 and st.blend < len(self.graph.blend_spaces):
                ref space1d = self.graph.blend_spaces[st.blend]
                var lead1d = self.leader if self.leader >= 0 else (space1d.samples[0].clip if len(space1d.samples) > 0 else -1)
                if lead1d >= 0 and lead1d < len(self.tracks):
                    var sum_d = Vec3()
                    var sum_yaw = Float32(0.0)
                    var sum_w = Float32(0.0)
                    for idx in range(len(space1d.samples)):
                        var w = self.weights[idx] if idx < len(self.weights) else Float32(0.0)
                        if w <= Float32(0.0001):
                            continue
                        var clip = space1d.samples[idx].clip
                        if clip < 0 or clip >= len(model.animations):
                            continue
                        var t0 = self.sample_time(clip, lead1d, self.prev_phase, space1d.sync)
                        var t1 = self.sample_time(clip, lead1d, self.phase, space1d.sync)
                        var ext = _extract_root_motion_or_compressed(
                            self.compressed_clips, self.compressed_clip_map,
                            model, clip, t0, t1, self.last_looped, self.root_node,
                            self.root_scratch_a, self.root_scratch_b,
                        )
                        sum_d = sum_d + ext[0] * w
                        sum_yaw += ext[1] * w
                        sum_w += w
                    if sum_w > Float32(1.0e-5):
                        var inv_w = Float32(1.0) / sum_w
                        raw_delta = sum_d * inv_w
                        raw_yaw = sum_yaw * inv_w
                        handled = True

            if not handled:
                raw_delta = root - self.last_root
                raw_yaw = _wrap_rad(root_yaw - self.last_root_yaw)

            # Weight root motion cleanly across active CrossfadeStack slots using normalized weights
            if self.crossfade.active_count() > 0:
                var nw_rm = self.crossfade.normalized_weights()
                var w_in_rm = nw_rm[0]
                var sw_rm = nw_rm[1].copy()
                var blend_d = raw_delta * w_in_rm
                var blend_y = raw_yaw * w_in_rm
                for cfi in range(len(self.crossfade.slots)):
                    if sw_rm[cfi] <= Float32(1.0e-4):
                        continue
                    var slot_rm = self._extract_state_slot_root_motion(model, cfi)
                    if slot_rm[2]:
                        blend_d = blend_d + slot_rm[0] * sw_rm[cfi]
                        blend_y += slot_rm[1] * sw_rm[cfi]
                raw_delta = blend_d
                raw_yaw = blend_y

            var dy = raw_delta.y if self.extract_vertical_root_motion else Float32(0.0)
            self.root_delta = Vec3(raw_delta.x, dy, raw_delta.z)
            self.root_yaw_delta = raw_yaw
            self.root_travel = self.root_travel + self.root_delta
        elif mode == ROOT_EXTRACT and restarted and self.crossfade.active_count() > 0:
            # On the exact restart tick of a crossfade transition, outgoing slots still contribute weighted root motion
            var nw_rm = self.crossfade.normalized_weights()
            var sw_rm = nw_rm[1].copy()
            var blend_d = Vec3()
            var blend_y = Float32(0.0)
            for cfi in range(len(self.crossfade.slots)):
                if sw_rm[cfi] <= Float32(1.0e-4):
                    continue
                var slot_rm = self._extract_state_slot_root_motion(model, cfi)
                if slot_rm[2]:
                    blend_d = blend_d + slot_rm[0] * sw_rm[cfi]
                    blend_y += slot_rm[1] * sw_rm[cfi]
            var dy = blend_d.y if self.extract_vertical_root_motion else Float32(0.0)
            self.root_delta = Vec3(blend_d.x, dy, blend_d.z)
            self.root_yaw_delta = blend_y
            self.root_travel = self.root_travel + self.root_delta
        if restarted and self.crossfade.active_count() == 0:
            self.root_travel = Vec3()
            self.root_yaw_delta = Float32(0.0)
        self.last_root = root
        self.last_root_yaw = root_yaw
        if mode == ROOT_STRIP or mode == ROOT_EXTRACT:
            var base = model.nodes[self.root_node].base_translation
            self.pose.t[self.root_node] = (
                base if self.extract_vertical_root_motion else Vec3(base.x, root.y, base.z)
            )
            if self.extract_root_yaw:
                var base_yaw = _quat_yaw(model.nodes[self.root_node].base_rotation)
                var strip_q = Quat(0.0, det_sin((base_yaw - root_yaw) * Float32(0.5)), 0.0, det_cos((base_yaw - root_yaw) * Float32(0.5)))
                self.pose.r[self.root_node] = strip_q.multiply(self.pose.r[self.root_node]).normalized()

    def update_layers(mut self, dt: Float32):
        var safe_dt = dt if isfinite(dt) else Float32(0.0)
        for index in range(len(self.graph.layers)):
            ref layer = self.graph.layers[index]
            var on = all_hold(layer.when, self.params)
            if on and len(layer.over) > 0:
                on = False
                var root_bn = (
                    self.graph.states[self.state].blend_node
                    if (self.state >= 0 and self.state < len(self.graph.states))
                    else -1
                )
                for state in layer.over:
                    if state == self.state:
                        on = True
                        break
                    for pi in range(len(self.active_state_path)):
                        if self.active_state_path[pi] == state:
                            on = True
                            break
                    if on:
                        break
                    if root_bn >= 0 and self._state_active_in_node(root_bn, state, 0):
                        on = True
                        break
            var target = Float32(0)
            if on:
                target = layer.weight
                if layer.weight_param >= 0:
                    target *= max(Float32(0), min(Float32(1), self.params[layer.weight_param]))
            var was_on = self.layers[index].on
            var w = self.layers[index].weight
            if layer.inertialize_on_toggle:
                w = target
                if (w > Float32(0.001)) != was_on:
                    self.layer_switched = True
            else:
                var step = safe_dt / max(Float32(0.001), layer.fade)
                if w < target:
                    w = min(target, w + step)
                else:
                    w = max(target, w - step)
            w = max(Float32(0.0), w)
            if w > 0 and not self.layers[index].on:
                self.layers[index].time = 0
                self.layers[index].on = True
                if layer.clip >= 0 and layer.clip < len(self.clips):
                    passed_events(self.clips[layer.clip], layer.clip, -1, 0, 0, w, self.events)
            elif w > 0:
                if layer.clip < 0 or layer.clip >= len(self.clips):
                    self.layers[index].time += safe_dt * (layer.rate if isfinite(layer.rate) else Float32(1.0))
                else:
                    ref info = self.clips[layer.clip]
                    var dur = info.duration
                    var before = self.layers[index].time
                    var rate = layer.rate if isfinite(layer.rate) else Float32(1.0)
                    var t = Float64(before) + Float64(safe_dt) * Float64(rate)
                    if not isfinite(t):
                        t = 0.0
                    var looped = 0
                    if layer.loop and isfinite(dur) and dur > Float32(0.0):
                        var d64 = Float64(dur)
                        var q_f64 = floor(t / d64)
                        if isfinite(q_f64):
                            var wrapped = t - q_f64 * d64
                            if wrapped < 0.0:
                                wrapped += d64
                            if wrapped >= d64:
                                wrapped = 0.0
                            t = wrapped
                            if q_f64 >= 0.0 and q_f64 <= 1.0e9:
                                looped = Int(q_f64)
                            elif q_f64 > 1.0e9:
                                looped = 1_000_000_000
                            else:
                                looped = 0
                        else:
                            t = 0.0
                            looped = 0
                    else:
                        var d64 = Float64(dur) if (isfinite(dur) and dur > Float32(0.0)) else 0.0
                        t = max(0.0, min(t, d64))
                    var t32 = Float32(t)
                    if layer.loop and isfinite(dur) and dur > Float32(0.0) and t32 >= dur:
                        t32 = Float32(0.0)
                    if w >= 0.5:
                        passed_events(info, layer.clip, before, t32, looped, w, self.events)
                    self.layers[index].time = t32
            if w <= 0:
                self.layers[index].on = False
            self.layers[index].weight = w

    def apply_layers(mut self, model: NativeModel, mut out: Pose, extra_dt: Float32 = Float32(0.0)):
        for index in range(len(self.graph.layers)):
            var w = self.layers[index].weight
            if w <= 0.001:
                continue
            ref layer = self.graph.layers[index]
            var l_bn = self.graph.layers[index].blend_node
            var l_add = self.graph.layers[index].additive
            var l_mask = self.graph.layers[index].mask
            if l_bn >= 0 and l_bn < len(self.graph.blend_nodes):
                var layer_t = self.layers[index].time
                self._ensure_blend_scratch(35)
                var tmp_bn = Pose()
                swap(tmp_bn, self._blend_scratch[34])
                self._evaluate_blend_node(model, l_bn, extra_dt, tmp_bn, 0, layer_t)
                if l_add:
                    if index < len(self.layer_refs) and self.layer_refs[index].count() == len(model.nodes):
                        if l_mask >= 0:
                            add_additive(out, tmp_bn, self.layer_refs[index], self.masks[l_mask], w)
                        else:
                            add_additive(out, tmp_bn, self.layer_refs[index], self.all_nodes, w)
                    else:
                        var ref_bn = Pose()
                        swap(ref_bn, self._blend_scratch[35])
                        ref_bn.rest(model)
                        if l_mask >= 0:
                            add_additive(out, tmp_bn, ref_bn, self.masks[l_mask], w)
                        else:
                            add_additive(out, tmp_bn, ref_bn, self.all_nodes, w)
                        swap(ref_bn, self._blend_scratch[35])
                elif l_mask >= 0:
                    blend_masked(out, tmp_bn, self.masks[l_mask], w)
                else:
                    blend_masked(out, tmp_bn, self.all_nodes, w)
                swap(tmp_bn, self._blend_scratch[34])
                continue
            if layer.clip < 0 or layer.clip >= len(self.clips):
                continue
            var sample_t = self.layers[index].time
            if extra_dt > Float32(0.0):
                var rate = layer.rate if isfinite(layer.rate) else Float32(1.0)
                var dur = self.clips[layer.clip].duration
                sample_t += extra_dt * rate
                if layer.loop and dur > Float32(1.0e-5):
                    sample_t = wrap_time(sample_t, dur)
                else:
                    sample_t = max(Float32(0.0), min(sample_t, dur))
            if _sample_clip_or_compressed(self.compressed_clips, self.compressed_clip_map, model, layer.clip, sample_t, self.scratch):
                self.compressed_samples_count += 1
            if layer.additive:
                if index < len(self.layer_refs) and self.layer_refs[index].count() == len(model.nodes):
                    if layer.mask >= 0:
                        add_additive(out, self.scratch, self.layer_refs[index], self.masks[layer.mask], w)
                    else:
                        add_additive(out, self.scratch, self.layer_refs[index], self.all_nodes, w)
                else:
                    if _sample_clip_or_compressed(self.compressed_clips, self.compressed_clip_map, model, layer.clip, layer.reference_time, self.reference):
                        self.compressed_samples_count += 1
                    if layer.mask >= 0:
                        add_additive(out, self.scratch, self.reference, self.masks[layer.mask], w)
                    else:
                        add_additive(out, self.scratch, self.reference, self.all_nodes, w)
            elif layer.mask >= 0:
                blend_masked(out, self.scratch, self.masks[layer.mask], w)
            else:
                blend_masked(out, self.scratch, self.all_nodes, w)

    def layer_cover(self, mut cover: List[Float32], count: Int, skip: Int = -1):
        """For each node, the share of the pose the override layers that play
        now have written (0: the state's own pose, 1: all a layer's)."""
        if len(cover) != count:
            cover = List[Float32](length=count, fill=0)
        else:
            for index in range(count):
                cover[index] = 0
        for index in range(len(self.graph.layers)):
            var w = self.layers[index].weight
            ref layer = self.graph.layers[index]
            if w <= 0.001 or layer.additive or index == skip:
                continue
            if layer.mask >= 0:
                for node in range(min(count, len(self.masks[layer.mask]))):
                    var m = min(Float32(1), self.masks[layer.mask][node] * w)
                    if m > 0:
                        cover[node] = 1.0 - (1.0 - cover[node]) * (1.0 - m)
            else:
                for node in range(count):
                    cover[node] = 1.0 - (1.0 - cover[node]) * (1.0 - min(Float32(1), w))

    def add_additive_again(mut self, model: NativeModel, share: Float32):
        """Applies active additive layers onto `self.pose` again at `share` of their weight."""
        if share <= 0.001:
            return
        for index in range(len(self.graph.layers)):
            var w = self.layers[index].weight * share
            if w <= 0.001 or not self.graph.layers[index].additive:
                continue
            # Evaluating a blend node borrows all of `self`, so keep the layer's fields by value.
            var blend_node = self.graph.layers[index].blend_node
            var clip = self.graph.layers[index].clip
            var mask = self.graph.layers[index].mask
            var reference_time = self.graph.layers[index].reference_time
            if blend_node >= 0 and blend_node < len(self.graph.blend_nodes):
                var sc = Pose()
                swap(sc, self.scratch)
                self._evaluate_blend_node(model, blend_node, Float32(0.0), sc, 0, self.layers[index].time)
                swap(sc, self.scratch)
            else:
                if _sample_clip_or_compressed(self.compressed_clips, self.compressed_clip_map, model, clip, self.layers[index].time, self.scratch):
                    self.compressed_samples_count += 1
            if index < len(self.layer_refs) and self.layer_refs[index].count() == len(model.nodes):
                if mask >= 0:
                    add_additive(self.pose, self.scratch, self.layer_refs[index], self.masks[mask], w)
                else:
                    add_additive(self.pose, self.scratch, self.layer_refs[index], self.all_nodes, w)
            else:
                if _sample_clip_or_compressed(self.compressed_clips, self.compressed_clip_map, model, clip, reference_time, self.reference):
                    self.compressed_samples_count += 1
                if mask >= 0:
                    add_additive(self.pose, self.scratch, self.reference, self.masks[mask], w)
                else:
                    add_additive(self.pose, self.scratch, self.reference, self.all_nodes, w)

    def write(self, mut model: NativeModel):
        write_pose(model, self.pose)

    def apply_to_skeleton(self, mut skel: SkeletonInstance, model: NativeModel):
        """Applies `self.pose` into `skel` without mutating the shared `NativeModel`."""
        skel.apply_pose(self.pose, model)

    def apply_layers_to_skeleton(
        mut self,
        mut skel: SkeletonInstance,
        model: NativeModel,
        handle: Int = -1,
        dt: Float32 = Float32(0.0),
        advance_layers: Bool = False,
    ):
        """Blends active upper-body / masked / additive `Animator.layers` directly onto
        `skel.pose` without clobbering unmasked base locomotion bones (e.g. from `MmController` /
        `MotionMatchingComponent`), then recomputes global & skinning matrices."""
        if not self.configured() or len(self.graph.layers) == 0 or len(model.nodes) == 0:
            return
        var eff_handle = handle if handle >= 0 else self.handle
        self.bind(model, eff_handle)
        if advance_layers and isfinite(dt) and dt > Float32(0.0):
            self.update_layers(dt)
        var any_active = False
        for i in range(len(self.layers)):
            if self.layers[i].weight > Float32(0.001):
                any_active = True
                break
        if not any_active:
            return
        skel.ensure_topology(model)
        var out = Pose()
        swap(out, skel.pose)
        self.apply_layers(model, out, Float32(0.0))
        swap(out, skel.pose)
        skel.update_matrices(model)
