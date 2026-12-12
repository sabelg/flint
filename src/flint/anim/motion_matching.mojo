"""3D Z-Score Normalized + SIMD8 SoA + 64-Frame AABB Chunked Motion Matching (`flint.anim.motion_matching`).

Upgrades in Flint v4 (100% backward-compatible with `NeonDrift` & v3 callers):
1. Extended `MotionFeature` with 3D `hip_vel`, `ang_vel`, and discrete `stance_tag`
   (`0=ground`, `1=hover/gerwalk`, `2=air/space`, `3=melee`, `-1=any`).
2. `finalize_and_normalize`: computes per-channel mean `mu_d` & std `sigma_d`
   (z-score standardization), encodes scalar trajectory facing angles as unit 2D
   `(cos, sin)` pairs (eliminating `floor` wraps and +-pi discontinuities), packs
   transposed 8-wide `SIMD[DType.float32, 8]` SoA feature columns, and builds
   64-frame AABB `(min, max)` chunk headers for exact branch-and-bound pruning.
3. Stateful `query_inertial` preventing same-frame micro-freeze (`exclude_window`)
   and ping-pong clip thrashing (`continuing_bias`).
4. `bake_clip_features` automatic indexer extracting local-frame trajectory, foot,
   and root/hip linear & angular velocity features from `NativeModel` animations.
"""
from std.collections import Dict, List
from std.math import sqrt, min, max, abs, floor, isfinite
from flint.core.detmath import det_sin, det_cos, det_atan2, PI
from flint.core.math import Vec3, Quat
from flint.assets.model import NativeModel
from flint.anim.animator import Animator
from flint.anim.inertialize import spring_damper_exact_f32, spring_damper_exact_vec3
from flint.anim.mm_controller import MmController, MmInput
from flint.anim.pose import Pose, SkeletonInstance, sample_pose, det_quat_to_scaled_angle
from flint.ecs.world import Component, STORAGE_TABLE, comp_hash64

comptime MM_BACKEND_SIMD8_DB: Int = 0
comptime MM_BACKEND_LMM: Int = 1
comptime MM_BACKEND_MM_DB: Int = 2

comptime STANCE_ANY: Int = -1
comptime STANCE_GROUND: Int = 0
comptime STANCE_HOVER_GERWALK: Int = 1
comptime STANCE_AIR_SPACE: Int = 2
comptime STANCE_MELEE: Int = 3

comptime MM_LANES: Int = 8
comptime MM_CHUNK_SIZE: Int = 64
comptime MM_DIM: Int = 33
comptime MM_F8 = SIMD[DType.float32, MM_LANES]


@always_inline
def _wrap_angle_diff(a: Float32, b: Float32) -> Float32:
    comptime TAU_F32: Float32 = 6.28318530717958647692
    var d = a - b
    return abs(d - floor((d + PI) / TAU_F32) * TAU_F32)


@always_inline
def _wrap_signed_angle(a: Float32) -> Float32:
    comptime TAU_F32: Float32 = 6.28318530717958647692
    return a - floor((a + PI) / TAU_F32) * TAU_F32


struct MotionFeature(Copyable, ImplicitlyCopyable, Movable):
    var traj_pos_200: Vec3
    var traj_pos_400: Vec3
    var traj_pos_800: Vec3
    var traj_facing_200: Float32
    var traj_facing_400: Float32
    var traj_facing_800: Float32
    var left_foot_pos: Vec3
    var left_foot_vel: Vec3
    var right_foot_pos: Vec3
    var right_foot_vel: Vec3
    var hip_vel: Vec3
    var ang_vel: Vec3
    var stance_tag: Int

    def __init__(out self):
        self.traj_pos_200 = Vec3(0, 0, 0.2)
        self.traj_pos_400 = Vec3(0, 0, 0.4)
        self.traj_pos_800 = Vec3(0, 0, 0.8)
        self.traj_facing_200 = 0.0
        self.traj_facing_400 = 0.0
        self.traj_facing_800 = 0.0
        self.left_foot_pos = Vec3(-0.15, 0.0, 0.0)
        self.left_foot_vel = Vec3()
        self.right_foot_pos = Vec3(0.15, 0.0, 0.0)
        self.right_foot_vel = Vec3()
        self.hip_vel = Vec3()
        self.ang_vel = Vec3()
        self.stance_tag = STANCE_GROUND


@always_inline
def _safe_mm_f32(v: Float32) -> Float32:
    return v if isfinite(v) else Float32(0.0)


@always_inline
def _safe_mm_vec3(v: Vec3) -> Vec3:
    return Vec3(_safe_mm_f32(v.x), _safe_mm_f32(v.y), _safe_mm_f32(v.z))


@always_inline
def _extract_raw_channels(f: MotionFeature, mut out: Array[Float32, MM_DIM]):
    """Flattens a `MotionFeature` into 33 continuous channels, converting facing
    angles into unit 2D `(cos, sin)` vectors."""
    out[0] = _safe_mm_f32(f.traj_pos_200.x)
    out[1] = _safe_mm_f32(f.traj_pos_200.y)
    out[2] = _safe_mm_f32(f.traj_pos_200.z)
    out[3] = _safe_mm_f32(f.traj_pos_400.x)
    out[4] = _safe_mm_f32(f.traj_pos_400.y)
    out[5] = _safe_mm_f32(f.traj_pos_400.z)
    out[6] = _safe_mm_f32(f.traj_pos_800.x)
    out[7] = _safe_mm_f32(f.traj_pos_800.y)
    out[8] = _safe_mm_f32(f.traj_pos_800.z)
    var f200 = _safe_mm_f32(f.traj_facing_200)
    var f400 = _safe_mm_f32(f.traj_facing_400)
    var f800 = _safe_mm_f32(f.traj_facing_800)
    out[9] = det_cos(f200)
    out[10] = det_sin(f200)
    out[11] = det_cos(f400)
    out[12] = det_sin(f400)
    out[13] = det_cos(f800)
    out[14] = det_sin(f800)
    out[15] = _safe_mm_f32(f.left_foot_pos.x)
    out[16] = _safe_mm_f32(f.left_foot_pos.y)
    out[17] = _safe_mm_f32(f.left_foot_pos.z)
    out[18] = _safe_mm_f32(f.left_foot_vel.x)
    out[19] = _safe_mm_f32(f.left_foot_vel.y)
    out[20] = _safe_mm_f32(f.left_foot_vel.z)
    out[21] = _safe_mm_f32(f.right_foot_pos.x)
    out[22] = _safe_mm_f32(f.right_foot_pos.y)
    out[23] = _safe_mm_f32(f.right_foot_pos.z)
    out[24] = _safe_mm_f32(f.right_foot_vel.x)
    out[25] = _safe_mm_f32(f.right_foot_vel.y)
    out[26] = _safe_mm_f32(f.right_foot_vel.z)
    out[27] = _safe_mm_f32(f.hip_vel.x)
    out[28] = _safe_mm_f32(f.hip_vel.y)
    out[29] = _safe_mm_f32(f.hip_vel.z)
    out[30] = _safe_mm_f32(f.ang_vel.x)
    out[31] = _safe_mm_f32(f.ang_vel.y)
    out[32] = _safe_mm_f32(f.ang_vel.z)


struct MotionFrame(Copyable, ImplicitlyCopyable, Movable):
    var clip_index: Int
    var frame_index: Int
    var time_seconds: Float32
    var feature: MotionFeature

    def __init__(out self, clip: Int = 0, frame: Int = 0, time_s: Float32 = 0.0, feature: MotionFeature = MotionFeature()):
        self.clip_index = clip
        self.frame_index = frame
        self.time_seconds = time_s
        self.feature = feature


@fieldwise_init
struct _ClipFrameSpan(Copyable, ImplicitlyCopyable, Movable):
    var start_idx: Int
    var count: Int
    var first_time: Float32
    var inv_dt: Float32
    var uniform: Bool


struct MotionDatabase(Copyable, Movable):
    var frames: List[MotionFrame]
    var weight_pos: Float32
    var weight_facing: Float32
    var weight_feet: Float32
    var weight_vel: Float32
    var weight_ang_vel: Float32
    var stance_mismatch_cost: Float32

    # Finalized Z-Score + SIMD8 SoA + 64-Frame AABB acceleration structures
    var is_finalized: Bool
    var padded_count: Int
    var means: List[Float32]
    var stds: List[Float32]
    var scales: List[Float32]
    var soa_features: List[Float32]
    var chunk_mins: List[Float32]
    var chunk_maxs: List[Float32]
    var chunk_starts: List[Int]
    var chunk_ends: List[Int]
    var chunk_stance_masks: List[UInt32]
    # O(1) indexed clip-time continuation lookup (clip_index -> frame span)
    var clip_spans: Dict[Int, _ClipFrameSpan]

    def __init__(out self):
        self.frames = List[MotionFrame]()
        self.weight_pos = 1.0
        self.weight_facing = 0.65
        self.weight_feet = 0.85
        self.weight_vel = 0.75
        self.weight_ang_vel = 0.50
        self.stance_mismatch_cost = 100.0
        self.is_finalized = False
        self.padded_count = 0
        self.means = List[Float32]()
        self.stds = List[Float32]()
        self.scales = List[Float32]()
        self.soa_features = List[Float32]()
        self.chunk_mins = List[Float32]()
        self.chunk_maxs = List[Float32]()
        self.chunk_starts = List[Int]()
        self.chunk_ends = List[Int]()
        self.chunk_stance_masks = List[UInt32]()
        self.clip_spans = Dict[Int, _ClipFrameSpan]()

    def add_frame(mut self, clip: Int, frame: Int, time_s: Float32, feature: MotionFeature):
        var clean = feature
        clean.traj_pos_200 = _safe_mm_vec3(clean.traj_pos_200)
        clean.traj_pos_400 = _safe_mm_vec3(clean.traj_pos_400)
        clean.traj_pos_800 = _safe_mm_vec3(clean.traj_pos_800)
        clean.traj_facing_200 = _safe_mm_f32(clean.traj_facing_200)
        clean.traj_facing_400 = _safe_mm_f32(clean.traj_facing_400)
        clean.traj_facing_800 = _safe_mm_f32(clean.traj_facing_800)
        clean.left_foot_pos = _safe_mm_vec3(clean.left_foot_pos)
        clean.left_foot_vel = _safe_mm_vec3(clean.left_foot_vel)
        clean.right_foot_pos = _safe_mm_vec3(clean.right_foot_pos)
        clean.right_foot_vel = _safe_mm_vec3(clean.right_foot_vel)
        clean.hip_vel = _safe_mm_vec3(clean.hip_vel)
        clean.ang_vel = _safe_mm_vec3(clean.ang_vel)
        self.frames.append(MotionFrame(clip, frame, _safe_mm_f32(time_s), clean))
        self.is_finalized = False

    def count(self) -> Int:
        return len(self.frames)

    def chunk_count(self) -> Int:
        return len(self.chunk_starts)

    def _channel_weights(self, mut w_out: Array[Float32, MM_DIM]):
        for d in range(9):
            w_out[d] = self.weight_pos
        for d in range(9, 15):
            w_out[d] = self.weight_facing
        for d in range(15, 18):
            w_out[d] = self.weight_feet
        for d in range(18, 21):
            w_out[d] = self.weight_feet * Float32(0.1)
        for d in range(21, 24):
            w_out[d] = self.weight_feet
        for d in range(24, 27):
            w_out[d] = self.weight_feet * Float32(0.1)
        for d in range(27, 30):
            w_out[d] = self.weight_vel
        for d in range(30, 33):
            w_out[d] = self.weight_ang_vel

    def finalize_and_normalize(mut self):
        """Computes per-channel mean `mu_d` & std `sigma_d` (z-score standardization),
        converts facing angles to unit 2D `(cos, sin)` pairs, packs transposed 8-wide
        `SIMD[DType.float32, 8]` SoA columns, and builds 64-frame AABB chunk headers."""
        var n = len(self.frames)
        if n == 0:
            self.is_finalized = False
            self.padded_count = 0
            self.chunk_starts.clear()
            self.chunk_ends.clear()
            return

        self.means = List[Float32](length=MM_DIM, fill=0.0)
        self.stds = List[Float32](length=MM_DIM, fill=1.0)
        self.scales = List[Float32](length=MM_DIM, fill=1.0)

        var raw_flat = List[Float32](length=n * MM_DIM, fill=0.0)
        var tmp = Array[Float32, MM_DIM](fill=0.0)
        var means64 = Array[Float64, MM_DIM](fill=0.0)

        for i in range(n):
            _extract_raw_channels(self.frames[i].feature, tmp)
            var base = i * MM_DIM
            for d in range(MM_DIM):
                var v = tmp[d] if isfinite(tmp[d]) else Float32(0.0)
                raw_flat[base + d] = v
                means64[d] += Float64(v)

        var inv_n64 = 1.0 / Float64(n)
        for d in range(MM_DIM):
            means64[d] *= inv_n64
            self.means[d] = Float32(means64[d]) if isfinite(means64[d]) else Float32(0.0)

        var vars_acc64 = Array[Float64, MM_DIM](fill=0.0)
        for i in range(n):
            var base = i * MM_DIM
            for d in range(MM_DIM):
                var diff64 = Float64(raw_flat[base + d]) - means64[d]
                vars_acc64[d] += diff64 * diff64
        var stds64 = Array[Float64, MM_DIM](fill=1.0)
        for d in range(MM_DIM):
            var s64 = sqrt(vars_acc64[d] * inv_n64)
            stds64[d] = s64 if isfinite(s64) else 1.0
            self.stds[d] = Float32(stds64[d])

        # Pool 3D vector group standard deviations so flat axes (e.g. y=0 on flat ground)
        # share their 3D feature group's physical scale instead of amplifying noise.
        var vec_groups: Array[Int, 9] = [0, 3, 6, 15, 18, 21, 24, 27, 30]
        for g_idx in range(9):
            var d0 = vec_groups[g_idx]
            var rms64 = sqrt(
                (stds64[d0] * stds64[d0] + stds64[d0 + 1] * stds64[d0 + 1] + stds64[d0 + 2] * stds64[d0 + 2])
                * (1.0 / 3.0)
            )
            var safe_s64 = max(0.10, rms64 if isfinite(rms64) else 0.10)
            stds64[d0] = max(stds64[d0], safe_s64)
            stds64[d0 + 1] = max(stds64[d0 + 1], safe_s64)
            stds64[d0 + 2] = max(stds64[d0 + 2], safe_s64)
            self.stds[d0] = Float32(stds64[d0])
            self.stds[d0 + 1] = Float32(stds64[d0 + 1])
            self.stds[d0 + 2] = Float32(stds64[d0 + 2])

        # Unit 2D `(cos, sin)` pairs are already dimensionless on S^1; floor std at 0.35
        for p_idx in range(3):
            var dc = 9 + p_idx * 2
            var pair_rms64 = sqrt((stds64[dc] * stds64[dc] + stds64[dc + 1] * stds64[dc + 1]) * 0.5)
            var safe_cs64 = max(0.35, pair_rms64 if isfinite(pair_rms64) else 0.35)
            stds64[dc] = max(stds64[dc], safe_cs64)
            stds64[dc + 1] = max(stds64[dc + 1], safe_cs64)
            self.stds[dc] = Float32(stds64[dc])
            self.stds[dc + 1] = Float32(stds64[dc + 1])

        var w_chan = Array[Float32, MM_DIM](fill=1.0)
        self._channel_weights(w_chan)
        for d in range(MM_DIM):
            var sc64 = sqrt(max(0.0, Float64(w_chan[d]))) / max(0.05, stds64[d])
            self.scales[d] = Float32(sc64) if isfinite(sc64) else Float32(1.0)

        # Pack transposed 8-wide SIMD SoA layout: `[num_groups][MM_DIM][8]`
        var num_groups = (n + MM_LANES - 1) // MM_LANES
        self.padded_count = num_groups * MM_LANES
        self.soa_features = List[Float32](length=num_groups * MM_DIM * MM_LANES, fill=0.0)

        for g in range(num_groups):
            var g_frame0 = g * MM_LANES
            var g_soa_base = g * MM_DIM * MM_LANES
            for lane in range(MM_LANES):
                var frame_i = g_frame0 + lane
                if frame_i < n:
                    var raw_base = frame_i * MM_DIM
                    for d in range(MM_DIM):
                        var z = (raw_flat[raw_base + d] - self.means[d]) * self.scales[d]
                        self.soa_features[g_soa_base + d * MM_LANES + lane] = z
                else:
                    # Replicate last valid frame in tail lanes (masked out during reduction)
                    var raw_base = (n - 1) * MM_DIM
                    for d in range(MM_DIM):
                        var z = (raw_flat[raw_base + d] - self.means[d]) * self.scales[d]
                        self.soa_features[g_soa_base + d * MM_LANES + lane] = z

        # Build 64-frame AABB `(min, max)` chunk headers + stance bitmasks
        var num_chunks = (n + MM_CHUNK_SIZE - 1) // MM_CHUNK_SIZE
        self.chunk_mins = List[Float32](length=num_chunks * MM_DIM, fill=Float32(1.0e30))
        self.chunk_maxs = List[Float32](length=num_chunks * MM_DIM, fill=Float32(-1.0e30))
        self.chunk_starts = List[Int](capacity=num_chunks)
        self.chunk_ends = List[Int](capacity=num_chunks)
        self.chunk_stance_masks = List[UInt32](length=num_chunks, fill=0)

        for c in range(num_chunks):
            var c_start = c * MM_CHUNK_SIZE
            var c_end = min(n, c_start + MM_CHUNK_SIZE)
            self.chunk_starts.append(c_start)
            self.chunk_ends.append(c_end)
            var c_base = c * MM_DIM
            var mask = UInt32(0)
            for i in range(c_start, c_end):
                var tag = self.frames[i].feature.stance_tag
                if tag >= 0 and tag < 32:
                    mask |= UInt32(1) << UInt32(tag)
                var g = i // MM_LANES
                var lane = i & (MM_LANES - 1)
                var g_soa_base = g * MM_DIM * MM_LANES
                for d in range(MM_DIM):
                    var val = self.soa_features[g_soa_base + d * MM_LANES + lane]
                    if val < self.chunk_mins[c_base + d]:
                        self.chunk_mins[c_base + d] = val
                    if val > self.chunk_maxs[c_base + d]:
                        self.chunk_maxs[c_base + d] = val
            self.chunk_stance_masks[c] = mask

        # Build O(1) indexed clip-time continuation table for contiguous clips
        self.clip_spans.clear()
        var i_span = 0
        while i_span < n:
            var c_id = self.frames[i_span].clip_index
            var start_i = i_span
            while i_span < n and self.frames[i_span].clip_index == c_id:
                i_span += 1
            var cnt = i_span - start_i
            if c_id in self.clip_spans:
                # Non-contiguous clip segments: mark non-uniform so binary/fallback handles it
                try:
                    var prev_sp = self.clip_spans[c_id]
                    prev_sp.uniform = False
                    self.clip_spans[c_id] = prev_sp
                except:
                    pass
            else:
                var t0 = self.frames[start_i].time_seconds
                var inv_dt = Float32(0.0)
                var is_unif = cnt >= 2
                if cnt >= 2:
                    var dt0 = self.frames[start_i + 1].time_seconds - t0
                    if dt0 > Float32(1.0e-5):
                        inv_dt = Float32(1.0) / dt0
                        for k in range(start_i + 1, start_i + cnt):
                            var expected = t0 + Float32(k - start_i) * dt0
                            if abs(self.frames[k].time_seconds - expected) > dt0 * Float32(0.25):
                                is_unif = False
                                break
                    else:
                        is_unif = False
                self.clip_spans[c_id] = _ClipFrameSpan(start_i, cnt, t0, inv_dt, is_unif)

        self.is_finalized = True

    @always_inline
    def _normalize_query(self, query: MotionFeature, mut q_norm: Array[Float32, MM_DIM]):
        var raw = Array[Float32, MM_DIM](fill=0.0)
        _extract_raw_channels(query, raw)
        for d in range(MM_DIM):
            q_norm[d] = (raw[d] - self.means[d]) * self.scales[d]

    @always_inline
    def _chunk_lower_bound(self, chunk_idx: Int, q_norm: Array[Float32, MM_DIM], query_stance: Int) -> Float32:
        var lb = Float32(0.0)
        if query_stance >= 0 and query_stance < 32:
            var bit = UInt32(1) << UInt32(query_stance)
            if (self.chunk_stance_masks[chunk_idx] & bit) == UInt32(0):
                lb += self.stance_mismatch_cost
        var c_base = chunk_idx * MM_DIM
        var min_ptr = self.chunk_mins.unsafe_ptr()
        var max_ptr = self.chunk_maxs.unsafe_ptr()
        for d in range(MM_DIM):
            var qv = q_norm[d]
            var lo = min_ptr[unsafe_offset=c_base + d]
            var hi = max_ptr[unsafe_offset=c_base + d]
            var below = lo - qv
            var above = qv - hi
            var excess = max(Float32(0.0), max(below, above))
            lb += excess * excess
        return lb

    def raw_cost_terms(self, f: MotionFeature, query: MotionFeature) -> Array[Float32, 6]:
        var d_p200 = (f.traj_pos_200 - query.traj_pos_200).length_squared()
        var d_p400 = (f.traj_pos_400 - query.traj_pos_400).length_squared()
        var d_p800 = (f.traj_pos_800 - query.traj_pos_800).length_squared()
        var pos_cost = (d_p200 + d_p400 + d_p800) * self.weight_pos

        var d_f200 = _wrap_angle_diff(f.traj_facing_200, query.traj_facing_200)
        var d_f400 = _wrap_angle_diff(f.traj_facing_400, query.traj_facing_400)
        var d_f800 = _wrap_angle_diff(f.traj_facing_800, query.traj_facing_800)
        var facing_cost = (d_f200 * d_f200 + d_f400 * d_f400 + d_f800 * d_f800) * self.weight_facing

        var d_lf = (f.left_foot_pos - query.left_foot_pos).length_squared()
        var d_rf = (f.right_foot_pos - query.right_foot_pos).length_squared()
        var d_lfv = (f.left_foot_vel - query.left_foot_vel).length_squared()
        var d_rfv = (f.right_foot_vel - query.right_foot_vel).length_squared()
        var feet_cost = (d_lf + d_rf + (d_lfv + d_rfv) * Float32(0.1)) * self.weight_feet

        var vel_cost = (f.hip_vel - query.hip_vel).length_squared() * self.weight_vel
        var ang_cost = (f.ang_vel - query.ang_vel).length_squared() * self.weight_ang_vel
        var stance_cost = Float32(0.0)
        if query.stance_tag >= 0 and f.stance_tag != query.stance_tag:
            stance_cost = self.stance_mismatch_cost
        return [pos_cost, facing_cost, feet_cost, vel_cost, ang_cost, stance_cost]

    def _raw_frame_cost(self, f: MotionFeature, query: MotionFeature) -> Float32:
        var terms = self.raw_cost_terms(f, query)
        return terms[0] + terms[1] + terms[2] + terms[3] + terms[4] + terms[5]

    def _eval_chunk_simd8(
        self,
        chunk_idx: Int,
        q_norm: Array[Float32, MM_DIM],
        query_stance: Int,
        cur_clip: Int,
        cur_time: Float32,
        cont_idx: Int,
        continuing_bias: Float32,
        exclude_window: Float32,
        mut best_idx: Int,
        mut best_cost: Float32,
    ):
        var c_start = self.chunk_starts[chunk_idx]
        var c_end = self.chunk_ends[chunk_idx]
        var g_start = c_start // MM_LANES
        var g_end = (c_end + MM_LANES - 1) // MM_LANES
        var soa_ptr = self.soa_features.unsafe_ptr()

        for g in range(g_start, g_end):
            var g_soa_base = g * MM_DIM * MM_LANES
            var acc = MM_F8(0.0)
            for d in range(MM_DIM):
                var col = soa_ptr.unsafe_load[width=MM_LANES](g_soa_base + d * MM_LANES)
                var diff = col - MM_F8(q_norm[d])
                acc += diff * diff

            var frame0 = g * MM_LANES
            comptime for lane in range(MM_LANES):
                var idx = frame0 + lane
                if idx >= c_start and idx < c_end:
                    if not self.excludes_frame(idx, cur_clip, cur_time, cont_idx, exclude_window):
                        var cost = acc[lane]
                        if query_stance >= 0 and self.frames[idx].feature.stance_tag != query_stance:
                            cost += self.stance_mismatch_cost
                        if idx == cont_idx:
                            cost -= continuing_bias
                        if cost < best_cost:
                            best_cost = cost
                            best_idx = idx

    def count_pruned_chunks(self, query: MotionFeature) -> Int:
        """Returns how many 64-frame chunks AABB branch-and-bound prunes for `query`."""
        if not self.is_finalized or len(self.chunk_starts) <= 1:
            return 0
        var q_norm = Array[Float32, MM_DIM](fill=0.0)
        self._normalize_query(query, q_norm)

        # Find chunk with smallest lower bound first so upper bound tightens immediately
        var num_chunks = len(self.chunk_starts)
        var seed_chunk = 0
        var min_lb = self._chunk_lower_bound(0, q_norm, query.stance_tag)
        for c in range(1, num_chunks):
            var lb = self._chunk_lower_bound(c, q_norm, query.stance_tag)
            if lb < min_lb:
                min_lb = lb
                seed_chunk = c

        var best_idx = 0
        var best_cost = Float32(1.0e30)
        self._eval_chunk_simd8(seed_chunk, q_norm, query.stance_tag, -1, 0.0, -1, 0.0, 0.0, best_idx, best_cost)

        var pruned = 0
        for c in range(num_chunks):
            if c == seed_chunk:
                continue
            var lb = self._chunk_lower_bound(c, q_norm, query.stance_tag)
            if lb >= best_cost:
                pruned += 1
            else:
                self._eval_chunk_simd8(c, q_norm, query.stance_tag, -1, 0.0, -1, 0.0, 0.0, best_idx, best_cost)
        return pruned

    def find_best_match(self, query: MotionFeature) -> Tuple[Int, Float32, Float32]:
        """Finds closest feature match in database. Returns `(clip_index, time_seconds, cost)`."""
        var n = len(self.frames)
        if n == 0:
            return (-1, Float32(0.0), Float32(1.0e30))

        if self.is_finalized and len(self.chunk_starts) > 0:
            var q_norm = Array[Float32, MM_DIM](fill=0.0)
            self._normalize_query(query, q_norm)

            var num_chunks = len(self.chunk_starts)
            var seed_chunk = 0
            var min_lb = self._chunk_lower_bound(0, q_norm, query.stance_tag)
            for c in range(1, num_chunks):
                var lb = self._chunk_lower_bound(c, q_norm, query.stance_tag)
                if lb < min_lb:
                    min_lb = lb
                    seed_chunk = c

            var best_idx = 0
            var best_cost = Float32(1.0e30)
            self._eval_chunk_simd8(seed_chunk, q_norm, query.stance_tag, -1, 0.0, -1, 0.0, 0.0, best_idx, best_cost)

            for c in range(num_chunks):
                if c == seed_chunk:
                    continue
                if self._chunk_lower_bound(c, q_norm, query.stance_tag) >= best_cost:
                    continue
                self._eval_chunk_simd8(c, q_norm, query.stance_tag, -1, 0.0, -1, 0.0, 0.0, best_idx, best_cost)

            return (self.frames[best_idx].clip_index, self.frames[best_idx].time_seconds, best_cost)

        var best_clip = self.frames[0].clip_index
        var best_time = self.frames[0].time_seconds
        var best_cost = Float32(1.0e30)
        for i in range(n):
            var total_cost = self._raw_frame_cost(self.frames[i].feature, query)
            if total_cost < best_cost:
                best_cost = total_cost
                best_clip = self.frames[i].clip_index
                best_time = self.frames[i].time_seconds
        return (best_clip, best_time, best_cost)

    def continuation_frame(self, cur_clip: Int, cur_time: Float32, exclude_window: Float32) -> Int:
        """O(1) indexed clip-time continuation lookup when finalized (with O(log N)/fallback)."""
        if cur_clip < 0 or len(self.frames) == 0:
            return -1
        var nearest_dt = max(Float32(0.05), exclude_window)
        if self.is_finalized and cur_clip in self.clip_spans:
            try:
                var sp = self.clip_spans[cur_clip]
                if sp.uniform and sp.count > 0 and sp.inv_dt > Float32(0.0):
                    var est = Int(floor((cur_time - sp.first_time) * sp.inv_dt + Float32(0.5)))
                    var clamped = max(0, min(sp.count - 1, est))
                    var best_idx = -1
                    var best_dt = nearest_dt
                    var lo = max(0, clamped - 2)
                    var hi = min(sp.count - 1, clamped + 2)
                    for offset in range(lo, hi + 1):
                        var idx = sp.start_idx + offset
                        var d_abs = abs(self.frames[idx].time_seconds - cur_time)
                        if d_abs <= best_dt:
                            best_dt = d_abs
                            best_idx = idx
                    return best_idx
            except:
                pass
        var cont_idx = -1
        for i in range(len(self.frames)):
            if self.frames[i].clip_index == cur_clip:
                var dt_abs = abs(self.frames[i].time_seconds - cur_time)
                if dt_abs <= nearest_dt:
                    nearest_dt = dt_abs
                    cont_idx = i
        return cont_idx

    def excludes_frame(self, idx: Int, cur_clip: Int, cur_time: Float32, cont_idx: Int, window: Float32) -> Bool:
        return (
            cur_clip >= 0 and window > 0 and idx != cont_idx and self.frames[idx].clip_index == cur_clip
            and abs(self.frames[idx].time_seconds - cur_time) < window
        )

    def query_inertial(
        self,
        query: MotionFeature,
        cur_clip: Int,
        cur_time: Float32,
        continuing_bias: Float32 = 0.08,
        exclude_window: Float32 = 0.12,
    ) -> Int:
        """Stateful motion-matching frame index search:
        - Identifies the natural continuation frame `cont_idx` nearest `(cur_clip, cur_time)`
          and discounts its cost by `continuing_bias` to prevent ping-pong clip thrashing.
        - Excludes all other neighbouring frames in `cur_clip` within `exclude_window`
          seconds of `cur_time` so playback never micro-loops or freezes in place.
        - Accelerates evaluation via SIMD8 SoA + 64-frame AABB branch-and-bound when finalized.
        """
        var n = len(self.frames)
        if n == 0:
            return -1

        var cont_idx = self.continuation_frame(cur_clip, cur_time, exclude_window)

        if self.is_finalized and len(self.chunk_starts) > 0:
            var q_norm = Array[Float32, MM_DIM](fill=0.0)
            self._normalize_query(query, q_norm)

            var num_chunks = len(self.chunk_starts)
            var seed_chunk = (cont_idx // MM_CHUNK_SIZE) if cont_idx >= 0 else 0
            var best_idx = -1
            var best_cost = Float32(1.0e30)

            self._eval_chunk_simd8(
                seed_chunk, q_norm, query.stance_tag,
                cur_clip, cur_time, cont_idx, continuing_bias, exclude_window,
                best_idx, best_cost,
            )

            var bias_allowance = max(Float32(0.0), continuing_bias) if cont_idx >= 0 else Float32(0.0)
            for c in range(num_chunks):
                if c == seed_chunk:
                    continue
                if self._chunk_lower_bound(c, q_norm, query.stance_tag) - bias_allowance >= best_cost:
                    continue
                self._eval_chunk_simd8(
                    c, q_norm, query.stance_tag,
                    cur_clip, cur_time, cont_idx, continuing_bias, exclude_window,
                    best_idx, best_cost,
                )

            if best_idx >= 0:
                return best_idx
            return cont_idx if cont_idx >= 0 else 0

        var best_idx = -1
        var best_cost = Float32(1.0e30)
        for i in range(n):
            if self.excludes_frame(i, cur_clip, cur_time, cont_idx, exclude_window):
                continue
            var cost = self._raw_frame_cost(self.frames[i].feature, query)
            if i == cont_idx:
                cost -= continuing_bias
            if cost < best_cost:
                best_cost = cost
                best_idx = i
        if best_idx >= 0:
            return best_idx
        return cont_idx if cont_idx >= 0 else 0

    def bake_clip_features(
        mut self,
        model: NativeModel,
        clip_index: Int,
        left_foot_node: Int,
        right_foot_node: Int,
        hip_node: Int = 0,
        sample_fps: Float32 = 30.0,
        loop: Bool = True,
        stance_tag: Int = STANCE_GROUND,
    ):
        """Automatically samples `model.animations[clip_index]` at `sample_fps` and
        appends root-heading-relative `MotionFrame` entries (`traj_pos/facing` at
        `+200/+400/+800ms`, foot positions/velocities, `hip_vel`, `ang_vel`, `stance_tag`)."""
        if clip_index < 0 or clip_index >= len(model.animations) or len(model.nodes) == 0:
            return
        var dur = model.animations[clip_index].duration
        if not isfinite(dur) or dur < Float32(0.0) or not isfinite(sample_fps):
            return
        comptime MAX_BAKE_STEPS: Int = 16384
        var fps = max(Float32(1.0), sample_fps)
        var raw_steps_f64 = Float64(dur) * Float64(fps) if dur > Float32(0.0) else 1.0
        var steps: Int
        var dt: Float32
        var inv_dt: Float32
        if isfinite(raw_steps_f64) and raw_steps_f64 > Float64(MAX_BAKE_STEPS):
            steps = MAX_BAKE_STEPS
            dt = dur / Float32(steps)
            inv_dt = Float32(steps) / dur
        else:
            steps = max(1, Int(raw_steps_f64)) if dur > Float32(0.0) else 1
            dt = Float32(1.0) / fps
            inv_dt = fps

        var skel_cur = SkeletonInstance(len(model.nodes))
        var skel_fut = SkeletonInstance(len(model.nodes))
        var pose_cur = Pose(len(model.nodes))
        var pose_fut = Pose(len(model.nodes))
        var pose_0 = Pose(len(model.nodes))
        var pose_end = Pose(len(model.nodes))

        var hip = hip_node if (hip_node >= 0 and hip_node < len(model.nodes)) else 0
        sample_pose(model, clip_index, Float32(0.0), pose_0)
        sample_pose(model, clip_index, dur, pose_end)
        skel_cur.apply_pose(pose_0, model)
        skel_fut.apply_pose(pose_end, model)
        var cycle_delta = skel_fut.global_position(hip) - skel_cur.global_position(hip)

        var horizons: Array[Float32, 3] = [Float32(0.2), Float32(0.4), Float32(0.8)]

        for k in range(steps):
            var t0 = min(dur, Float32(k) * dt)
            sample_pose(model, clip_index, t0, pose_cur)
            skel_cur.apply_pose(pose_cur, model)

            var p_hip0 = skel_cur.global_position(hip)
            var q_hip0 = skel_cur.global_rotation(hip)
            var fwd0 = q_hip0.rotate(Vec3(0.0, 0.0, 1.0))
            var yaw0 = det_atan2(fwd0.x, fwd0.z) if (fwd0.x * fwd0.x + fwd0.z * fwd0.z > Float32(1.0e-8)) else Float32(0.0)
            var cy = det_cos(-yaw0)
            var sy = det_sin(-yaw0)

            var feat = MotionFeature()
            feat.stance_tag = stance_tag

            # Local foot positions at t0
            if left_foot_node >= 0 and left_foot_node < skel_cur.node_count:
                var dl = skel_cur.global_position(left_foot_node) - p_hip0
                feat.left_foot_pos = Vec3(dl.x * cy + dl.z * sy, dl.y, -dl.x * sy + dl.z * cy)
            if right_foot_node >= 0 and right_foot_node < skel_cur.node_count:
                var dr = skel_cur.global_position(right_foot_node) - p_hip0
                feat.right_foot_pos = Vec3(dr.x * cy + dr.z * sy, dr.y, -dr.x * sy + dr.z * cy)

            # Finite-difference velocities over +dt
            var t_vel = t0 + dt
            var vel_wraps = 0
            if dur > Float32(1.0e-4):
                if loop:
                    var d64 = Float64(dur)
                    var q_v = floor(Float64(t_vel) / d64)
                    if isfinite(q_v) and q_v >= 0.0:
                        t_vel = Float32(Float64(t_vel) - q_v * d64)
                        if t_vel >= dur:
                            t_vel = Float32(0.0)
                        vel_wraps = Int(min(1.0e9, q_v))
                else:
                    t_vel = min(dur, t_vel)
            else:
                t_vel = Float32(0.0)

            sample_pose(model, clip_index, t_vel, pose_fut)
            skel_fut.apply_pose(pose_fut, model)
            var wrap_shift_v = cycle_delta * Float32(vel_wraps)
            var p_hip1 = skel_fut.global_position(hip) + wrap_shift_v
            var q_hip1 = skel_fut.global_rotation(hip)

            var v_hip_w = (p_hip1 - p_hip0) * inv_dt
            feat.hip_vel = Vec3(v_hip_w.x * cy + v_hip_w.z * sy, v_hip_w.y, -v_hip_w.x * sy + v_hip_w.z * cy)

            var w_hip_w = det_quat_to_scaled_angle(q_hip1.multiply(q_hip0.conjugate())) * inv_dt
            feat.ang_vel = Vec3(w_hip_w.x * cy + w_hip_w.z * sy, w_hip_w.y, -w_hip_w.x * sy + w_hip_w.z * cy)

            if left_foot_node >= 0 and left_foot_node < skel_fut.node_count:
                var pl1 = skel_fut.global_position(left_foot_node) + wrap_shift_v - p_hip1
                var lf1 = Vec3(pl1.x * cy + pl1.z * sy, pl1.y, -pl1.x * sy + pl1.z * cy)
                feat.left_foot_vel = (lf1 - feat.left_foot_pos) * inv_dt
            if right_foot_node >= 0 and right_foot_node < skel_fut.node_count:
                var pr1 = skel_fut.global_position(right_foot_node) + wrap_shift_v - p_hip1
                var rf1 = Vec3(pr1.x * cy + pr1.z * sy, pr1.y, -pr1.x * sy + pr1.z * cy)
                feat.right_foot_vel = (rf1 - feat.right_foot_pos) * inv_dt

            # Future trajectory horizons +200ms, +400ms, +800ms
            for h_idx in range(3):
                var th = t0 + horizons[h_idx]
                var h_wraps = 0
                var extra_t = Float32(0.0)
                if dur > Float32(1.0e-4):
                    if loop:
                        var d64 = Float64(dur)
                        var q_h = floor(Float64(th) / d64)
                        if isfinite(q_h) and q_h >= 0.0:
                            th = Float32(Float64(th) - q_h * d64)
                            if th >= dur:
                                th = Float32(0.0)
                            h_wraps = Int(min(1.0e9, q_h))
                    else:
                        if th > dur:
                            extra_t = th - dur
                            th = dur
                else:
                    th = Float32(0.0)

                sample_pose(model, clip_index, th, pose_fut)
                skel_fut.apply_pose(pose_fut, model)
                var p_h = skel_fut.global_position(hip) + cycle_delta * Float32(h_wraps) + v_hip_w * extra_t
                var dp = p_h - p_hip0
                var local_p = Vec3(dp.x * cy + dp.z * sy, dp.y, -dp.x * sy + dp.z * cy)

                var q_h = skel_fut.global_rotation(hip)
                var fwd_h = q_h.rotate(Vec3(0.0, 0.0, 1.0))
                var yaw_h = det_atan2(fwd_h.x, fwd_h.z) if (fwd_h.x * fwd_h.x + fwd_h.z * fwd_h.z > Float32(1.0e-8)) else yaw0
                var rel_yaw = _wrap_signed_angle(yaw_h - yaw0)

                if h_idx == 0:
                    feat.traj_pos_200 = local_p
                    feat.traj_facing_200 = rel_yaw
                elif h_idx == 1:
                    feat.traj_pos_400 = local_p
                    feat.traj_facing_400 = rel_yaw
                else:
                    feat.traj_pos_800 = local_p
                    feat.traj_facing_800 = rel_yaw

            self.add_frame(clip_index, k, t0, feat)


# =========================================================================
# Live Runtime `MotionMatchingController` & ECS Component
# =========================================================================

@fieldwise_init
struct MotionMatchFootLock(Copyable, ImplicitlyCopyable, Movable):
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


struct MotionMatchingController(Copyable, Movable):
    """Live runtime Motion Matching locomotion controller:
    - Critically-damped spring trajectory predictor synthesizing `+200/+400/+800ms`
      local positions and facing angles from desired velocity & heading.
    - Live `SkeletonInstance` pose-feature extractor (foot positions/velocities,
      hip linear & angular velocity).
    - Configurable search cadence, cost weights, direct clip-hopping with Bollo
      quintic inertialization, and two-bone foot-contact locking."""
    var hip_node: Int
    var left_foot_node: Int
    var right_foot_node: Int
    var left_leg: MotionMatchFootLock
    var right_leg: MotionMatchFootLock
    var enable_foot_lock: Bool
    var foot_lock_speed_thresh: Float32
    var foot_lock_max_height: Float32
    var search_interval_s: Float32
    var search_timer: Float32
    var continuing_bias: Float32
    var exclude_window: Float32
    var inertial_halflife: Float32
    var vel_halflife: Float32
    var rot_halflife: Float32
    var stance_tag: Int
    var current_vel_world: Vec3
    var current_acc_world: Vec3
    var current_facing_rad: Float32
    var current_ang_vel_y: Float32
    var current_clip: Int
    var current_time: Float32
    var last_matched_frame: Int
    var last_query: MotionFeature
    var hops_count: Int
    var searches_count: Int
    var stride_warp_scale: Float32
    var _prev_hip_pos: Vec3
    var _prev_hip_yaw: Float32
    var _has_prev_pose: Bool

    def __init__(
        out self,
        hip_node: Int = 0,
        left_foot_node: Int = -1,
        right_foot_node: Int = -1,
    ):
        self.hip_node = hip_node
        self.left_foot_node = left_foot_node
        self.right_foot_node = right_foot_node
        self.left_leg = MotionMatchFootLock.make(-1, -1, left_foot_node)
        self.right_leg = MotionMatchFootLock.make(-1, -1, right_foot_node)
        self.enable_foot_lock = True
        self.foot_lock_speed_thresh = Float32(0.35)
        self.foot_lock_max_height = Float32(0.16)
        self.search_interval_s = Float32(0.08)
        self.search_timer = Float32(1.0)
        self.continuing_bias = Float32(0.08)
        self.exclude_window = Float32(0.12)
        self.inertial_halflife = Float32(0.08)
        self.vel_halflife = Float32(0.20)
        self.rot_halflife = Float32(0.16)
        self.stance_tag = STANCE_GROUND
        self.current_vel_world = Vec3()
        self.current_acc_world = Vec3()
        self.current_facing_rad = Float32(0.0)
        self.current_ang_vel_y = Float32(0.0)
        self.current_clip = -1
        self.current_time = Float32(0.0)
        self.last_matched_frame = -1
        self.last_query = MotionFeature()
        self.hops_count = 0
        self.searches_count = 0
        self.stride_warp_scale = Float32(1.0)
        self._prev_hip_pos = Vec3()
        self._prev_hip_yaw = Float32(0.0)
        self._has_prev_pose = False

    def configure_legs(
        mut self,
        l_hip: Int,
        l_knee: Int,
        l_ankle: Int,
        r_hip: Int,
        r_knee: Int,
        r_ankle: Int,
    ):
        self.left_foot_node = l_ankle
        self.right_foot_node = r_ankle
        self.left_leg = MotionMatchFootLock.make(l_hip, l_knee, l_ankle)
        self.right_leg = MotionMatchFootLock.make(r_hip, r_knee, r_ankle)

    def predict_trajectory(
        self,
        desired_vel_world: Vec3,
        desired_facing_rad: Float32,
        mut out_feature: MotionFeature,
    ):
        """Synthesizes `+200/+400/+800ms` root-local trajectory positions & facing angles
        by integrating critically damped springs (`spring_damper_exact_*`)."""
        var cur_yaw = self.current_facing_rad
        var cy = det_cos(-cur_yaw)
        var sy = det_sin(-cur_yaw)

        var sim_pos = Vec3()
        var sim_vel = self.current_vel_world
        var sim_acc = self.current_acc_world
        var sim_yaw = Float32(0.0)
        var sim_ang_v = self.current_ang_vel_y
        var target_rel_yaw = _wrap_signed_angle(desired_facing_rad - cur_yaw)

        # Integrate in 50ms substeps up to 800ms (16 steps)
        comptime SUB_DT: Float32 = 0.05
        for step_i in range(1, 17):
            var sv = spring_damper_exact_vec3(sim_vel, sim_acc, desired_vel_world, self.vel_halflife, SUB_DT)
            sim_vel = sv[0]
            sim_acc = sv[1]
            sim_pos = sim_pos + sim_vel * SUB_DT

            var sr = spring_damper_exact_f32(sim_yaw, sim_ang_v, target_rel_yaw, self.rot_halflife, SUB_DT)
            sim_yaw = sr[0]
            sim_ang_v = sr[1]

            if step_i == 4 or step_i == 8 or step_i == 16:
                var lp = Vec3(
                    sim_pos.x * cy + sim_pos.z * sy,
                    sim_pos.y,
                    -sim_pos.x * sy + sim_pos.z * cy,
                )
                var ry = _wrap_signed_angle(sim_yaw)
                if step_i == 4:
                    out_feature.traj_pos_200 = lp
                    out_feature.traj_facing_200 = ry
                elif step_i == 8:
                    out_feature.traj_pos_400 = lp
                    out_feature.traj_facing_400 = ry
                else:
                    out_feature.traj_pos_800 = lp
                    out_feature.traj_facing_800 = ry

    def extract_live_feature(
        mut self,
        skel: SkeletonInstance,
        dt: Float32,
        mut out_feature: MotionFeature,
    ):
        """Extracts root-heading-local foot positions/velocities and hip linear/angular
        velocity directly from the live `SkeletonInstance`."""
        out_feature.stance_tag = self.stance_tag
        if skel.node_count == 0:
            return
        var hip = self.hip_node if (self.hip_node >= 0 and self.hip_node < skel.node_count) else 0
        var p_hip = skel.global_position(hip)
        var q_hip = skel.global_rotation(hip)
        var fwd = q_hip.rotate(Vec3(0.0, 0.0, 1.0))
        var yaw = det_atan2(fwd.x, fwd.z) if (fwd.x * fwd.x + fwd.z * fwd.z > Float32(1.0e-8)) else Float32(0.0)
        var cy = det_cos(-yaw)
        var sy = det_sin(-yaw)
        var inv_dt = Float32(1.0) / max(Float32(1.0e-4), dt)

        if self.left_foot_node >= 0 and self.left_foot_node < skel.node_count:
            var pl = skel.global_position(self.left_foot_node) - p_hip
            var l_local = Vec3(pl.x * cy + pl.z * sy, pl.y, -pl.x * sy + pl.z * cy)
            if self.left_leg.has_prev:
                out_feature.left_foot_vel = (l_local - self.left_leg.prev_pos_model) * inv_dt
            else:
                out_feature.left_foot_vel = Vec3()
            out_feature.left_foot_pos = l_local

        if self.right_foot_node >= 0 and self.right_foot_node < skel.node_count:
            var pr = skel.global_position(self.right_foot_node) - p_hip
            var r_local = Vec3(pr.x * cy + pr.z * sy, pr.y, -pr.x * sy + pr.z * cy)
            if self.right_leg.has_prev:
                out_feature.right_foot_vel = (r_local - self.right_leg.prev_pos_model) * inv_dt
            else:
                out_feature.right_foot_vel = Vec3()
            out_feature.right_foot_pos = r_local

        var ctrl_vel_local = Vec3(
            self.current_vel_world.x * cy + self.current_vel_world.z * sy,
            self.current_vel_world.y,
            -self.current_vel_world.x * sy + self.current_vel_world.z * cy,
        )
        if self._has_prev_pose:
            var vh_w = (p_hip - self._prev_hip_pos) * inv_dt
            var vh_local = Vec3(vh_w.x * cy + vh_w.z * sy, vh_w.y, -vh_w.x * sy + vh_w.z * cy)
            out_feature.hip_vel = Vec3(
                ctrl_vel_local.x + vh_local.x,
                vh_local.y if abs(vh_local.y) > Float32(1.0e-4) else ctrl_vel_local.y,
                ctrl_vel_local.z + vh_local.z,
            )
            var dyaw = _wrap_signed_angle(yaw - self._prev_hip_yaw) * inv_dt
            out_feature.ang_vel = Vec3(Float32(0.0), self.current_ang_vel_y + dyaw, Float32(0.0))
        else:
            out_feature.hip_vel = ctrl_vel_local
            out_feature.ang_vel = Vec3(Float32(0.0), self.current_ang_vel_y, Float32(0.0))

        self._prev_hip_pos = p_hip
        self._prev_hip_yaw = yaw
        self._has_prev_pose = True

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

    def update(
        mut self,
        db: MotionDatabase,
        mut animator: Animator,
        mut skel: SkeletonInstance,
        model: NativeModel,
        handle: Int,
        desired_vel_world: Vec3,
        desired_facing_rad: Float32,
        dt: Float32,
        ground_y_model: Float32 = Float32(0.0),
        force_search: Bool = False,
        tick_animator: Bool = True,
        root_pos_world: Vec3 = Vec3(),
        root_rot_world: Quat = Quat.identity(),
        left_contact_hint: Int = -1,
        right_contact_hint: Int = -1,
    ) -> Bool:
        """Runs one live Motion Matching tick:
        1. Advances velocity/facing springs and search timer.
        2. Predicts future trajectory + extracts live skeleton pose features.
        3. Queries `MotionDatabase.query_inertial` and triggers direct clip-hopping
           with Bollo quintic inertialization inside `Animator`.
        4. Evaluates `Animator` (once, or paused re-sample on hop when `tick_animator=False`
           from ECS to prevent double-ticking!) into `skel` and applies world-space
           contact-tagged two-bone foot locking.
        Returns `True` if a clip/time hop occurred on this tick."""
        var safe_dt = max(Float32(1.0e-5), dt)
        var sv = spring_damper_exact_vec3(
            self.current_vel_world, self.current_acc_world, desired_vel_world, self.vel_halflife, safe_dt
        )
        self.current_vel_world = sv[0]
        self.current_acc_world = sv[1]

        var rel_target = _wrap_signed_angle(desired_facing_rad - self.current_facing_rad)
        var sr = spring_damper_exact_f32(Float32(0.0), self.current_ang_vel_y, rel_target, self.rot_halflife, safe_dt)
        self.current_facing_rad = _wrap_signed_angle(self.current_facing_rad + sr[0])
        self.current_ang_vel_y = sr[1]

        self.search_timer += safe_dt
        var hopped = False

        if db.count() > 0 and (force_search or self.current_clip < 0 or self.search_timer >= self.search_interval_s):
            self.search_timer = Float32(0.0)
            var query = MotionFeature()
            self.extract_live_feature(skel, safe_dt, query)
            self.predict_trajectory(desired_vel_world, desired_facing_rad, query)
            self.last_query = query

            var cont_idx = db.continuation_frame(self.current_clip, self.current_time, self.exclude_window)
            var best_idx = db.query_inertial(
                query,
                self.current_clip,
                self.current_time,
                self.continuing_bias,
                self.exclude_window,
            )
            self.searches_count += 1
            if best_idx >= 0 and best_idx < db.count():
                ref chosen = db.frames[best_idx]
                self.last_matched_frame = best_idx
                # Compute stride-warp ratio from desired horizontal speed vs matched frame speed
                var des_spd = sqrt(desired_vel_world.x * desired_vel_world.x + desired_vel_world.z * desired_vel_world.z)
                var clip_spd = sqrt(
                    chosen.feature.hip_vel.x * chosen.feature.hip_vel.x
                    + chosen.feature.hip_vel.z * chosen.feature.hip_vel.z
                )
                if clip_spd > Float32(0.25) and des_spd > Float32(0.10):
                    self.stride_warp_scale = max(Float32(0.65), min(Float32(1.45), des_spd / clip_spd))
                else:
                    self.stride_warp_scale = Float32(1.0)
                var is_hop = (
                    self.current_clip < 0
                    or best_idx != cont_idx
                    and (chosen.clip_index != self.current_clip or abs(chosen.time_seconds - self.current_time) > self.exclude_window)
                )
                if is_hop:
                    self.current_clip = chosen.clip_index
                    self.current_time = chosen.time_seconds
                    animator.request_direct_clip_hop(
                        chosen.clip_index, chosen.time_seconds, self.inertial_halflife
                    )
                    self.hops_count += 1
                    hopped = True

        if tick_animator:
            animator.update(model, handle, safe_dt)
        elif hopped:
            # Animator was already ticked by `_sys_anim_update`; re-sample the hopped pose
            # without advancing animation clocks a second time.
            animator.evaluate_paused(model, handle)

        if animator.override_active:
            self.current_clip = animator.override_clip
            self.current_time = animator.clip_time
        else:
            self.current_clip = animator.clip_of_state()
            self.current_time = animator.clip_time

        animator.apply_to_skeleton(skel, model)
        if self.enable_foot_lock:
            Self._apply_foot_lock(
                self.left_leg,
                self.foot_lock_speed_thresh,
                self.foot_lock_max_height,
                skel,
                model,
                safe_dt,
                ground_y_model,
                root_pos_world,
                root_rot_world,
                left_contact_hint,
            )
            Self._apply_foot_lock(
                self.right_leg,
                self.foot_lock_speed_thresh,
                self.foot_lock_max_height,
                skel,
                model,
                safe_dt,
                ground_y_model,
                root_pos_world,
                root_rot_world,
                right_contact_hint,
            )
        return hopped


struct MotionMatchingComponent(Component, Copyable, Movable):
    """Unified ECS Motion Matching component supporting selectable backends:
    - `MM_BACKEND_SIMD8_DB` (default): SIMD8 SoA `MotionDatabase` + `MotionMatchingController`
      driving `Animator` with Bollo quintic inertialization.
    - `MM_BACKEND_LMM` / `MM_BACKEND_MM_DB`: Holden SIGGRAPH 2020 `MmController` + `LmmNetworks`
      decompressor/stepper/projector writing directly into `SkeletonInstance`."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.anim.MotionMatchingComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE

    var backend: Int
    var controller: MotionMatchingController
    var database: MotionDatabase
    var lmm_controllers: List[MmController]  # 0 or 1 active MmController (+ optional LmmNetworks)
    var lmm_bone_to_node: List[Int]          # maps MmDatabase bone index -> NativeModel node index
    var desired_vel_world: Vec3
    var desired_facing_rad: Float32
    var ground_y_model: Float32
    var clamp_to_kcc: Bool
    var apply_stride_warp: Bool
    var enabled: Bool

    def __init__(out self):
        self.backend = MM_BACKEND_SIMD8_DB
        self.controller = MotionMatchingController()
        self.database = MotionDatabase()
        self.lmm_controllers = List[MmController]()
        self.lmm_bone_to_node = List[Int]()
        self.desired_vel_world = Vec3()
        self.desired_facing_rad = Float32(0.0)
        self.ground_y_model = Float32(0.0)
        self.clamp_to_kcc = True
        self.apply_stride_warp = True
        self.enabled = True

    def __init__(out self, *, copy: Self):
        self.backend = copy.backend
        self.controller = copy.controller.copy()
        self.database = copy.database.copy()
        self.lmm_controllers = copy.lmm_controllers.copy()
        self.lmm_bone_to_node = copy.lmm_bone_to_node.copy()
        self.desired_vel_world = copy.desired_vel_world
        self.desired_facing_rad = copy.desired_facing_rad
        self.ground_y_model = copy.ground_y_model
        self.clamp_to_kcc = copy.clamp_to_kcc
        self.apply_stride_warp = copy.apply_stride_warp
        self.enabled = copy.enabled

    def attach_mm_controller(
        mut self,
        var ctrl: MmController,
        var bone_to_node: List[Int],
        use_lmm: Bool = True,
    ):
        """Attaches an `MmController` (with or without `LmmNetworks`) as the unified backend."""
        ctrl.lmm_enabled = use_lmm and ctrl.has_networks()
        self.lmm_controllers.clear()
        self.lmm_controllers.append(ctrl^)
        self.lmm_bone_to_node = bone_to_node^
        self.backend = MM_BACKEND_LMM if use_lmm else MM_BACKEND_MM_DB

    def has_mm_controller(self) -> Bool:
        return len(self.lmm_controllers) > 0

    def step_mm_controller(
        mut self,
        mut skel: SkeletonInstance,
        model: NativeModel,
        dt: Float32,
        out_root_pos: Vec3,
    ) -> Tuple[Bool, Vec3, Quat]:
        """Advances the unified `MmController`/`LmmNetworks` backend and writes its pose into `skel`.
        Returns `(ok, sim_position, sim_rotation)`."""
        _ = out_root_pos
        if len(self.lmm_controllers) == 0:
            return (False, Vec3(), Quat.identity())
        ref mc = self.lmm_controllers[0]
        var des_spd = sqrt(
            self.desired_vel_world.x * self.desired_vel_world.x
            + self.desired_vel_world.z * self.desired_vel_world.z
        )
        var move_v = Vec3()
        var walk_flag = True
        if des_spd > Float32(1.0e-4):
            var max_spd = max(Float32(1.0), mc.cfg.run_fwrd_speed)
            move_v = Vec3(
                max(Float32(-1.0), min(Float32(1.0), self.desired_vel_world.x / max_spd)),
                Float32(0.0),
                max(Float32(-1.0), min(Float32(1.0), self.desired_vel_world.z / max_spd)),
            )
            walk_flag = des_spd <= (mc.cfg.walk_fwrd_speed + mc.cfg.run_fwrd_speed) * Float32(0.5)
        var inp = MmInput(move_v, Vec3(), walk_flag, False, self.desired_facing_rad)
        mc.update(inp, dt)
        skel.ensure_topology(model)
        var nb = mc.out.count()
        var n_map = len(self.lmm_bone_to_node)
        for bi in range(1, nb):
            var node_i = self.lmm_bone_to_node[bi] if bi < n_map else bi
            if node_i >= 0 and node_i < skel.pose.count():
                skel.pose.t[node_i] = mc.out.pos[bi]
                skel.pose.r[node_i] = mc.out.rot[bi]
        skel.update_matrices(model)
        return (True, mc.sim_position, mc.sim_rotation)
