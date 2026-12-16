"""Motion-matching animation database, features and search (`flint.anim.mm_database`).

The database layout, matching features and search follow "Learned Motion Matching" (Holden,
Kanoun, Perepichka, Popa; SIGGRAPH 2020) and its MIT reference implementation
(https://github.com/orangeduck/Motion-Matching, `database.h` and `generate_database.py`):

* Every frame stores, per bone, the local position, velocity, rotation and angular velocity.
  Bone 0 is the *simulation bone*: the hips projected on the ground, facing the smoothed hip
  heading, in animation (world) space; every other bone is local to its parent. Frames are
  grouped into ranges (one per source clip, mirrored copies included).
* Matching features (27 floats): left/right foot position and velocity and hip velocity in the
  simulation-bone frame, plus the future trajectory (positions and facing directions in the
  ground plane, 20/40/60 frames ahead). Each group is normalised by its mean and by its mean
  per-dimension standard deviation divided by the group weight.
* Search: a brute-force scan (`search_brute`) and Holden's two-level AABB tree (boxes over 16
  and 64 consecutive frames, `search`). Both visit frames in the same order, accumulate costs
  in the same order and only accept strictly better costs, so they return the same frame.

`MmDatabaseBuilder` turns retargeted clips (`flint.anim.retarget.RetargetClip`) into a
database: optional left/right mirroring, simulation-bone extraction, central-difference
velocities, and foot contacts from toe speed with a majority filter.

`save` / `load` use the reference `database.bin` layout (quaternions stored w, x, y, z) with the
bone names appended, so the offline trainer (`tools/learned_mm/train.py`) reads the same file;
`save_features` writes the reference `features.bin` layout.
"""
from std.math import sqrt, abs, isfinite
from flint.core.math import Vec3
from flint.core.transform import Quat
from flint.core.detmath import f32_bits, f32_from_bits, det_exp
from flint.platform.os import read_bytes, write_bytes
from flint.assets.model import NativeModel
from flint.anim.pose import Pose, SkeletonInstance, sample_pose
from flint.anim.retarget import RetargetSkeleton, RetargetClip
from flint.anim.mm_springs import (
    MmPose, mm_quat_abs, mm_quat_inv, mm_quat_mul, mm_quat_mul_inv, mm_quat_inv_mul_vec, mm_quat_mul_vec,
    mm_quat_to_scaled_angle_axis, mm_quat_between,
)

comptime MM_BOUND_SM: Int = 16
comptime MM_BOUND_LR: Int = 64
comptime MM_LANES: Int = 8
comptime MM_F8 = SIMD[DType.float32, MM_LANES]
comptime MM_NFEATURES: Int = 27
comptime MM_UNIFIED_NFEATURES: Int = 33
comptime MM_FPS: Float32 = 60.0
comptime MM_BIG: Float32 = 3.0e38


struct MmSearchScratch(Copyable, Movable):
    """Zero-allocation reusable normalized-query scratch buffer shared across both
    33-channel (`MotionDatabase`) and 27-channel (`MmDatabase` / LMM) search schemas."""
    var q_norm: List[Float32]
    var active_dim: Int

    def __init__(out self, capacity: Int = MM_UNIFIED_NFEATURES):
        var cap = max(MM_UNIFIED_NFEATURES, capacity)
        self.q_norm = List[Float32](capacity=cap)
        self.q_norm.resize(cap, Float32(0.0))
        self.active_dim = cap

    def ensure(mut self, dim: Int):
        var d = max(0, dim)
        if len(self.q_norm) < d:
            self.q_norm.resize(d, Float32(0.0))
        elif len(self.q_norm) > d:
            self.q_norm.shrink(d)
        self.active_dim = d

    @always_inline
    def ptr(self) -> Pointer[Float32, ImmutAnyOrigin]:
        return rebind[Pointer[Float32, ImmutAnyOrigin]](self.q_norm.unsafe_ptr())


# ----------------------------------------------------------------------------- byte IO

struct MmBytes(Movable):
    var data: List[UInt8]
    var at: Int

    def __init__(out self):
        self.data = List[UInt8]()
        self.at = 0

    def __init__(out self, var data: List[UInt8]):
        self.data = data^
        self.at = 0

    def u32(mut self, v: Int):
        var x = UInt32(v)
        for k in range(4):
            self.data.append(UInt8((x >> UInt32(8 * k)) & 255))

    def f32(mut self, v: Float32):
        self.u32(Int(f32_bits(v)))

    def u8(mut self, v: Int):
        self.data.append(UInt8(v))

    def read_u32(mut self) raises -> Int:
        if self.at + 4 > len(self.data):
            raise Error("mm: truncated file")
        var x = UInt32(0)
        for k in range(4):
            x |= UInt32(self.data[self.at + k]) << UInt32(8 * k)
        self.at += 4
        return Int(x)

    def read_i32(mut self) raises -> Int:
        var u = self.read_u32()
        return u - (1 << 32) if u >= (1 << 31) else u

    def read_f32(mut self) raises -> Float32:
        return f32_from_bits(UInt32(self.read_u32()))

    def read_u8(mut self) raises -> Int:
        if self.at >= len(self.data):
            raise Error("mm: truncated file")
        self.at += 1
        return Int(self.data[self.at - 1])

    def remaining(self) -> Int:
        return len(self.data) - self.at


# ----------------------------------------------------------------------------- weights

@fieldwise_init
struct MmFeatureWeights(Copyable, ImplicitlyCopyable, Movable):
    var foot_position: Float32
    var foot_velocity: Float32
    var hip_velocity: Float32
    var trajectory_positions: Float32
    var trajectory_directions: Float32

    @staticmethod
    def default() -> Self:
        """The reference controller's weights."""
        return Self(0.75, 1.0, 1.0, 1.0, 1.5)


# ----------------------------------------------------------------------------- kinematics

def mm_fk_velocity(
    pos: List[Vec3], vel: List[Vec3], rot: List[Quat], ang: List[Vec3], base: Int, parents: List[Int], bone: Int
) -> Tuple[Vec3, Vec3, Quat, Vec3]:
    """Global position, velocity, rotation and angular velocity of `bone` for the frame whose
    bone 0 sits at index `base` of the flat per-bone arrays."""
    if bone < 0 or bone >= len(parents):
        return (Vec3(), Vec3(), Quat.identity(), Vec3())
    var chain = List[Int]()
    var b = bone
    while b >= 0:
        chain.append(b)
        b = parents[b]
    var j0 = chain[len(chain) - 1]
    var gp = pos[base + j0]
    var gv = vel[base + j0]
    var gr = rot[base + j0]
    var ga = ang[base + j0]
    var k = len(chain) - 2
    while k >= 0:
        var j = chain[k]
        var lp = gr.rotate(pos[base + j])
        gv = gv + gr.rotate(vel[base + j]) + ga.cross(lp)
        gp = gp + lp
        ga = gr.rotate(ang[base + j]) + ga
        gr = gr.multiply(rot[base + j]).normalized()
        k -= 1
    return (gp, gv, gr, ga)


def mm_fk_full(pose: MmPose, parents: List[Int], mut gpos: List[Vec3], mut grot: List[Quat]):
    """Global transforms of every bone of `pose` (parents precede children)."""
    var n = pose.count()
    if len(gpos) != n:
        gpos = List[Vec3](length=n, fill=Vec3())
        grot = List[Quat](length=n, fill=Quat())
    for i in range(n):
        var p = parents[i]
        if p < 0:
            gpos[i] = pose.pos[i]
            grot[i] = pose.rot[i]
        else:
            gpos[i] = grot[p].rotate(pose.pos[i]) + gpos[p]
            grot[i] = grot[p].multiply(pose.rot[i]).normalized()


# ----------------------------------------------------------------------------- database

struct MmDatabase(Copyable, Movable):
    var nframes: Int
    var nbones: Int
    var names: List[String]
    var parents: List[Int]
    var pos: List[Vec3]          # [frame * nbones + bone]
    var vel: List[Vec3]
    var rot: List[Quat]
    var ang: List[Vec3]
    var range_starts: List[Int]
    var range_stops: List[Int]
    var ncontacts: Int
    var contacts: List[Bool]     # [frame * ncontacts + c]
    var nfeatures: Int
    var features: List[Float32]  # normalised, [frame * nfeatures + j]
    var features_offset: List[Float32]
    var features_scale: List[Float32]
    # Single-path unified SIMD8 SoA columns [group * nfeatures * 8 + d * 8 + lane]
    var padded_count: Int
    var soa_features: List[Float32]
    var bound_sm_min: List[Float32]
    var bound_sm_max: List[Float32]
    var bound_lr_min: List[Float32]
    var bound_lr_max: List[Float32]
    var bound_sm_stance_masks: List[UInt32]
    var bound_lr_stance_masks: List[UInt32]
    var bone_left_foot: Int
    var bone_right_foot: Int
    var bone_hips: Int
    var bone_left_toe: Int
    var bone_right_toe: Int
    # Unified clip/time/stance metadata shared with `MotionDatabase`
    var frame_clip_indices: List[Int]
    var frame_source_indices: List[Int]
    var frame_times: List[Float32]
    var frame_stances: List[Int]

    def __init__(out self):
        self.nframes = 0
        self.nbones = 0
        self.names = List[String]()
        self.parents = List[Int]()
        self.pos = List[Vec3]()
        self.vel = List[Vec3]()
        self.rot = List[Quat]()
        self.ang = List[Vec3]()
        self.range_starts = List[Int]()
        self.range_stops = List[Int]()
        self.ncontacts = 2
        self.contacts = List[Bool]()
        self.nfeatures = 0
        self.features = List[Float32]()
        self.features_offset = List[Float32]()
        self.features_scale = List[Float32]()
        self.padded_count = 0
        self.soa_features = List[Float32]()
        self.bound_sm_min = List[Float32]()
        self.bound_sm_max = List[Float32]()
        self.bound_lr_min = List[Float32]()
        self.bound_lr_max = List[Float32]()
        self.bound_sm_stance_masks = List[UInt32]()
        self.bound_lr_stance_masks = List[UInt32]()
        self.bone_left_foot = -1
        self.bone_right_foot = -1
        self.bone_hips = -1
        self.bone_left_toe = -1
        self.bone_right_toe = -1
        self.frame_clip_indices = List[Int]()
        self.frame_source_indices = List[Int]()
        self.frame_times = List[Float32]()
        self.frame_stances = List[Int]()

    def nranges(self) -> Int:
        return len(self.range_starts)

    def bone_index(self, name: String) -> Int:
        for i in range(len(self.names)):
            if self.names[i] == name:
                return i
        return -1

    def resolve_bones(mut self):
        """Feature / contact bones by name (stick biped or SOMA-style names), preserving any
        explicitly configured indices (e.g. from `bake_clip_features`)."""
        if self.bone_hips < 0:
            self.bone_hips = self._first(["Hips", "Pelvis"])
        if self.bone_left_foot < 0:
            self.bone_left_foot = self._first(["LeftFoot", "LeftAnkle", "LeftFootMod"])
        if self.bone_right_foot < 0:
            self.bone_right_foot = self._first(["RightFoot", "RightAnkle", "RightFootMod"])
        if self.bone_left_toe < 0:
            self.bone_left_toe = self._first(["LeftToes", "LeftToe", "LeftToeBase"])
        if self.bone_right_toe < 0:
            self.bone_right_toe = self._first(["RightToes", "RightToe", "RightToeBase"])
        if self.bone_hips < 0:
            self.bone_hips = 1 if self.nbones > 1 else 0

    def _first(self, names: List[String]) -> Int:
        for n in names:
            var i = self.bone_index(n)
            if i >= 0:
                return i
        return -1

    @always_inline
    def frame_base(self, frame: Int) -> Int:
        return frame * self.nbones

    def pose_at(self, frame: Int, mut out: MmPose):
        var n = self.nbones
        if out.count() != n:
            out = MmPose(n)
        var b = frame * n
        for i in range(n):
            out.pos[i] = self.pos[b + i]
            out.vel[i] = self.vel[b + i]
            out.rot[i] = self.rot[b + i]
            out.ang[i] = self.ang[b + i]

    def contact(self, frame: Int, c: Int) -> Bool:
        return self.contacts[frame * self.ncontacts + c]

    def range_of(self, frame: Int) -> Int:
        for r in range(len(self.range_starts)):
            if frame >= self.range_starts[r] and frame < self.range_stops[r]:
                return r
        return -1

    def trajectory_index_clamp(self, frame: Int, offset: Int) -> Int:
        var r = self.range_of(frame)
        if r < 0:
            return frame
        return min(max(frame + offset, self.range_starts[r]), self.range_stops[r] - 1)

    @always_inline
    def feature(self, frame: Int, j: Int) -> Float32:
        return self.features[frame * self.nfeatures + j]

    # ------------------------------------------------------------------ features

    def _set_raw(mut self, frame: Int, j: Int, v: Float32):
        self.features[frame * self.nfeatures + j] = v

    def _bone_position_feature(mut self, mut offset: Int, bone: Int, weight: Float32):
        for i in range(self.nframes):
            var b = i * self.nbones
            var g = mm_fk_velocity(self.pos, self.vel, self.rot, self.ang, b, self.parents, bone)
            var p = mm_quat_inv_mul_vec(self.rot[b], g[0] - self.pos[b])
            self._set_raw(i, offset + 0, p.x)
            self._set_raw(i, offset + 1, p.y)
            self._set_raw(i, offset + 2, p.z)
        self._normalize_feature(offset, 3, weight)
        offset += 3

    def _bone_velocity_feature(mut self, mut offset: Int, bone: Int, weight: Float32):
        for i in range(self.nframes):
            var b = i * self.nbones
            var g = mm_fk_velocity(self.pos, self.vel, self.rot, self.ang, b, self.parents, bone)
            var v = mm_quat_inv_mul_vec(self.rot[b], g[1])
            self._set_raw(i, offset + 0, v.x)
            self._set_raw(i, offset + 1, v.y)
            self._set_raw(i, offset + 2, v.z)
        self._normalize_feature(offset, 3, weight)
        offset += 3

    def _trajectory_position_feature(mut self, mut offset: Int, weight: Float32):
        for i in range(self.nframes):
            var b = i * self.nbones
            var k = 0
            for step in [20, 40, 60]:
                var t = self.trajectory_index_clamp(i, step)
                var p = mm_quat_inv_mul_vec(self.rot[b], self.pos[t * self.nbones] - self.pos[b])
                self._set_raw(i, offset + k, p.x)
                self._set_raw(i, offset + k + 1, p.z)
                k += 2
        self._normalize_feature(offset, 6, weight)
        offset += 6

    def _trajectory_direction_feature(mut self, mut offset: Int, weight: Float32):
        for i in range(self.nframes):
            var b = i * self.nbones
            var k = 0
            for step in [20, 40, 60]:
                var t = self.trajectory_index_clamp(i, step)
                var d = mm_quat_inv_mul_vec(self.rot[b], self.rot[t * self.nbones].rotate(Vec3(0, 0, 1)))
                self._set_raw(i, offset + k, d.x)
                self._set_raw(i, offset + k + 1, d.z)
                k += 2
        self._normalize_feature(offset, 6, weight)
        offset += 6

    def _normalize_feature(mut self, offset: Int, size: Int, weight: Float32):
        var n = self.nframes
        var nf = self.nfeatures
        for j in range(size):
            var m: Float32 = 0
            for i in range(n):
                m += self.features[i * nf + offset + j] / Float32(n)
            self.features_offset[offset + j] = m
        var std: Float32 = 0
        for j in range(size):
            var v: Float32 = 0
            for i in range(n):
                var d = self.features[i * nf + offset + j] - self.features_offset[offset + j]
                v += d * d / Float32(n)
            std += sqrt(v) / Float32(size)
        std = max(std, Float32(1.0e-6))
        for j in range(size):
            self.features_scale[offset + j] = std / weight
        for i in range(n):
            for j in range(size):
                var k = i * nf + offset + j
                self.features[k] = (self.features[k] - self.features_offset[offset + j]) / self.features_scale[offset + j]

    def build_matching_features(mut self, w: MmFeatureWeights = MmFeatureWeights.default()):
        """Computes the normalised 27-float feature of every frame and the AABB bounds."""
        self.resolve_bones()
        self.nfeatures = MM_NFEATURES
        self.features = List[Float32](length=self.nframes * self.nfeatures, fill=0)
        self.features_offset = List[Float32](length=self.nfeatures, fill=0)
        self.features_scale = List[Float32](length=self.nfeatures, fill=1)
        var offset = 0
        self._bone_position_feature(offset, self.bone_left_foot, w.foot_position)
        self._bone_position_feature(offset, self.bone_right_foot, w.foot_position)
        self._bone_velocity_feature(offset, self.bone_left_foot, w.foot_velocity)
        self._bone_velocity_feature(offset, self.bone_right_foot, w.foot_velocity)
        self._bone_velocity_feature(offset, self.bone_hips, w.hip_velocity)
        self._trajectory_position_feature(offset, w.trajectory_positions)
        self._trajectory_direction_feature(offset, w.trajectory_directions)
        self.build_bounds()

    def build_bounds(mut self):
        """Builds unified 16/64-frame AABB bounds, stance bitmasks, and transposed 8-wide
        SIMD8 SoA feature columns (`[num_groups][nfeatures][8]`) for any `nfeatures` (27 or 33)."""
        var nf = self.nfeatures
        var n = self.nframes
        if n <= 0 or nf <= 0:
            self.padded_count = 0
            self.soa_features.clear()
            self.bound_sm_min.clear()
            self.bound_sm_max.clear()
            self.bound_lr_min.clear()
            self.bound_lr_max.clear()
            self.bound_sm_stance_masks.clear()
            self.bound_lr_stance_masks.clear()
            return
        var nsm = (n + MM_BOUND_SM - 1) // MM_BOUND_SM
        var nlr = (n + MM_BOUND_LR - 1) // MM_BOUND_LR
        self.bound_sm_min = List[Float32](length=nsm * nf, fill=MM_BIG)
        self.bound_sm_max = List[Float32](length=nsm * nf, fill=-MM_BIG)
        self.bound_lr_min = List[Float32](length=nlr * nf, fill=MM_BIG)
        self.bound_lr_max = List[Float32](length=nlr * nf, fill=-MM_BIG)
        self.bound_sm_stance_masks = List[UInt32](length=nsm, fill=UInt32(0))
        self.bound_lr_stance_masks = List[UInt32](length=nlr, fill=UInt32(0))
        var has_stances = len(self.frame_stances) == n
        for i in range(n):
            var sm_i = i // MM_BOUND_SM
            var lr_i = i // MM_BOUND_LR
            if has_stances:
                var tag = self.frame_stances[i]
                if tag >= 0 and tag < 32:
                    var bit = UInt32(1) << UInt32(tag)
                    self.bound_sm_stance_masks[sm_i] |= bit
                    self.bound_lr_stance_masks[lr_i] |= bit
            var ism = sm_i * nf
            var ilr = lr_i * nf
            var fbase = i * nf
            for j in range(nf):
                var v = self.features[fbase + j]
                self.bound_sm_min[ism + j] = min(self.bound_sm_min[ism + j], v)
                self.bound_sm_max[ism + j] = max(self.bound_sm_max[ism + j], v)
                self.bound_lr_min[ilr + j] = min(self.bound_lr_min[ilr + j], v)
                self.bound_lr_max[ilr + j] = max(self.bound_lr_max[ilr + j], v)

        # Pack unified 8-wide transposed SIMD8 SoA columns: [num_groups][nf][8]
        var num_groups = (n + MM_LANES - 1) // MM_LANES
        self.padded_count = num_groups * MM_LANES
        self.soa_features = List[Float32](length=num_groups * nf * MM_LANES, fill=Float32(0.0))
        for g in range(num_groups):
            var g_frame0 = g * MM_LANES
            var g_soa_base = g * nf * MM_LANES
            for lane in range(MM_LANES):
                var frame_i = g_frame0 + lane
                var src_frame = frame_i if frame_i < n else (n - 1)
                var src_base = src_frame * nf
                for d in range(nf):
                    self.soa_features[g_soa_base + d * MM_LANES + lane] = self.features[src_base + d]

    def lr_chunk_count(self) -> Int:
        if self.nframes <= 0 or len(self.bound_lr_min) == 0:
            return 0
        return (self.nframes + MM_BOUND_LR - 1) // MM_BOUND_LR

    def normalize_query(self, query: List[Float32]) -> List[Float32]:
        var nf = self.nfeatures
        var q = List[Float32](length=nf, fill=0)
        if nf <= 0:
            return q^
        var q_in = query.unsafe_ptr()
        var q_out = q.unsafe_ptr()
        var off_p = self.features_offset.unsafe_ptr()
        var sc_p = self.features_scale.unsafe_ptr()
        var j = 0
        while j + MM_LANES <= nf:
            var v = (
                q_in.unsafe_load[width=MM_LANES](j) - off_p.unsafe_load[width=MM_LANES](j)
            ) / sc_p.unsafe_load[width=MM_LANES](j)
            q_out.unsafe_store[width=MM_LANES](j, v)
            j += MM_LANES
        while j < nf:
            q_out[unsafe_offset=j] = (q_in[unsafe_offset=j] - off_p[unsafe_offset=j]) / sc_p[unsafe_offset=j]
            j += 1
        return q^

    def normalize_query_into(self, query: List[Float32], mut scratch: MmSearchScratch):
        """Zero-allocation SIMD8 query normalization into a reusable `MmSearchScratch` buffer."""
        var nf = self.nfeatures
        scratch.ensure(nf)
        if nf <= 0:
            return
        var q_in = query.unsafe_ptr()
        var q_out = scratch.q_norm.unsafe_ptr()
        var off_p = self.features_offset.unsafe_ptr()
        var sc_p = self.features_scale.unsafe_ptr()
        var j = 0
        while j + MM_LANES <= nf:
            var v = (
                q_in.unsafe_load[width=MM_LANES](j) - off_p.unsafe_load[width=MM_LANES](j)
            ) / sc_p.unsafe_load[width=MM_LANES](j)
            q_out.unsafe_store[width=MM_LANES](j, v)
            j += MM_LANES
        while j < nf:
            q_out[unsafe_offset=j] = (q_in[unsafe_offset=j] - off_p[unsafe_offset=j]) / sc_p[unsafe_offset=j]
            j += 1

    def denormalized_feature(self, frame: Int, j: Int) -> Float32:
        return self.features[frame * self.nfeatures + j] * self.features_scale[j] + self.features_offset[j]

    def sync_unified_features(
        mut self,
        nframes: Int,
        nfeatures: Int,
        var features: List[Float32],
        var offset: List[Float32],
        var scale: List[Float32],
        var clip_indices: List[Int],
        var source_indices: List[Int],
        var times: List[Float32],
        var stances: List[Int],
    ):
        """Populates `MmDatabase`'s canonical feature table, clip ranges, metadata, SIMD8 SoA
        columns, and 16/64-frame AABB bounds from a unified feature set."""
        self.nframes = nframes
        self.nfeatures = nfeatures
        self.features = features^
        self.features_offset = offset^
        self.features_scale = scale^
        self.frame_clip_indices = clip_indices^
        self.frame_source_indices = source_indices^
        self.frame_times = times^
        self.frame_stances = stances^
        self.range_starts.clear()
        self.range_stops.clear()
        if nframes > 0:
            var start = 0
            var cur_c = self.frame_clip_indices[0] if len(self.frame_clip_indices) > 0 else 0
            for i in range(1, nframes):
                var ci = self.frame_clip_indices[i] if i < len(self.frame_clip_indices) else cur_c
                if ci != cur_c:
                    self.range_starts.append(start)
                    self.range_stops.append(i)
                    start = i
                    cur_c = ci
            self.range_starts.append(start)
            self.range_stops.append(nframes)
        self.build_bounds()

    @always_inline
    def _stance_box_penalty(self, masks: List[UInt32], box: Int, query_stance: Int, stance_mismatch_cost: Float32) -> Float32:
        if query_stance >= 0 and query_stance < 32 and box < len(masks):
            var bit = UInt32(1) << UInt32(query_stance)
            if (masks[box] & bit) == UInt32(0):
                return stance_mismatch_cost
        return Float32(0.0)

    def _eval_slice_simd8_ptr(
        self,
        q_ptr: Pointer[Float32, ImmutAnyOrigin],
        f_start: Int,
        f_end: Int,
        query_stance: Int,
        has_stances: Bool,
        has_clips: Bool,
        cont_idx: Int,
        continuing_bias: Float32,
        cur_clip: Int,
        cur_time: Float32,
        exclude_window: Float32,
        stance_mismatch_cost: Float32,
        transition_cost: Float32,
        curr_ignore_idx: Int,
        ignore_surrounding: Int,
        mut best_idx: Int,
        mut best_cost: Float32,
    ):
        """Unified SIMD8 SoA evaluator over frames `[f_start, f_end)` for any `nfeatures`."""
        var nf = self.nfeatures
        var g_start = f_start // MM_LANES
        var g_end = (f_end + MM_LANES - 1) // MM_LANES
        var soa_ptr = self.soa_features.unsafe_ptr()

        for g in range(g_start, g_end):
            var g_soa_base = g * nf * MM_LANES
            var acc = MM_F8(transition_cost)
            for d in range(nf):
                var col = soa_ptr.unsafe_load[width=MM_LANES](g_soa_base + d * MM_LANES)
                var diff = MM_F8(q_ptr[unsafe_offset=d]) - col
                acc += diff * diff

            var frame0 = g * MM_LANES
            comptime for lane in range(MM_LANES):
                var idx = frame0 + lane
                if idx >= f_start and idx < f_end:
                    var excluded = False
                    if curr_ignore_idx != -1 and ignore_surrounding > 0 and abs(idx - curr_ignore_idx) < ignore_surrounding:
                        excluded = True
                    elif (
                        cur_clip >= 0
                        and exclude_window > Float32(0.0)
                        and idx != cont_idx
                        and has_clips
                        and self.frame_clip_indices[idx] == cur_clip
                        and abs(self.frame_times[idx] - cur_time) < exclude_window
                    ):
                        excluded = True
                    if not excluded:
                        var cost = acc[lane]
                        if query_stance >= 0 and has_stances and self.frame_stances[idx] != query_stance:
                            cost += stance_mismatch_cost
                        if idx == cont_idx:
                            cost -= continuing_bias
                        if cost < best_cost:
                            best_cost = cost
                            best_idx = idx

    def _eval_lr_chunk_unified_ptr(
        self,
        q_ptr: Pointer[Float32, ImmutAnyOrigin],
        i_lr: Int,
        lr_start: Int,
        lr_end: Int,
        query_stance: Int,
        has_stances: Bool,
        has_clips: Bool,
        cont_idx: Int,
        continuing_bias: Float32,
        bias_allow: Float32,
        cur_clip: Int,
        cur_time: Float32,
        exclude_window: Float32,
        stance_mismatch_cost: Float32,
        transition_cost: Float32,
        curr_ignore_idx: Int,
        ignore_surrounding: Int,
        mut best_idx: Int,
        mut best_cost: Float32,
    ):
        var i = lr_start
        while i < lr_end:
            var i_sm = i // MM_BOUND_SM
            var i_sm_next = min(lr_end, (i_sm + 1) * MM_BOUND_SM)
            var sm_start_cost = transition_cost + self._stance_box_penalty(
                self.bound_sm_stance_masks, i_sm, query_stance, stance_mismatch_cost
            )
            if self._box_cost_ptr(q_ptr, self.bound_sm_min, self.bound_sm_max, i_sm, sm_start_cost, best_cost + bias_allow) - bias_allow >= best_cost:
                i = i_sm_next
                continue
            self._eval_slice_simd8_ptr(
                q_ptr,
                i,
                i_sm_next,
                query_stance,
                has_stances,
                has_clips,
                cont_idx,
                continuing_bias,
                cur_clip,
                cur_time,
                exclude_window,
                stance_mismatch_cost,
                transition_cost,
                curr_ignore_idx,
                ignore_surrounding,
                best_idx,
                best_cost,
            )
            i = i_sm_next

    def search_unified_ptr(
        self,
        q_ptr: Pointer[Float32, ImmutAnyOrigin],
        q_len: Int,
        query_stance: Int = -1,
        cont_idx: Int = -1,
        continuing_bias: Float32 = 0.0,
        cur_clip: Int = -1,
        cur_time: Float32 = 0.0,
        exclude_window: Float32 = 0.0,
        stance_mismatch_cost: Float32 = 100.0,
        transition_cost: Float32 = 0.0,
        curr_ignore_idx: Int = -1,
        ignore_range_end: Int = 0,
        ignore_surrounding: Int = 0,
        respect_ranges: Bool = False,
    ) -> Tuple[Int, Float32]:
        """Zero-allocation SIMD8 SoA + 16/64-frame AABB unified search shared by BOTH
        `MotionMatchingController` (33-ch) and `MmController` (27-ch LMM)."""
        if self.nframes == 0 or self.nfeatures == 0 or q_len < self.nfeatures:
            return (-1, MM_BIG)
        var best_idx = -1
        var best_cost = MM_BIG
        var has_stances = len(self.frame_stances) == self.nframes
        var has_clips = len(self.frame_clip_indices) == self.nframes and len(self.frame_times) == self.nframes
        var bias_allow = max(Float32(0.0), continuing_bias) if cont_idx >= 0 else Float32(0.0)

        if respect_ranges:
            if curr_ignore_idx >= 0 and curr_ignore_idx < self.nframes:
                best_idx = curr_ignore_idx
                best_cost = self._frame_cost_ptr(q_ptr, curr_ignore_idx, Float32(0.0), MM_BIG)
            for r in range(len(self.range_starts)):
                var i = self.range_starts[r]
                var range_end = self.range_stops[r] - ignore_range_end
                while i < range_end:
                    var i_lr = i // MM_BOUND_LR
                    var i_lr_next = min(range_end, (i_lr + 1) * MM_BOUND_LR)
                    var lr_start_cost = transition_cost + self._stance_box_penalty(
                        self.bound_lr_stance_masks, i_lr, query_stance, stance_mismatch_cost
                    )
                    if self._box_cost_ptr(q_ptr, self.bound_lr_min, self.bound_lr_max, i_lr, lr_start_cost, best_cost + bias_allow) - bias_allow >= best_cost:
                        i = i_lr_next
                        continue
                    self._eval_lr_chunk_unified_ptr(
                        q_ptr, i_lr, i, i_lr_next, query_stance, has_stances, has_clips,
                        cont_idx, continuing_bias, bias_allow, cur_clip, cur_time,
                        exclude_window, stance_mismatch_cost, transition_cost,
                        curr_ignore_idx, ignore_surrounding, best_idx, best_cost,
                    )
                    i = i_lr_next
            return (best_idx, best_cost)

        # Seed with continuation chunk (or tightest LR AABB chunk) for immediate pruning
        var nlr = (self.nframes + MM_BOUND_LR - 1) // MM_BOUND_LR
        var seed_lr = 0
        if cont_idx >= 0 and cont_idx < self.nframes:
            var c0 = self._frame_cost_ptr(q_ptr, cont_idx, Float32(0.0), MM_BIG)
            if query_stance >= 0 and has_stances and self.frame_stances[cont_idx] != query_stance:
                c0 += stance_mismatch_cost
            c0 -= continuing_bias
            best_idx = cont_idx
            best_cost = c0
            seed_lr = cont_idx // MM_BOUND_LR
        else:
            var min_lb = MM_BIG
            for c in range(nlr):
                var lb_start = transition_cost + self._stance_box_penalty(
                    self.bound_lr_stance_masks, c, query_stance, stance_mismatch_cost
                )
                var lb = self._box_cost_ptr(q_ptr, self.bound_lr_min, self.bound_lr_max, c, lb_start, min_lb)
                if lb < min_lb:
                    min_lb = lb
                    seed_lr = c

        var seed_s = seed_lr * MM_BOUND_LR
        var seed_e = min(self.nframes, seed_s + MM_BOUND_LR)
        self._eval_lr_chunk_unified_ptr(
            q_ptr, seed_lr, seed_s, seed_e, query_stance, has_stances, has_clips,
            cont_idx, continuing_bias, bias_allow, cur_clip, cur_time,
            exclude_window, stance_mismatch_cost, transition_cost,
            curr_ignore_idx, ignore_surrounding, best_idx, best_cost,
        )

        for i_lr in range(nlr):
            if i_lr == seed_lr:
                continue
            var lr_start_cost = transition_cost + self._stance_box_penalty(
                self.bound_lr_stance_masks, i_lr, query_stance, stance_mismatch_cost
            )
            if self._box_cost_ptr(q_ptr, self.bound_lr_min, self.bound_lr_max, i_lr, lr_start_cost, best_cost + bias_allow) - bias_allow >= best_cost:
                continue
            var cs = i_lr * MM_BOUND_LR
            var ce = min(self.nframes, cs + MM_BOUND_LR)
            self._eval_lr_chunk_unified_ptr(
                q_ptr, i_lr, cs, ce, query_stance, has_stances, has_clips,
                cont_idx, continuing_bias, bias_allow, cur_clip, cur_time,
                exclude_window, stance_mismatch_cost, transition_cost,
                curr_ignore_idx, ignore_surrounding, best_idx, best_cost,
            )
        return (best_idx, best_cost)

    def search_unified_scratch(
        self,
        scratch: MmSearchScratch,
        query_stance: Int = -1,
        cont_idx: Int = -1,
        continuing_bias: Float32 = 0.0,
        cur_clip: Int = -1,
        cur_time: Float32 = 0.0,
        exclude_window: Float32 = 0.0,
        stance_mismatch_cost: Float32 = 100.0,
        transition_cost: Float32 = 0.0,
        curr_ignore_idx: Int = -1,
        ignore_range_end: Int = 0,
        ignore_surrounding: Int = 0,
        respect_ranges: Bool = False,
    ) -> Tuple[Int, Float32]:
        """Zero-allocation search reading directly from a reusable `MmSearchScratch`."""
        return self.search_unified_ptr(
            scratch.ptr(),
            scratch.active_dim,
            query_stance,
            cont_idx,
            continuing_bias,
            cur_clip,
            cur_time,
            exclude_window,
            stance_mismatch_cost,
            transition_cost,
            curr_ignore_idx,
            ignore_range_end,
            ignore_surrounding,
            respect_ranges,
        )

    def search_unified(
        self,
        q: List[Float32],
        query_stance: Int = -1,
        cont_idx: Int = -1,
        continuing_bias: Float32 = 0.0,
        cur_clip: Int = -1,
        cur_time: Float32 = 0.0,
        exclude_window: Float32 = 0.0,
        stance_mismatch_cost: Float32 = 100.0,
        transition_cost: Float32 = 0.0,
        curr_ignore_idx: Int = -1,
        ignore_range_end: Int = 0,
        ignore_surrounding: Int = 0,
        respect_ranges: Bool = False,
    ) -> Tuple[Int, Float32]:
        """Single-path SIMD8 SoA + 16/64-frame AABB unified search shared by BOTH
        `MotionMatchingController` (33-ch) and `MmController` (27-ch LMM)."""
        var q_ptr = rebind[Pointer[Float32, ImmutAnyOrigin]](q.unsafe_ptr())
        return self.search_unified_ptr(
            q_ptr,
            len(q),
            query_stance,
            cont_idx,
            continuing_bias,
            cur_clip,
            cur_time,
            exclude_window,
            stance_mismatch_cost,
            transition_cost,
            curr_ignore_idx,
            ignore_range_end,
            ignore_surrounding,
            respect_ranges,
        )

    def count_pruned_lr_chunks_ptr(
        self,
        q_ptr: Pointer[Float32, ImmutAnyOrigin],
        q_len: Int,
        query_stance: Int = -1,
        stance_mismatch_cost: Float32 = 100.0,
    ) -> Int:
        """Zero-allocation count of 64-frame AABB chunks pruned by `search_unified`."""
        var nlr = self.lr_chunk_count()
        if nlr <= 1 or q_len < self.nfeatures:
            return 0
        var has_stances = len(self.frame_stances) == self.nframes
        var seed_lr = 0
        var min_lb = MM_BIG
        for c in range(nlr):
            var lb_start = self._stance_box_penalty(
                self.bound_lr_stance_masks, c, query_stance, stance_mismatch_cost
            )
            var lb = self._box_cost_ptr(q_ptr, self.bound_lr_min, self.bound_lr_max, c, lb_start, min_lb)
            if lb < min_lb:
                min_lb = lb
                seed_lr = c
        var best_idx = -1
        var best_cost = MM_BIG
        var seed_s = seed_lr * MM_BOUND_LR
        var seed_e = min(self.nframes, seed_s + MM_BOUND_LR)
        self._eval_lr_chunk_unified_ptr(
            q_ptr, seed_lr, seed_s, seed_e, query_stance, has_stances, False,
            -1, Float32(0.0), Float32(0.0), -1, Float32(0.0), Float32(0.0),
            stance_mismatch_cost, Float32(0.0), -1, 0, best_idx, best_cost,
        )
        var pruned = 0
        for i_lr in range(nlr):
            if i_lr == seed_lr:
                continue
            var lb_start = self._stance_box_penalty(
                self.bound_lr_stance_masks, i_lr, query_stance, stance_mismatch_cost
            )
            if self._box_cost_ptr(q_ptr, self.bound_lr_min, self.bound_lr_max, i_lr, lb_start, best_cost) >= best_cost:
                pruned += 1
            else:
                var cs = i_lr * MM_BOUND_LR
                var ce = min(self.nframes, cs + MM_BOUND_LR)
                self._eval_lr_chunk_unified_ptr(
                    q_ptr, i_lr, cs, ce, query_stance, has_stances, False,
                    -1, Float32(0.0), Float32(0.0), -1, Float32(0.0), Float32(0.0),
                    stance_mismatch_cost, Float32(0.0), -1, 0, best_idx, best_cost,
                )
        return pruned

    def count_pruned_lr_chunks(
        self,
        q: List[Float32],
        query_stance: Int = -1,
        stance_mismatch_cost: Float32 = 100.0,
    ) -> Int:
        """Returns how many 64-frame AABB chunks `search_unified` prunes for `q`."""
        var q_ptr = rebind[Pointer[Float32, ImmutAnyOrigin]](q.unsafe_ptr())
        return self.count_pruned_lr_chunks_ptr(q_ptr, len(q), query_stance, stance_mismatch_cost)

    # ------------------------------------------------------------------ search

    @always_inline
    def _frame_cost_ptr(self, q_ptr: Pointer[Float32, ImmutAnyOrigin], i: Int, start: Float32, best: Float32) -> Float32:
        var c = start
        var nf = self.nfeatures
        var base = i * nf
        for j in range(nf):
            var d = q_ptr[unsafe_offset=j] - self.features[base + j]
            c += d * d
            if c >= best:
                break
        return c

    def _frame_cost(self, q: List[Float32], i: Int, start: Float32, best: Float32) -> Float32:
        var q_ptr = rebind[Pointer[Float32, ImmutAnyOrigin]](q.unsafe_ptr())
        return self._frame_cost_ptr(q_ptr, i, start, best)

    def search_brute(
        self, q: List[Float32], mut best_index: Int, mut best_cost: Float32,
        transition_cost: Float32 = 0, ignore_range_end: Int = 20, ignore_surrounding: Int = 20,
    ):
        """Brute-force nearest frame to the normalised query `q`. On entry `best_index` is the
        playing frame (or -1), which competes with its own cost."""
        var curr = best_index
        if best_index != -1:
            best_cost = self._frame_cost(q, best_index, 0, MM_BIG)
        for r in range(len(self.range_starts)):
            var stop = self.range_stops[r] - ignore_range_end
            for i in range(self.range_starts[r], stop):
                if curr != -1 and abs(i - curr) < ignore_surrounding:
                    continue
                var c = self._frame_cost(q, i, transition_cost, best_cost)
                if c < best_cost:
                    best_index = i
                    best_cost = c

    @always_inline
    def _box_cost_ptr(
        self, q_ptr: Pointer[Float32, ImmutAnyOrigin], lo: List[Float32], hi: List[Float32], box: Int, start: Float32, best: Float32
    ) -> Float32:
        """SIMD8-vectorized AABB lower-bound distance evaluation over all `nfeatures` channels."""
        var c = start
        if c >= best:
            return c
        var nf = self.nfeatures
        var base = box * nf
        var lo_ptr = lo.unsafe_ptr().unsafe_offset(base)
        var hi_ptr = hi.unsafe_ptr().unsafe_offset(base)
        var acc = MM_F8(0.0)
        var j = 0
        while j + MM_LANES <= nf:
            var v = q_ptr.unsafe_load[width=MM_LANES](j)
            var vlo = lo_ptr.unsafe_load[width=MM_LANES](j)
            var vhi = hi_ptr.unsafe_load[width=MM_LANES](j)
            var cl = min(max(v, vlo), vhi)
            var d = v - cl
            acc += d * d
            var cur = c + acc.reduce_add()
            if cur >= best:
                return cur * Float32(0.999999)
            j += MM_LANES
        c += acc.reduce_add()
        while j < nf:
            var v = q_ptr[unsafe_offset=j]
            var cl = min(max(v, lo_ptr[unsafe_offset=j]), hi_ptr[unsafe_offset=j])
            var d = v - cl
            c += d * d
            if c >= best:
                return c * Float32(0.999999)
            j += 1
        return c * Float32(0.999999)

    @always_inline
    def frame_cost_simd8_ptr(
        self, q_ptr: Pointer[Float32, ImmutAnyOrigin], i: Int, start: Float32 = Float32(0.0)
    ) -> Float32:
        """SIMD8-vectorized feature distance evaluation for a single database frame `i`."""
        var nf = self.nfeatures
        var base = i * nf
        var f_ptr = self.features.unsafe_ptr().unsafe_offset(base)
        var acc = MM_F8(0.0)
        var j = 0
        while j + MM_LANES <= nf:
            var d = q_ptr.unsafe_load[width=MM_LANES](j) - f_ptr.unsafe_load[width=MM_LANES](j)
            acc += d * d
            j += MM_LANES
        var c = start + acc.reduce_add()
        while j < nf:
            var d = q_ptr[unsafe_offset=j] - f_ptr[unsafe_offset=j]
            c += d * d
            j += 1
        return c

    @always_inline
    def _box_cost(self, q: List[Float32], lo: List[Float32], hi: List[Float32], box: Int, start: Float32, best: Float32) -> Float32:
        var q_ptr = rebind[Pointer[Float32, ImmutAnyOrigin]](q.unsafe_ptr())
        return self._box_cost_ptr(q_ptr, lo, hi, box, start, best)

    def search(
        self, q: List[Float32], mut best_index: Int, mut best_cost: Float32,
        transition_cost: Float32 = 0, ignore_range_end: Int = 20, ignore_surrounding: Int = 20,
    ):
        """Routes `MmController` range search through the single-path SIMD8 `search_unified` engine."""
        var res = self.search_unified(
            q,
            query_stance=-1,
            cont_idx=-1,
            continuing_bias=Float32(0.0),
            cur_clip=-1,
            cur_time=Float32(0.0),
            exclude_window=Float32(0.0),
            stance_mismatch_cost=Float32(100.0),
            transition_cost=transition_cost,
            curr_ignore_idx=best_index,
            ignore_range_end=ignore_range_end,
            ignore_surrounding=ignore_surrounding,
            respect_ranges=True,
        )
        best_index = res[0]
        best_cost = res[1]

    # ------------------------------------------------------------------ files

    def save(self, path: String) raises:
        var w = MmBytes()
        var nf = self.nframes
        var nb = self.nbones
        w.u32(nf); w.u32(nb)
        for v in self.pos:
            w.f32(v.x); w.f32(v.y); w.f32(v.z)
        w.u32(nf); w.u32(nb)
        for v in self.vel:
            w.f32(v.x); w.f32(v.y); w.f32(v.z)
        w.u32(nf); w.u32(nb)
        for q in self.rot:
            w.f32(q.w); w.f32(q.x); w.f32(q.y); w.f32(q.z)
        w.u32(nf); w.u32(nb)
        for v in self.ang:
            w.f32(v.x); w.f32(v.y); w.f32(v.z)
        w.u32(nb)
        for p in self.parents:
            w.u32(p if p >= 0 else (1 << 32) - 1)
        w.u32(len(self.range_starts))
        for s in self.range_starts:
            w.u32(s)
        w.u32(len(self.range_stops))
        for s in self.range_stops:
            w.u32(s)
        w.u32(nf); w.u32(self.ncontacts)
        for c in self.contacts:
            w.u8(1 if c else 0)
        # Flint extension: bone names
        w.u32(len(self.names))
        for n in self.names:
            var bytes = n.as_bytes()
            w.u32(len(bytes))
            for b in bytes:
                w.u8(Int(b))
        if not write_bytes(path, w.data):
            raise Error("mm: cannot write " + path)

    @staticmethod
    def load(path: String) raises -> MmDatabase:
        var bytes = read_bytes(path)
        if len(bytes) == 0:
            raise Error("mm: cannot read " + path)
        var r = MmBytes(bytes^)
        var db = MmDatabase()
        db.nframes = r.read_u32()
        db.nbones = r.read_u32()
        var n = db.nframes * db.nbones
        db.pos = List[Vec3](capacity=n)
        for _ in range(n):
            var x = r.read_f32(); var y = r.read_f32(); var z = r.read_f32()
            db.pos.append(Vec3(x, y, z))
        _ = r.read_u32(); _ = r.read_u32()
        db.vel = List[Vec3](capacity=n)
        for _ in range(n):
            var x = r.read_f32(); var y = r.read_f32(); var z = r.read_f32()
            db.vel.append(Vec3(x, y, z))
        _ = r.read_u32(); _ = r.read_u32()
        db.rot = List[Quat](capacity=n)
        for _ in range(n):
            var qw = r.read_f32(); var qx = r.read_f32(); var qy = r.read_f32(); var qz = r.read_f32()
            db.rot.append(Quat(qx, qy, qz, qw))
        _ = r.read_u32(); _ = r.read_u32()
        db.ang = List[Vec3](capacity=n)
        for _ in range(n):
            var x = r.read_f32(); var y = r.read_f32(); var z = r.read_f32()
            db.ang.append(Vec3(x, y, z))
        var nb = r.read_u32()
        for _ in range(nb):
            db.parents.append(r.read_i32())
        var nr = r.read_u32()
        for _ in range(nr):
            db.range_starts.append(r.read_u32())
        nr = r.read_u32()
        for _ in range(nr):
            db.range_stops.append(r.read_u32())
        _ = r.read_u32()
        db.ncontacts = r.read_u32()
        for _ in range(db.nframes * db.ncontacts):
            db.contacts.append(r.read_u8() != 0)
        if r.remaining() >= 4:
            var nn = r.read_u32()
            for _ in range(nn):
                var l = r.read_u32()
                var s = String()
                for _ in range(l):
                    s += chr(r.read_u8())
                db.names.append(s^)
        while len(db.names) < db.nbones:
            db.names.append("bone_" + String(len(db.names)))
        db.resolve_bones()
        return db^

    def model_bone_map(self) -> List[Int]:
        """Returns the `bone_to_node` index map (`[-1, 0, 1, ..., nbones - 2]`) mapping a
        `bake_clip_features`-built `MmDatabase` (bone 0 = Simulation, bone `ni+1` = `model.nodes[ni]`)
        directly back to `NativeModel` node indices."""
        var out = List[Int](capacity=self.nbones)
        if self.nbones > 0:
            out.append(-1)
            for bi in range(1, self.nbones):
                out.append(bi - 1)
        return out^

    def bake_clip_features(
        mut self,
        model: NativeModel,
        clip_index: Int,
        hip_node: Int = 0,
        left_foot_node: Int = -1,
        right_foot_node: Int = -1,
        sample_fps: Float32 = MM_FPS,
        stance_tag: Int = 0,
        contact_speed: Float32 = Float32(0.15),
        rebuild_features: Bool = True,
        weights: MmFeatureWeights = MmFeatureWeights.default(),
    ):
        """Bakes a `NativeModel` animation clip directly into this unified `MmDatabase` (#048):
        samples full-skeleton poses + ground-projected simulation bone (`bone 0`), computes
        central-difference linear/angular velocities and foot contact tags, appends the clip range
        with `stance_tag`, and (when `rebuild_features=True`) rebuilds normalized 27-channel
        matching features, 16/64-frame AABB bounds, and transposed SIMD8 SoA columns."""
        var n_nodes = len(model.nodes)
        if clip_index < 0 or clip_index >= len(model.animations) or n_nodes == 0:
            return
        var dur = model.animations[clip_index].duration
        if not isfinite(dur) or dur < Float32(0.0):
            return
        var fps = max(Float32(1.0), min(Float32(240.0), sample_fps)) if isfinite(sample_fps) else MM_FPS
        var dt = Float32(1.0) / fps
        var nf = max(1, min(60000, Int(dur * fps) + 1))
        var hip = hip_node if (hip_node >= 0 and hip_node < n_nodes) else 0
        var nb = n_nodes + 1

        if self.nbones == 0:
            var node_par = List[Int](length=n_nodes, fill=-1)
            for ni in range(n_nodes):
                for ci in range(len(model.nodes[ni].children)):
                    var ch = model.nodes[ni].children[ci]
                    if ch >= 0 and ch < n_nodes:
                        node_par[ch] = ni
            self.nbones = nb
            self.names.clear()
            self.parents.clear()
            self.names.append("Simulation")
            self.parents.append(-1)
            for ni in range(n_nodes):
                var nm = model.nodes[ni].name
                self.names.append(nm if nm.byte_length() > 0 else ("node_" + String(ni)))
                self.parents.append(node_par[ni] + 1 if node_par[ni] >= 0 else 0)
            self.bone_hips = hip + 1
            if left_foot_node >= 0 and left_foot_node < n_nodes:
                self.bone_left_foot = left_foot_node + 1
            if right_foot_node >= 0 and right_foot_node < n_nodes:
                self.bone_right_foot = right_foot_node + 1
            self.resolve_bones()
        elif self.nbones != nb:
            return

        var skel = SkeletonInstance(n_nodes)
        skel.ensure_topology(model)
        var pose_cur = Pose(n_nodes)

        var pos = List[Vec3](length=nf * nb, fill=Vec3())
        var qr = List[Quat](length=nf * nb, fill=Quat.identity())
        var times = List[Float32](capacity=nf)

        for f in range(nf):
            var t0 = min(dur, Float32(f) * dt)
            times.append(t0)
            sample_pose(model, clip_index, t0, pose_cur)
            skel.apply_pose(pose_cur, model)

            var p_hip = skel.global_position(hip)
            var sim_p = Vec3(p_hip.x, Float32(0.0), p_hip.z)
            var fwd = skel.global_rotation(hip).rotate(Vec3(Float32(0.0), Float32(0.0), Float32(1.0)))
            var fwd_h = Vec3(fwd.x, Float32(0.0), fwd.z)
            var fl = fwd_h.length()
            fwd_h = fwd_h * (Float32(1.0) / fl) if fl > Float32(1.0e-6) else Vec3(Float32(0.0), Float32(0.0), Float32(1.0))
            var sim_r = mm_quat_between(Vec3(Float32(0.0), Float32(0.0), Float32(1.0)), fwd_h)
            if f > 0 and sim_r.dot(qr[(f - 1) * nb]) < Float32(0.0):
                sim_r = Quat(-sim_r.x, -sim_r.y, -sim_r.z, -sim_r.w)
            pos[f * nb] = sim_p
            qr[f * nb] = sim_r

            var inv_sim_r = mm_quat_inv(sim_r)
            for ni in range(n_nodes):
                var bi = ni + 1
                var lp: Vec3
                var lq: Quat
                if self.parents[bi] == 0:
                    lp = mm_quat_inv_mul_vec(sim_r, skel.global_position(ni) - sim_p)
                    lq = inv_sim_r.multiply(skel.global_rotation(ni)).normalized()
                else:
                    lp = pose_cur.t[ni]
                    lq = pose_cur.r[ni].normalized()
                if f > 0 and lq.dot(qr[(f - 1) * nb + bi]) < Float32(0.0):
                    lq = Quat(-lq.x, -lq.y, -lq.z, -lq.w)
                pos[f * nb + bi] = lp
                qr[f * nb + bi] = lq

        var vel = List[Vec3](length=nf * nb, fill=Vec3())
        var ang = List[Vec3](length=nf * nb, fill=Vec3())
        if nf >= 2:
            for f in range(1, nf - 1):
                for j in range(nb):
                    var a = (f - 1) * nb + j
                    var c = f * nb + j
                    var b = (f + 1) * nb + j
                    vel[c] = ((pos[b] - pos[c]) * fps + (pos[c] - pos[a]) * fps) * Float32(0.5)
                    var w1 = mm_quat_to_scaled_angle_axis(mm_quat_abs(mm_quat_mul_inv(qr[b], qr[c])))
                    var w0 = mm_quat_to_scaled_angle_axis(mm_quat_abs(mm_quat_mul_inv(qr[c], qr[a])))
                    ang[c] = (w1 * fps + w0 * fps) * Float32(0.5)
            for j in range(nb):
                var v0 = (pos[nb + j] - pos[j]) * fps
                var a0 = mm_quat_to_scaled_angle_axis(mm_quat_abs(mm_quat_mul_inv(qr[nb + j], qr[j]))) * fps
                vel[j] = v0
                ang[j] = a0
                var last = (nf - 1) * nb + j
                var prev = (nf - 2) * nb + j
                vel[last] = (pos[last] - pos[prev]) * fps
                ang[last] = mm_quat_to_scaled_angle_axis(mm_quat_abs(mm_quat_mul_inv(qr[last], qr[prev]))) * fps

        var contact_bones = [
            self.bone_left_toe if self.bone_left_toe >= 0 else self.bone_left_foot,
            self.bone_right_toe if self.bone_right_toe >= 0 else self.bone_right_foot,
        ]
        var raw_contacts = List[Bool](length=nf * 2, fill=False)
        for f in range(nf):
            for c in range(2):
                var cb = contact_bones[c]
                if cb < 0 or cb >= nb:
                    continue
                var g = mm_fk_velocity(pos, vel, qr, ang, f * nb, self.parents, cb)
                raw_contacts[f * 2 + c] = g[1].length() < contact_speed

        var first = self.nframes
        for f in range(nf):
            for c in range(2):
                if nf >= 6:
                    var cnt = 0
                    for k in range(-3, 3):
                        var g_i = min(max(f + k, 0), nf - 1)
                        if raw_contacts[g_i * 2 + c]:
                            cnt += 1
                    self.contacts.append(cnt >= 3)
                else:
                    self.contacts.append(raw_contacts[f * 2 + c])
        for i in range(nf * nb):
            self.pos.append(pos[i])
            self.vel.append(vel[i])
            self.rot.append(qr[i])
            self.ang.append(ang[i])
        for f in range(nf):
            self.frame_clip_indices.append(clip_index)
            self.frame_source_indices.append(f)
            self.frame_times.append(times[f])
            self.frame_stances.append(stance_tag)
        self.nframes += nf
        self.range_starts.append(first)
        self.range_stops.append(first + nf)
        if rebuild_features and self.nframes > 0:
            self.build_matching_features(weights)

    def save_features(self, path: String) raises:
        var w = MmBytes()
        w.u32(self.nframes); w.u32(self.nfeatures)
        for v in self.features:
            w.f32(v)
        w.u32(self.nfeatures)
        for v in self.features_offset:
            w.f32(v)
        w.u32(self.nfeatures)
        for v in self.features_scale:
            w.f32(v)
        if not write_bytes(path, w.data):
            raise Error("mm: cannot write " + path)


# ----------------------------------------------------------------------------- builder

def _smooth_vec(src: List[Vec3], window: Int) -> List[Vec3]:
    """Gaussian smoothing (sigma = window / 6) with renormalised edges."""
    var n = len(src)
    var half = window // 2
    var sigma = Float32(window) / 6
    var w = List[Float32](length=2 * half + 1, fill=0)
    for k in range(-half, half + 1):
        w[k + half] = det_exp(-Float32(k * k) / (2 * sigma * sigma))
    var out = List[Vec3](length=n, fill=Vec3())
    for i in range(n):
        var acc = Vec3()
        var ws: Float32 = 0
        for k in range(-half, half + 1):
            var j = i + k
            if j < 0 or j >= n:
                continue
            acc = acc + src[j] * w[k + half]
            ws += w[k + half]
        out[i] = acc * (Float32(1) / ws)
    return out^


def mm_mirror_index(names: List[String]) -> List[Int]:
    """For every joint, its left/right counterpart (itself when unpaired)."""
    var out = List[Int](length=len(names), fill=-1)
    for i in range(len(names)):
        var n = names[i]
        var other = n
        if n.startswith("Left"):
            other = "Right" + String(n[byte=4:])
        elif n.startswith("Right"):
            other = "Left" + String(n[byte=5:])
        out[i] = i
        for j in range(len(names)):
            if names[j] == other:
                out[i] = j
    return out^


struct MmDatabaseBuilder(Movable):
    """Accumulates retargeted clips into an `MmDatabase` (bone 0 = simulation bone, bone j+1 =
    skeleton joint j). The skeleton must have identity rest rotations and mirror-symmetric
    rest offsets for `mirror=True` (the Flint stick biped does)."""
    var skeleton: RetargetSkeleton
    var db: MmDatabase
    var mirror_of: List[Int]
    var position_joint: Int   # projected on the ground for the simulation bone position
    var direction_joint: Int  # its +Z heading gives the simulation bone direction
    var position_window: Int
    var direction_window: Int
    var contact_speed: Float32

    def __init__(out self, var skeleton: RetargetSkeleton):
        self.mirror_of = mm_mirror_index(skeleton.names)
        self.position_joint = max(0, skeleton.index_of("Chest"))
        self.direction_joint = max(0, skeleton.index_of("Hips"))
        self.position_window = 31
        self.direction_window = 61
        self.contact_speed = 0.15
        self.db = MmDatabase()
        self.db.nbones = skeleton.count() + 1
        self.db.names.append("Simulation")
        self.db.parents.append(-1)
        for j in range(skeleton.count()):
            self.db.names.append(skeleton.names[j])
            self.db.parents.append(skeleton.parents[j] + 1)
        self.skeleton = skeleton^
        self.db.resolve_bones()

    def add_clip(
        mut self,
        clip: RetargetClip,
        mirror: Bool = False,
        start: Int = 0,
        stop: Int = -1,
        stance: Int = 0,
    ):
        """Appends frames [start, stop) of `clip` (resampled to 60 Hz) as one range with `stance` tag."""
        var sk = self.skeleton.copy()
        var nj = sk.count()
        var s_end = clip.frame_count() if stop < 0 else min(stop, clip.frame_count())
        if s_end - start < 8:
            return
        # resample to 60 fps
        var src_rate = clip.sample_rate
        var dur = Float32(s_end - 1 - start) / src_rate
        var nf = Int(dur * MM_FPS) + 1
        var lrot = List[List[Quat]]()
        var root = List[Vec3]()
        for f in range(nf):
            var t = Float32(f) / MM_FPS * src_rate + Float32(start)
            var a = min(Int(t), s_end - 1)
            var b = min(a + 1, s_end - 1)
            var u = t - Float32(a)
            var rs = List[Quat](capacity=nj)
            for j in range(nj):
                rs.append(clip.rotations[a][j].slerp(clip.rotations[b][j], u))
            lrot.append(rs^)
            root.append(clip.root[a] + (clip.root[b] - clip.root[a]) * u)
        # global transforms (and mirrored)
        var gpos = List[List[Vec3]]()
        var grot = List[List[Quat]]()
        for f in range(nf):
            var gp = List[Vec3]()
            var gr = List[Quat]()
            sk.world(lrot[f], root[f], gp, gr)
            if mirror:
                var mp = List[Vec3](length=nj, fill=Vec3())
                var mr = List[Quat](length=nj, fill=Quat())
                for j in range(nj):
                    var o = self.mirror_of[j]
                    mp[j] = Vec3(-gp[o].x, gp[o].y, gp[o].z)
                    mr[j] = Quat(gr[o].x, -gr[o].y, -gr[o].z, gr[o].w)
                gp = mp^
                gr = mr^
            gpos.append(gp^)
            grot.append(gr^)
        # local rotations from the (possibly mirrored) globals, with sign continuity
        var rot = List[List[Quat]]()
        for f in range(nf):
            var rs = List[Quat](capacity=nj)
            for j in range(nj):
                var p = sk.parents[j]
                var q = grot[f][j] if p < 0 else grot[f][p].conjugate().multiply(grot[f][j]).normalized()
                if f > 0 and q.dot(rot[f - 1][j]) < 0:
                    q = Quat(-q.x, -q.y, -q.z, -q.w)
                rs.append(q)
            rot.append(rs^)
        # simulation bone
        var sim_p = List[Vec3](capacity=nf)
        var sim_d = List[Vec3](capacity=nf)
        for f in range(nf):
            var pp = gpos[f][self.position_joint]
            sim_p.append(Vec3(pp.x, 0, pp.z))
            var d = grot[f][self.direction_joint].rotate(Vec3(0, 0, 1))
            d = Vec3(d.x, 0, d.z)
            var l = d.length()
            sim_d.append(d * (Float32(1) / l) if l > Float32(1.0e-6) else Vec3(0, 0, 1))
        sim_p = _smooth_vec(sim_p, self.position_window)
        sim_d = _smooth_vec(sim_d, self.direction_window)
        var nb = nj + 1
        var pos = List[Vec3](length=nf * nb, fill=Vec3())
        var qr = List[Quat](length=nf * nb, fill=Quat())
        for f in range(nf):
            var d = sim_d[f]
            var l = d.length()
            d = d * (Float32(1) / l) if l > Float32(1.0e-6) else Vec3(0, 0, 1)
            var sr = mm_quat_between(Vec3(0, 0, 1), d)
            if f > 0 and sr.dot(qr[(f - 1) * nb]) < 0:
                sr = Quat(-sr.x, -sr.y, -sr.z, -sr.w)
            pos[f * nb] = sim_p[f]
            qr[f * nb] = sr
            for j in range(nj):
                var p = sk.parents[j]
                if p < 0:
                    pos[f * nb + j + 1] = mm_quat_inv_mul_vec(sr, gpos[f][j] - sim_p[f])
                    qr[f * nb + j + 1] = mm_quat_inv(sr).multiply(rot[f][j]).normalized()
                else:
                    pos[f * nb + j + 1] = sk.rest_t[j]
                    qr[f * nb + j + 1] = rot[f][j]
        # velocities (central differences, linear extrapolation at the ends)
        var vel = List[Vec3](length=nf * nb, fill=Vec3())
        var ang = List[Vec3](length=nf * nb, fill=Vec3())
        for f in range(1, nf - 1):
            for j in range(nb):
                var a = (f - 1) * nb + j
                var c = f * nb + j
                var b = (f + 1) * nb + j
                vel[c] = ((pos[b] - pos[c]) * MM_FPS + (pos[c] - pos[a]) * MM_FPS) * Float32(0.5)
                var w1 = mm_quat_to_scaled_angle_axis(mm_quat_abs(mm_quat_mul_inv(qr[b], qr[c])))
                var w0 = mm_quat_to_scaled_angle_axis(mm_quat_abs(mm_quat_mul_inv(qr[c], qr[a])))
                ang[c] = (w1 * MM_FPS + w0 * MM_FPS) * Float32(0.5)
        for j in range(nb):
            vel[j] = vel[nb + j] - (vel[3 * nb + j] - vel[2 * nb + j])
            ang[j] = ang[nb + j] - (ang[3 * nb + j] - ang[2 * nb + j])
            var l = (nf - 1) * nb + j
            vel[l] = vel[l - nb] + (vel[l - nb] - vel[l - 2 * nb])
            ang[l] = ang[l - nb] + (ang[l - nb] - ang[l - 2 * nb])
        # contacts: toe speed under the threshold, then a 6-frame majority filter
        var toes = [self.db.bone_left_toe, self.db.bone_right_toe]
        var raw = List[Bool](length=nf * 2, fill=False)
        for f in range(nf):
            for c in range(2):
                if toes[c] < 0:
                    continue
                var g = mm_fk_velocity(pos, vel, qr, ang, f * nb, self.db.parents, toes[c])
                raw[f * 2 + c] = g[1].length() < self.contact_speed
        var first = self.db.nframes
        for f in range(nf):
            for c in range(2):
                var cnt = 0
                for k in range(-3, 3):
                    var g = min(max(f + k, 0), nf - 1)
                    if raw[g * 2 + c]:
                        cnt += 1
                self.db.contacts.append(cnt >= 3)
        for i in range(nf * nb):
            self.db.pos.append(pos[i])
            self.db.vel.append(vel[i])
            self.db.rot.append(qr[i])
            self.db.ang.append(ang[i])
        var clip_idx = len(self.db.range_starts)
        for f in range(nf):
            self.db.frame_clip_indices.append(clip_idx)
            self.db.frame_source_indices.append(f)
            self.db.frame_times.append(Float32(f) / MM_FPS)
            self.db.frame_stances.append(stance)
        self.db.nframes += nf
        self.db.range_starts.append(first)
        self.db.range_stops.append(first + nf)

    def finish(mut self, w: MmFeatureWeights = MmFeatureWeights.default()) -> MmDatabase:
        self.db.build_matching_features(w)
        return self.db.copy()
