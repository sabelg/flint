"""Poses: every node's local translation, rotation and scale, sampled from a
clip, blended, masked, added and inertialized (package 3.3 / v4).

Upgrades in Flint v4:
- glTF 2.0 `INTERP_STEP` (`<=` binary search reaching final keyframe) and exact
  `INTERP_CUBICSPLINE` Hermite spline evaluation (`[in_tan, vertex, out_tan]`).
- Zero-allocation topological `SkeletonInstance` (`parents` + `topo_order` cached
  once on bind/resize, flat linear FK in `update_matrices`) plus
  `prev_world_matrices` / `snapshot_prev_matrices` for exact motion vectors and
  non-mutating `Pose` / `SkeletonInstance` helpers.
- Bollo (GDC 2018) scalar-axis clamped rotational `Inertializer` (monotonic angle
  decay with zero pi-overshoot), scale inertialization, fast `is_settled` early-out
  paying zero per-bone trig when settled, and `reparent_socket_inertial` for
  seamless world-space weapon/hardpoint re-parenting.
"""
from std.math import isfinite, sqrt
from flint.core.detmath import det_sin, det_cos, det_acos
from flint.core.math import Vec3
from flint.core.serial import BlobReader, BlobWriter
from flint.core.transform import Quat, Mat4, trs
from flint.core.ik import solve_two_bone_pole
from flint.anim.inertialize import (
    InertializeScalar,
    InertializeVec3,
    InertializeQuat,
    halflife_to_bollo_duration,
)
from flint.assets.model import (
    NativeModel, INTERP_STEP, INTERP_CUBICSPLINE,
)


@always_inline
def _safe_unit_quat(quat: Quat) -> Quat:
    """Returns a finite unit quaternion, falling back to identity on zero-length or non-finite input."""
    if not (isfinite(quat.x) and isfinite(quat.y) and isfinite(quat.z) and isfinite(quat.w)):
        return Quat()
    var l2 = quat.length_squared()
    if not isfinite(l2) or l2 < Float32(1.0e-12):
        return Quat()
    var inv = Float32(1.0) / sqrt(l2)
    return Quat(quat.x * inv, quat.y * inv, quat.z * inv, quat.w * inv)


@always_inline
def _safe_quat_delta(q_to: Quat, q_from: Quat) -> Quat:
    """Shortest-arc relative rotation `q_to * q_from^-1` with hemisphere alignment (`dot < 0 -> negate`)
    and zero-length quaternion fallback to identity."""
    var a = _safe_unit_quat(q_to)
    var b = _safe_unit_quat(q_from)
    if a.dot(b) < Float32(0.0):
        a = Quat(-a.x, -a.y, -a.z, -a.w)
    return _safe_unit_quat(a.multiply(b.conjugate())).shortest()


@always_inline
def _safe_slerp(a: Quat, b: Quat, amount: Float32) -> Quat:
    """Hemisphere-aligned slerp (`dot < 0 -> negate`) with zero-length/non-finite quaternion fallback."""
    var qa = _safe_unit_quat(a)
    var qb = _safe_unit_quat(b)
    if qa.dot(qb) < Float32(0.0):
        qb = Quat(-qb.x, -qb.y, -qb.z, -qb.w)
    return _safe_unit_quat(qa.slerp(qb, amount))


@always_inline
def det_quat_to_scaled_angle(quat: Quat) -> Vec3:
    """Deterministic quaternion logarithm doubled (axis * angle in [0, pi])."""
    var q = _safe_unit_quat(quat).shortest()
    var length = sqrt(q.x * q.x + q.y * q.y + q.z * q.z)
    if length < Float32(0.00001):
        return Vec3(q.x * Float32(2.0), q.y * Float32(2.0), q.z * Float32(2.0))
    var half = det_acos(max(Float32(-1.0), min(Float32(1.0), q.w)))
    var scale = Float32(2.0) * half / length
    return Vec3(q.x * scale, q.y * scale, q.z * scale)


@always_inline
def det_quat_from_scaled_angle(value: Vec3) -> Quat:
    """Deterministic quaternion exponential from scaled-angle vector."""
    if not (isfinite(value.x) and isfinite(value.y) and isfinite(value.z)):
        return Quat()
    var angle = value.length()
    if not isfinite(angle):
        return Quat()
    if angle < Float32(0.00001):
        return _safe_unit_quat(Quat(
            value.x * Float32(0.5),
            value.y * Float32(0.5),
            value.z * Float32(0.5),
            Float32(1.0),
        ))
    var half = angle * Float32(0.5)
    var scale = det_sin(half) / angle
    return _safe_unit_quat(Quat(value.x * scale, value.y * scale, value.z * scale, det_cos(half)))


def invert_affine_mat4(m: Mat4) -> Mat4:
    """Exact inverse of an affine 4x4 matrix `[A, t; 0, 1]` via 3x3 cofactor."""
    var a00 = m.at(0, 0)
    var a01 = m.at(0, 1)
    var a02 = m.at(0, 2)
    var a10 = m.at(1, 0)
    var a11 = m.at(1, 1)
    var a12 = m.at(1, 2)
    var a20 = m.at(2, 0)
    var a21 = m.at(2, 1)
    var a22 = m.at(2, 2)

    var c00 = a11 * a22 - a12 * a21
    var c01 = a12 * a20 - a10 * a22
    var c02 = a10 * a21 - a11 * a20
    var det = a00 * c00 + a01 * c01 + a02 * c02
    if abs(det) < Float32(1.0e-12):
        return Mat4()
    var inv_det = Float32(1.0) / det

    var c10 = a02 * a21 - a01 * a22
    var c11 = a00 * a22 - a02 * a20
    var c12 = a01 * a20 - a00 * a21
    var c20 = a01 * a12 - a02 * a11
    var c21 = a02 * a10 - a00 * a12
    var c22 = a00 * a11 - a01 * a10

    var out = Mat4()
    out.set(0, 0, c00 * inv_det)
    out.set(0, 1, c10 * inv_det)
    out.set(0, 2, c20 * inv_det)
    out.set(1, 0, c01 * inv_det)
    out.set(1, 1, c11 * inv_det)
    out.set(1, 2, c21 * inv_det)
    out.set(2, 0, c02 * inv_det)
    out.set(2, 1, c12 * inv_det)
    out.set(2, 2, c22 * inv_det)

    var tx = m.at(0, 3)
    var ty = m.at(1, 3)
    var tz = m.at(2, 3)
    out.set(0, 3, -(out.at(0, 0) * tx + out.at(0, 1) * ty + out.at(0, 2) * tz))
    out.set(1, 3, -(out.at(1, 0) * tx + out.at(1, 1) * ty + out.at(1, 2) * tz))
    out.set(2, 3, -(out.at(2, 0) * tx + out.at(2, 1) * ty + out.at(2, 2) * tz))
    return out^


def decompose_trs(m: Mat4) -> Tuple[Vec3, Quat, Vec3]:
    """Decomposes an affine TRS matrix into `(translation, rotation, scale)`."""
    var t = Vec3(m.at(0, 3), m.at(1, 3), m.at(2, 3))
    var c0 = Vec3(m.at(0, 0), m.at(1, 0), m.at(2, 0))
    var c1 = Vec3(m.at(0, 1), m.at(1, 1), m.at(2, 1))
    var c2 = Vec3(m.at(0, 2), m.at(1, 2), m.at(2, 2))
    var sx = c0.length()
    var sy = c1.length()
    var sz = c2.length()
    if sx < Float32(1.0e-6) or sy < Float32(1.0e-6) or sz < Float32(1.0e-6):
        return (t, Quat(), Vec3(sx, sy, sz))
    if c0.dot(c1.cross(c2)) < Float32(0.0):
        sx = -sx
    var r0 = c0 * (Float32(1.0) / sx)
    var r1 = c1 * (Float32(1.0) / sy)
    var r2 = c2 * (Float32(1.0) / sz)

    var trace = r0.x + r1.y + r2.z
    var q: Quat
    if trace > Float32(0.0):
        var s = sqrt(trace + Float32(1.0)) * Float32(2.0)
        q = Quat((r1.z - r2.y) / s, (r2.x - r0.z) / s, (r0.y - r1.x) / s, Float32(0.25) * s).normalized()
    elif r0.x > r1.y and r0.x > r2.z:
        var s = sqrt(max(Float32(1.0e-6), Float32(1.0) + r0.x - r1.y - r2.z)) * Float32(2.0)
        q = Quat(Float32(0.25) * s, (r0.y + r1.x) / s, (r2.x + r0.z) / s, (r1.z - r2.y) / s).normalized()
    elif r1.y > r2.z:
        var s = sqrt(max(Float32(1.0e-6), Float32(1.0) + r1.y - r0.x - r2.z)) * Float32(2.0)
        q = Quat((r0.y + r1.x) / s, Float32(0.25) * s, (r1.z + r2.y) / s, (r2.x - r0.z) / s).normalized()
    else:
        var s = sqrt(max(Float32(1.0e-6), Float32(1.0) + r2.z - r0.x - r1.y)) * Float32(2.0)
        q = Quat((r2.x + r0.z) / s, (r1.z + r2.y) / s, Float32(0.25) * s, (r0.y - r1.x) / s).normalized()
    return (t, _safe_unit_quat(q), Vec3(sx, sy, sz))


struct Pose(Copyable, Movable):
    var morphs: Dict[Int, List[Float32]]
    var t: List[Vec3]
    var r: List[Quat]
    var s: List[Vec3]

    def __init__(out self, count: Int = 0):
        self.morphs = Dict[Int, List[Float32]]()
        self.t = List[Vec3](length=count, fill=Vec3())
        self.r = List[Quat](length=count, fill=Quat())
        self.s = List[Vec3](length=count, fill=Vec3(1, 1, 1))

    def count(self) -> Int:
        return len(self.t)

    def resize(mut self, count: Int):
        if len(self.t) != count:
            self = Pose(count)

    def rest(mut self, model: NativeModel):
        """The model's rest pose (each node's base transform)."""
        self.resize(len(model.nodes))
        self.morphs.clear()
        for index in range(len(model.nodes)):
            if len(model.nodes[index].base_morph_weights) > 0:
                self.morphs[index] = model.nodes[index].base_morph_weights.copy()
            self.t[index] = model.nodes[index].base_translation
            self.r[index] = model.nodes[index].base_rotation
            self.s[index] = model.nodes[index].base_scale

    def read(mut self, model: NativeModel):
        """The model's current node transforms."""
        self.resize(len(model.nodes))
        self.morphs.clear()
        for index in range(len(model.nodes)):
            if len(model.nodes[index].morph_weights) > 0:
                self.morphs[index] = model.nodes[index].morph_weights.copy()
            self.t[index] = model.nodes[index].translation
            self.r[index] = model.nodes[index].rotation
            self.s[index] = model.nodes[index].scale

    def assign(mut self, other: Pose):
        self.resize(other.count())
        if len(other.morphs) > 0:
            self.morphs = other.morphs.copy()
        else:
            self.morphs.clear()
        for index in range(other.count()):
            self.t[index] = other.t[index]
            self.r[index] = other.r[index]
            self.s[index] = other.s[index]


def _topology_hash(model: NativeModel) -> UInt64:
    """Zero-allocation FNV-1a signature over node hierarchy edges."""
    var h = UInt64(14695981039346656037)
    var n = len(model.nodes)
    h = (h ^ UInt64(n)) * UInt64(1099511628211)
    for r in model.roots:
        h = (h ^ UInt64(r + 257)) * UInt64(1099511628211)
    for i in range(n):
        h = (h ^ UInt64(i + 1)) * UInt64(1099511628211)
        for ch in model.nodes[i].children:
            h = (h ^ UInt64(ch + 513)) * UInt64(1099511628211)
    return h


struct SkeletonInstance(Copyable, Movable):
    """Decoupled runtime skeleton instance: holds per-instance node transforms,
    topological cache, current & previous-frame world matrices without mutating
    the shared `NativeModel` asset."""
    var pose: Pose
    var world_matrices: List[Mat4]
    var prev_world_matrices: List[Mat4]
    var prev_morphs: Dict[Int, List[Float32]]
    var has_prev: Bool
    var node_count: Int
    var parents: List[Int]
    var topo_order: List[Int]
    var topo_signature: UInt64
    var socket_delta_t: Vec3
    var socket_delta_r: Quat

    def __init__(out self, count: Int = 0):
        self.pose = Pose(count)
        self.world_matrices = List[Mat4](length=count, fill=Mat4())
        self.prev_morphs = Dict[Int, List[Float32]]()
        self.prev_world_matrices = List[Mat4](length=count, fill=Mat4())
        self.has_prev = False
        self.node_count = count
        self.parents = List[Int](length=count, fill=-1)
        self.topo_order = List[Int](capacity=count)
        for i in range(count):
            self.topo_order.append(i)
        self.topo_signature = 0
        self.socket_delta_t = Vec3()
        self.socket_delta_r = Quat()

    def resize(mut self, count: Int):
        if self.node_count == count and len(self.world_matrices) == count and len(self.prev_world_matrices) == count:
            return
        self.node_count = count
        self.pose.resize(count)
        self.world_matrices = List[Mat4](length=count, fill=Mat4())
        self.prev_world_matrices = List[Mat4](length=count, fill=Mat4())
        self.has_prev = False
        self.parents = List[Int](length=count, fill=-1)
        self.topo_order = List[Int](capacity=count)
        for i in range(count):
            self.topo_order.append(i)
        self.topo_signature = 0

    def ensure_topology(mut self, model: NativeModel):
        """Builds `parents` and parent-before-child `topo_order` once per rig."""
        var n = len(model.nodes)
        var sig = _topology_hash(model)
        if self.node_count == n and self.topo_signature == sig and len(self.topo_order) == n and len(self.parents) == n:
            return
        self.resize(n)
        self.topo_signature = sig
        for i in range(n):
            self.parents[i] = -1
        for i in range(n):
            for ch in model.nodes[i].children:
                if ch >= 0 and ch < n and ch != i:
                    self.parents[ch] = i

        self.topo_order.clear()
        var visited = List[Bool](length=n, fill=False)
        for root in model.roots:
            if root >= 0 and root < n and self.parents[root] < 0 and not visited[root]:
                visited[root] = True
                self.topo_order.append(root)
        for i in range(n):
            if self.parents[i] < 0 and not visited[i]:
                visited[i] = True
                self.topo_order.append(i)
        var cursor = 0
        while cursor < len(self.topo_order):
            var u = self.topo_order[cursor]
            cursor += 1
            for ch in model.nodes[u].children:
                if ch >= 0 and ch < n and not visited[ch]:
                    visited[ch] = True
                    self.topo_order.append(ch)
        for i in range(n):
            if not visited[i]:
                visited[i] = True
                self.topo_order.append(i)

    def snapshot_prev_matrices(mut self):
        """Captures current `world_matrices` into `prev_world_matrices` with zero allocations."""
        if len(self.pose.morphs) > 0:
            self.prev_morphs = self.pose.morphs.copy()
        else:
            self.prev_morphs.clear()
        var n = len(self.world_matrices)
        if len(self.prev_world_matrices) != n:
            self.prev_world_matrices = List[Mat4](length=n, fill=Mat4())
        for i in range(n):
            self.prev_world_matrices[i] = self.world_matrices[i].copy()
        self.has_prev = True

    def reset_to_rest(mut self, model: NativeModel):
        self.ensure_topology(model)
        self.pose.rest(model)
        self.has_prev = False
        self.update_matrices(model)

    def apply_pose(mut self, new_pose: Pose, model: NativeModel):
        self.ensure_topology(model)
        self.pose.assign(new_pose)
        self.update_matrices(model)

    def update_matrices(mut self, model: NativeModel):
        """Zero-allocation, non-recursive topological forward kinematics."""
        self.ensure_topology(model)
        if self.pose.count() != self.node_count:
            self.pose.resize(self.node_count)
        for idx in range(self.node_count):
            var node = self.topo_order[idx]
            var local = trs(self.pose.t[node], self.pose.r[node], self.pose.s[node])
            var p = self.parents[node]
            if p >= 0:
                self.world_matrices[node] = self.world_matrices[p].multiply(local)
            else:
                self.world_matrices[node] = local^

    def global_position(self, node: Int) -> Vec3:
        """Model-space joint position read from `world_matrices` (or pose chain)."""
        if node < 0 or node >= self.node_count:
            return Vec3()
        if node < len(self.world_matrices):
            return Vec3(
                self.world_matrices[node].at(0, 3),
                self.world_matrices[node].at(1, 3),
                self.world_matrices[node].at(2, 3),
            )
        var pos = Vec3()
        var cur = node
        var iteration_guard = 0
        while cur >= 0 and iteration_guard < 128:
            pos = self.pose.t[cur] + self.pose.r[cur].rotate(pos)
            cur = self.parents[cur] if cur < len(self.parents) else -1
            iteration_guard += 1
        return pos

    def global_rotation(self, node: Int) -> Quat:
        """Model-space joint rotation computed directly from `self.pose` + `self.parents`."""
        if node < 0 or node >= self.pose.count():
            return Quat()
        var rot = Quat()
        var cur = node
        var iteration_guard = 0
        while cur >= 0 and iteration_guard < 128:
            rot = _safe_unit_quat(self.pose.r[cur]).multiply(rot)
            cur = self.parents[cur] if cur < len(self.parents) else -1
            iteration_guard += 1
        return _safe_unit_quat(rot)

    def pose_global_position(self, node: Int) -> Vec3:
        """Model-space joint position computed directly from `self.pose` + `self.parents`
        (including parent scales) without requiring a full `update_matrices()` pass."""
        if node < 0 or node >= self.pose.count():
            return Vec3()
        var pos = Vec3()
        var cur = node
        var iteration_guard = 0
        while cur >= 0 and iteration_guard < 128:
            var s = self.pose.s[cur]
            pos = Vec3(pos.x * s.x, pos.y * s.y, pos.z * s.z)
            pos = self.pose.t[cur] + self.pose.r[cur].rotate(pos)
            cur = self.parents[cur] if cur < len(self.parents) else -1
            iteration_guard += 1
        return pos

    def global_scale(self, node: Int) -> Vec3:
        """Accumulated world scale of `node` computed directly from `self.pose.s` + `self.parents`."""
        if node < 0 or node >= self.pose.count():
            return Vec3(1.0, 1.0, 1.0)
        var sc = Vec3(1.0, 1.0, 1.0)
        var cur = node
        var iteration_guard = 0
        while cur >= 0 and iteration_guard < 128:
            var s = self.pose.s[cur]
            sc = Vec3(sc.x * s.x, sc.y * s.y, sc.z * s.z)
            cur = self.parents[cur] if cur < len(self.parents) else -1
            iteration_guard += 1
        return sc

    def offset_node(
        mut self,
        node: Int,
        model_delta: Vec3,
        model: NativeModel,
        update_mats: Bool = True,
    ):
        """Moves a joint in `self.pose` by a model-space offset (accounting for parent world
        rotation and parent world scale) without mutating `model`."""
        self.ensure_topology(model)
        if node < 0 or node >= self.node_count:
            return
        var parent = self.parents[node]
        var local = model_delta
        if parent >= 0:
            local = self.global_rotation(parent).conjugate().rotate(model_delta)
            var pscale = self.global_scale(parent)
            local = Vec3(
                local.x / pscale.x if abs(pscale.x) > Float32(1.0e-6) else local.x,
                local.y / pscale.y if abs(pscale.y) > Float32(1.0e-6) else local.y,
                local.z / pscale.z if abs(pscale.z) > Float32(1.0e-6) else local.z,
            )
        self.pose.t[node] = self.pose.t[node] + local
        if update_mats:
            self.update_matrices(model)

    def rotate_node_model(
        mut self,
        node: Int,
        rotation: Quat,
        model: NativeModel,
        update_mats: Bool = True,
    ):
        """Turns a joint in `self.pose` by a model-space rotation without mutating `model`."""
        self.ensure_topology(model)
        if node < 0 or node >= self.node_count:
            return
        var parent = self.parents[node]
        var parent_rot = self.global_rotation(parent) if parent >= 0 else Quat()
        var safe_rot = _safe_unit_quat(rotation)
        var local_delta = parent_rot.conjugate().multiply(safe_rot).multiply(parent_rot)
        self.pose.r[node] = _safe_unit_quat(local_delta.multiply(_safe_unit_quat(self.pose.r[node])))
        if update_mats:
            self.update_matrices(model)

    def solve_two_bone(
        mut self,
        upper: Int,
        middle: Int,
        end: Int,
        target: Vec3,
        pole_pos: Vec3,
        model: NativeModel,
        weight: Float32 = 1.0,
        update_mats: Bool = True,
    ):
        """Solves pole-tracked two-bone IK directly on `self.pose` without mutating `model`."""
        self.ensure_topology(model)
        if upper < 0 or middle < 0 or end < 0 or weight <= Float32(0.0):
            return
        var a = self.pose_global_position(upper)
        var b = self.pose_global_position(middle)
        var c = self.pose_global_position(end)
        var goal = c + (target - c) * min(Float32(1.0), weight)
        var res = solve_two_bone_pole(
            a, b, c, goal, pole_pos,
            self.global_rotation(upper),
            self.global_rotation(middle),
        )
        self.pose.r[upper] = _safe_unit_quat(_safe_unit_quat(self.pose.r[upper]).multiply(_safe_unit_quat(res[0])))
        self.pose.r[middle] = _safe_unit_quat(_safe_unit_quat(self.pose.r[middle]).multiply(_safe_unit_quat(res[1])))
        if update_mats:
            self.update_matrices(model)


def write_pose(mut model: NativeModel, pose: Pose):
    """Puts the pose into the model's nodes (one revision bump)."""
    var count = min(len(model.nodes), pose.count())
    for index in range(count):
        model.nodes[index].translation = pose.t[index]
        model.nodes[index].rotation = pose.r[index]
        model.nodes[index].scale = pose.s[index]
    for pair in pose.morphs.items():
        if pair.key >= 0 and pair.key < count:
            model.nodes[pair.key].morph_weights = pair.value.copy()
    model.transforms_revision += 1


def sample_pose(model: NativeModel, clip: Int, time_seconds: Float32, mut pose: Pose):
    """Samples `clip` at `time_seconds` over the rest pose, supporting glTF 2.0
    `LINEAR`, `STEP` (`<=` binary search reaching final keyframe), and exact
    `CUBICSPLINE` Hermite tangents (`[in_tan, vertex, out_tan]`)."""
    pose.rest(model)
    if clip < 0 or clip >= len(model.animations):
        return
    ref animation = model.animations[clip]
    var dur = animation.duration if (isfinite(animation.duration) and animation.duration >= Float32(0.0)) else Float32(0.0)
    var safe_t = time_seconds if isfinite(time_seconds) else Float32(0.0)
    var time = max(Float32(0), min(dur, safe_t))
    for channel in animation.channels:
        var key_count = len(channel.times)
        if channel.node < 0 or channel.node >= pose.count() or key_count == 0:
            continue
        var lower = 0
        var next = 0
        if key_count > 1:
            if time <= channel.times[0]:
                lower = 0
                next = 0
            elif time >= channel.times[key_count - 1]:
                lower = key_count - 1
                next = lower
            else:
                var lower_bound = 0
                var upper_bound = key_count - 1
                while lower_bound + 1 < upper_bound:
                    var middle = (lower_bound + upper_bound) // 2
                    if channel.times[middle] <= time:
                        lower_bound = middle
                    else:
                        upper_bound = middle
                lower = lower_bound
                next = upper_bound

        var is_step = channel.step or channel.interp_mode == INTERP_STEP
        var is_cubic = (not is_step) and channel.interp_mode == INTERP_CUBICSPLINE
        var dt_seg = channel.times[next] - channel.times[lower]
        var amount = Float32(0)
        if not is_step and next != lower and dt_seg > Float32(0):
            amount = max(Float32(0), min(Float32(1), (time - channel.times[lower]) / dt_seg))

        if channel.path == 3:
            pose.morphs[channel.node] = channel.sample_weights(lower, next, amount, dt_seg)
            continue
        var components = channel.components()
        if is_cubic:
            var stride = components * 3
            var v0_at = lower * stride + components
            var out_tan0_at = lower * stride + components * 2
            var in_tan1_at = next * stride
            var v1_at = next * stride + components
            if v0_at + components > len(channel.values) or v1_at + components > len(channel.values):
                continue
            if next == lower or dt_seg <= Float32(0):
                if channel.path == 0:
                    pose.t[channel.node] = Vec3(channel.values[v0_at], channel.values[v0_at + 1], channel.values[v0_at + 2])
                elif channel.path == 1:
                    pose.r[channel.node] = _safe_unit_quat(
                        Quat(channel.values[v0_at], channel.values[v0_at + 1], channel.values[v0_at + 2], channel.values[v0_at + 3])
                    )
                else:
                    pose.s[channel.node] = Vec3(channel.values[v0_at], channel.values[v0_at + 1], channel.values[v0_at + 2])
            else:
                var s2 = amount * amount
                var s3 = s2 * amount
                var h00 = Float32(2.0) * s3 - Float32(3.0) * s2 + Float32(1.0)
                var h10 = (s3 - Float32(2.0) * s2 + amount) * dt_seg
                var h01 = Float32(-2.0) * s3 + Float32(3.0) * s2
                var h11 = (s3 - s2) * dt_seg
                if channel.path == 0:
                    pose.t[channel.node] = Vec3(
                        h00 * channel.values[v0_at] + h10 * channel.values[out_tan0_at] + h01 * channel.values[v1_at] + h11 * channel.values[in_tan1_at],
                        h00 * channel.values[v0_at + 1] + h10 * channel.values[out_tan0_at + 1] + h01 * channel.values[v1_at + 1] + h11 * channel.values[in_tan1_at + 1],
                        h00 * channel.values[v0_at + 2] + h10 * channel.values[out_tan0_at + 2] + h01 * channel.values[v1_at + 2] + h11 * channel.values[in_tan1_at + 2],
                    )
                elif channel.path == 1:
                    var q0 = _safe_unit_quat(
                        Quat(channel.values[v0_at], channel.values[v0_at + 1], channel.values[v0_at + 2], channel.values[v0_at + 3])
                    )
                    var q1 = _safe_unit_quat(
                        Quat(channel.values[v1_at], channel.values[v1_at + 1], channel.values[v1_at + 2], channel.values[v1_at + 3])
                    )
                    var out_tan0 = Quat(
                        channel.values[out_tan0_at],
                        channel.values[out_tan0_at + 1],
                        channel.values[out_tan0_at + 2],
                        channel.values[out_tan0_at + 3],
                    )
                    var in_tan1 = Quat(
                        channel.values[in_tan1_at],
                        channel.values[in_tan1_at + 1],
                        channel.values[in_tan1_at + 2],
                        channel.values[in_tan1_at + 3],
                    )
                    if q0.dot(q1) < Float32(0.0):
                        q1 = Quat(-q1.x, -q1.y, -q1.z, -q1.w)
                        in_tan1 = Quat(-in_tan1.x, -in_tan1.y, -in_tan1.z, -in_tan1.w)
                    var raw = Quat(
                        h00 * q0.x + h10 * out_tan0.x + h01 * q1.x + h11 * in_tan1.x,
                        h00 * q0.y + h10 * out_tan0.y + h01 * q1.y + h11 * in_tan1.y,
                        h00 * q0.z + h10 * out_tan0.z + h01 * q1.z + h11 * in_tan1.z,
                        h00 * q0.w + h10 * out_tan0.w + h01 * q1.w + h11 * in_tan1.w,
                    )
                    var raw_l2 = raw.length_squared()
                    if (
                        not (isfinite(raw.x) and isfinite(raw.y) and isfinite(raw.z) and isfinite(raw.w))
                        or not isfinite(raw_l2)
                        or raw_l2 < Float32(1.0e-12)
                    ):
                        pose.r[channel.node] = _safe_slerp(q0, q1, amount)
                    else:
                        var inv = Float32(1.0) / sqrt(raw_l2)
                        pose.r[channel.node] = Quat(raw.x * inv, raw.y * inv, raw.z * inv, raw.w * inv)
                else:
                    pose.s[channel.node] = Vec3(
                        h00 * channel.values[v0_at] + h10 * channel.values[out_tan0_at] + h01 * channel.values[v1_at] + h11 * channel.values[in_tan1_at],
                        h00 * channel.values[v0_at + 1] + h10 * channel.values[out_tan0_at + 1] + h01 * channel.values[v1_at + 1] + h11 * channel.values[in_tan1_at + 1],
                        h00 * channel.values[v0_at + 2] + h10 * channel.values[out_tan0_at + 2] + h01 * channel.values[v1_at + 2] + h11 * channel.values[in_tan1_at + 2],
                    )
            continue

        var first = lower * components
        var second = next * components
        if first + components > len(channel.values) or second + components > len(channel.values):
            continue
        if channel.path == 0:
            pose.t[channel.node] = Vec3(
                channel.values[first] + (channel.values[second] - channel.values[first]) * amount,
                channel.values[first + 1] + (channel.values[second + 1] - channel.values[first + 1]) * amount,
                channel.values[first + 2] + (channel.values[second + 2] - channel.values[first + 2]) * amount,
            )
        elif channel.path == 1:
            var a = Quat(channel.values[first], channel.values[first + 1], channel.values[first + 2], channel.values[first + 3])
            var b = Quat(channel.values[second], channel.values[second + 1], channel.values[second + 2], channel.values[second + 3])
            pose.r[channel.node] = _safe_slerp(a, b, amount)
        else:
            pose.s[channel.node] = Vec3(
                channel.values[first] + (channel.values[second] - channel.values[first]) * amount,
                channel.values[first + 1] + (channel.values[second + 1] - channel.values[first + 1]) * amount,
                channel.values[first + 2] + (channel.values[second + 2] - channel.values[first + 2]) * amount,
            )


def lerp3(a: Vec3, b: Vec3, w: Float32) -> Vec3:
    return a + (b - a) * w


def _blend_morph_weights(mut base: Pose, other: Pose, index: Int, weight: Float32):
    if index not in base.morphs or index not in other.morphs:
        return
    try:
        ref dst = base.morphs[index]
        ref src = other.morphs[index]
        for j in range(min(len(dst), len(src))):
            dst[j] += weight * (src[j] - dst[j])
    except:
        return


def blend_into(mut base: Pose, other: Pose, weight: Float32):
    """Blends base pose toward other by weight, across every node."""
    if not isfinite(weight) or weight <= 0:
        return
    var count = min(base.count(), other.count())
    for index in other.morphs.keys():
        _blend_morph_weights(base, other, index, min(Float32(1), weight))
    if weight >= 1:
        for index in range(count):
            base.t[index] = other.t[index]
            base.r[index] = _safe_unit_quat(other.r[index])
            base.s[index] = other.s[index]
        return
    for index in range(count):
        base.t[index] = lerp3(base.t[index], other.t[index], weight)
        base.r[index] = _safe_slerp(base.r[index], other.r[index], weight)
        base.s[index] = lerp3(base.s[index], other.s[index], weight)


def blend_masked(mut base: Pose, other: Pose, mask: List[Float32], weight: Float32):
    """An override layer: each node moves toward other by weight x its mask
    weight; nodes outside the mask keep the base."""
    if not isfinite(weight) or weight <= 0:
        return
    var count = min(min(base.count(), other.count()), len(mask))
    for index in range(count):
        var mw = mask[index]
        if not isfinite(mw):
            continue
        var w = min(Float32(1), mw * weight)
        if not isfinite(w) or w <= 0:
            continue
        if len(other.morphs) > 0:
            _blend_morph_weights(base, other, index, w)
        if w >= 1:
            base.t[index] = other.t[index]
            base.r[index] = _safe_unit_quat(other.r[index])
            base.s[index] = other.s[index]
            continue
        base.t[index] = lerp3(base.t[index], other.t[index], w)
        base.r[index] = _safe_slerp(base.r[index], other.r[index], w)
        base.s[index] = lerp3(base.s[index], other.s[index], w)


def add_additive(mut base: Pose, layer: Pose, reference: Pose, mask: List[Float32], weight: Float32):
    """An additive layer: layer's change from reference, times weight x the
    node's mask weight, on top of base (rotation: base * delta, translation
    added, scale multiplied by lerp(1, layer.s / ref.s, mw))."""
    if not isfinite(weight) or weight <= 0:
        return
    var count = min(min(base.count(), layer.count()), min(reference.count(), len(mask)))
    var identity = Quat()
    for index in range(count):
        var mw = mask[index]
        if not isfinite(mw):
            continue
        var w = mw * weight
        if not isfinite(w) or w <= 0:
            continue
        if index in layer.morphs and index in reference.morphs and index in base.morphs:
            try:
                ref dst = base.morphs[index]
                ref src = layer.morphs[index]
                ref rest = reference.morphs[index]
                for j in range(min(len(dst), min(len(src), len(rest)))):
                    dst[j] += w * (src[j] - rest[j])
            except:
                pass
        var ref_r = _safe_unit_quat(reference.r[index])
        var lay_r = _safe_unit_quat(layer.r[index])
        if ref_r.dot(lay_r) < Float32(0.0):
            lay_r = Quat(-lay_r.x, -lay_r.y, -lay_r.z, -lay_r.w)
        var delta = _safe_unit_quat(ref_r.conjugate().multiply(lay_r)).shortest()
        var base_r = _safe_unit_quat(base.r[index])
        base.r[index] = _safe_unit_quat(base_r.multiply(_safe_slerp(identity, delta, w)))
        base.t[index] = base.t[index] + (layer.t[index] - reference.t[index]) * w
        var rx = layer.s[index].x / reference.s[index].x if abs(reference.s[index].x) > Float32(1.0e-5) else Float32(1.0)
        var ry = layer.s[index].y / reference.s[index].y if abs(reference.s[index].y) > Float32(1.0e-5) else Float32(1.0)
        var rz = layer.s[index].z / reference.s[index].z if abs(reference.s[index].z) > Float32(1.0e-5) else Float32(1.0)
        base.s[index] = Vec3(
            base.s[index].x * (Float32(1.0) + (rx - Float32(1.0)) * w),
            base.s[index].y * (Float32(1.0) + (ry - Float32(1.0)) * w),
            base.s[index].z * (Float32(1.0) + (rz - Float32(1.0)) * w),
        )


def full_mask(count: Int) -> List[Float32]:
    return List[Float32](length=count, fill=1)


struct Inertializer(Copyable, Movable):
    """Unified Bollo (GDC 2018) zero-overshoot finite-duration quintic inertializer
    for joint TRS (`t`, `r`, `s`) and `Pose.morphs`, powered by `flint.anim.inertialize`.

    On transition, fits C^2 zero-overshoot quintic polynomials reaching exact 0 at
    finite duration `t1` (no infinite spring tail), and pays zero per-bone trig
    when `is_settled == True`.
    """
    var has_pose: Bool
    var is_settled: Bool
    var has_prev_settled: Bool
    var quintic_active: Bool
    var inertialize_morphs: Bool
    var last_dt: Float32
    var out_t: List[Vec3]
    var out_r: List[Quat]
    var out_s: List[Vec3]
    var prev_t: List[Vec3]
    var prev_r: List[Quat]
    var prev_s: List[Vec3]
    var out_vel_t: List[Vec3]
    var out_vel_r: List[Vec3]
    var out_vel_s: List[Vec3]
    var off_t: List[Vec3]
    var vel_t: List[Vec3]
    var off_r: List[Vec3]
    var vel_r: List[Vec3]
    var rot_axis: List[Vec3]
    var rot_ang: List[Float32]
    var rot_vel: List[Float32]
    var off_s: List[Vec3]
    var vel_s: List[Vec3]
    var quintic_t: List[InertializeVec3]
    var quintic_r: List[InertializeQuat]
    var quintic_s: List[InertializeVec3]
    var out_morphs: Dict[Int, List[Float32]]
    var prev_morphs: Dict[Int, List[Float32]]
    var out_vel_morphs: Dict[Int, List[Float32]]
    var off_morphs: Dict[Int, List[Float32]]
    var quintic_morphs: Dict[Int, List[InertializeScalar]]

    def __init__(out self):
        self.has_pose = False
        self.is_settled = True
        self.has_prev_settled = False
        self.quintic_active = False
        self.inertialize_morphs = True
        self.last_dt = Float32(0.0166667)
        self.out_t = List[Vec3]()
        self.out_r = List[Quat]()
        self.out_s = List[Vec3]()
        self.prev_t = List[Vec3]()
        self.prev_r = List[Quat]()
        self.prev_s = List[Vec3]()
        self.out_vel_t = List[Vec3]()
        self.out_vel_r = List[Vec3]()
        self.out_vel_s = List[Vec3]()
        self.off_t = List[Vec3]()
        self.vel_t = List[Vec3]()
        self.off_r = List[Vec3]()
        self.vel_r = List[Vec3]()
        self.rot_axis = List[Vec3]()
        self.rot_ang = List[Float32]()
        self.rot_vel = List[Float32]()
        self.off_s = List[Vec3]()
        self.vel_s = List[Vec3]()
        self.quintic_t = List[InertializeVec3]()
        self.quintic_r = List[InertializeQuat]()
        self.quintic_s = List[InertializeVec3]()
        self.out_morphs = Dict[Int, List[Float32]]()
        self.prev_morphs = Dict[Int, List[Float32]]()
        self.out_vel_morphs = Dict[Int, List[Float32]]()
        self.off_morphs = Dict[Int, List[Float32]]()
        self.quintic_morphs = Dict[Int, List[InertializeScalar]]()

    @staticmethod
    def _write_quintic_scalar(s: InertializeScalar, mut writer: BlobWriter):
        writer.f32(s.x0)
        writer.f32(s.v0)
        writer.f32(s.a0)
        writer.f32(s.A)
        writer.f32(s.B)
        writer.f32(s.C)
        writer.f32(s.t1)
        writer.f32(s.elapsed)
        writer.f32(s.sign)

    @staticmethod
    def _read_quintic_scalar(mut reader: BlobReader) -> InertializeScalar:
        var s = InertializeScalar()
        s.x0 = reader.f32()
        s.v0 = reader.f32()
        s.a0 = reader.f32()
        s.A = reader.f32()
        s.B = reader.f32()
        s.C = reader.f32()
        s.t1 = reader.f32()
        s.elapsed = reader.f32()
        s.sign = reader.f32()
        return s

    def write_history(self, mut writer: BlobWriter):
        writer.boolean(self.has_pose)
        writer.boolean(self.is_settled)
        writer.boolean(self.has_prev_settled)
        writer.f32(self.last_dt)
        writer.integer(len(self.out_t))
        for i in range(len(self.out_t)):
            writer.vec3(self.out_t[i])
            writer.quat(self.out_r[i])
            writer.vec3(self.out_s[i])
            writer.vec3(self.prev_t[i])
            writer.quat(self.prev_r[i])
            writer.vec3(self.prev_s[i])
            writer.vec3(self.out_vel_t[i])
            writer.vec3(self.out_vel_r[i])
            writer.vec3(self.out_vel_s[i])
            writer.vec3(self.off_t[i])
            writer.vec3(self.vel_t[i])
            writer.vec3(self.off_r[i])
            writer.vec3(self.vel_r[i])
            writer.vec3(self.rot_axis[i])
            writer.f32(self.rot_ang[i])
            writer.f32(self.rot_vel[i])
            writer.vec3(self.off_s[i])
            writer.vec3(self.vel_s[i])
        writer.boolean(self.quintic_active)
        writer.boolean(self.inertialize_morphs)
        if self.quintic_active:
            for i in range(len(self.out_t)):
                writer.vec3(self.quintic_t[i].axis)
                Self._write_quintic_scalar(self.quintic_t[i].scalar, writer)
                writer.vec3(self.quintic_r[i].axis)
                Self._write_quintic_scalar(self.quintic_r[i].scalar, writer)
                writer.vec3(self.quintic_s[i].axis)
                Self._write_quintic_scalar(self.quintic_s[i].scalar, writer)

    def read_history(mut self, mut reader: BlobReader) raises:
        var has_pose = reader.boolean()
        var settled = reader.boolean()
        var previous_settled = reader.boolean()
        var dt = reader.f32()
        var count = reader.integer()
        # Each joint stores fourteen vectors, two quaternions and two scalars.
        if reader.failed or count < 0 or count > 65536 or count > (reader.limit() - reader.offset) // 208:
            raise Error("Invalid inertial pose history length")
        self.resize(count)
        self.has_pose = has_pose
        self.is_settled = settled
        self.has_prev_settled = previous_settled
        self.quintic_active = False
        self.last_dt = dt
        for i in range(count):
            self.out_t[i] = reader.vec3()
            self.out_r[i] = reader.quat()
            self.out_s[i] = reader.vec3()
            self.prev_t[i] = reader.vec3()
            self.prev_r[i] = reader.quat()
            self.prev_s[i] = reader.vec3()
            self.out_vel_t[i] = reader.vec3()
            self.out_vel_r[i] = reader.vec3()
            self.out_vel_s[i] = reader.vec3()
            self.off_t[i] = reader.vec3()
            self.vel_t[i] = reader.vec3()
            self.off_r[i] = reader.vec3()
            self.vel_r[i] = reader.vec3()
            self.rot_axis[i] = reader.vec3()
            self.rot_ang[i] = reader.f32()
            self.rot_vel[i] = reader.f32()
            self.off_s[i] = reader.vec3()
            self.vel_s[i] = reader.vec3()
        if reader.offset + 2 <= reader.limit():
            var qa = reader.boolean()
            var im = reader.boolean()
            self.quintic_active = qa
            self.inertialize_morphs = im
            if qa:
                for i in range(count):
                    self.quintic_t[i].axis = reader.vec3()
                    self.quintic_t[i].scalar = Self._read_quintic_scalar(reader)
                    self.quintic_r[i].axis = reader.vec3()
                    self.quintic_r[i].scalar = Self._read_quintic_scalar(reader)
                    self.quintic_s[i].axis = reader.vec3()
                    self.quintic_s[i].scalar = Self._read_quintic_scalar(reader)

    def resize(mut self, count: Int):
        if len(self.out_t) == count:
            return
        self.out_t = List[Vec3](length=count, fill=Vec3())
        self.out_r = List[Quat](length=count, fill=Quat())
        self.out_s = List[Vec3](length=count, fill=Vec3(1, 1, 1))
        self.prev_t = List[Vec3](length=count, fill=Vec3())
        self.prev_r = List[Quat](length=count, fill=Quat())
        self.prev_s = List[Vec3](length=count, fill=Vec3(1, 1, 1))
        self.out_vel_t = List[Vec3](length=count, fill=Vec3())
        self.out_vel_r = List[Vec3](length=count, fill=Vec3())
        self.out_vel_s = List[Vec3](length=count, fill=Vec3())
        self.off_t = List[Vec3](length=count, fill=Vec3())
        self.vel_t = List[Vec3](length=count, fill=Vec3())
        self.off_r = List[Vec3](length=count, fill=Vec3())
        self.vel_r = List[Vec3](length=count, fill=Vec3())
        self.rot_axis = List[Vec3](length=count, fill=Vec3(0, 1, 0))
        self.rot_ang = List[Float32](length=count, fill=0.0)
        self.rot_vel = List[Float32](length=count, fill=0.0)
        self.off_s = List[Vec3](length=count, fill=Vec3())
        self.vel_s = List[Vec3](length=count, fill=Vec3())
        self.quintic_t = List[InertializeVec3](length=count, fill=InertializeVec3())
        self.quintic_r = List[InertializeQuat](length=count, fill=InertializeQuat())
        self.quintic_s = List[InertializeVec3](length=count, fill=InertializeVec3())
        self.out_morphs.clear()
        self.prev_morphs.clear()
        self.out_vel_morphs.clear()
        self.off_morphs.clear()
        self.quintic_morphs.clear()
        self.has_pose = False
        self.is_settled = True
        self.has_prev_settled = False
        self.quintic_active = False

    def reset(mut self):
        """Forget the last output: the next pose is shown as it is."""
        self.has_pose = False
        self.is_settled = True
        self.has_prev_settled = False
        self.quintic_active = False
        for i in range(len(self.off_t)):
            self.off_t[i] = Vec3()
            self.vel_t[i] = Vec3()
            self.off_r[i] = Vec3()
            self.vel_r[i] = Vec3()
            self.rot_ang[i] = Float32(0.0)
            self.rot_vel[i] = Float32(0.0)
            self.off_s[i] = Vec3()
            self.vel_s[i] = Vec3()
            self.quintic_t[i] = InertializeVec3()
            self.quintic_r[i] = InertializeQuat()
            self.quintic_s[i] = InertializeVec3()
        self.out_morphs.clear()
        self.prev_morphs.clear()
        self.out_vel_morphs.clear()
        self.off_morphs.clear()
        self.quintic_morphs.clear()

    def _arm_quintic_from_offsets(mut self, duration: Float32):
        """Arms Bollo quintic polynomials from current `off_t`/`rot_ang`/`off_s` offsets."""
        var count = len(self.off_t)
        for index in range(count):
            self.quintic_t[index].start(self.off_t[index], self.vel_t[index], duration)
            self.quintic_s[index].start(self.off_s[index], self.vel_s[index], duration)
            self.quintic_r[index].start_angle_axis(
                self.rot_axis[index], self.rot_ang[index], self.rot_vel[index], duration
            )
        self.quintic_active = True

    def _sync_settled_morphs(mut self, pose: Pose, dt: Float32):
        var keys = List[Int]()
        for k in pose.morphs.keys():
            keys.append(k)
        for ki in range(len(keys)):
            var node_idx = keys[ki]
            try:
                ref src_w = pose.morphs[node_idx]
                if dt > Float32(0.0):
                    if node_idx in self.out_morphs:
                        self.prev_morphs[node_idx] = self.out_morphs[node_idx].copy()
                    else:
                        self.prev_morphs[node_idx] = src_w.copy()
                self.out_morphs[node_idx] = src_w.copy()
            except:
                pass

    def _start_morph_quintics(
        mut self, pose: Pose, ahead: Pose, dt: Float32, duration: Float32
    ):
        var inv_dt = Float32(1.0) / max(Float32(1.0e-5), dt)
        var inv_last = Float32(1.0) / max(Float32(1.0e-5), self.last_dt)
        # Collect union of node keys across pose.morphs and out_morphs
        var keys = List[Int]()
        for k in pose.morphs.keys():
            keys.append(k)
        for k in self.out_morphs.keys():
            if k not in pose.morphs:
                keys.append(k)

        for ki in range(len(keys)):
            var node_idx = keys[ki]
            var n_cur = 0
            var n_out = 0
            try:
                if node_idx in pose.morphs:
                    n_cur = len(pose.morphs[node_idx])
                if node_idx in self.out_morphs:
                    n_out = len(self.out_morphs[node_idx])
            except:
                pass
            var n_w = max(n_cur, n_out)
            if n_w == 0:
                continue

            var q_list = List[InertializeScalar](length=n_w, fill=InertializeScalar())
            var off_list = List[Float32](length=n_w, fill=Float32(0.0))
            var vel_list = List[Float32](length=n_w, fill=Float32(0.0))
            for wi in range(n_w):
                var cur_v = Float32(0.0)
                var ahead_v = Float32(0.0)
                var out_v = Float32(0.0)
                var prev_v: Float32 = Float32(0.0)
                var out_vel_v = Float32(0.0)
                try:
                    if node_idx in pose.morphs and wi < len(pose.morphs[node_idx]):
                        cur_v = pose.morphs[node_idx][wi]
                    if node_idx in ahead.morphs and wi < len(ahead.morphs[node_idx]):
                        ahead_v = ahead.morphs[node_idx][wi]
                    else:
                        ahead_v = cur_v
                    if node_idx in self.out_morphs and wi < len(self.out_morphs[node_idx]):
                        out_v = self.out_morphs[node_idx][wi]
                    prev_v = out_v
                    if node_idx in self.prev_morphs and wi < len(self.prev_morphs[node_idx]):
                        prev_v = self.prev_morphs[node_idx][wi]
                    if (
                        not self.is_settled
                        and node_idx in self.out_vel_morphs
                        and wi < len(self.out_vel_morphs[node_idx])
                    ):
                        out_vel_v = self.out_vel_morphs[node_idx][wi]
                    elif self.has_prev_settled:
                        out_vel_v = (out_v - prev_v) * inv_last
                except:
                    _ = prev_v
                var src_vel = (ahead_v - cur_v) * inv_dt
                var offset = out_v - cur_v
                var rel_vel = out_vel_v - src_vel
                var sc = InertializeScalar()
                sc.start(offset, rel_vel, duration)
                q_list[wi] = sc
                off_list[wi] = offset
                vel_list[wi] = out_vel_v
            self.quintic_morphs[node_idx] = q_list^
            self.off_morphs[node_idx] = off_list^
            self.out_vel_morphs[node_idx] = vel_list^

    def _step_and_apply_morphs(mut self, mut pose: Pose, dt: Float32) -> Float32:
        var max_morph_off = Float32(0.0)
        var inv_dt = Float32(1.0) / max(Float32(1.0e-5), dt) if dt > Float32(0.0) else Float32(0.0)
        var keys = List[Int]()
        for k in self.quintic_morphs.keys():
            keys.append(k)
        for k in pose.morphs.keys():
            if k not in self.quintic_morphs:
                keys.append(k)

        for ki in range(len(keys)):
            var node_idx = keys[ki]
            var n_cur = 0
            var n_q = 0
            try:
                if node_idx in pose.morphs:
                    n_cur = len(pose.morphs[node_idx])
                if node_idx in self.quintic_morphs:
                    n_q = len(self.quintic_morphs[node_idx])
            except:
                pass
            var n_w = max(n_cur, n_q)
            if n_w == 0:
                continue

            var final_w = List[Float32](length=n_w, fill=Float32(0.0))
            var prev_w = List[Float32](length=n_w, fill=Float32(0.0))
            var vel_w = List[Float32](length=n_w, fill=Float32(0.0))
            var off_w = List[Float32](length=n_w, fill=Float32(0.0))
            for wi in range(n_w):
                var cur_v = Float32(0.0)
                var old_out = Float32(0.0)
                var off_v = Float32(0.0)
                try:
                    if node_idx in pose.morphs and wi < len(pose.morphs[node_idx]):
                        cur_v = pose.morphs[node_idx][wi]
                    if node_idx in self.out_morphs and wi < len(self.out_morphs[node_idx]):
                        old_out = self.out_morphs[node_idx][wi]
                    else:
                        old_out = cur_v
                    if node_idx in self.quintic_morphs and wi < len(self.quintic_morphs[node_idx]):
                        if dt > Float32(0.0):
                            off_v = self.quintic_morphs[node_idx][wi].step(dt)
                        else:
                            off_v = self.quintic_morphs[node_idx][wi].evaluate_at(
                                self.quintic_morphs[node_idx][wi].elapsed
                            )
                except:
                    pass
                var f_val = cur_v + off_v
                final_w[wi] = f_val
                prev_w[wi] = old_out
                off_w[wi] = off_v
                if dt > Float32(0.0):
                    vel_w[wi] = (f_val - old_out) * inv_dt
                max_morph_off = max(max_morph_off, abs(off_v))
            pose.morphs[node_idx] = final_w.copy()
            self.prev_morphs[node_idx] = prev_w^
            self.out_morphs[node_idx] = final_w^
            self.out_vel_morphs[node_idx] = vel_w^
            self.off_morphs[node_idx] = off_w^
        return max_morph_off

    def apply(mut self, mut pose: Pose, ahead: Pose, switching: Bool, halflife: Float32, dt: Float32):
        """Applies Bollo (2018) zero-overshoot quintic inertialization to `pose`
        (`t`, `r`, `s`, and `morphs`)."""
        var count = pose.count()
        self.resize(count)
        var duration = halflife_to_bollo_duration(halflife)
        var switch_now = switching and self.has_pose and duration > Float32(0.0) and dt > Float32(0.0) and ahead.count() == count

        # Fast settled early-out: zero per-bone trig!
        if self.has_pose and not switch_now and self.is_settled:
            if dt > Float32(0.0):
                self.last_dt = dt
                self.has_prev_settled = True
                for index in range(count):
                    var safe_r = _safe_unit_quat(pose.r[index])
                    if safe_r.dot(self.out_r[index]) < Float32(0.0):
                        safe_r = Quat(-safe_r.x, -safe_r.y, -safe_r.z, -safe_r.w)
                    self.prev_t[index] = self.out_t[index]
                    self.prev_r[index] = self.out_r[index]
                    self.prev_s[index] = self.out_s[index]
                    self.out_t[index] = pose.t[index]
                    self.out_r[index] = safe_r
                    self.out_s[index] = pose.s[index]
                    pose.r[index] = safe_r
            else:
                for index in range(count):
                    var safe_r = _safe_unit_quat(pose.r[index])
                    if safe_r.dot(self.out_r[index]) < Float32(0.0):
                        safe_r = Quat(-safe_r.x, -safe_r.y, -safe_r.z, -safe_r.w)
                    self.out_t[index] = pose.t[index]
                    self.out_r[index] = safe_r
                    self.out_s[index] = pose.s[index]
                    pose.r[index] = safe_r
            self._sync_settled_morphs(pose, dt)
            return

        if switch_now:
            # Reconstruct output velocities on-demand if we were previously in settled fast-path
            if self.is_settled and self.has_prev_settled and self.last_dt > Float32(0.0):
                var inv_last = Float32(1.0) / self.last_dt
                for index in range(count):
                    self.out_vel_t[index] = (self.out_t[index] - self.prev_t[index]) * inv_last
                    self.out_vel_r[index] = det_quat_to_scaled_angle(
                        _safe_quat_delta(self.out_r[index], self.prev_r[index])
                    ) * inv_last
                    self.out_vel_s[index] = (self.out_s[index] - self.prev_s[index]) * inv_last

            var inverse_dt = Float32(1.0) / dt
            for index in range(count):
                var src_t = pose.t[index]
                var src_r = _safe_unit_quat(pose.r[index])
                var src_s = pose.s[index]
                var src_vel_t = (ahead.t[index] - src_t) * inverse_dt
                var src_vel_r = det_quat_to_scaled_angle(_safe_quat_delta(ahead.r[index], src_r)) * inverse_dt
                var src_vel_s = (ahead.s[index] - src_s) * inverse_dt

                self.off_t[index] = self.out_t[index] - src_t
                self.vel_t[index] = self.out_vel_t[index] - src_vel_t
                self.off_s[index] = self.out_s[index] - src_s
                self.vel_s[index] = self.out_vel_s[index] - src_vel_s

                var theta_vec = det_quat_to_scaled_angle(_safe_quat_delta(self.out_r[index], src_r))
                var theta_0 = theta_vec.length()
                var omega_diff = self.out_vel_r[index] - src_vel_r
                if theta_0 > Float32(1.0e-6):
                    var u = theta_vec * (Float32(1.0) / theta_0)
                    var dtheta_0 = min(Float32(0.0), omega_diff.dot(u))
                    self.rot_axis[index] = u
                    self.rot_ang[index] = theta_0
                    self.rot_vel[index] = dtheta_0
                    self.off_r[index] = theta_vec
                    self.vel_r[index] = u * dtheta_0
                else:
                    self.rot_axis[index] = Vec3(0, 1, 0)
                    self.rot_ang[index] = Float32(0.0)
                    self.rot_vel[index] = Float32(0.0)
                    self.off_r[index] = Vec3()
                    self.vel_r[index] = Vec3()
            self._arm_quintic_from_offsets(duration)
            if self.inertialize_morphs:
                self._start_morph_quintics(pose, ahead, dt, duration)
            else:
                self.quintic_morphs.clear()
                self.off_morphs.clear()
            self.is_settled = False
        elif not self.has_pose:
            for index in range(count):
                var safe_r = _safe_unit_quat(pose.r[index])
                self.off_t[index] = Vec3()
                self.vel_t[index] = Vec3()
                self.off_r[index] = Vec3()
                self.vel_r[index] = Vec3()
                self.rot_axis[index] = Vec3(0, 1, 0)
                self.rot_ang[index] = Float32(0.0)
                self.rot_vel[index] = Float32(0.0)
                self.off_s[index] = Vec3()
                self.vel_s[index] = Vec3()
                self.out_vel_t[index] = Vec3()
                self.out_vel_r[index] = Vec3()
                self.out_vel_s[index] = Vec3()
                self.out_t[index] = pose.t[index]
                self.out_r[index] = safe_r
                self.out_s[index] = pose.s[index]
                self.prev_t[index] = pose.t[index]
                self.prev_r[index] = safe_r
                self.prev_s[index] = pose.s[index]
                pose.r[index] = safe_r
            self._sync_settled_morphs(pose, dt)
            self.has_pose = True
            self.is_settled = True
            self.has_prev_settled = False
            self.quintic_active = False
            if dt > Float32(0.0):
                self.last_dt = dt
            return
        elif not self.is_settled and not self.quintic_active:
            # Externally seeded offsets (e.g., ragdoll recovery or socket reparent): arm Bollo quintics
            self._arm_quintic_from_offsets(max(Float32(0.05), duration))

        var max_active_offset = Float32(0.0)
        var all_finished = True
        for index in range(count):
            if dt > Float32(0.0) and duration > Float32(0.0):
                var ot = self.quintic_t[index].step(dt)
                var os = self.quintic_s[index].step(dt)
                var rang = self.quintic_r[index].step_angle(dt)
                self.off_t[index] = ot
                self.vel_t[index] = self.quintic_t[index].derivative_at(self.quintic_t[index].scalar.elapsed)
                self.off_s[index] = os
                self.vel_s[index] = self.quintic_s[index].derivative_at(self.quintic_s[index].scalar.elapsed)
                self.rot_ang[index] = max(Float32(0.0), rang)
                self.rot_vel[index] = self.quintic_r[index].scalar.derivative_at(self.quintic_r[index].scalar.elapsed)
                self.rot_axis[index] = self.quintic_r[index].axis
                self.off_r[index] = self.rot_axis[index] * self.rot_ang[index]
                self.vel_r[index] = self.rot_axis[index] * self.rot_vel[index]
                if not (
                    self.quintic_t[index].is_finished()
                    and self.quintic_s[index].is_finished()
                    and self.quintic_r[index].is_finished()
                ):
                    all_finished = False
            else:
                all_finished = False

            var off_t_len = self.off_t[index].length()
            var off_s_len = self.off_s[index].length()
            var ang_mag = self.rot_ang[index]
            max_active_offset = max(max_active_offset, max(off_t_len, max(ang_mag, off_s_len)))

            var final_t = pose.t[index] + self.off_t[index]
            var src_r = _safe_unit_quat(pose.r[index])
            var final_r = src_r
            if ang_mag > Float32(1.0e-7):
                final_r = _safe_unit_quat(det_quat_from_scaled_angle(self.off_r[index]).multiply(src_r))
            if self.has_pose and final_r.dot(self.out_r[index]) < Float32(0.0):
                final_r = Quat(-final_r.x, -final_r.y, -final_r.z, -final_r.w)
            var final_s = pose.s[index] + self.off_s[index]

            if self.has_pose and dt > Float32(0.0):
                var inv_dt = Float32(1.0) / dt
                self.out_vel_t[index] = (final_t - self.out_t[index]) * inv_dt
                self.out_vel_r[index] = det_quat_to_scaled_angle(_safe_quat_delta(final_r, self.out_r[index])) * inv_dt
                self.out_vel_s[index] = (final_s - self.out_s[index]) * inv_dt
            else:
                self.out_vel_t[index] = Vec3()
                self.out_vel_r[index] = Vec3()
                self.out_vel_s[index] = Vec3()

            self.prev_t[index] = self.out_t[index]
            self.prev_r[index] = self.out_r[index]
            self.prev_s[index] = self.out_s[index]
            self.out_t[index] = final_t
            self.out_r[index] = final_r
            self.out_s[index] = final_s
            pose.t[index] = final_t
            pose.r[index] = final_r
            pose.s[index] = final_s

        var max_morph_off = Float32(0.0)
        if self.inertialize_morphs:
            max_morph_off = self._step_and_apply_morphs(pose, dt)
        else:
            self._sync_settled_morphs(pose, dt)
        max_active_offset = max(max_active_offset, max_morph_off)

        if dt > Float32(0.0):
            self.last_dt = dt
            self.has_prev_settled = True
        if (all_finished and max_morph_off < Float32(1.0e-5)) or max_active_offset < Float32(1.0e-5):
            for index in range(count):
                self.off_t[index] = Vec3()
                self.vel_t[index] = Vec3()
                self.off_r[index] = Vec3()
                self.vel_r[index] = Vec3()
                self.rot_ang[index] = Float32(0.0)
                self.rot_vel[index] = Float32(0.0)
                self.off_s[index] = Vec3()
                self.vel_s[index] = Vec3()
            self.quintic_morphs.clear()
            self.off_morphs.clear()
            self.is_settled = True
            self.quintic_active = False
        self.has_pose = True

    def largest_offset(self) -> Float32:
        """The largest remaining offset: metres of translation, radians of rotation, scale, or morph delta."""
        if self.is_settled:
            return Float32(0.0)
        var largest = Float32(0.0)
        for index in range(len(self.off_t)):
            largest = max(largest, max(self.off_t[index].length(), max(self.rot_ang[index], self.off_s[index].length())))
        for k in self.off_morphs.keys():
            try:
                ref ow = self.off_morphs[k]
                for wi in range(len(ow)):
                    largest = max(largest, abs(ow[wi]))
            except:
                pass
        return largest


def reparent_socket_inertial(
    mut skel: SkeletonInstance,
    child_node: Int,
    new_parent_world: Mat4,
    local_offset: Mat4,
):
    """Computes exact world-space continuity when re-parenting an articulated socket
    or weapon (`child_node`, e.g. VF-1 gunpod switching from ventral hardpoint to hand)
    under `new_parent_world` toward target `local_offset`.

    Sets `skel.pose` at `child_node` to `inv(new_parent_world) * old_world` so
    `new_parent_world * trs(pose[child_node]) == old_world` with zero world pop,
    and records the continuity delta `(socket_delta_t, socket_delta_r)` relative
    to `local_offset`.
    """
    if child_node < 0 or child_node >= skel.node_count or child_node >= len(skel.world_matrices):
        return
    var w_old = skel.world_matrices[child_node].copy()
    var inv_parent = invert_affine_mat4(new_parent_world)
    var l_cont = inv_parent.multiply(w_old)
    var cont_trs = decompose_trs(l_cont)
    var tgt_trs = decompose_trs(local_offset)

    skel.socket_delta_t = cont_trs[0] - tgt_trs[0]
    skel.socket_delta_r = _safe_quat_delta(cont_trs[1], tgt_trs[1])

    skel.pose.t[child_node] = cont_trs[0]
    skel.pose.r[child_node] = _safe_unit_quat(cont_trs[1])
    skel.pose.s[child_node] = cont_trs[2]
    skel.world_matrices[child_node] = new_parent_world.multiply(trs(cont_trs[0], skel.pose.r[child_node], cont_trs[2]))


def reparent_socket_inertial(
    mut skel: SkeletonInstance,
    mut inert: Inertializer,
    child_node: Int,
    new_parent_world: Mat4,
    local_offset: Mat4,
):
    """Re-parents `child_node` under `new_parent_world` and seeds `inert` so subsequent
    `inert.apply` calls smoothly decay `child_node` from its old world transform onto
    `new_parent_world * local_offset`."""
    reparent_socket_inertial(skel, child_node, new_parent_world, local_offset)
    if child_node < 0 or child_node >= skel.node_count:
        return
    inert.resize(skel.node_count)
    var tgt_trs = decompose_trs(local_offset)
    var cont_t = skel.pose.t[child_node]
    var cont_r = _safe_unit_quat(skel.pose.r[child_node])
    var cont_s = skel.pose.s[child_node]

    if not inert.has_pose:
        for i in range(skel.node_count):
            var safe_r = _safe_unit_quat(skel.pose.r[i])
            inert.out_t[i] = skel.pose.t[i]
            inert.out_r[i] = safe_r
            inert.out_s[i] = skel.pose.s[i]
            inert.prev_t[i] = skel.pose.t[i]
            inert.prev_r[i] = safe_r
            inert.prev_s[i] = skel.pose.s[i]
        inert.has_pose = True

    inert.off_t[child_node] = cont_t - tgt_trs[0]
    inert.vel_t[child_node] = Vec3()
    inert.off_s[child_node] = cont_s - tgt_trs[2]
    inert.vel_s[child_node] = Vec3()

    var theta_vec = det_quat_to_scaled_angle(_safe_quat_delta(cont_r, tgt_trs[1]))
    var theta_0 = theta_vec.length()
    if theta_0 > Float32(1.0e-6):
        inert.rot_axis[child_node] = theta_vec * (Float32(1.0) / theta_0)
        inert.rot_ang[child_node] = theta_0
    else:
        inert.rot_axis[child_node] = Vec3(0, 1, 0)
        inert.rot_ang[child_node] = Float32(0.0)
    inert.rot_vel[child_node] = Float32(0.0)
    inert.off_r[child_node] = theta_vec
    inert.vel_r[child_node] = Vec3()
    inert.out_t[child_node] = cont_t
    inert.out_r[child_node] = cont_r
    inert.out_s[child_node] = cont_s
    inert.is_settled = False
    inert.quintic_active = False


def bone_mask(model: NativeModel, bones: List[String], weights: List[Float32], children: Bool) -> List[Float32]:
    """Per-node weights for a layer: each named bone gets its weight and,
    with children, every descendant without its own entry takes its
    nearest named ancestor's."""
    var count = len(model.nodes)
    var mask = List[Float32](length=count, fill=0)
    var named = List[Bool](length=count, fill=False)
    for index in range(min(len(bones), len(weights))):
        var node = model.find_node(bones[index])
        if node >= 0:
            mask[node] = weights[index]
            named[node] = True
    if not children:
        return mask^
    var parents = List[Int](length=count, fill=-1)
    for index in range(count):
        for child in model.nodes[index].children:
            if child >= 0 and child < count:
                parents[child] = index
    for index in range(count):
        if named[index]:
            continue
        var current = parents[index]
        var iteration_guard = 0
        while current >= 0 and iteration_guard < 128:
            if named[current]:
                mask[index] = mask[current]
                break
            current = parents[current]
            iteration_guard += 1
    return mask^
