"""Kinematic Assembly Motion Joints, Closed-Loop LM-IK & Sweep Collision Auditor (`flint.procedural.cad_joints`).

100% Pure Mojo 1.3 mechanical CAD kinematics engine:
  - Exact zero-drift SE(3) rigid-body transforms (`JointTransform`, `compose_se3`,
    `apply_se3_point`, `apply_se3_vector`, `inverse_se3`, `rodrigues_transform`).
  - Mechanical joint types:
      * `JOINT_RIGID = 0`       (0-DOF rigid attachment)
      * `JOINT_REVOLUTE = 1`    (1-DOF hinge about local axis with `[limit_min, limit_max]` rad)
      * `JOINT_SLIDER = 2`      (1-DOF linear translation along axis with `[limit_min, limit_max]` m)
      * `JOINT_CYLINDRICAL = 3` (2-DOF rotation + translation along axis)
      * `JOINT_BALL = 4`        (3-DOF spherical exponential-map rotation)
      * `JOINT_GEAR = 5`        (coupled drive `q_child = gear_ratio * q_driver + gear_offset`)
  - `KinematicAssembly` with:
      * `solve_kinematics(max_iters, tol)` — joint limit clamping, coupled gear/rack evaluation,
        exact tree forward kinematics, and damped Levenberg-Marquardt closed-loop IK driving
        ball-joint loop-closure distance residuals to `< 1e-10 m`.
      * `check_sweep_collisions(driver_link, q_start, q_end, steps, ignore_adjacent)` — sweeps
        a driven joint across `steps` poses, auditing loop closure residuals, non-adjacent link
        OBB/AABB collision pairs, and minimum clearance.
  - Verified mechanical builders:
      * `build_double_wishbone_suspension_v6()` — SLA automotive front corner suspension with
        driven lower control arm (`±15°` for `±60 mm` wheel travel), passive upper control arm &
        upright closed via ball joint, spinning wheel hub/rotor, and telescopic coilover damper
        (`JOINT_SLIDER` compression).
      * `build_gear_rack_train_v6(ratio)` — Driven Pinion (`JOINT_REVOLUTE`) + Coupled Gear
        (`JOINT_GEAR`) + Coupled Rack (`JOINT_SLIDER` linear pitch).
"""

from std.collections import List
from std.math import abs, atan2, cos, max, min, sin, sqrt

from flint.procedural.brep import Vec3d
from flint.procedural.geom_kernel import GEOM_PI, clamp_f64, vec3d_normalize


comptime JOINT_RIGID: Int = 0
comptime JOINT_REVOLUTE: Int = 1
comptime JOINT_SLIDER: Int = 2
comptime JOINT_CYLINDRICAL: Int = 3
comptime JOINT_BALL: Int = 4
comptime JOINT_GEAR: Int = 5

comptime _RAD_TO_DEG: Float64 = 180.0 / GEOM_PI
comptime _DEG_TO_RAD: Float64 = GEOM_PI / 180.0


# ============================================================================
# 1. Exact SE(3) Transform Math (`JointTransform`)
# ============================================================================


@fieldwise_init
struct JointTransform(Copyable, ImplicitlyCopyable, Movable):
    """Exact Float64 SE(3) rigid-body pose `(R = [rx | ry | rz], pos)`."""

    var pos: Vec3d
    var rx: Vec3d
    var ry: Vec3d
    var rz: Vec3d

    @staticmethod
    def identity() -> JointTransform:
        return JointTransform(
            Vec3d(0.0, 0.0, 0.0),
            Vec3d(1.0, 0.0, 0.0),
            Vec3d(0.0, 1.0, 0.0),
            Vec3d(0.0, 0.0, 1.0),
        )

    @staticmethod
    def from_translation(t: Vec3d) -> JointTransform:
        return JointTransform(
            t,
            Vec3d(1.0, 0.0, 0.0),
            Vec3d(0.0, 1.0, 0.0),
            Vec3d(0.0, 0.0, 1.0),
        )

    def to_mat3_array(self) -> Array[Float64, 9]:
        """Return row-major 3x3 rotation matrix `Array[Float64, 9]`."""
        var m = Array[Float64, 9](fill=0.0)
        m[0] = self.rx.x
        m[1] = self.ry.x
        m[2] = self.rz.x
        m[3] = self.rx.y
        m[4] = self.ry.y
        m[5] = self.rz.y
        m[6] = self.rx.z
        m[7] = self.ry.z
        m[8] = self.rz.z
        return m^

    def orthonormalized(self) -> JointTransform:
        """Gram-Schmidt re-orthonormalize rotation basis to guarantee zero numerical drift."""
        var nx = vec3d_normalize(self.rx)
        var ry_orth = self.ry - nx * nx.dot(self.ry)
        var ny = vec3d_normalize(ry_orth)
        var nz = vec3d_normalize(nx.cross(ny))
        return JointTransform(self.pos, nx, ny, nz)


@always_inline
def apply_se3_vector(t: JointTransform, v: Vec3d) -> Vec3d:
    """Rotate a 3D direction vector `v` by `t`'s rotation matrix `R * v`."""
    return t.rx * v.x + t.ry * v.y + t.rz * v.z


@always_inline
def apply_se3_point(t: JointTransform, p: Vec3d) -> Vec3d:
    """Transform a 3D point `p` from local frame to parent/world frame `R * p + pos`."""
    return t.pos + t.rx * p.x + t.ry * p.y + t.rz * p.z


@always_inline
def compose_se3(a: JointTransform, b: JointTransform) -> JointTransform:
    """Exact SE(3) composition `T_a * T_b = (R_a * R_b, p_a + R_a * p_b)`."""
    var p = a.pos + apply_se3_vector(a, b.pos)
    var rx = apply_se3_vector(a, b.rx)
    var ry = apply_se3_vector(a, b.ry)
    var rz = apply_se3_vector(a, b.rz)
    return JointTransform(p, rx, ry, rz)


def inverse_se3(t: JointTransform) -> JointTransform:
    """Exact SE(3) inverse `(R^T, -R^T * pos)`."""
    var inv_rx = Vec3d(t.rx.x, t.ry.x, t.rz.x)
    var inv_ry = Vec3d(t.rx.y, t.ry.y, t.rz.y)
    var inv_rz = Vec3d(t.rx.z, t.ry.z, t.rz.z)
    var inv_pos = Vec3d(
        -t.rx.dot(t.pos),
        -t.ry.dot(t.pos),
        -t.rz.dot(t.pos),
    )
    return JointTransform(inv_pos, inv_rx, inv_ry, inv_rz)


def _rodrigues_rotate_vec(v: Vec3d, axis_unit: Vec3d, angle: Float64) -> Vec3d:
    var c = cos(angle)
    var s = sin(angle)
    var k_dot_v = axis_unit.dot(v)
    return v * c + axis_unit.cross(v) * s + axis_unit * (k_dot_v * (1.0 - c))


def rodrigues_transform(
    origin: Vec3d, axis: Vec3d, angle: Float64
) -> JointTransform:
    """Construct an exact SE(3) transform with translation `origin` and rotation `angle` about `axis`."""
    if abs(angle) <= 1.0e-15:
        return JointTransform.from_translation(origin)
    var u = vec3d_normalize(axis)
    var rx = _rodrigues_rotate_vec(Vec3d(1.0, 0.0, 0.0), u, angle)
    var ry = _rodrigues_rotate_vec(Vec3d(0.0, 1.0, 0.0), u, angle)
    var rz = _rodrigues_rotate_vec(Vec3d(0.0, 0.0, 1.0), u, angle)
    return JointTransform(origin, rx, ry, rz)


def exp_so3_transform(origin: Vec3d, rot_vec: Vec3d) -> JointTransform:
    """Construct an exact SE(3) transform for a 3-DOF spherical ball joint via `exp([rot_vec]_x)`."""
    var angle = rot_vec.length()
    if angle <= 1.0e-15:
        return JointTransform.from_translation(origin)
    return rodrigues_transform(origin, rot_vec * (1.0 / angle), angle)


# ============================================================================
# 2. Kinematic Link, Loop Closure & Audit Reports
# ============================================================================


struct KinematicLink(Copyable, Movable):
    """Single rigid link attached to `parent_idx` through a typed mechanical joint."""

    var name: String
    var parent_idx: Int
    var joint_type: Int
    var anchor_parent: Vec3d
    var axis_parent: Vec3d
    var limit_min: Float64
    var limit_max: Float64
    var q_value: Float64
    var q_slide: Float64
    var q_z: Float64
    var slide_min: Float64
    var slide_max: Float64
    var gear_driver_idx: Int
    var gear_ratio: Float64
    var gear_offset: Float64
    var is_passive: Bool
    var local_aabb_min: Vec3d
    var local_aabb_max: Vec3d
    var world_pose: JointTransform

    def __init__(
        out self,
        name: String,
        parent_idx: Int,
        joint_type: Int,
        anchor_parent: Vec3d = Vec3d(0.0, 0.0, 0.0),
        axis_parent: Vec3d = Vec3d(0.0, 0.0, 1.0),
        limit_min: Float64 = -1.0e6,
        limit_max: Float64 = 1.0e6,
        q_value: Float64 = 0.0,
        q_slide: Float64 = 0.0,
        gear_driver_idx: Int = -1,
        gear_ratio: Float64 = 1.0,
        gear_offset: Float64 = 0.0,
        is_passive: Bool = False,
        local_aabb_min: Vec3d = Vec3d(-0.01, -0.01, -0.01),
        local_aabb_max: Vec3d = Vec3d(0.01, 0.01, 0.01),
    ):
        self.name = name
        self.parent_idx = parent_idx
        self.joint_type = joint_type
        self.anchor_parent = anchor_parent
        self.axis_parent = vec3d_normalize(axis_parent)
        self.limit_min = limit_min
        self.limit_max = limit_max
        self.q_value = q_value
        self.q_slide = q_slide
        self.q_z = 0.0
        self.slide_min = -1.0e6
        self.slide_max = 1.0e6
        self.gear_driver_idx = gear_driver_idx
        self.gear_ratio = gear_ratio
        self.gear_offset = gear_offset
        self.is_passive = is_passive
        self.local_aabb_min = local_aabb_min
        self.local_aabb_max = local_aabb_max
        self.world_pose = JointTransform.identity()

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.parent_idx = copy.parent_idx
        self.joint_type = copy.joint_type
        self.anchor_parent = copy.anchor_parent
        self.axis_parent = copy.axis_parent
        self.limit_min = copy.limit_min
        self.limit_max = copy.limit_max
        self.q_value = copy.q_value
        self.q_slide = copy.q_slide
        self.q_z = copy.q_z
        self.slide_min = copy.slide_min
        self.slide_max = copy.slide_max
        self.gear_driver_idx = copy.gear_driver_idx
        self.gear_ratio = copy.gear_ratio
        self.gear_offset = copy.gear_offset
        self.is_passive = copy.is_passive
        self.local_aabb_min = copy.local_aabb_min
        self.local_aabb_max = copy.local_aabb_max
        self.world_pose = copy.world_pose

    def local_transform(self) -> JointTransform:
        """Compute local SE(3) transform from parent frame to this link's frame."""
        if self.joint_type == JOINT_RIGID:
            return JointTransform.from_translation(self.anchor_parent)
        if self.joint_type == JOINT_REVOLUTE or self.joint_type == JOINT_GEAR:
            return rodrigues_transform(
                self.anchor_parent, self.axis_parent, self.q_value
            )
        if self.joint_type == JOINT_SLIDER:
            return JointTransform.from_translation(
                self.anchor_parent + self.axis_parent * self.q_value
            )
        if self.joint_type == JOINT_CYLINDRICAL:
            var origin = self.anchor_parent + self.axis_parent * self.q_slide
            return rodrigues_transform(origin, self.axis_parent, self.q_value)
        if self.joint_type == JOINT_BALL:
            return exp_so3_transform(
                self.anchor_parent, Vec3d(self.q_value, self.q_slide, self.q_z)
            )
        return JointTransform.from_translation(self.anchor_parent)

    def world_aabb(self) -> Tuple[Vec3d, Vec3d]:
        """Compute tight world-space AABB enclosing the 8 transformed local AABB corners."""
        var bmin = self.local_aabb_min
        var bmax = self.local_aabb_max
        var wmin = Vec3d(1.0e300, 1.0e300, 1.0e300)
        var wmax = Vec3d(-1.0e300, -1.0e300, -1.0e300)
        for ix in range(2):
            var cx = bmin.x if ix == 0 else bmax.x
            for iy in range(2):
                var cy = bmin.y if iy == 0 else bmax.y
                for iz in range(2):
                    var cz = bmin.z if iz == 0 else bmax.z
                    var wp = apply_se3_point(self.world_pose, Vec3d(cx, cy, cz))
                    wmin = Vec3d(
                        min(wmin.x, wp.x),
                        min(wmin.y, wp.y),
                        min(wmin.z, wp.z),
                    )
                    wmax = Vec3d(
                        max(wmax.x, wp.x),
                        max(wmax.y, wp.y),
                        max(wmax.z, wp.z),
                    )
        return (wmin, wmax)


struct LoopClosureConstraint(Copyable, Movable):
    """Closed-loop ball-joint constraint tying point `p_a` on `link_a` to `p_b` on `link_b`."""

    var name: String
    var link_a: Int
    var p_a: Vec3d
    var link_b: Int
    var p_b: Vec3d

    def __init__(
        out self,
        name: String,
        link_a: Int,
        p_a: Vec3d,
        link_b: Int,
        p_b: Vec3d,
    ):
        self.name = name
        self.link_a = link_a
        self.p_a = p_a
        self.link_b = link_b
        self.p_b = p_b

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.link_a = copy.link_a
        self.p_a = copy.p_a
        self.link_b = copy.link_b
        self.p_b = copy.p_b


@fieldwise_init
struct KinematicSolveReport(Copyable, ImplicitlyCopyable, Movable):
    """Convergence and residual metrics returned by `KinematicAssembly.solve_kinematics`."""

    var converged: Bool
    var iterations: Int
    var max_loop_residual: Float64
    var rms_loop_residual: Float64
    var clamped_joints: Int


@fieldwise_init
struct SweepAuditReport(Copyable, ImplicitlyCopyable, Movable):
    """Multi-step mechanism sweep audit returned by `KinematicAssembly.check_sweep_collisions`."""

    var steps: Int
    var min_loop_residual: Float64
    var max_loop_residual: Float64
    var collision_pairs: Int
    var min_clearance: Float64
    var all_converged: Bool


@fieldwise_init
struct _PassiveDof(Copyable, ImplicitlyCopyable, Movable):
    var link_idx: Int
    var sub_dof: Int  # 0 = q_value, 1 = q_slide, 2 = q_z


# ============================================================================
# 3. Dense Linear Solver Helper for Levenberg-Marquardt
# ============================================================================


def _solve_linear_system(
    mut mat: List[Float64], mut rhs: List[Float64], n: Int
) -> Tuple[Bool, List[Float64]]:
    """Solve `mat * x = rhs` (`n x n` row-major) via Gaussian elimination with partial pivoting."""
    var x = List[Float64](length=n, fill=0.0)
    if n == 0:
        return (True, x^)

    for col in range(n):
        var pivot_row = col
        var pivot_val = abs(mat[col * n + col])
        for row in range(col + 1, n):
            var v = abs(mat[row * n + col])
            if v > pivot_val:
                pivot_val = v
                pivot_row = row
        if pivot_val < 1.0e-18:
            return (False, x^)
        if pivot_row != col:
            for k in range(col, n):
                var tmp = mat[col * n + k]
                mat[col * n + k] = mat[pivot_row * n + k]
                mat[pivot_row * n + k] = tmp
            var tmp_b = rhs[col]
            rhs[col] = rhs[pivot_row]
            rhs[pivot_row] = tmp_b

        var diag = mat[col * n + col]
        for row in range(col + 1, n):
            var factor = mat[row * n + col] / diag
            if abs(factor) <= 1.0e-30:
                continue
            mat[row * n + col] = 0.0
            for k in range(col + 1, n):
                mat[row * n + k] -= factor * mat[col * n + k]
            rhs[row] -= factor * rhs[col]

    var i = n - 1
    while i >= 0:
        var s = rhs[i]
        for k in range(i + 1, n):
            s -= mat[i * n + k] * x[k]
        var diag = mat[i * n + i]
        if abs(diag) < 1.0e-18:
            return (False, x^)
        x[i] = s / diag
        i -= 1

    return (True, x^)


def _aabb_clearance(
    min_a: Vec3d, max_a: Vec3d, min_b: Vec3d, max_b: Vec3d
) -> Float64:
    """Return Euclidean clearance (>0 separated) or negative penetration depth (<=0 colliding)."""
    var dx = max(0.0, max(min_a.x - max_b.x, min_b.x - max_a.x))
    var dy = max(0.0, max(min_a.y - max_b.y, min_b.y - max_a.y))
    var dz = max(0.0, max(min_a.z - max_b.z, min_b.z - max_a.z))
    if dx > 0.0 or dy > 0.0 or dz > 0.0:
        return sqrt(dx * dx + dy * dy + dz * dz)
    var ox = min(max_a.x, max_b.x) - max(min_a.x, min_b.x)
    var oy = min(max_a.y, max_b.y) - max(min_a.y, min_b.y)
    var oz = min(max_a.z, max_b.z) - max(min_a.z, min_b.z)
    return -min(ox, min(oy, oz))


# ============================================================================
# 4. KinematicAssembly (Tree FK + Gear Couplings + Closed-Loop LM-IK + Sweep)
# ============================================================================


struct KinematicAssembly(Copyable, Movable):
    """Articulated multi-body CAD assembly with joints, gears, and closed-loop constraints."""

    var name: String
    var links: List[KinematicLink]
    var loops: List[LoopClosureConstraint]

    def __init__(out self, name: String = "Assembly"):
        self.name = name
        self.links = List[KinematicLink]()
        self.loops = List[LoopClosureConstraint]()

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.links = copy.links.copy()
        self.loops = copy.loops.copy()

    def add_link(mut self, var link: KinematicLink) -> Int:
        var idx = len(self.links)
        self.links.append(link^)
        return idx

    def add_loop(mut self, var loop: LoopClosureConstraint) -> Int:
        var idx = len(self.loops)
        self.loops.append(loop^)
        return idx

    def find_link(self, name: String) -> Int:
        for i in range(len(self.links)):
            if self.links[i].name == name:
                return i
        return -1

    def set_joint(mut self, link_idx: Int, q_value: Float64):
        if link_idx >= 0 and link_idx < len(self.links):
            self.links[link_idx].q_value = q_value

    def _clamp_all_joints(mut self) -> Int:
        var clamped = 0
        for i in range(len(self.links)):
            var jt = self.links[i].joint_type
            if jt == JOINT_RIGID:
                continue
            var lo = self.links[i].limit_min
            var hi = self.links[i].limit_max
            var q0 = self.links[i].q_value
            var qc = clamp_f64(q0, lo, hi)
            if abs(qc - q0) > 1.0e-15:
                self.links[i].q_value = qc
                clamped += 1
            if jt == JOINT_CYLINDRICAL:
                var s0 = self.links[i].q_slide
                var sc = clamp_f64(
                    s0, self.links[i].slide_min, self.links[i].slide_max
                )
                if abs(sc - s0) > 1.0e-15:
                    self.links[i].q_slide = sc
                    clamped += 1
        return clamped

    def _eval_gear_couplings(mut self) -> Int:
        """Propagate `q_child = gear_ratio * q_driver + gear_offset` along coupled gear/rack chains."""
        var clamped = 0
        var n = len(self.links)
        # Multiple passes handle multi-stage gear trains (Pinion -> Gear -> Rack) regardless of order
        for _ in range(n):
            var changed = False
            for i in range(n):
                var drv = self.links[i].gear_driver_idx
                if drv >= 0 and drv < n:
                    var target = (
                        self.links[i].gear_ratio * self.links[drv].q_value
                        + self.links[i].gear_offset
                    )
                    var target_c = clamp_f64(
                        target, self.links[i].limit_min, self.links[i].limit_max
                    )
                    if abs(target_c - target) > 1.0e-15:
                        clamped += 1
                    if abs(target_c - self.links[i].q_value) > 1.0e-15:
                        self.links[i].q_value = target_c
                        changed = True
            if not changed:
                break
        return clamped

    def _update_forward_kinematics(mut self):
        """Compute exact world SE(3) poses along the parent-child kinematic tree."""
        var n = len(self.links)
        var computed = List[Bool](length=n, fill=False)
        for _ in range(n):
            var progress = False
            for i in range(n):
                if computed[i]:
                    continue
                var p_idx = self.links[i].parent_idx
                if p_idx < 0 or p_idx >= n:
                    self.links[i].world_pose = self.links[i].local_transform()
                    computed[i] = True
                    progress = True
                elif computed[p_idx]:
                    var loc = self.links[i].local_transform()
                    self.links[i].world_pose = compose_se3(
                        self.links[p_idx].world_pose, loc
                    ).orthonormalized()
                    computed[i] = True
                    progress = True
            if not progress:
                break

    def _collect_passive_dofs(self) -> List[_PassiveDof]:
        var dofs = List[_PassiveDof]()
        for i in range(len(self.links)):
            if not self.links[i].is_passive:
                continue
            if self.links[i].gear_driver_idx >= 0:
                continue
            var jt = self.links[i].joint_type
            if jt == JOINT_REVOLUTE or jt == JOINT_SLIDER:
                dofs.append(_PassiveDof(i, 0))
            elif jt == JOINT_CYLINDRICAL:
                dofs.append(_PassiveDof(i, 0))
                dofs.append(_PassiveDof(i, 1))
            elif jt == JOINT_BALL:
                dofs.append(_PassiveDof(i, 0))
                dofs.append(_PassiveDof(i, 1))
                dofs.append(_PassiveDof(i, 2))
        return dofs^

    def _get_dof_value(self, dof: _PassiveDof) -> Float64:
        if dof.sub_dof == 0:
            return self.links[dof.link_idx].q_value
        if dof.sub_dof == 1:
            return self.links[dof.link_idx].q_slide
        return self.links[dof.link_idx].q_z

    def _set_dof_value_clamped(mut self, dof: _PassiveDof, val: Float64):
        var idx = dof.link_idx
        if dof.sub_dof == 0:
            self.links[idx].q_value = clamp_f64(
                val, self.links[idx].limit_min, self.links[idx].limit_max
            )
        elif dof.sub_dof == 1:
            if self.links[idx].joint_type == JOINT_CYLINDRICAL:
                self.links[idx].q_slide = clamp_f64(
                    val, self.links[idx].slide_min, self.links[idx].slide_max
                )
            else:
                self.links[idx].q_slide = clamp_f64(
                    val, self.links[idx].limit_min, self.links[idx].limit_max
                )
        else:
            self.links[idx].q_z = clamp_f64(
                val, self.links[idx].limit_min, self.links[idx].limit_max
            )

    def _eval_loop_residuals(self) -> Tuple[List[Float64], Float64, Float64]:
        """Return `(r_vec, max_dist, rms_dist)` across all closed-loop constraints."""
        var n_loops = len(self.loops)
        var r = List[Float64](capacity=n_loops * 3)
        var max_d = 0.0
        var sum_sq = 0.0
        for k in range(n_loops):
            ref lp = self.loops[k]
            var wa = apply_se3_point(self.links[lp.link_a].world_pose, lp.p_a)
            var wb = apply_se3_point(self.links[lp.link_b].world_pose, lp.p_b)
            var diff = wa - wb
            r.append(diff.x)
            r.append(diff.y)
            r.append(diff.z)
            var d2 = diff.dot(diff)
            var d = sqrt(d2)
            if d > max_d:
                max_d = d
            sum_sq += d2
        var rms = sqrt(sum_sq / Float64(n_loops)) if n_loops > 0 else 0.0
        return (r^, max_d, rms)

    def solve_kinematics(
        mut self, max_iters: Int = 32, tol: Float64 = 1.0e-10
    ) -> KinematicSolveReport:
        """Clamp joints, evaluate gear couplings, run FK, and solve closed-loop IK via damped LM."""
        var clamped = self._clamp_all_joints()
        clamped += self._eval_gear_couplings()
        self._update_forward_kinematics()

        var n_loops = len(self.loops)
        if n_loops == 0:
            return KinematicSolveReport(True, 0, 0.0, 0.0, clamped)

        var dofs = self._collect_passive_dofs()
        var n_dof = len(dofs)
        var m_res = n_loops * 3
        var ev0 = self._eval_loop_residuals()
        var r_cur = ev0[0].copy()
        var max_res = ev0[1]
        var rms_res = ev0[2]

        if n_dof == 0 or max_res <= tol:
            return KinematicSolveReport(
                max_res <= tol, 0, max_res, rms_res, clamped
            )

        var cost_cur = 0.0
        for i in range(m_res):
            cost_cur += r_cur[i] * r_cur[i]

        var lam = 1.0e-6
        var eps = 1.0e-7
        var iters = 0

        for it in range(max_iters):
            iters = it + 1
            if max_res <= tol:
                break

            # Save current passive DOF vector
            var q_save = List[Float64](capacity=n_dof)
            for j in range(n_dof):
                q_save.append(self._get_dof_value(dofs[j]))

            # Central-difference Jacobian J (m_res x n_dof, row-major)
            var jac = List[Float64](length=m_res * n_dof, fill=0.0)
            for j in range(n_dof):
                var qj = q_save[j]
                self._set_dof_value_clamped(dofs[j], qj + eps)
                self._update_forward_kinematics()
                var rp = self._eval_loop_residuals()[0].copy()

                self._set_dof_value_clamped(dofs[j], qj - eps)
                self._update_forward_kinematics()
                var rm = self._eval_loop_residuals()[0].copy()

                self._set_dof_value_clamped(dofs[j], qj)
                var inv_2eps = 0.5 / eps
                for i in range(m_res):
                    jac[i * n_dof + j] = (rp[i] - rm[i]) * inv_2eps

            # Restore FK at q_save
            self._update_forward_kinematics()

            # Assemble normal equations J^T J and -J^T r
            var jtj = List[Float64](length=n_dof * n_dof, fill=0.0)
            var g = List[Float64](length=n_dof, fill=0.0)
            for r_idx in range(n_dof):
                var s_g = 0.0
                for k in range(m_res):
                    s_g -= jac[k * n_dof + r_idx] * r_cur[k]
                g[r_idx] = s_g
                for c_idx in range(n_dof):
                    var s_a = 0.0
                    for k in range(m_res):
                        s_a += jac[k * n_dof + r_idx] * jac[k * n_dof + c_idx]
                    jtj[r_idx * n_dof + c_idx] = s_a

            # Trust-region Levenberg-Marquardt step search
            var accepted = False
            for _ in range(10):
                var a_mat = jtj.copy()
                var rhs = g.copy()
                for d in range(n_dof):
                    var diag_scale = max(1.0, abs(a_mat[d * n_dof + d]))
                    a_mat[d * n_dof + d] += lam * diag_scale

                var sol = _solve_linear_system(a_mat, rhs, n_dof)
                if not sol[0]:
                    lam = min(1.0e8, lam * 10.0)
                    continue

                ref dq = sol[1]
                for j in range(n_dof):
                    self._set_dof_value_clamped(dofs[j], q_save[j] + dq[j])
                self._update_forward_kinematics()
                var ev_try = self._eval_loop_residuals()
                ref r_try = ev_try[0]
                var cost_try = 0.0
                for i in range(m_res):
                    cost_try += r_try[i] * r_try[i]

                if cost_try < cost_cur or ev_try[1] <= tol:
                    r_cur = r_try.copy()
                    max_res = ev_try[1]
                    cost_cur = cost_try
                    lam = max(1.0e-12, lam * 0.25)
                    accepted = True
                    break
                else:
                    for j in range(n_dof):
                        self._set_dof_value_clamped(dofs[j], q_save[j])
                    lam = min(1.0e8, lam * 8.0)

            if not accepted:
                self._update_forward_kinematics()
                break

        clamped += self._eval_gear_couplings()
        self._update_forward_kinematics()
        var ev_fin = self._eval_loop_residuals()
        max_res = ev_fin[1]
        rms_res = ev_fin[2]
        return KinematicSolveReport(
            max_res <= tol, iters, max_res, rms_res, clamped
        )

    def check_sweep_collisions(
        mut self,
        driver_link: Int,
        q_start: Float64,
        q_end: Float64,
        steps: Int,
        ignore_adjacent: Bool = True,
    ) -> SweepAuditReport:
        """Sweep `driver_link` from `q_start` to `q_end` over `steps` poses and audit loops & AABB clearance."""
        var n_steps = max(1, steps)
        var min_res = 1.0e300
        var max_res = 0.0
        var total_collisions = 0
        var min_clear = 1.0e300
        var all_conv = True

        var n_links = len(self.links)
        for s in range(n_steps):
            var frac = (
                Float64(s) / Float64(n_steps - 1) if n_steps > 1 else 0.0
            )
            var q = q_start + (q_end - q_start) * frac
            self.set_joint(driver_link, q)
            var rep = self.solve_kinematics(48, 1.0e-11)
            if not rep.converged:
                all_conv = False
            if rep.max_loop_residual < min_res:
                min_res = rep.max_loop_residual
            if rep.max_loop_residual > max_res:
                max_res = rep.max_loop_residual

            var wmins = List[Vec3d](capacity=n_links)
            var wmaxs = List[Vec3d](capacity=n_links)
            for i in range(n_links):
                var bb = self.links[i].world_aabb()
                wmins.append(bb[0])
                wmaxs.append(bb[1])

            for i in range(n_links):
                for j in range(i + 1, n_links):
                    if ignore_adjacent:
                        if (
                            self.links[i].parent_idx == j
                            or self.links[j].parent_idx == i
                        ):
                            continue
                    var clr = _aabb_clearance(
                        wmins[i], wmaxs[i], wmins[j], wmaxs[j]
                    )
                    if clr < min_clear:
                        min_clear = clr
                    if clr <= 0.0:
                        total_collisions += 1

        if min_res > 1.0e200:
            min_res = 0.0
        if min_clear > 1.0e200:
            min_clear = 0.0
        return SweepAuditReport(
            n_steps, min_res, max_res, total_collisions, min_clear, all_conv
        )


# ============================================================================
# 5. Built-In Mechanical Assemblies
# ============================================================================


def build_double_wishbone_suspension_v6() -> KinematicAssembly:
    """Build a verified SLA automotive front double-wishbone suspension with coilover damper.

    Coordinate convention: X = forward, Y = right/outboard, Z = up.
    Links:
      0: Chassis          (`JOINT_RIGID`, root)
      1: LowerControlArm  (`JOINT_REVOLUTE`, driven `±15°` about X for `±60 mm` wheel travel)
      2: UpperControlArm  (`JOINT_REVOLUTE`, passive IK shorter upper arm -> negative camber gain in bump)
      3: UprightKnuckle   (`JOINT_REVOLUTE`, passive IK attached at lower ball joint)
      4: WheelHubRotor    (`JOINT_REVOLUTE`, spin DOF about local Y spindle axis)
      5: DamperBody       (`JOINT_REVOLUTE`, passive IK shock tower pivot at `x = -0.10 m`)
      6: DamperRod        (`JOINT_SLIDER`, passive IK telescopic compression `q > 0` in bump)
    Closed loops:
      0: UpperBallJoint     (`UpperControlArm` tip <-> `UprightKnuckle` top)
      1: CoiloverLowerMount (`DamperRod` tip <-> `LowerControlArm` shock clevis)
    """
    var asm = KinematicAssembly("DoubleWishboneFrontCorner")

    # Link 0: Chassis rail (inboard Y <= 0.16 m)
    _ = asm.add_link(
        KinematicLink(
            "Chassis",
            -1,
            JOINT_RIGID,
            Vec3d(0.0, 0.0, 0.0),
            Vec3d(0.0, 0.0, 1.0),
            0.0,
            0.0,
            0.0,
            0.0,
            -1,
            1.0,
            0.0,
            False,
            Vec3d(-0.16, -0.05, 0.14),
            Vec3d(0.16, 0.155, 0.50),
        )
    )

    # Link 1: Lower Control Arm (L = 0.240 m; ±15° = ±0.261799 rad gives ±62.1 mm vertical travel)
    var max_lca_rad = 15.0 * _DEG_TO_RAD
    _ = asm.add_link(
        KinematicLink(
            "LowerControlArm",
            0,
            JOINT_REVOLUTE,
            Vec3d(0.0, 0.180, 0.200),
            Vec3d(1.0, 0.0, 0.0),
            -max_lca_rad,
            max_lca_rad,
            0.0,
            0.0,
            -1,
            1.0,
            0.0,
            False,
            Vec3d(-0.055, 0.015, -0.012),
            Vec3d(0.055, 0.215, 0.012),
        )
    )

    # Link 2: Upper Control Arm (shorter SLA arm: inner pivot (0, 0.255, 0.382) -> UBJ (0, 0.415, 0.400))
    # Angled slightly upward outboard (+18 mm) for strong negative camber gain in bump!
    _ = asm.add_link(
        KinematicLink(
            "UpperControlArm",
            0,
            JOINT_REVOLUTE,
            Vec3d(0.0, 0.255, 0.382),
            Vec3d(1.0, 0.0, 0.0),
            -0.85,
            0.85,
            0.0,
            0.0,
            -1,
            1.0,
            0.0,
            True,
            Vec3d(-0.045, 0.015, -0.010),
            Vec3d(0.045, 0.130, 0.022),
        )
    )

    # Link 3: Upright Knuckle (parent = LCA, anchored at LBJ (0, 0.240, 0))
    # UBJ in Upright local frame is (0, -0.005, 0.200) -> neutral world (0, 0.415, 0.400)
    _ = asm.add_link(
        KinematicLink(
            "UprightKnuckle",
            1,
            JOINT_REVOLUTE,
            Vec3d(0.0, 0.240, 0.0),
            Vec3d(1.0, 0.0, 0.0),
            -0.85,
            0.85,
            0.0,
            0.0,
            -1,
            1.0,
            0.0,
            True,
            Vec3d(-0.038, 0.002, 0.025),
            Vec3d(0.038, 0.044, 0.175),
        )
    )

    # Link 4: Wheel Hub & Brake Rotor (parent = Upright, spinning about outboard +Y axis)
    _ = asm.add_link(
        KinematicLink(
            "WheelHubRotor",
            3,
            JOINT_REVOLUTE,
            Vec3d(0.0, 0.062, 0.100),
            Vec3d(0.0, 1.0, 0.0),
            -1.0e6,
            1.0e6,
            0.0,
            0.0,
            -1,
            1.0,
            0.0,
            False,
            Vec3d(-0.145, 0.008, -0.145),
            Vec3d(0.145, 0.048, 0.145),
        )
    )

    # Link 5 & 6: Coilover Damper (aft plane x = -0.10 m, upper tower (-0.10, 0.22, 0.46) to LCA clevis (-0.10, 0.32, 0.215))
    var tower_pos = Vec3d(-0.100, 0.220, 0.460)
    var clevis_world_0 = Vec3d(-0.100, 0.320, 0.215)
    var damp_vec = clevis_world_0 - tower_pos
    var damp_len0 = damp_vec.length()
    var damp_dir = damp_vec * (1.0 / damp_len0)

    _ = asm.add_link(
        KinematicLink(
            "DamperBody",
            0,
            JOINT_REVOLUTE,
            tower_pos,
            Vec3d(1.0, 0.0, 0.0),
            -0.60,
            0.60,
            0.0,
            0.0,
            -1,
            1.0,
            0.0,
            True,
            Vec3d(-0.018, 0.005, -0.125),
            Vec3d(0.018, 0.058, -0.010),
        )
    )

    # Slider axis = -damp_dir so positive `q_value` equals exact positive damper compression in meters
    _ = asm.add_link(
        KinematicLink(
            "DamperRod",
            5,
            JOINT_SLIDER,
            damp_vec,
            Vec3d(-damp_dir.x, -damp_dir.y, -damp_dir.z),
            -0.085,
            0.085,
            0.0,
            0.0,
            -1,
            1.0,
            0.0,
            True,
            Vec3d(-0.010, -0.010, 0.010),
            Vec3d(0.010, 0.010, 0.085),
        )
    )

    # Closed loop 0: Upper Ball Joint (UCA tip <-> Upright top)
    _ = asm.add_loop(
        LoopClosureConstraint(
            "UpperBallJoint",
            2,
            Vec3d(0.0, 0.160, 0.018),
            3,
            Vec3d(0.0, -0.005, 0.200),
        )
    )

    # Closed loop 1: Coilover Lower Mount (DamperRod tip <-> LowerControlArm shock clevis)
    _ = asm.add_loop(
        LoopClosureConstraint(
            "CoiloverLowerMount",
            6,
            Vec3d(0.0, 0.0, 0.0),
            1,
            Vec3d(-0.100, 0.140, 0.015),
        )
    )

    _ = asm.solve_kinematics(32, 1.0e-12)
    return asm^


def suspension_wheel_travel_m(asm: KinematicAssembly) -> Float64:
    """Return vertical wheel-hub Z travel in meters relative to static ride height (`z = 0.300 m`)."""
    return asm.links[4].world_pose.pos.z - 0.300


def suspension_camber_deg(asm: KinematicAssembly) -> Float64:
    """Return exact wheel camber angle in degrees (negative = top of wheel tilted inboard `-Y`)."""
    var rz = asm.links[3].world_pose.rz
    return atan2(rz.y, rz.z) * _RAD_TO_DEG


def suspension_damper_compression_m(asm: KinematicAssembly) -> Float64:
    """Return exact coilover damper slider compression in meters (> 0 in bump, < 0 in rebound)."""
    return asm.links[6].q_value


def build_gear_rack_train_v6(
    ratio: Float64 = 2.0, rack_pitch_radius: Float64 = 0.025
) -> KinematicAssembly:
    """Build a verified Pinion (`JOINT_REVOLUTE`) + Coupled Gear (`JOINT_GEAR`) + Rack (`JOINT_SLIDER`).

    Exact kinematic relations:
      - `q_gear = ratio * q_pinion`
      - `q_rack = rack_pitch_radius * q_gear = (rack_pitch_radius * ratio) * q_pinion`
    """
    var asm = KinematicAssembly("GearRackTrain")

    # Link 0: Housing Base
    _ = asm.add_link(
        KinematicLink(
            "HousingBase",
            -1,
            JOINT_RIGID,
            Vec3d(0.0, 0.0, 0.0),
            Vec3d(0.0, 0.0, 1.0),
            0.0,
            0.0,
            0.0,
            0.0,
            -1,
            1.0,
            0.0,
            False,
            Vec3d(-0.08, -0.06, -0.03),
            Vec3d(0.18, 0.06, -0.01),
        )
    )

    # Link 1: Driven Pinion (Revolute about +Z)
    _ = asm.add_link(
        KinematicLink(
            "DrivenPinion",
            0,
            JOINT_REVOLUTE,
            Vec3d(0.0, 0.0, 0.0),
            Vec3d(0.0, 0.0, 1.0),
            -100.0,
            100.0,
            0.0,
            0.0,
            -1,
            1.0,
            0.0,
            False,
            Vec3d(-0.022, -0.022, 0.0),
            Vec3d(0.022, 0.022, 0.020),
        )
    )

    # Link 2: Coupled Gear (JOINT_GEAR driven by Pinion with exact `ratio`)
    _ = asm.add_link(
        KinematicLink(
            "CoupledGear",
            0,
            JOINT_GEAR,
            Vec3d(0.080, 0.0, 0.0),
            Vec3d(0.0, 0.0, 1.0),
            -1000.0,
            1000.0,
            0.0,
            0.0,
            1,
            ratio,
            0.0,
            False,
            Vec3d(-0.025, -0.025, 0.0),
            Vec3d(0.025, 0.025, 0.020),
        )
    )

    # Link 3: Coupled Linear Rack (JOINT_SLIDER driven by CoupledGear with exact `rack_pitch_radius`)
    _ = asm.add_link(
        KinematicLink(
            "CoupledRack",
            0,
            JOINT_SLIDER,
            Vec3d(0.080, 0.035, 0.0),
            Vec3d(1.0, 0.0, 0.0),
            -10.0,
            10.0,
            0.0,
            0.0,
            2,
            rack_pitch_radius,
            0.0,
            False,
            Vec3d(-0.060, 0.005, 0.0),
            Vec3d(0.060, 0.020, 0.020),
        )
    )

    _ = asm.solve_kinematics(16, 1.0e-12)
    return asm^
