"""Buss & Kim SDLS Jacobian IK with Null-Space Stacking, Swing-Cone FABRIK & Two-Hand Grip (`flint.anim.jacobian_ik`).

100% Pure Mojo 1.2 general N-DOF inverse kinematics suite:
  - `IkJoint` / `IkChain`: serial N-DOF kinematic chain with revolute joint limits, rest angles,
    exact forward kinematics, and analytic 3xN geometric Jacobian `J_i = axis_i x (p_end - p_i)`.
  - `solve_ik_sdls`: Buss & Kim (2005) Selectively Damped Least Squares using exact 3x3 symmetric
    Jacobi SVD of `J * J^T`, orthogonal null-space posture projection (`P_1 = I - V_r V_r^T`),
    and active-set joint box-limit clamping.
  - `solve_ik_fabrik`: Forward And Backward Reaching IK preserving exact segment lengths with
    swing-cone joint angle limits.
  - `solve_two_hand_grip`: simultaneous dual-arm weapon grip solver locking main & off hands
    onto arbitrary weapon-local grip sockets.
"""
from std.collections import List
from std.math import sqrt

from flint.anim.inertialize import quat_from_scaled_angle_axis
from flint.core.detmath import PI as _PI, det_acos, det_cos, det_sin
from flint.core.math import Quat, Vec3
from flint.physics.poly_inertia import jacobi_eig3x3


@fieldwise_init
struct IkJoint(Copyable, ImplicitlyCopyable, Movable):
    var axis: Vec3
    var offset: Vec3
    var angle: Float32
    var min_angle: Float32
    var max_angle: Float32
    var rest_angle: Float32

    @staticmethod
    def make(
        axis: Vec3,
        offset: Vec3,
        min_deg: Float32 = -135.0,
        max_deg: Float32 = 135.0,
        rest_deg: Float32 = 0.0,
    ) -> Self:
        var d2r = _PI / Float32(180.0)
        return Self(
            axis=axis.normalized(),
            offset=offset,
            angle=rest_deg * d2r,
            min_angle=min_deg * d2r,
            max_angle=max_deg * d2r,
            rest_angle=rest_deg * d2r,
        )


struct IkChain(Copyable, Movable):
    var root_pos: Vec3
    var root_rot: Quat
    var joints: List[IkJoint]

    def __init__(out self, root_pos: Vec3 = Vec3(), root_rot: Quat = Quat.identity()):
        self.root_pos = root_pos
        self.root_rot = root_rot
        self.joints = List[IkJoint]()

    def __init__(out self, *, copy: Self):
        self.root_pos = copy.root_pos
        self.root_rot = copy.root_rot
        self.joints = copy.joints.copy()

    def forward_kinematics(self) -> Tuple[List[Vec3], List[Vec3]]:
        """Returns `(joint_positions[n+1], world_axes[n])` where `joint_positions[n]` is end effector."""
        var pos = List[Vec3]()
        var axes = List[Vec3]()
        var cur_p = self.root_pos
        var cur_q = self.root_rot.normalized()
        pos.append(cur_p)
        for i in range(len(self.joints)):
            ref j = self.joints[i]
            var w_axis = cur_q.rotate(j.axis).normalized()
            axes.append(w_axis)
            var dq = quat_from_scaled_angle_axis(w_axis * j.angle)
            cur_q = (dq * cur_q).normalized()
            cur_p = cur_p + cur_q.rotate(j.offset)
            pos.append(cur_p)
        return (pos^, axes^)

    def end_effector(self) -> Vec3:
        var fk = self.forward_kinematics()
        return fk[0][len(fk[0]) - 1]


@fieldwise_init
struct IkSolveResult(Copyable, ImplicitlyCopyable, Movable):
    var converged: Bool
    var iterations: Int
    var residual_m: Float32
    var end_pos: Vec3


def _quat_to_cols(q: Quat) -> Array[Vec3, 3]:
    var qn = q.normalized()
    var out: Array[Vec3, 3] = [
        qn.rotate(Vec3(1.0, 0.0, 0.0)),
        qn.rotate(Vec3(0.0, 1.0, 0.0)),
        qn.rotate(Vec3(0.0, 0.0, 1.0)),
    ]
    return out^


def solve_ik_sdls(
    mut chain: IkChain,
    target: Vec3,
    max_iters: Int = 48,
    tol: Float32 = 1e-4,
    max_step_rad: Float32 = 0.45,
    nullspace_gain: Float32 = 0.12,
) -> IkSolveResult:
    """Buss & Kim (2005) SDLS Jacobian IK with SVD null-space posture stacking & joint box limits."""
    var n = len(chain.joints)
    if n == 0:
        return IkSolveResult(False, 0, (target - chain.root_pos).length(), chain.root_pos)

    var iters = 0

    for it in range(max_iters):
        iters = it + 1
        var fk = chain.forward_kinematics()
        ref pts = fk[0]
        ref axes = fk[1]
        var end_p = pts[n]
        var e = target - end_p
        var err_len = e.length()
        if err_len <= tol:
            return IkSolveResult(True, iters, err_len, end_p)

        # Build 3xN geometric Jacobian columns J[:, i] = axis_i x (end_p - pts[i])
        var j_cols = List[Vec3]()
        for i in range(n):
            j_cols.append(axes[i].cross(end_p - pts[i]))

        # Form 3x3 symmetric G = J * J^T in Float64
        var g00 = 0.0; var g11 = 0.0; var g22 = 0.0
        var g01 = 0.0; var g02 = 0.0; var g12 = 0.0
        for i in range(n):
            var c = j_cols[i]
            var cx = Float64(c.x); var cy = Float64(c.y); var cz = Float64(c.z)
            g00 += cx * cx; g11 += cy * cy; g22 += cz * cz
            g01 += cx * cy; g02 += cx * cz; g12 += cy * cz

        var eig = jacobi_eig3x3(g00, g11, g22, g01, g02, g12)
        var lam = eig[0]  # eigenvalues = sigma_k^2
        var u_cols = _quat_to_cols(eig[1])
        var sig: Array[Float32, 3] = [
            sqrt(max(Float32(0.0), lam.x)),
            sqrt(max(Float32(0.0), lam.y)),
            sqrt(max(Float32(0.0), lam.z)),
        ]

        # Compute right singular vectors V_k = (1/sigma_k) * J^T * u_k for active singular modes
        var dq = List[Float32](length=n, fill=Float32(0.0))
        var v_modes = List[List[Float32]]()

        for k in range(3):
            var sk = sig[k]
            if sk < Float32(1e-5):
                continue
            var uk = u_cols[k]
            var vk = List[Float32](length=n, fill=Float32(0.0))
            var inv_s = Float32(1.0) / sk
            var m_sum = Float32(0.0)
            var n_sum = Float32(0.0)
            for i in range(n):
                var ji_dot_u = j_cols[i].dot(uk)
                vk[i] = ji_dot_u * inv_s
                m_sum += abs(vk[i]) * j_cols[i].length()
                n_sum += abs(ji_dot_u)
            v_modes.append(vk.copy())

            # Buss & Kim SDLS selective clamping per singular mode
            var alpha = uk.dot(e)
            var n_k = max(Float32(1e-5), n_sum)
            var m_k = max(Float32(1e-5), m_sum)
            var gamma_k = min(Float32(1.0), n_k / m_k) * max_step_rad
            var omega_scale = alpha * inv_s
            # Clamp mode step vector to gamma_k in L-infinity norm
            var max_vi = Float32(0.0)
            for i in range(n):
                max_vi = max(max_vi, abs(vk[i] * omega_scale))
            var damp = Float32(1.0)
            if max_vi > gamma_k and max_vi > Float32(1e-8):
                damp = gamma_k / max_vi
            var coeff = omega_scale * damp
            for i in range(n):
                dq[i] += vk[i] * coeff

        # Orthogonal null-space posture stacking: P_1 * q_posture = q_p - sum_k (v_k . q_p) v_k
        if nullspace_gain > Float32(0.0) and len(v_modes) < n:
            var q_sec = List[Float32](length=n, fill=Float32(0.0))
            for i in range(n):
                q_sec[i] = (chain.joints[i].rest_angle - chain.joints[i].angle) * nullspace_gain
            for mk in range(len(v_modes)):
                ref vk = v_modes[mk]
                var proj = Float32(0.0)
                for i in range(n):
                    proj += vk[i] * q_sec[i]
                for i in range(n):
                    q_sec[i] -= vk[i] * proj
            for i in range(n):
                dq[i] += q_sec[i]

        # Global step cap & active-set box limit clamp
        var max_dq = Float32(0.0)
        for i in range(n):
            max_dq = max(max_dq, abs(dq[i]))
        var g_scale = max_step_rad / max_dq if max_dq > max_step_rad else Float32(1.0)
        for i in range(n):
            var a_new = chain.joints[i].angle + dq[i] * g_scale
            chain.joints[i].angle = max(chain.joints[i].min_angle, min(chain.joints[i].max_angle, a_new))

    var end_final = chain.end_effector()
    var err_final = (target - end_final).length()
    return IkSolveResult(err_final <= tol, iters, err_final, end_final)


# ---------------------------------------------------------------------------
# 2. Swing-Cone FABRIK Multi-Segment IK
# ---------------------------------------------------------------------------

def _clamp_cone_dir(dir: Vec3, parent_dir: Vec3, cos_max: Float32) -> Vec3:
    var d = dir.normalized()
    var p = parent_dir.normalized()
    var dot = max(Float32(-1.0), min(Float32(1.0), d.dot(p)))
    if dot >= cos_max:
        return d
    var ang_max = det_acos(max(Float32(-1.0), min(Float32(1.0), cos_max)))
    var perp = d - p * dot
    var pl = perp.length()
    if pl < Float32(1e-6):
        var ref_v = Vec3(0.0, 1.0, 0.0) if abs(p.y) < Float32(0.9) else Vec3(1.0, 0.0, 0.0)
        perp = ref_v.cross(p).normalized()
    else:
        perp = perp * (Float32(1.0) / pl)
    return (p * det_cos(ang_max) + perp * det_sin(ang_max)).normalized()


def solve_ik_fabrik(
    mut points: List[Vec3],
    target: Vec3,
    max_cone_deg: Float32 = 75.0,
    max_iters: Int = 64,
    tol: Float32 = 1e-4,
) -> IkSolveResult:
    """FABRIK solver preserving exact bone lengths with optional per-joint swing-cone limits."""
    var n = len(points)
    if n < 2:
        var p0 = points[0] if n == 1 else Vec3()
        return IkSolveResult(False, 0, (target - p0).length(), p0)

    var lengths = List[Float32]()
    var total_len = Float32(0.0)
    for i in range(n - 1):
        var l = max(Float32(1e-5), (points[i + 1] - points[i]).length())
        lengths.append(l)
        total_len += l

    var root = points[0]
    var root_dir = (points[1] - points[0]).normalized()
    var cos_cone = det_cos(max(Float32(5.0), min(Float32(179.0), max_cone_deg)) * _PI / Float32(180.0))

    # Unreachable straight-stretch fast path (still respects cone if unconstrained)
    if (target - root).length() >= total_len and max_cone_deg >= Float32(175.0):
        var dir = (target - root).normalized()
        for i in range(n - 1):
            points[i + 1] = points[i] + dir * lengths[i]
        var end_p = points[n - 1]
        return IkSolveResult((target - end_p).length() <= tol, 1, (target - end_p).length(), end_p)

    var iters = 0
    for it in range(max_iters):
        iters = it + 1
        var err = (target - points[n - 1]).length()
        if err <= tol:
            return IkSolveResult(True, iters, err, points[n - 1])

        # Backward reaching pass: pin tip to target & respect swing cone
        points[n - 1] = target
        var back_prev = (points[n - 2] - points[n - 1]).normalized()
        for i in range(n - 2, -1, -1):
            var dir = (points[i] - points[i + 1]).normalized()
            if dir.length_squared() < Float32(1e-8):
                dir = back_prev if back_prev.length_squared() > Float32(1e-8) else Vec3(0.0, -1.0, 0.0)
            var cdir = _clamp_cone_dir(dir, back_prev, cos_cone) if i < n - 2 else dir
            points[i] = points[i + 1] + cdir * lengths[i]
            back_prev = cdir

        # Forward reaching pass: re-pin root and enforce swing-cone limits
        points[0] = root
        var prev_dir = root_dir
        for i in range(n - 1):
            var raw_dir = (points[i + 1] - points[i]).normalized()
            if raw_dir.length_squared() < Float32(1e-8):
                raw_dir = prev_dir
            var clamped = _clamp_cone_dir(raw_dir, prev_dir, cos_cone) if i > 0 else raw_dir
            points[i + 1] = points[i] + clamped * lengths[i]
            prev_dir = clamped

    var final_err = (target - points[n - 1]).length()
    return IkSolveResult(final_err <= tol, iters, final_err, points[n - 1])


# ---------------------------------------------------------------------------
# 3. Two-Hand Weapon Grip Solver
# ---------------------------------------------------------------------------

@fieldwise_init
struct TwoHandGripResult(Copyable, ImplicitlyCopyable, Movable):
    var main_elbow: Vec3
    var main_hand: Vec3
    var main_residual_m: Float32
    var off_elbow: Vec3
    var off_hand: Vec3
    var off_residual_m: Float32


def solve_two_bone_positions(
    root: Vec3, upper_len: Float32, lower_len: Float32, target: Vec3, pole_dir: Vec3
) -> Tuple[Vec3, Vec3]:
    """Exact law-of-cosines analytic 2-bone IK returning `(mid_joint_pos, end_effector_pos)`."""
    var to_t = target - root
    var dist = to_t.length()
    var dir = to_t * (Float32(1.0) / dist) if dist > Float32(1e-6) else Vec3(0.0, -1.0, 0.0)
    var min_d = abs(upper_len - lower_len) + Float32(1e-4)
    var max_d = upper_len + lower_len - Float32(1e-4)
    var d = max(min_d, min(max_d, dist))
    var cos_a = (upper_len * upper_len + d * d - lower_len * lower_len) / max(Float32(1e-6), Float32(2.0) * upper_len * d)
    cos_a = max(Float32(-1.0), min(Float32(1.0), cos_a))
    var sin_a = sqrt(max(Float32(0.0), Float32(1.0) - cos_a * cos_a))
    var bend = pole_dir - dir * pole_dir.dot(dir)
    if bend.length_squared() < Float32(1e-8):
        var ref_v = Vec3(0.0, 1.0, 0.0) if abs(dir.y) < Float32(0.9) else Vec3(1.0, 0.0, 0.0)
        bend = ref_v.cross(dir)
    bend = bend.normalized()
    var mid = root + dir * (upper_len * cos_a) + bend * (upper_len * sin_a)
    var end_p = root + dir * d
    return (mid, end_p)


def solve_two_hand_grip(
    weapon_origin: Vec3,
    weapon_rot: Quat,
    main_grip_local: Vec3,
    off_grip_local: Vec3,
    shoulder_r: Vec3,
    upper_r: Float32,
    lower_r: Float32,
    shoulder_l: Vec3,
    upper_l: Float32,
    lower_l: Float32,
    pole_r: Vec3 = Vec3(0.4, -0.3, -0.6),
    pole_l: Vec3 = Vec3(-0.4, -0.3, -0.6),
) -> TwoHandGripResult:
    """Simultaneously locks both hands onto weapon-local main & off-hand grip sockets."""
    var q = weapon_rot.normalized()
    var tgt_r = weapon_origin + q.rotate(main_grip_local)
    var tgt_l = weapon_origin + q.rotate(off_grip_local)
    var sol_r = solve_two_bone_positions(shoulder_r, upper_r, lower_r, tgt_r, pole_r)
    var sol_l = solve_two_bone_positions(shoulder_l, upper_l, lower_l, tgt_l, pole_l)
    return TwoHandGripResult(
        main_elbow=sol_r[0],
        main_hand=sol_r[1],
        main_residual_m=(sol_r[1] - tgt_r).length(),
        off_elbow=sol_l[0],
        off_hand=sol_l[1],
        off_residual_m=(sol_l[1] - tgt_l).length(),
    )
