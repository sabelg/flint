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

from flint.anim.inertialize import quat_from_scaled_angle_axis, quat_to_scaled_angle_axis
from flint.anim.pose import SkeletonInstance
from flint.assets.model import NativeModel
from flint.core.detmath import PI as _PI, det_acos, det_asin, det_atan2, det_cos, det_sin, det_sqrt_f64
from flint.core.ik import fabrik_constrained, shortest_arc_quat, solve_two_bone_pole
from flint.core.math import Quat, Vec3
from flint.physics.poly_inertia import jacobi_eig3x3


@always_inline
def _det_sqrt(x: Float32) -> Float32:
    if x <= Float32(0.0):
        return Float32(0.0)
    return Float32(det_sqrt_f64(Float64(x)))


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

    def forward_kinematics_into(self, mut pos: List[Vec3], mut axes: List[Vec3]):
        """Zero-allocation forward kinematics writing into pre-sized scratch buffers."""
        var n = len(self.joints)
        if len(pos) != n + 1:
            pos = List[Vec3](length=n + 1, fill=Vec3())
        if len(axes) != n:
            axes = List[Vec3](length=n, fill=Vec3(0.0, 1.0, 0.0))
        var cur_p = self.root_pos
        var cur_q = self.root_rot.normalized()
        pos[0] = cur_p
        for i in range(n):
            ref j = self.joints[i]
            var w_axis = cur_q.rotate(j.axis).normalized()
            axes[i] = w_axis
            var dq = quat_from_scaled_angle_axis(w_axis * j.angle)
            cur_q = (dq * cur_q).normalized()
            cur_p = cur_p + cur_q.rotate(j.offset)
            pos[i + 1] = cur_p

    def forward_kinematics(self) -> Tuple[List[Vec3], List[Vec3]]:
        """Returns `(joint_positions[n+1], world_axes[n])` where `joint_positions[n]` is end effector."""
        var pos = List[Vec3](length=len(self.joints) + 1, fill=Vec3())
        var axes = List[Vec3](length=len(self.joints), fill=Vec3(0.0, 1.0, 0.0))
        self.forward_kinematics_into(pos, axes)
        return (pos^, axes^)

    def end_effector(self) -> Vec3:
        var cur_p = self.root_pos
        var cur_q = self.root_rot.normalized()
        for i in range(len(self.joints)):
            ref j = self.joints[i]
            var w_axis = cur_q.rotate(j.axis).normalized()
            var dq = quat_from_scaled_angle_axis(w_axis * j.angle)
            cur_q = (dq * cur_q).normalized()
            cur_p = cur_p + cur_q.rotate(j.offset)
        return cur_p


struct IkSdlsScratch(Copyable, Movable):
    """Reusable zero-allocation scratch workspace for `solve_ik_sdls_scratch`."""
    var pts: List[Vec3]
    var axes: List[Vec3]
    var j_cols: List[Vec3]
    var dq: List[Float32]
    var v_modes: List[Float32]  # flat 3 * n
    var q_sec: List[Float32]

    def __init__(out self, n: Int = 0):
        self.pts = List[Vec3](length=n + 1, fill=Vec3())
        self.axes = List[Vec3](length=n, fill=Vec3(0.0, 1.0, 0.0))
        self.j_cols = List[Vec3](length=n, fill=Vec3())
        self.dq = List[Float32](length=n, fill=Float32(0.0))
        self.v_modes = List[Float32](length=3 * n, fill=Float32(0.0))
        self.q_sec = List[Float32](length=n, fill=Float32(0.0))

    def ensure(mut self, n: Int):
        if len(self.dq) == n:
            return
        self.pts = List[Vec3](length=n + 1, fill=Vec3())
        self.axes = List[Vec3](length=n, fill=Vec3(0.0, 1.0, 0.0))
        self.j_cols = List[Vec3](length=n, fill=Vec3())
        self.dq = List[Float32](length=n, fill=Float32(0.0))
        self.v_modes = List[Float32](length=3 * n, fill=Float32(0.0))
        self.q_sec = List[Float32](length=n, fill=Float32(0.0))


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


def solve_ik_sdls_scratch(
    mut chain: IkChain,
    target: Vec3,
    mut scratch: IkSdlsScratch,
    max_iters: Int = 48,
    tol: Float32 = 1e-4,
    max_step_rad: Float32 = 0.45,
    nullspace_gain: Float32 = 0.12,
) -> IkSolveResult:
    """Zero-allocation Buss & Kim (2005) SDLS Jacobian IK with SVD null-space posture stacking."""
    var n = len(chain.joints)
    if n == 0:
        return IkSolveResult(False, 0, (target - chain.root_pos).length(), chain.root_pos)

    scratch.ensure(n)
    var iters = 0

    for it in range(max_iters):
        iters = it + 1
        chain.forward_kinematics_into(scratch.pts, scratch.axes)
        var end_p = scratch.pts[n]
        var e = target - end_p
        var err_len = e.length()
        if err_len <= tol:
            return IkSolveResult(True, iters, err_len, end_p)

        # Build 3xN geometric Jacobian columns J[:, i] = axis_i x (end_p - pts[i])
        var g00 = 0.0; var g11 = 0.0; var g22 = 0.0
        var g01 = 0.0; var g02 = 0.0; var g12 = 0.0
        for i in range(n):
            var c = scratch.axes[i].cross(end_p - scratch.pts[i])
            scratch.j_cols[i] = c
            scratch.dq[i] = Float32(0.0)
            var cx = Float64(c.x); var cy = Float64(c.y); var cz = Float64(c.z)
            g00 += cx * cx; g11 += cy * cy; g22 += cz * cz
            g01 += cx * cy; g02 += cx * cz; g12 += cy * cz

        var eig = jacobi_eig3x3(g00, g11, g22, g01, g02, g12)
        var lam = eig[0]
        var u_cols = _quat_to_cols(eig[1])
        var sig: Array[Float32, 3] = [
            _det_sqrt(max(Float32(0.0), lam.x)),
            _det_sqrt(max(Float32(0.0), lam.y)),
            _det_sqrt(max(Float32(0.0), lam.z)),
        ]

        var active_modes = 0
        for k in range(3):
            var sk = sig[k]
            if sk < Float32(1e-5):
                continue
            var uk = u_cols[k]
            var inv_s = Float32(1.0) / sk
            var m_sum = Float32(0.0)
            var n_sum = Float32(0.0)
            var mode_off = active_modes * n
            for i in range(n):
                var ji_dot_u = scratch.j_cols[i].dot(uk)
                var vi = ji_dot_u * inv_s
                scratch.v_modes[mode_off + i] = vi
                m_sum += abs(vi) * scratch.j_cols[i].length()
                n_sum += abs(ji_dot_u)
            active_modes += 1

            var alpha = uk.dot(e)
            var n_k = max(Float32(1e-5), n_sum)
            var m_k = max(Float32(1e-5), m_sum)
            var gamma_k = min(Float32(1.0), n_k / m_k) * max_step_rad
            var omega_scale = alpha * inv_s
            var max_vi = Float32(0.0)
            for i in range(n):
                max_vi = max(max_vi, abs(scratch.v_modes[mode_off + i] * omega_scale))
            var damp = Float32(1.0)
            if max_vi > gamma_k and max_vi > Float32(1e-8):
                damp = gamma_k / max_vi
            var coeff = omega_scale * damp
            for i in range(n):
                scratch.dq[i] += scratch.v_modes[mode_off + i] * coeff

        if nullspace_gain > Float32(0.0) and active_modes < n:
            for i in range(n):
                scratch.q_sec[i] = (chain.joints[i].rest_angle - chain.joints[i].angle) * nullspace_gain
            for mk in range(active_modes):
                var mode_off = mk * n
                var proj = Float32(0.0)
                for i in range(n):
                    proj += scratch.v_modes[mode_off + i] * scratch.q_sec[i]
                for i in range(n):
                    scratch.q_sec[i] -= scratch.v_modes[mode_off + i] * proj
            for i in range(n):
                scratch.dq[i] += scratch.q_sec[i]

        var max_dq = Float32(0.0)
        for i in range(n):
            max_dq = max(max_dq, abs(scratch.dq[i]))
        var g_scale = max_step_rad / max_dq if max_dq > max_step_rad else Float32(1.0)
        for i in range(n):
            var a_new = chain.joints[i].angle + scratch.dq[i] * g_scale
            chain.joints[i].angle = max(chain.joints[i].min_angle, min(chain.joints[i].max_angle, a_new))

    var end_final = chain.end_effector()
    var err_final = (target - end_final).length()
    return IkSolveResult(err_final <= tol, iters, err_final, end_final)


def solve_ik_sdls(
    mut chain: IkChain,
    target: Vec3,
    max_iters: Int = 48,
    tol: Float32 = 1e-4,
    max_step_rad: Float32 = 0.45,
    nullspace_gain: Float32 = 0.12,
) -> IkSolveResult:
    """Buss & Kim (2005) SDLS Jacobian IK with SVD null-space posture stacking & joint box limits."""
    var scratch = IkSdlsScratch(len(chain.joints))
    return solve_ik_sdls_scratch(chain, target, scratch, max_iters, tol, max_step_rad, nullspace_gain)


# ---------------------------------------------------------------------------
# 2. Swing-Cone FABRIK Multi-Segment IK (delegated to `flint.core.ik.fabrik_constrained`)
# ---------------------------------------------------------------------------

def solve_ik_fabrik(
    mut points: List[Vec3],
    target: Vec3,
    max_cone_deg: Float32 = 75.0,
    max_iters: Int = 64,
    tol: Float32 = 1e-4,
) -> IkSolveResult:
    """FABRIK solver preserving exact bone lengths with optional per-joint swing-cone limits,
    delegating directly to the canonical `flint.core.ik.fabrik_constrained` kernel."""
    var n = len(points)
    if n < 2:
        var p0 = points[0] if n == 1 else Vec3()
        return IkSolveResult(False, 0, (target - p0).length(), p0)

    var segs = n - 1
    var cone_rad = max(Float32(5.0), min(Float32(179.0), max_cone_deg)) * _PI / Float32(180.0)
    var cone_limits = List[Float32](length=segs, fill=cone_rad)
    cone_limits[0] = _PI  # root segment swings freely; interior joints obey max_cone_deg

    # Build straight rest chain preserving exact segment lengths so `fabrik_constrained`
    # measures each interior joint's cone angle relative to its parent segment direction.
    var root = points[0]
    var base_d = (points[1] - root).normalized()
    if base_d.length_squared() < Float32(1.0e-8):
        base_d = Vec3(1.0, 0.0, 0.0)
    var rest_points = List[Vec3](capacity=n)
    rest_points.append(root)
    var total_len = Float32(0.0)
    for i in range(segs):
        var seg_l = max(Float32(1.0e-5), (points[i + 1] - points[i]).length())
        total_len += seg_l
        rest_points.append(rest_points[i] + base_d * seg_l)

    var out_rotations = List[Quat](length=n, fill=Quat.identity())
    var lengths_scratch = List[Float32](length=segs, fill=Float32(0.0))
    var iters_cap = max(1, max_iters)
    var converged = fabrik_constrained(
        points,
        rest_points,
        target,
        cone_limits,
        out_rotations,
        lengths_scratch,
        iterations=iters_cap,
        tolerance=tol,
    )
    var end_p = points[n - 1]
    var final_err = (target - end_p).length()

    # If forward-only cone clamping stalled at a reachable target, restart from a smooth
    # root-to-target arc and re-run `fabrik_constrained` to redistribute joint curvature.
    if (not converged) and final_err > tol and segs >= 2:
        var chord = target - root
        var cd = chord.length()
        if cd > Float32(1.0e-5) and cd < total_len:
            var u_c = chord * (Float32(1.0) / cd)
            var mid_idx = n // 2
            var mid_off = (points[mid_idx] - root) - u_c * (points[mid_idx] - root).dot(u_c)
            var bend_n: Vec3
            if mid_off.length_squared() > Float32(1.0e-6):
                bend_n = mid_off.normalized()
            else:
                var ref_v = Vec3(0.0, 1.0, 0.0) if abs(u_c.y) < Float32(0.9) else Vec3(1.0, 0.0, 0.0)
                bend_n = u_c.cross(ref_v).normalized()
            var sag = max(Float32(0.05), (total_len - cd) * Float32(0.6))
            var pts_w = points.copy()
            for i in range(1, n - 1):
                var t = Float32(i) / Float32(segs)
                pts_w[i] = root + chord * t + bend_n * (sag * det_sin(t * _PI))
            var conv_w = fabrik_constrained(
                pts_w,
                rest_points,
                target,
                cone_limits,
                out_rotations,
                lengths_scratch,
                iterations=iters_cap,
                tolerance=tol,
            )
            var err_w = (target - pts_w[n - 1]).length()
            if err_w < final_err:
                points = pts_w^
                end_p = points[n - 1]
                final_err = err_w
                converged = conv_w

    return IkSolveResult(converged or final_err <= tol, iters_cap, final_err, end_p)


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
    var sin_a = _det_sqrt(max(Float32(0.0), Float32(1.0) - cos_a * cos_a))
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


# ---------------------------------------------------------------------------
# 4. Zero-Allocation `detmath`-Pure `FullBodyIkSolver` on `SkeletonInstance`
# ---------------------------------------------------------------------------

struct JointConeLimit(Copyable, ImplicitlyCopyable, Movable):
    """Unified per-joint swing-twist cone AND hinge constraint (with optional out-of-plane
    `hinge_off_axis_rad` tolerance & bone-axis twist) on a `SkeletonInstance` bone
    (unifies `jacobian_ik` and `retarget_ik` joint limits)."""
    var bone_node: Int
    var twist_axis: Vec3
    var swing_x_rad: Float32
    var swing_z_rad: Float32
    var twist_min_rad: Float32
    var twist_max_rad: Float32
    var stiffness: Float32     # [0, 1): 0 = free, 0.8 = stiff spine/clavicle
    var rest_rot: Quat
    var mass_weight: Float32
    var is_hinge: Bool
    var hinge_axis: Vec3
    var hinge_min_rad: Float32
    var hinge_max_rad: Float32
    var hinge_off_axis_rad: Float32
    var hinge_allow_twist: Bool

    def __init__(
        out self,
        bone_node: Int,
        twist_axis: Vec3,
        swing_x_rad: Float32,
        swing_z_rad: Float32,
        twist_min_rad: Float32,
        twist_max_rad: Float32,
        stiffness: Float32,
        rest_rot: Quat,
        mass_weight: Float32,
        is_hinge: Bool,
        hinge_axis: Vec3,
        hinge_min_rad: Float32,
        hinge_max_rad: Float32,
        hinge_off_axis_rad: Float32 = Float32(0.0),
        hinge_allow_twist: Bool = False,
    ):
        self.bone_node = bone_node
        self.twist_axis = twist_axis
        self.swing_x_rad = swing_x_rad
        self.swing_z_rad = swing_z_rad
        self.twist_min_rad = twist_min_rad
        self.twist_max_rad = twist_max_rad
        self.stiffness = stiffness
        self.rest_rot = rest_rot
        self.mass_weight = mass_weight
        self.is_hinge = is_hinge
        self.hinge_axis = hinge_axis
        self.hinge_min_rad = hinge_min_rad
        self.hinge_max_rad = hinge_max_rad
        self.hinge_off_axis_rad = max(Float32(0.0), hinge_off_axis_rad)
        self.hinge_allow_twist = hinge_allow_twist

    @staticmethod
    def make(
        bone_node: Int,
        swing_deg: Float32 = 65.0,
        twist_min_deg: Float32 = -45.0,
        twist_max_deg: Float32 = 45.0,
        stiffness: Float32 = 0.15,
        twist_axis: Vec3 = Vec3(0.0, 1.0, 0.0),
        rest_rot: Quat = Quat.identity(),
        mass_weight: Float32 = 1.0,
    ) -> Self:
        var d2r = _PI / Float32(180.0)
        var sw = max(Float32(1.0), min(Float32(175.0), swing_deg)) * d2r
        return Self(
            bone_node=bone_node,
            twist_axis=twist_axis.normalized(),
            swing_x_rad=sw,
            swing_z_rad=sw,
            twist_min_rad=twist_min_deg * d2r,
            twist_max_rad=twist_max_deg * d2r,
            stiffness=max(Float32(0.0), min(Float32(0.95), stiffness)),
            rest_rot=rest_rot.normalized(),
            mass_weight=max(Float32(0.0), mass_weight),
            is_hinge=False,
            hinge_axis=Vec3(1.0, 0.0, 0.0),
            hinge_min_rad=Float32(0.0),
            hinge_max_rad=Float32(2.6),
            hinge_off_axis_rad=Float32(0.0),
            hinge_allow_twist=False,
        )

    @staticmethod
    def make_hinge(
        bone_node: Int,
        hinge_axis: Vec3,
        hinge_min_deg: Float32 = 0.0,
        hinge_max_deg: Float32 = 145.0,
        stiffness: Float32 = 0.1,
        rest_rot: Quat = Quat.identity(),
        mass_weight: Float32 = 1.0,
        off_axis_deg: Float32 = 0.0,
        twist_axis: Vec3 = Vec3(0.0, 0.0, 0.0),
        twist_min_deg: Float32 = 0.0,
        twist_max_deg: Float32 = 0.0,
    ) -> Self:
        var d2r = _PI / Float32(180.0)
        var ax = hinge_axis.normalized()
        var has_custom_t = twist_axis.length_squared() > Float32(1.0e-8)
        var off_rad = max(Float32(0.0), off_axis_deg * d2r)
        var allow_tw = has_custom_t or off_rad > Float32(0.0)
        return Self(
            bone_node=bone_node,
            twist_axis=twist_axis.normalized() if has_custom_t else ax,
            swing_x_rad=Float32(0.02),
            swing_z_rad=Float32(0.02),
            twist_min_rad=(twist_min_deg if allow_tw else hinge_min_deg) * d2r,
            twist_max_rad=(twist_max_deg if allow_tw else hinge_max_deg) * d2r,
            stiffness=max(Float32(0.0), min(Float32(0.95), stiffness)),
            rest_rot=rest_rot.normalized(),
            mass_weight=max(Float32(0.0), mass_weight),
            is_hinge=True,
            hinge_axis=ax,
            hinge_min_rad=hinge_min_deg * d2r,
            hinge_max_rad=hinge_max_deg * d2r,
            hinge_off_axis_rad=off_rad,
            hinge_allow_twist=allow_tw,
        )


def clamp_swing_twist_cone(q_local: Quat, limit: JointConeLimit) -> Quat:
    """Clamps local rotation `q_local` relative to `limit.rest_rot` using exact
    `detmath` hinge projection (with optional `hinge_off_axis_rad` tolerance & bone-axis twist
    when `limit.is_hinge`) or elliptical swing-twist cone decomposition."""
    var rest_n = limit.rest_rot.normalized()
    var rest_inv = rest_n.conjugate()
    var q_rel = (rest_inv * q_local.normalized()).normalized()
    if q_rel.w < Float32(0.0):
        q_rel = Quat(-q_rel.x, -q_rel.y, -q_rel.z, -q_rel.w)

    if limit.is_hinge and not limit.hinge_allow_twist and limit.hinge_off_axis_rad <= Float32(0.0):
        var hax = limit.hinge_axis.normalized()
        var v = Vec3(q_rel.x, q_rel.y, q_rel.z)
        var proj = hax * v.dot(hax)
        var q_h = Quat(proj.x, proj.y, proj.z, q_rel.w)
        var hl2 = q_h.length_squared()
        if hl2 > Float32(1.0e-12):
            var inv_h = Float32(1.0) / _det_sqrt(hl2)
            q_h = Quat(q_h.x * inv_h, q_h.y * inv_h, q_h.z * inv_h, q_h.w * inv_h)
        else:
            q_h = Quat.identity()
        var ang = quat_to_scaled_angle_axis(q_h).dot(hax)
        var h_min = min(limit.hinge_min_rad, limit.hinge_max_rad)
        var h_max = max(limit.hinge_min_rad, limit.hinge_max_rad)
        var ang_c = max(h_min, min(h_max, ang))
        return (rest_n * quat_from_scaled_angle_axis(hax * ang_c)).normalized()

    var axis = limit.twist_axis.normalized()
    var v = Vec3(q_rel.x, q_rel.y, q_rel.z)
    var proj = axis * v.dot(axis)
    var q_twist = Quat(proj.x, proj.y, proj.z, q_rel.w)
    var tw_l2 = q_twist.length_squared()
    if tw_l2 > Float32(1.0e-12):
        var inv_tw = Float32(1.0) / _det_sqrt(tw_l2)
        q_twist = Quat(q_twist.x * inv_tw, q_twist.y * inv_tw, q_twist.z * inv_tw, q_twist.w * inv_tw)
    else:
        q_twist = Quat.identity()

    var q_swing = (q_rel * q_twist.conjugate()).normalized()
    if q_swing.w < Float32(0.0):
        q_swing = Quat(-q_swing.x, -q_swing.y, -q_swing.z, -q_swing.w)

    # Clamp twist angle to [twist_min_rad, twist_max_rad]
    var tw_aa = quat_to_scaled_angle_axis(q_twist)
    var tw_ang = tw_aa.dot(axis)
    var tw_clamped = max(limit.twist_min_rad, min(limit.twist_max_rad, tw_ang))
    var q_tw_c = quat_from_scaled_angle_axis(axis * tw_clamped)

    if limit.is_hinge:
        # Anatomical hinge with in-plane flexion [hinge_min_rad, hinge_max_rad] plus
        # out-of-plane swing tolerance [-hinge_off_axis_rad, +hinge_off_axis_rad].
        var hax = limit.hinge_axis.normalized()
        var dir_v = q_swing.rotate(axis)
        var vp = dir_v - hax * dir_v.dot(hax)
        var ang = Float32(0.0)
        if vp.length() > Float32(1.0e-6):
            ang = det_atan2(axis.cross(vp).dot(hax), axis.dot(vp))
        var off = det_asin(max(Float32(-1.0), min(Float32(1.0), dir_v.dot(hax))))
        var h_min = min(limit.hinge_min_rad, limit.hinge_max_rad)
        var h_max = max(limit.hinge_min_rad, limit.hinge_max_rad)
        var a2 = max(h_min, min(h_max, ang))
        var o2 = max(-limit.hinge_off_axis_rad, min(limit.hinge_off_axis_rad, off))
        var q_sw_c = q_swing
        if abs(a2 - ang) > Float32(1.0e-6) or abs(o2 - off) > Float32(1.0e-6):
            var inplane = quat_from_scaled_angle_axis(hax * a2).rotate(axis)
            var v2 = inplane * det_cos(o2) + hax * det_sin(o2)
            q_sw_c = shortest_arc_quat(axis, v2)
        return (rest_n * (q_sw_c * q_tw_c)).normalized()

    # Clamp swing angle within elliptical cone (swing_x_rad, swing_z_rad)
    var sw_aa = quat_to_scaled_angle_axis(q_swing)
    var sw_mag = sw_aa.length()
    var q_sw_c = q_swing
    if sw_mag > Float32(1.0e-6):
        var ref_u = Vec3(1.0, 0.0, 0.0) if abs(axis.x) < Float32(0.9) else Vec3(0.0, 0.0, 1.0)
        var t1 = axis.cross(ref_u).normalized()
        var t2 = axis.cross(t1).normalized()
        var sx = sw_aa.dot(t1)
        var sz = sw_aa.dot(t2)
        var rx = max(Float32(1.0e-3), limit.swing_x_rad)
        var rz = max(Float32(1.0e-3), limit.swing_z_rad)
        var ell = (sx / rx) * (sx / rx) + (sz / rz) * (sz / rz)
        if ell > Float32(1.0):
            var inv_e = Float32(1.0) / _det_sqrt(ell)
            var clamped_sw = t1 * (sx * inv_e) + t2 * (sz * inv_e)
            q_sw_c = quat_from_scaled_angle_axis(clamped_sw)

    return (rest_n * (q_sw_c * q_tw_c)).normalized()


@always_inline
def _is_strict_hinge(limit: JointConeLimit) -> Bool:
    """Returns True when `limit` is a pure 1-DOF hinge (zero twist and zero off-axis play)."""
    return limit.is_hinge and not limit.hinge_allow_twist and limit.hinge_off_axis_rad <= Float32(0.0)


@always_inline
def _world_hinge_axis(skel: SkeletonInstance, jn: Int, limit: JointConeLimit) -> Vec3:
    """Computes the unit world-space hinge axis for joint `jn` under `limit.rest_rot`."""
    var par = skel.parents[jn]
    var base_w = (
        (skel.global_rotation(par) * limit.rest_rot.normalized()).normalized()
        if par >= 0 and par < skel.node_count
        else limit.rest_rot.normalized()
    )
    return base_w.rotate(limit.hinge_axis).normalized()


def _project_hinge_vec(
    want_dir: Vec3, par_w: Quat, u_local: Vec3, limit: JointConeLimit
) -> Tuple[Vec3, Float32, Quat]:
    """Projects a desired world bone direction `want_dir` strictly onto joint's hinge plane
    orthogonal to world hinge axis `hw = (par_w * rest_rot).rotate(hinge_axis)`, clamping the
    signed in-plane flexion angle to `[hinge_min_rad, hinge_max_rad]` (with optional off-axis
    play `hinge_off_axis_rad`). Returns `(projected_world_dir, clamped_angle_rad, clamped_local_rot)`."""
    var rest_n = limit.rest_rot.normalized()
    var base_w = (par_w * rest_n).normalized()
    var h_loc = limit.hinge_axis.normalized()
    if h_loc.length_squared() < Float32(1.0e-8):
        h_loc = Vec3(1.0, 0.0, 0.0)
    var hw = base_w.rotate(h_loc).normalized()
    var rest_dir = base_w.rotate(u_local).normalized()
    var rest_par = rest_dir.dot(hw)
    var rest_perp = rest_dir - hw * rest_par
    var rest_perp_len = rest_perp.length()
    var h_min = min(limit.hinge_min_rad, limit.hinge_max_rad)
    var h_max = max(limit.hinge_min_rad, limit.hinge_max_rad)
    if rest_perp_len < Float32(1.0e-6):
        var ang0 = max(h_min, min(h_max, Float32(0.0)))
        var q0 = (rest_n * quat_from_scaled_angle_axis(h_loc * ang0)).normalized()
        return (rest_dir, ang0, q0)

    var e0 = rest_perp * (Float32(1.0) / rest_perp_len)
    var e1 = hw.cross(e0).normalized()
    var w_perp = want_dir - hw * want_dir.dot(hw)
    var ang: Float32
    if w_perp.length_squared() > Float32(1.0e-8):
        ang = det_atan2(w_perp.dot(e1), w_perp.dot(e0))
    else:
        ang = max(h_min, min(h_max, Float32(0.0)))

    # Circle-shortest clamp into `[h_min, h_max]` (avoids +-pi wrap-around snapping)
    var ang_c = ang
    if ang < h_min or ang > h_max:
        var d_min = abs(det_atan2(det_sin(ang - h_min), det_cos(ang - h_min)))
        var d_max = abs(det_atan2(det_sin(ang - h_max), det_cos(ang - h_max)))
        ang_c = h_min if d_min <= d_max else h_max

    var inplane_u = e0 * det_cos(ang_c) + e1 * det_sin(ang_c)
    if limit.hinge_off_axis_rad <= Float32(0.0) and not limit.hinge_allow_twist:
        var proj_dir = (inplane_u * rest_perp_len + hw * rest_par).normalized()
        var q_loc = (rest_n * quat_from_scaled_angle_axis(h_loc * ang_c)).normalized()
        return (proj_dir, ang_c, q_loc)

    var off_ang = det_asin(max(Float32(-1.0), min(Float32(1.0), want_dir.dot(hw))))
    var rest_off = det_asin(max(Float32(-1.0), min(Float32(1.0), rest_par)))
    var clamped_off = rest_off + max(-limit.hinge_off_axis_rad, min(limit.hinge_off_axis_rad, off_ang - rest_off))
    var proj_dir = (inplane_u * det_cos(clamped_off) + hw * det_sin(clamped_off)).normalized()
    var q_hinge_w = (quat_from_scaled_angle_axis(hw * ang_c) * base_w).normalized()
    var cur_h_dir = q_hinge_w.rotate(u_local).normalized()
    var dq_off = shortest_arc_quat(cur_h_dir, proj_dir)
    var cand_w = (dq_off * q_hinge_w).normalized()
    var q_loc = clamp_swing_twist_cone((par_w.conjugate() * cand_w).normalized(), limit)
    var actual_dir = (par_w * q_loc).normalized().rotate(u_local).normalized()
    return (actual_dir, ang_c, q_loc)


def _joint_was_clamped_at_bound(q_unclamped: Quat, q_clamped: Quat, limit: JointConeLimit) -> Bool:
    """Returns True when `q_unclamped` hit or sits at an active `JointConeLimit` boundary
    (swing/twist cone or hinge flexion/twist limit), excluding benign off-axis projection
    on a free mid-range hinge."""
    if limit.is_hinge:
        if limit.hinge_max_rad - limit.hinge_min_rad <= Float32(1.0e-5):
            return True
        var rest_inv = limit.rest_rot.normalized().conjugate()
        var q_rel = (rest_inv * q_unclamped.normalized()).normalized()
        if q_rel.w < Float32(0.0):
            q_rel = Quat(-q_rel.x, -q_rel.y, -q_rel.z, -q_rel.w)
        var hax = limit.hinge_axis.normalized()
        if not limit.hinge_allow_twist and limit.hinge_off_axis_rad <= Float32(0.0):
            var v = Vec3(q_rel.x, q_rel.y, q_rel.z)
            var proj = hax * v.dot(hax)
            var q_h = Quat(proj.x, proj.y, proj.z, q_rel.w)
            var hl2 = q_h.length_squared()
            if hl2 > Float32(1.0e-12):
                var inv_h = Float32(1.0) / _det_sqrt(hl2)
                q_h = Quat(q_h.x * inv_h, q_h.y * inv_h, q_h.z * inv_h, q_h.w * inv_h)
            else:
                q_h = Quat.identity()
            var ang = quat_to_scaled_angle_axis(q_h).dot(hax)
            return ang <= limit.hinge_min_rad + Float32(1.0e-4) or ang >= limit.hinge_max_rad - Float32(1.0e-4)
        var axis = limit.twist_axis.normalized()
        var v = Vec3(q_rel.x, q_rel.y, q_rel.z)
        var proj = axis * v.dot(axis)
        var q_twist = Quat(proj.x, proj.y, proj.z, q_rel.w)
        var tw_l2 = q_twist.length_squared()
        if tw_l2 > Float32(1.0e-12):
            var inv_tw = Float32(1.0) / _det_sqrt(tw_l2)
            q_twist = Quat(q_twist.x * inv_tw, q_twist.y * inv_tw, q_twist.z * inv_tw, q_twist.w * inv_tw)
        else:
            q_twist = Quat.identity()
        var q_swing = (q_rel * q_twist.conjugate()).normalized()
        if q_swing.w < Float32(0.0):
            q_swing = Quat(-q_swing.x, -q_swing.y, -q_swing.z, -q_swing.w)
        if limit.twist_max_rad - limit.twist_min_rad > Float32(1.0e-5):
            var tw_ang = quat_to_scaled_angle_axis(q_twist).dot(axis)
            if tw_ang <= limit.twist_min_rad + Float32(1.0e-4) or tw_ang >= limit.twist_max_rad - Float32(1.0e-4):
                return True
        var dir_v = q_swing.rotate(axis)
        var vp = dir_v - hax * dir_v.dot(hax)
        var ang = Float32(0.0)
        if vp.length() > Float32(1.0e-6):
            ang = det_atan2(axis.cross(vp).dot(hax), axis.dot(vp))
        return ang <= limit.hinge_min_rad + Float32(1.0e-4) or ang >= limit.hinge_max_rad - Float32(1.0e-4)

    # Non-hinge elliptical swing-twist cone: check exact swing ellipse & twist bounds directly
    var rest_inv = limit.rest_rot.normalized().conjugate()
    var q_rel = (rest_inv * q_unclamped.normalized()).normalized()
    if q_rel.w < Float32(0.0):
        q_rel = Quat(-q_rel.x, -q_rel.y, -q_rel.z, -q_rel.w)
    var axis = limit.twist_axis.normalized()
    var v = Vec3(q_rel.x, q_rel.y, q_rel.z)
    var proj = axis * v.dot(axis)
    var q_twist = Quat(proj.x, proj.y, proj.z, q_rel.w)
    var tw_l2 = q_twist.length_squared()
    if tw_l2 > Float32(1.0e-12):
        var inv_tw = Float32(1.0) / _det_sqrt(tw_l2)
        q_twist = Quat(q_twist.x * inv_tw, q_twist.y * inv_tw, q_twist.z * inv_tw, q_twist.w * inv_tw)
    else:
        q_twist = Quat.identity()
    var tw_ang = quat_to_scaled_angle_axis(q_twist).dot(axis)
    if tw_ang < limit.twist_min_rad - Float32(1.0e-5) or tw_ang > limit.twist_max_rad + Float32(1.0e-5):
        return True
    var q_swing = (q_rel * q_twist.conjugate()).normalized()
    if q_swing.w < Float32(0.0):
        q_swing = Quat(-q_swing.x, -q_swing.y, -q_swing.z, -q_swing.w)
    var sw_aa = quat_to_scaled_angle_axis(q_swing)
    if sw_aa.length() > Float32(1.0e-6):
        var ref_u = Vec3(1.0, 0.0, 0.0) if abs(axis.x) < Float32(0.9) else Vec3(0.0, 0.0, 1.0)
        var t1 = axis.cross(ref_u).normalized()
        var t2 = axis.cross(t1).normalized()
        var sx = sw_aa.dot(t1)
        var sz = sw_aa.dot(t2)
        var rx = max(Float32(1.0e-3), limit.swing_x_rad)
        var rz = max(Float32(1.0e-3), limit.swing_z_rad)
        var ell = (sx / rx) * (sx / rx) + (sz / rz) * (sz / rz)
        if ell > Float32(1.0 - 1.0e-4):
            return True
    var qn = q_unclamped.normalized()
    var qc = q_clamped.normalized()
    var sgn = Float32(-1.0) if qn.dot(qc) < Float32(0.0) else Float32(1.0)
    var dx = qc.x - sgn * qn.x
    var dy = qc.y - sgn * qn.y
    var dz = qc.z - sgn * qn.z
    var dw = qc.w - sgn * qn.w
    return (dx * dx + dy * dy + dz * dz + dw * dw) > Float32(1.0e-10)


struct IkEffectorTarget(Copyable, Movable):
    """6-DOF (position + orientation) + look-at + pole-vector + priority tier + optional named-chain effector task for `FullBodyIkSolver`."""
    var bone_node: Int
    var chain_root_node: Int   # -1: climb all the way to pelvis/root
    var target_pos: Vec3
    var pos_weight: Float32
    var target_rot: Quat
    var rot_weight: Float32
    var look_axis_local: Vec3
    var look_target: Vec3
    var look_weight: Float32
    var is_foot: Bool          # grounded foot anchor (informs CoM & pelvis support)
    var has_pole: Bool
    var pole_pos: Vec3
    var pole_weight: Float32
    var priority: Int          # 0 = highest priority tier; higher numbers solved in null-space of lower numbers
    var chain_name: String     # non-empty: dispatch directly through `FullBodyIkSolver.solve_chain(...)`

    def __init__(
        out self,
        bone_node: Int = -1,
        chain_root_node: Int = -1,
        target_pos: Vec3 = Vec3(),
        pos_weight: Float32 = Float32(1.0),
        target_rot: Quat = Quat.identity(),
        rot_weight: Float32 = Float32(0.0),
        look_axis_local: Vec3 = Vec3(0.0, 0.0, 1.0),
        look_target: Vec3 = Vec3(),
        look_weight: Float32 = Float32(0.0),
        is_foot: Bool = False,
        has_pole: Bool = False,
        pole_pos: Vec3 = Vec3(),
        pole_weight: Float32 = Float32(0.0),
        priority: Int = 0,
        chain_name: String = "",
    ):
        self.bone_node = bone_node
        self.chain_root_node = chain_root_node
        self.target_pos = target_pos
        self.pos_weight = pos_weight
        self.target_rot = target_rot
        self.rot_weight = rot_weight
        self.look_axis_local = look_axis_local
        self.look_target = look_target
        self.look_weight = look_weight
        self.is_foot = is_foot
        self.has_pole = has_pole
        self.pole_pos = pole_pos
        self.pole_weight = pole_weight
        self.priority = priority
        self.chain_name = chain_name

    def __init__(out self, *, copy: Self):
        self.bone_node = copy.bone_node
        self.chain_root_node = copy.chain_root_node
        self.target_pos = copy.target_pos
        self.pos_weight = copy.pos_weight
        self.target_rot = copy.target_rot
        self.rot_weight = copy.rot_weight
        self.look_axis_local = copy.look_axis_local
        self.look_target = copy.look_target
        self.look_weight = copy.look_weight
        self.is_foot = copy.is_foot
        self.has_pole = copy.has_pole
        self.pole_pos = copy.pole_pos
        self.pole_weight = copy.pole_weight
        self.priority = copy.priority
        self.chain_name = copy.chain_name

    @staticmethod
    def position_rot(
        bone_node: Int,
        target_pos: Vec3,
        target_rot: Quat = Quat.identity(),
        pos_weight: Float32 = 1.0,
        rot_weight: Float32 = 0.0,
        chain_root_node: Int = -1,
        is_foot: Bool = False,
        has_pole: Bool = False,
        pole_pos: Vec3 = Vec3(),
        pole_weight: Float32 = 0.35,
        priority: Int = 0,
        chain_name: String = "",
    ) -> Self:
        return Self(
            bone_node=bone_node,
            chain_root_node=chain_root_node,
            target_pos=target_pos,
            pos_weight=pos_weight,
            target_rot=target_rot.normalized(),
            rot_weight=rot_weight,
            look_axis_local=Vec3(0.0, 0.0, 1.0),
            look_target=Vec3(),
            look_weight=Float32(0.0),
            is_foot=is_foot,
            has_pole=has_pole,
            pole_pos=pole_pos,
            pole_weight=pole_weight,
            priority=priority,
            chain_name=chain_name,
        )

    @staticmethod
    def look_at(
        bone_node: Int,
        look_target: Vec3,
        look_axis_local: Vec3 = Vec3(0.0, 0.0, 1.0),
        look_weight: Float32 = 0.75,
        chain_root_node: Int = -1,
        priority: Int = 0,
        chain_name: String = "",
    ) -> Self:
        return Self(
            bone_node=bone_node,
            chain_root_node=chain_root_node,
            target_pos=Vec3(),
            pos_weight=Float32(0.0),
            target_rot=Quat.identity(),
            rot_weight=Float32(0.0),
            look_axis_local=look_axis_local.normalized(),
            look_target=look_target,
            look_weight=look_weight,
            is_foot=False,
            has_pole=False,
            pole_pos=Vec3(),
            pole_weight=Float32(0.0),
            priority=priority,
            chain_name=chain_name,
        )

    @staticmethod
    def for_chain(
        chain_name: String,
        target_pos: Vec3,
        pos_weight: Float32 = 1.0,
        priority: Int = 0,
    ) -> Self:
        """Creates an effector that dispatches directly through a named `FullBodyIkChain`."""
        return Self(
            bone_node=-1,
            chain_root_node=-1,
            target_pos=target_pos,
            pos_weight=pos_weight,
            priority=priority,
            chain_name=chain_name,
        )


def _solve_spd_nxn(
    a: List[Float32],
    b: List[Float32],
    m: Int,
    mut l: List[Float32],
    mut z: List[Float32],
    mut x: List[Float32],
):
    """Zero-allocation Cholesky solver for coupled `m x m` SPD DLS normal equations `A x = b`."""
    if m <= 0:
        return
    if len(l) < m * m:
        l.resize(m * m, Float32(0.0))
    if len(z) < m:
        z.resize(m, Float32(0.0))
    if len(x) < m:
        x.resize(m, Float32(0.0))
    for i in range(m):
        var row_i = i * m
        for j in range(i + 1):
            var row_j = j * m
            var s = a[row_i + j]
            for k in range(j):
                s -= l[row_i + k] * l[row_j + k]
            if i == j:
                l[row_i + j] = _det_sqrt(max(Float32(1.0e-10), s))
            else:
                l[row_i + j] = s / max(Float32(1.0e-7), l[row_j + j])
    for i in range(m):
        var row_i = i * m
        var s = b[i]
        for k in range(i):
            s -= l[row_i + k] * z[k]
        z[i] = s / max(Float32(1.0e-7), l[row_i + i])
    var ii = m - 1
    while ii >= 0:
        var s = z[ii]
        for k in range(ii + 1, m):
            s -= l[k * m + ii] * x[k]
        x[ii] = s / max(Float32(1.0e-7), l[ii * m + ii])
        ii -= 1


@fieldwise_init
struct FullBodyIkResult(Copyable, ImplicitlyCopyable, Movable):
    var converged: Bool
    var iterations: Int
    var max_pos_err_m: Float32
    var max_rot_err_rad: Float32
    var com_pos: Vec3
    var pelvis_delta: Vec3


struct FullBodyIkChain(Copyable, Movable):
    """Registered IK chain on `FullBodyIkSolver` populated from `.flrig` v2 `FrigIkChainDef`
    (`FRIG_IK_TWO_BONE=0`, `FRIG_IK_FABRIK=1`, `FRIG_IK_SDLS=2`, `FRIG_IK_FULL_BODY=3`)
    with explicit semantic role (`AUTO=0`, `LEG=1`, `ARM=2`, `SPINE=3`, `TAIL=4`)."""
    var name: String
    var root_node: Int
    var mid_node: Int
    var end_node: Int
    var pole_local: Vec3
    var chain_kind: Int
    var role: Int

    def __init__(
        out self,
        name: String = "",
        root_node: Int = -1,
        mid_node: Int = -1,
        end_node: Int = -1,
        pole_local: Vec3 = Vec3(0.0, 0.0, 1.0),
        chain_kind: Int = 3,
        role: Int = 0,
    ):
        self.name = name
        self.root_node = root_node
        self.mid_node = mid_node
        self.end_node = end_node
        self.pole_local = pole_local
        self.chain_kind = chain_kind
        self.role = role

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.root_node = copy.root_node
        self.mid_node = copy.mid_node
        self.end_node = copy.end_node
        self.pole_local = copy.pole_local
        self.chain_kind = copy.chain_kind
        self.role = copy.role


struct FullBodyIkSolver(Copyable, Movable):
    """Zero-allocation `flint.core.detmath`-pure Full-Body Branched-Tree 6-DOF IK Solver
    operating directly on `SkeletonInstance`:
    - Simultaneous 6-DOF hand/foot/look effectors across branched chains.
    - True 1-DOF hinge-axis projected Jacobian columns for strict `is_hinge=True` joints.
    - Pelvis / spine / clavicle Center-of-Mass coupling.
    - Per-bone stiffness weights and exact swing-twist joint cone clamping.
    - Registered `.flrig` v2 IK chains (`FRIG_IK_FABRIK`, `FRIG_IK_SDLS`, `FRIG_IK_FULL_BODY`,
      and non-leg 2-bone arm/spine/tail chains).
    - Pre-allocated scratch buffers so `solve()` performs zero heap allocations per iteration."""
    var pelvis_node: Int
    var com_target: Vec3
    var com_weight: Float32
    var pelvis_pull_gain: Float32
    var max_pelvis_shift_m: Float32
    var damping: Float32
    var max_step_rad: Float32
    var joint_limits: List[JointConeLimit]
    var chains: List[FullBodyIkChain]
    var node_to_limit: List[Int]
    var bone_stiffness: List[Float32]
    var bone_mass: List[Float32]
    # Pre-allocated scratch buffers (zero heap allocations inside `solve()`)
    var _scratch_rot_acc: List[Vec3]
    var _scratch_rot_w: List[Float32]
    var _scratch_ancestors: List[Int]
    var _scratch_tiers: List[Int]       # reusable sorted unique priority tiers
    var _scratch_saved_r: List[Quat]    # reusable pose rotation snapshot for weighted blending
    var _scratch_saved_t: List[Vec3]    # reusable pose translation snapshot for weighted blending
    # Coupled active-tier Jacobian & chain-level `I - J^+ J` null-space scratch workspace
    var _ns_active_joints: List[Int]
    var _ns_node_to_col: List[Int]
    var _ns_in_tier: List[Bool]
    var _ns_dof_comp: List[Float32]
    var _ns_j_tier: List[Float32]
    var _ns_j_eff: List[Float32]
    var _ns_rhs: List[Float32]
    var _ns_gram: List[Float32]
    var _ns_chol: List[Float32]
    var _ns_z: List[Float32]
    var _ns_y: List[Float32]
    var _ns_dq: List[Float32]
    var _ns_basis_rows: List[Float32]
    var _ns_basis_count: Int
    # Pre-allocated reusable chain-solve / FABRIK scratch workspace (zero per-solve heap allocations)
    var _chain_rev_nodes: List[Int]
    var _chain_nodes: List[Int]
    var _chain_pts: List[Vec3]
    var _chain_rest_pts: List[Vec3]
    var _chain_cone_limits: List[Float32]
    var _chain_out_rots: List[Quat]
    var _chain_len_scratch: List[Float32]
    var _chain_u_local: List[Vec3]
    var _chain_world_rots: List[Quat]
    var _chain_local_rots: List[Quat]
    var _chain_single_eff: List[IkEffectorTarget]
    var _prepared_nodes: Int

    def __init__(out self, pelvis_node: Int = 0):
        self.pelvis_node = pelvis_node
        self.com_target = Vec3()
        self.com_weight = Float32(0.0)
        self.pelvis_pull_gain = Float32(0.25)
        self.max_pelvis_shift_m = Float32(0.35)
        self.damping = Float32(0.18)
        self.max_step_rad = Float32(0.30)
        self.joint_limits = List[JointConeLimit]()
        self.chains = List[FullBodyIkChain]()
        self.node_to_limit = List[Int]()
        self.bone_stiffness = List[Float32]()
        self.bone_mass = List[Float32]()
        self._scratch_rot_acc = List[Vec3]()
        self._scratch_rot_w = List[Float32]()
        self._scratch_ancestors = List[Int]()
        self._scratch_tiers = List[Int]()
        self._scratch_saved_r = List[Quat]()
        self._scratch_saved_t = List[Vec3]()
        self._ns_active_joints = List[Int]()
        self._ns_node_to_col = List[Int]()
        self._ns_in_tier = List[Bool]()
        self._ns_dof_comp = List[Float32]()
        self._ns_j_tier = List[Float32]()
        self._ns_j_eff = List[Float32]()
        self._ns_rhs = List[Float32]()
        self._ns_gram = List[Float32]()
        self._ns_chol = List[Float32]()
        self._ns_z = List[Float32]()
        self._ns_y = List[Float32]()
        self._ns_dq = List[Float32]()
        self._ns_basis_rows = List[Float32]()
        self._ns_basis_count = 0
        self._chain_rev_nodes = List[Int]()
        self._chain_nodes = List[Int]()
        self._chain_pts = List[Vec3]()
        self._chain_rest_pts = List[Vec3]()
        self._chain_cone_limits = List[Float32]()
        self._chain_out_rots = List[Quat]()
        self._chain_len_scratch = List[Float32]()
        self._chain_u_local = List[Vec3]()
        self._chain_world_rots = List[Quat]()
        self._chain_local_rots = List[Quat]()
        self._chain_single_eff = List[IkEffectorTarget]()
        self._prepared_nodes = 0

    def prepare(mut self, node_count: Int):
        """Pre-allocates all per-node scratch buffers so `solve()` and `solve_chain()` run zero-allocation."""
        if self._prepared_nodes == node_count and len(self._scratch_rot_acc) == node_count:
            return
        self._prepared_nodes = node_count
        self.node_to_limit = List[Int](length=node_count, fill=-1)
        self.bone_stiffness = List[Float32](length=node_count, fill=Float32(0.10))
        self.bone_mass = List[Float32](length=node_count, fill=Float32(1.0))
        self._scratch_rot_acc = List[Vec3](length=node_count, fill=Vec3())
        self._scratch_rot_w = List[Float32](length=node_count, fill=Float32(0.0))
        self._scratch_ancestors = List[Int](length=max(32, node_count), fill=-1)
        self._scratch_tiers = List[Int](capacity=16)
        self._scratch_saved_r = List[Quat](length=node_count, fill=Quat.identity())
        self._scratch_saved_t = List[Vec3](length=node_count, fill=Vec3())
        self._ns_active_joints = List[Int](capacity=max(32, node_count))
        self._ns_node_to_col = List[Int](length=node_count, fill=-1)
        self._ns_in_tier = List[Bool](length=max(32, node_count), fill=False)
        var max_d = max(48, node_count * 3)
        self._ns_dof_comp = List[Float32](length=max_d, fill=Float32(1.0))
        self._ns_dq = List[Float32](length=max_d, fill=Float32(0.0))
        self._ns_j_tier = List[Float32](capacity=24 * max_d)
        self._ns_j_eff = List[Float32](capacity=24 * max_d)
        self._ns_rhs = List[Float32](capacity=64)
        self._ns_gram = List[Float32](capacity=64 * 64)
        self._ns_chol = List[Float32](capacity=64 * 64)
        self._ns_z = List[Float32](capacity=64)
        self._ns_y = List[Float32](capacity=64)
        self._ns_basis_rows = List[Float32](capacity=24 * max_d)
        self._ns_basis_count = 0
        var chain_cap = max(16, node_count)
        self._chain_rev_nodes = List[Int](capacity=chain_cap)
        self._chain_nodes = List[Int](capacity=chain_cap)
        self._chain_pts = List[Vec3](capacity=chain_cap)
        self._chain_rest_pts = List[Vec3](capacity=chain_cap)
        self._chain_cone_limits = List[Float32](capacity=chain_cap)
        self._chain_out_rots = List[Quat](capacity=chain_cap)
        self._chain_len_scratch = List[Float32](capacity=chain_cap)
        self._chain_u_local = List[Vec3](capacity=chain_cap)
        self._chain_world_rots = List[Quat](capacity=chain_cap)
        self._chain_local_rots = List[Quat](capacity=chain_cap)
        self._chain_single_eff = List[IkEffectorTarget](capacity=1)
        self._chain_single_eff.append(IkEffectorTarget())
        for i in range(len(self.joint_limits)):
            var bn = self.joint_limits[i].bone_node
            if bn >= 0 and bn < node_count:
                self.node_to_limit[bn] = i
                self.bone_stiffness[bn] = self.joint_limits[i].stiffness
                self.bone_mass[bn] = self.joint_limits[i].mass_weight

    @staticmethod
    def _project_chain_nullspace(
        basis_rows: List[Float32],
        rank: Int,
        mut vec: List[Float32],
        offset: Int,
        d_dim: Int,
    ):
        """Projects `vec[offset .. offset + d_dim)` orthogonally onto `P = I - V_ns^T V_ns`
        (`I - J_high^+ J_high` across the full coupled active-joint DOF space `R^D`)."""
        for k in range(rank):
            var b_off = k * d_dim
            var dot = Float32(0.0)
            for d in range(d_dim):
                dot += basis_rows[b_off + d] * vec[offset + d]
            if abs(dot) > Float32(1.0e-12):
                for d in range(d_dim):
                    vec[offset + d] -= dot * basis_rows[b_off + d]

    @staticmethod
    def _append_chain_nullspace_row(
        mut basis_rows: List[Float32],
        mut rank: Int,
        j_buf: List[Float32],
        row_off: Int,
        d_dim: Int,
    ):
        """Modified Gram-Schmidt inserts a Jacobian row into the chain-level constrained basis `V_ns`."""
        if rank >= d_dim:
            return
        var dst_off = rank * d_dim
        if len(basis_rows) < (rank + 1) * d_dim:
            basis_rows.resize((rank + 1) * d_dim, Float32(0.0))
        for d in range(d_dim):
            basis_rows[dst_off + d] = j_buf[row_off + d]
        # Two-pass modified Gram-Schmidt for numerical orthogonality
        for _ in range(2):
            for k in range(rank):
                var b_off = k * d_dim
                var dot = Float32(0.0)
                for d in range(d_dim):
                    dot += basis_rows[b_off + d] * basis_rows[dst_off + d]
                if abs(dot) > Float32(1.0e-12):
                    for d in range(d_dim):
                        basis_rows[dst_off + d] -= dot * basis_rows[b_off + d]
        var n2 = Float32(0.0)
        for d in range(d_dim):
            var v = basis_rows[dst_off + d]
            n2 += v * v
        if n2 > Float32(1.0e-8):
            var inv_n = Float32(1.0) / _det_sqrt(n2)
            for d in range(d_dim):
                basis_rows[dst_off + d] *= inv_n
            rank += 1

    @staticmethod
    def _mask_and_reorthonormalize_basis(
        mut basis_rows: List[Float32],
        mut rank: Int,
        dof_comp: List[Float32],
        d_dim: Int,
    ):
        """Masks columns with zero compliance (clamped joints) out of existing `V_ns` rows
        and re-orthonormalizes in-place so `P_tilde = I - V_ns^T V_ns` stays W-consistent
        across 3+ priority tiers when a mid-tier clamps a joint."""
        var out_rank = 0
        for r in range(rank):
            var src_off = r * d_dim
            var dst_off = out_rank * d_dim
            for d in range(d_dim):
                basis_rows[dst_off + d] = basis_rows[src_off + d] if dof_comp[d] > Float32(0.0) else Float32(0.0)
            for _ in range(2):
                for k in range(out_rank):
                    var b_off = k * d_dim
                    var dot = Float32(0.0)
                    for d in range(d_dim):
                        dot += basis_rows[b_off + d] * basis_rows[dst_off + d]
                    if abs(dot) > Float32(1.0e-12):
                        for d in range(d_dim):
                            basis_rows[dst_off + d] -= dot * basis_rows[b_off + d]
            var n2 = Float32(0.0)
            for d in range(d_dim):
                var v = basis_rows[dst_off + d]
                n2 += v * v
            if n2 > Float32(1.0e-8):
                var inv_n = Float32(1.0) / _det_sqrt(n2)
                for d in range(d_dim):
                    basis_rows[dst_off + d] *= inv_n
                out_rank += 1
        rank = out_rank

    def add_joint_limit(mut self, limit: JointConeLimit):
        var idx = len(self.joint_limits)
        self.joint_limits.append(limit)
        if limit.bone_node >= 0 and limit.bone_node < len(self.node_to_limit):
            self.node_to_limit[limit.bone_node] = idx
            self.bone_stiffness[limit.bone_node] = limit.stiffness
            self.bone_mass[limit.bone_node] = limit.mass_weight

    def add_chain(mut self, chain: FullBodyIkChain):
        """Registers a `.flrig` v2 IK chain (deduplicated by root/end/kind)."""
        for i in range(len(self.chains)):
            ref ex = self.chains[i]
            if (
                ex.root_node == chain.root_node
                and ex.end_node == chain.end_node
                and ex.chain_kind == chain.chain_kind
            ):
                self.chains[i] = chain.copy()
                return
        self.chains.append(chain.copy())

    def find_chain(self, name: String) -> Int:
        for i in range(len(self.chains)):
            if self.chains[i].name == name:
                return i
        return -1

    def find_chain_for_effector(self, eff: IkEffectorTarget) -> Int:
        """Resolves a registered chain index for `eff`:
        1. Explicit `eff.chain_name` match when non-empty.
        2. Dedicated non-full-body chain (`TWO_BONE`/`FABRIK`/`SDLS`) matching `(root_node, end_node)`
           when `eff` specifies a position-only sub-chain (`chain_root_node >= 0`)."""
        if eff.chain_name.byte_length() > 0:
            return self.find_chain(eff.chain_name)
        if eff.chain_root_node >= 0 and eff.rot_weight <= Float32(0.0) and eff.look_weight <= Float32(0.0):
            for i in range(len(self.chains)):
                ref ch = self.chains[i]
                if (
                    ch.chain_kind != 3
                    and ch.end_node == eff.bone_node
                    and ch.root_node == eff.chain_root_node
                ):
                    return i
        return -1

    def solve_chain(
        mut self,
        mut skel: SkeletonInstance,
        model: NativeModel,
        chain_idx: Int,
        target_pos: Vec3,
        max_iters: Int = 20,
        tol: Float32 = 1e-3,
    ) -> FullBodyIkResult:
        """Zero-allocation solver for a registered `FullBodyIkChain` on `skel`, dispatching:
        - `FRIG_IK_TWO_BONE` (0): analytic 2-bone pole IK (`solve_two_bone_pole`) + cone/hinge clamping.
        - `FRIG_IK_FABRIK` (1): `flint.core.ik.fabrik_constrained` using preallocated solver scratch
          with proper asymmetric hinge range `hinge_max_rad - hinge_min_rad` & `[hinge_min_rad, hinge_max_rad]` clamping.
        - `FRIG_IK_SDLS` (2) / `FRIG_IK_FULL_BODY` (3): coupled damped Jacobian IK via preallocated scratch."""
        if chain_idx < 0 or chain_idx >= len(self.chains):
            return FullBodyIkResult(False, 0, Float32(0.0), Float32(0.0), Vec3(), Vec3())
        skel.ensure_topology(model)
        var n = skel.node_count
        if n == 0:
            return FullBodyIkResult(False, 0, Float32(0.0), Float32(0.0), Vec3(), Vec3())
        self.prepare(n)
        skel.update_matrices(model)
        # Copy scalar chain metadata without allocating `String` name
        var ch_root = self.chains[chain_idx].root_node
        var ch_mid = self.chains[chain_idx].mid_node
        var ch_end = self.chains[chain_idx].end_node
        var ch_pole = self.chains[chain_idx].pole_local
        var ch_kind = self.chains[chain_idx].chain_kind
        var ch_role = self.chains[chain_idx].role
        if ch_end < 0 or ch_end >= n:
            return FullBodyIkResult(False, 0, Float32(0.0), Float32(0.0), Vec3(), Vec3())

        if (
            ch_kind == 0  # FRIG_IK_TWO_BONE / analytic 2-bone
            and ch_root >= 0
            and ch_root < n
            and ch_mid >= 0
            and ch_mid < n
            and ch_root != ch_mid
            and ch_mid != ch_end
            and skel.parents[ch_end] == ch_mid
            and skel.parents[ch_mid] == ch_root
        ):
            var p_root = skel.global_position(ch_root)
            var p_mid = skel.global_position(ch_mid)
            var p_end = skel.global_position(ch_end)
            var gr_root = skel.global_rotation(ch_root)
            var gr_mid = skel.global_rotation(ch_mid)
            var pole_w = p_mid + Vec3(0.0, 0.0, 1.0)
            if ch_pole.length_squared() > Float32(1.0e-6):
                var par_r = skel.parents[ch_root]
                var ref_q = skel.global_rotation(par_r) if (par_r >= 0 and par_r < n) else Quat.identity()
                pole_w = p_root + ref_q.rotate(ch_pole).normalized()
            var dq = solve_two_bone_pole(p_root, p_mid, p_end, target_pos, pole_w, gr_root, gr_mid)
            var new_r_root = (skel.pose.r[ch_root] * dq[0]).normalized()
            var new_r_mid = (skel.pose.r[ch_mid] * dq[1]).normalized()
            var lim_r = self.node_to_limit[ch_root]
            if lim_r >= 0 and lim_r < len(self.joint_limits):
                new_r_root = clamp_swing_twist_cone(new_r_root, self.joint_limits[lim_r])
            var lim_m = self.node_to_limit[ch_mid]
            if lim_m >= 0 and lim_m < len(self.joint_limits):
                new_r_mid = clamp_swing_twist_cone(new_r_mid, self.joint_limits[lim_m])
            skel.pose.r[ch_root] = new_r_root
            skel.pose.r[ch_mid] = new_r_mid
            skel.update_matrices(model)
            var end_err_2b = (target_pos - skel.global_position(ch_end)).length()
            return FullBodyIkResult(
                converged=end_err_2b <= tol * Float32(5.0),
                iterations=1,
                max_pos_err_m=end_err_2b,
                max_rot_err_rad=Float32(0.0),
                com_pos=self.compute_com(skel),
                pelvis_delta=Vec3(),
            )

        if ch_kind == 1:  # FRIG_IK_FABRIK (zero-alloc via preallocated `_chain_*` scratch)
            self._chain_rev_nodes.clear()
            var cur = ch_end
            var iteration_guard = 0
            while cur >= 0 and cur < n and iteration_guard < n:
                self._chain_rev_nodes.append(cur)
                if cur == ch_root:
                    break
                cur = skel.parents[cur]
                iteration_guard += 1
            var k = len(self._chain_rev_nodes)
            if k < 2:
                return FullBodyIkResult(False, 0, (target_pos - skel.global_position(ch_end)).length(), Float32(0.0), self.compute_com(skel), Vec3())
            self._chain_nodes.clear()
            self._chain_pts.clear()
            self._chain_rest_pts.clear()
            self._chain_out_rots.clear()
            for i in range(k):
                var nid = self._chain_rev_nodes[k - 1 - i]
                var gp = skel.global_position(nid)
                self._chain_nodes.append(nid)
                self._chain_pts.append(gp)
                self._chain_rest_pts.append(gp)
                self._chain_out_rots.append(Quat.identity())
            var segs = k - 1
            self._chain_cone_limits.clear()
            self._chain_len_scratch.clear()
            self._chain_u_local.clear()
            self._chain_world_rots.clear()
            self._chain_local_rots.clear()

            var has_any_hinge = False
            var total_len = Float32(0.0)
            for i in range(segs):
                var jn = self._chain_nodes[i]
                var gr = skel.global_rotation(jn).normalized()
                var seg_v = self._chain_pts[i + 1] - self._chain_pts[i]
                var seg_l = max(Float32(1.0e-5), seg_v.length())
                total_len += seg_l
                var u_loc = gr.conjugate().rotate(seg_v * (Float32(1.0) / seg_l)).normalized()
                self._chain_len_scratch.append(seg_l)
                self._chain_u_local.append(u_loc)
                self._chain_world_rots.append(gr)
                self._chain_local_rots.append(skel.pose.r[jn].normalized())

                var cone_val = _PI
                var lim_idx = self.node_to_limit[jn]
                if lim_idx >= 0 and lim_idx < len(self.joint_limits):
                    ref lim = self.joint_limits[lim_idx]
                    if lim.is_hinge:
                        has_any_hinge = True
                        var h_min = min(lim.hinge_min_rad, lim.hinge_max_rad)
                        var h_max = max(lim.hinge_min_rad, lim.hinge_max_rad)
                        var h_range = max(Float32(0.0), h_max - h_min)
                        var h_reach = max(h_range, max(abs(h_min), abs(h_max))) + lim.hinge_off_axis_rad
                        cone_val = min(_PI, h_reach) if h_range <= Float32(1.0e-4) else max(Float32(0.05), min(_PI, h_reach))
                    elif i > 0:
                        cone_val = max(Float32(0.05), min(_PI, max(lim.swing_x_rad, lim.swing_z_rad)))
                self._chain_cone_limits.append(cone_val)

            var iters_cap = max(1, max_iters)
            var iters_used = iters_cap

            if has_any_hinge:
                # Planar hinge-enforced FABRIK: projects onto every hinge plane & clamps
                # `[hinge_min_rad, hinge_max_rad]` on BOTH backward AND forward passes across ALL iterations.
                var root_pos = self._chain_pts[0]
                var root_par = skel.parents[ch_root]
                var root_par_rot = (
                    skel.global_rotation(root_par).normalized()
                    if (root_par >= 0 and root_par < n)
                    else Quat.identity()
                )

                # Break exact collinear singularity (straight chain with closer target) strictly in-plane
                var t_vec = target_pos - root_pos
                var t_dist = t_vec.length()
                if segs >= 2 and t_dist < total_len - tol:
                    var is_collinear = True
                    var base_d = (self._chain_pts[1] - root_pos).normalized()
                    for i in range(1, segs):
                        var sd = (self._chain_pts[i + 1] - self._chain_pts[i]).normalized()
                        if base_d.cross(sd).length_squared() > Float32(1.0e-4):
                            is_collinear = False
                            break
                    if is_collinear and (t_dist <= Float32(1.0e-4) or base_d.cross(t_vec * (Float32(1.0) / t_dist)).length_squared() <= Float32(1.0e-4)):
                        for i in range(1, segs):
                            var lim_idx = self.node_to_limit[self._chain_nodes[i]]
                            if lim_idx >= 0 and lim_idx < len(self.joint_limits) and self.joint_limits[lim_idx].is_hinge:
                                ref lim = self.joint_limits[lim_idx]
                                var h_min = min(lim.hinge_min_rad, lim.hinge_max_rad)
                                var h_max = max(lim.hinge_min_rad, lim.hinge_max_rad)
                                var mid_a = (h_min + h_max) * Float32(0.5)
                                if abs(mid_a) < Float32(1.0e-3):
                                    mid_a = max(h_min, min(h_max, Float32(0.08)))
                                var nudge_a = max(h_min, min(h_max, mid_a if abs(mid_a) <= Float32(0.15) else (Float32(0.15) if mid_a > Float32(0.0) else Float32(-0.15))))
                                var h_loc = lim.hinge_axis.normalized()
                                if h_loc.length_squared() < Float32(1.0e-8):
                                    h_loc = Vec3(1.0, 0.0, 0.0)
                                var q_loc = (lim.rest_rot.normalized() * quat_from_scaled_angle_axis(h_loc * nudge_a)).normalized()
                                self._chain_local_rots[i] = q_loc
                                for fj in range(i, segs):
                                    var pw = root_par_rot if fj == 0 else self._chain_world_rots[fj - 1]
                                    self._chain_world_rots[fj] = (pw * self._chain_local_rots[fj]).normalized()
                                    self._chain_pts[fj + 1] = self._chain_pts[fj] + self._chain_world_rots[fj].rotate(self._chain_u_local[fj]).normalized() * self._chain_len_scratch[fj]
                                break

                iters_used = 0
                for it in range(iters_cap):
                    iters_used = it + 1

                    # 1. Backward reaching pass (end-effector -> root) with per-hinge planar projection & clamping
                    self._chain_pts[k - 1] = target_pos
                    var bi = segs - 1
                    while bi >= 0:
                        var cur_seg = self._chain_pts[bi + 1] - self._chain_pts[bi]
                        var cur_l = cur_seg.length()
                        var cand_fwd = (
                            cur_seg * (Float32(1.0) / cur_l)
                            if cur_l > Float32(1.0e-6)
                            else self._chain_world_rots[bi].rotate(self._chain_u_local[bi]).normalized()
                        )
                        var lim_idx = self.node_to_limit[self._chain_nodes[bi]]
                        if lim_idx >= 0 and lim_idx < len(self.joint_limits) and self.joint_limits[lim_idx].is_hinge:
                            var par_w = root_par_rot if bi == 0 else self._chain_world_rots[bi - 1]
                            var proj = _project_hinge_vec(cand_fwd, par_w, self._chain_u_local[bi], self.joint_limits[lim_idx])
                            cand_fwd = proj[0]
                        self._chain_pts[bi] = self._chain_pts[bi + 1] - cand_fwd * self._chain_len_scratch[bi]
                        bi -= 1

                    # 2. Forward reaching pass (root -> end-effector) with exact planar hinge projection & joint clamping
                    self._chain_pts[0] = root_pos
                    for fi in range(segs):
                        var par_w = root_par_rot if fi == 0 else self._chain_world_rots[fi - 1]
                        var cur_w = self._chain_world_rots[fi]
                        var cur_dir = cur_w.rotate(self._chain_u_local[fi]).normalized()
                        var seg_want = self._chain_pts[fi + 1] - self._chain_pts[fi]
                        var want_l = seg_want.length()
                        var want_dir = (
                            seg_want * (Float32(1.0) / want_l)
                            if want_l > Float32(1.0e-6)
                            else cur_dir
                        )
                        var lim_idx = self.node_to_limit[self._chain_nodes[fi]]
                        var new_local: Quat
                        var new_w: Quat
                        if lim_idx >= 0 and lim_idx < len(self.joint_limits) and self.joint_limits[lim_idx].is_hinge:
                            var proj = _project_hinge_vec(want_dir, par_w, self._chain_u_local[fi], self.joint_limits[lim_idx])
                            new_local = proj[2]
                            new_w = (par_w * new_local).normalized()
                        else:
                            var dq_w = shortest_arc_quat(cur_dir, want_dir)
                            new_w = (dq_w * cur_w).normalized()
                            new_local = (par_w.conjugate() * new_w).normalized()
                            if lim_idx >= 0 and lim_idx < len(self.joint_limits):
                                new_local = clamp_swing_twist_cone(new_local, self.joint_limits[lim_idx])
                                new_w = (par_w * new_local).normalized()
                        self._chain_local_rots[fi] = new_local
                        self._chain_world_rots[fi] = new_w
                        var actual_dir = new_w.rotate(self._chain_u_local[fi]).normalized()
                        self._chain_pts[fi + 1] = self._chain_pts[fi] + actual_dir * self._chain_len_scratch[fi]

                    if (self._chain_pts[k - 1] - target_pos).length() <= tol:
                        break

                for i in range(segs):
                    skel.pose.r[self._chain_nodes[i]] = self._chain_local_rots[i]
                skel.update_matrices(model)
            else:
                _ = fabrik_constrained(
                    self._chain_pts,
                    self._chain_rest_pts,
                    target_pos,
                    self._chain_cone_limits,
                    self._chain_out_rots,
                    self._chain_len_scratch,
                    iterations=iters_cap,
                    tolerance=tol,
                )
                # Reconstruct minimal-twist local rotations along the solved chain with swing-twist clamping.
                for i in range(segs):
                    var jn = self._chain_nodes[i]
                    var child = self._chain_nodes[i + 1]
                    var p_j = skel.global_position(jn)
                    var cur_dir = (skel.global_position(child) - p_j).normalized()
                    var want_dir = (self._chain_pts[i + 1] - p_j).normalized()
                    if cur_dir.length_squared() > Float32(1.0e-8) and want_dir.length_squared() > Float32(1.0e-8):
                        var lim_idx = self.node_to_limit[jn]
                        var dq_w = shortest_arc_quat(cur_dir, want_dir)
                        var new_w = (dq_w * skel.global_rotation(jn)).normalized()
                        var par = skel.parents[jn]
                        var new_local = (
                            (skel.global_rotation(par).conjugate() * new_w).normalized()
                            if par >= 0 and par < n
                            else new_w
                        )
                        if lim_idx >= 0 and lim_idx < len(self.joint_limits):
                            new_local = clamp_swing_twist_cone(new_local, self.joint_limits[lim_idx])
                        skel.pose.r[jn] = new_local
                        skel.update_matrices(model)
            var end_err = (target_pos - skel.global_position(ch_end)).length()
            return FullBodyIkResult(
                converged=end_err <= tol * Float32(5.0),
                iterations=iters_used,
                max_pos_err_m=end_err,
                max_rot_err_rad=Float32(0.0),
                com_pos=self.compute_com(skel),
                pelvis_delta=Vec3(),
            )

        # FRIG_IK_SDLS (2), FRIG_IK_FULL_BODY (3), or multi-segment fallback: zero-alloc single-effector DLS
        var has_pole = ch_pole.length_squared() > Float32(1.0e-6)
        var pole_w = Vec3()
        if has_pole and ch_root >= 0 and ch_root < n:
            var par_r = skel.parents[ch_root]
            var ref_q = skel.global_rotation(par_r) if (par_r >= 0 and par_r < n) else Quat.identity()
            pole_w = skel.global_position(ch_root) + ref_q.rotate(ch_pole).normalized()
        if len(self._chain_single_eff) == 0:
            self._chain_single_eff.append(IkEffectorTarget())
        self._chain_single_eff[0].bone_node = ch_end
        self._chain_single_eff[0].chain_root_node = ch_root
        self._chain_single_eff[0].target_pos = target_pos
        self._chain_single_eff[0].pos_weight = Float32(1.0)
        self._chain_single_eff[0].target_rot = Quat.identity()
        self._chain_single_eff[0].rot_weight = Float32(0.0)
        self._chain_single_eff[0].look_weight = Float32(0.0)
        self._chain_single_eff[0].is_foot = (ch_role == 1)
        self._chain_single_eff[0].has_pole = has_pole
        self._chain_single_eff[0].pole_pos = pole_w
        self._chain_single_eff[0].pole_weight = Float32(0.35) if has_pole else Float32(0.0)
        self._chain_single_eff[0].priority = 0
        var eff_addr = Int(self._chain_single_eff.unsafe_ptr())
        return self._solve_from_addr(skel, model, eff_addr, 1, max_iters=max_iters, tol=tol)

    def set_bone_stiffness(mut self, bone_node: Int, stiffness: Float32):
        if bone_node >= 0 and bone_node < len(self.bone_stiffness):
            self.bone_stiffness[bone_node] = max(Float32(0.0), min(Float32(0.95), stiffness))

    def compute_com(self, skel: SkeletonInstance) -> Vec3:
        var sum_p = Vec3()
        var sum_m = Float32(0.0)
        var n = min(skel.node_count, len(self.bone_mass))
        for i in range(n):
            var m = self.bone_mass[i]
            if m > Float32(0.0):
                sum_p = sum_p + skel.global_position(i) * m
                sum_m += m
        if sum_m > Float32(1.0e-5):
            return sum_p * (Float32(1.0) / sum_m)
        return skel.global_position(self.pelvis_node) if self.pelvis_node >= 0 and self.pelvis_node < skel.node_count else Vec3()

    def solve(
        mut self,
        mut skel: SkeletonInstance,
        model: NativeModel,
        effectors: List[IkEffectorTarget],
        max_iters: Int = 20,
        tol: Float32 = 1e-3,
    ) -> FullBodyIkResult:
        """Solves simultaneous 6-DOF effectors, look-at tasks, CoM/pelvis coupling, and
        swing-twist joint cone limits directly on `skel` with zero per-iteration allocations."""
        var eff_count = len(effectors)
        if eff_count == 0:
            return FullBodyIkResult(True, 0, Float32(0.0), Float32(0.0), Vec3(), Vec3())
        var eff_addr = Int(effectors.unsafe_ptr())
        var res = self._solve_from_addr(skel, model, eff_addr, eff_count, max_iters=max_iters, tol=tol)
        _ = len(effectors)
        return res

    def _solve_from_addr(
        mut self,
        mut skel: SkeletonInstance,
        model: NativeModel,
        eff_addr: Int,
        eff_count: Int,
        max_iters: Int = 20,
        tol: Float32 = 1e-3,
    ) -> FullBodyIkResult:
        skel.ensure_topology(model)
        var n = skel.node_count
        if n == 0 or eff_count <= 0 or eff_addr == 0:
            return FullBodyIkResult(True, 0, Float32(0.0), Float32(0.0), Vec3(), Vec3())
        self.prepare(n)
        skel.update_matrices(model)
        var eff_ptr = Pointer[IkEffectorTarget, ImmAnyOrigin](unsafe_from_address=eff_addr)

        var pelvis_init = (
            skel.pose.t[self.pelvis_node]
            if self.pelvis_node >= 0 and self.pelvis_node < n
            else Vec3()
        )
        var lam2 = self.damping * self.damping
        var iters = 0
        var n_iters = max(1, max_iters)

        # Collect sorted unique priority tiers (zero-alloc via reusable `_scratch_tiers`)
        self._scratch_tiers.clear()
        for ei in range(eff_count):
            var p = eff_ptr[unsafe_offset=ei].priority
            var seen = False
            for ti in range(len(self._scratch_tiers)):
                if self._scratch_tiers[ti] == p:
                    seen = True
                    break
            if not seen:
                self._scratch_tiers.append(p)
        # Insertion sort tiers ascending (tier 0 = highest priority)
        for ti in range(1, len(self._scratch_tiers)):
            var key = self._scratch_tiers[ti]
            var tj = ti - 1
            while tj >= 0 and self._scratch_tiers[tj] > key:
                self._scratch_tiers[tj + 1] = self._scratch_tiers[tj]
                tj -= 1
            self._scratch_tiers[tj + 1] = key
        var num_tiers = len(self._scratch_tiers)

        # Collect active joints across all effectors into compact DOF table `0 .. M-1` (`D = 3*M`)
        self._ns_active_joints.clear()
        for i in range(n):
            self._ns_node_to_col[i] = -1
        for ei in range(eff_count):
            ref eff = eff_ptr[unsafe_offset=ei]
            var eb = eff.bone_node
            if eb < 0 or eb >= n:
                continue
            if self._ns_node_to_col[eb] < 0:
                self._ns_node_to_col[eb] = len(self._ns_active_joints)
                self._ns_active_joints.append(eb)
            var cur_a = skel.parents[eb]
            var stop_a = eff.chain_root_node
            var guard_a = 0
            while cur_a >= 0 and cur_a < n and guard_a < len(self._scratch_ancestors):
                if self._ns_node_to_col[cur_a] < 0:
                    self._ns_node_to_col[cur_a] = len(self._ns_active_joints)
                    self._ns_active_joints.append(cur_a)
                if cur_a == stop_a:
                    break
                cur_a = skel.parents[cur_a]
                guard_a += 1

        var m_joints = len(self._ns_active_joints)
        var d_dim = m_joints * 3
        if d_dim == 0:
            return FullBodyIkResult(True, 0, Float32(0.0), Float32(0.0), self.compute_com(skel), Vec3())
        if len(self._ns_dof_comp) < d_dim:
            self._ns_dof_comp.resize(d_dim, Float32(1.0))
        if len(self._ns_dq) < d_dim:
            self._ns_dq.resize(d_dim, Float32(0.0))
        if len(self._ns_in_tier) < m_joints:
            self._ns_in_tier.resize(m_joints, False)
        for it in range(n_iters):
            iters = it + 1
            self._ns_basis_count = 0
            # Refresh per-DOF compliance `W = diag(1 - stiffness)` at start of each iteration
            # (clamped joints get masked to `0.0` dynamically during tier application below)
            for u in range(m_joints):
                var jn = self._ns_active_joints[u]
                var comp = max(Float32(0.0), Float32(1.0) - self.bone_stiffness[jn])
                self._ns_dof_comp[u * 3 + 0] = comp
                self._ns_dof_comp[u * 3 + 1] = comp
                self._ns_dof_comp[u * 3 + 2] = comp

            var iter_pos_err = Float32(0.0)
            var iter_rot_err = Float32(0.0)

            # 1. Pelvis / CoM coupling: pull pelvis slightly toward top-priority effector residuals + CoM target
            if self.pelvis_node >= 0 and self.pelvis_node < n and (self.pelvis_pull_gain > Float32(0.0) or self.com_weight > Float32(0.0)):
                var top_prio = self._scratch_tiers[0]
                var pull_sum = Vec3()
                var pull_w = Float32(0.0)
                for ei in range(eff_count):
                    ref eff = eff_ptr[unsafe_offset=ei]
                    if eff.pos_weight > Float32(0.0) and eff.bone_node >= 0 and eff.bone_node < n:
                        var cur_ep = skel.global_position(eff.bone_node)
                        var err_e = eff.target_pos - cur_ep
                        var prio_scale = Float32(1.0) if eff.priority == top_prio else Float32(0.25)
                        var w_e = eff.pos_weight * prio_scale * (Float32(0.6) if eff.is_foot else Float32(0.35))
                        pull_sum = pull_sum + err_e * w_e
                        pull_w += w_e
                var pelvis_step = Vec3()
                if pull_w > Float32(1.0e-5) and self.pelvis_pull_gain > Float32(0.0):
                    pelvis_step = pelvis_step + pull_sum * (self.pelvis_pull_gain / pull_w)
                if self.com_weight > Float32(0.0):
                    var com_now = self.compute_com(skel)
                    var com_err = self.com_target - com_now
                    pelvis_step = pelvis_step + Vec3(com_err.x, Float32(0.0), com_err.z) * (self.com_weight * Float32(0.25))
                if pelvis_step.length_squared() > Float32(1.0e-10):
                    var p_parent = skel.parents[self.pelvis_node]
                    var step_local = pelvis_step
                    if p_parent >= 0 and p_parent < n:
                        step_local = skel.global_rotation(p_parent).conjugate().rotate(pelvis_step)
                    var cand_t = skel.pose.t[self.pelvis_node] + step_local
                    var total_shift = cand_t - pelvis_init
                    var s_len = total_shift.length()
                    if s_len > self.max_pelvis_shift_m and s_len > Float32(1.0e-6):
                        cand_t = pelvis_init + total_shift * (self.max_pelvis_shift_m / s_len)
                    skel.pose.t[self.pelvis_node] = cand_t
                    skel.update_matrices(model)

            # 2. Prioritized coupled active-tier Jacobian solve with exact chain-level `I - J^+ J` null-space projection
            for tier_idx in range(num_tiers):
                var cur_tier = self._scratch_tiers[tier_idx]
                var n_rows = 0
                for d in range(d_dim):
                    self._ns_dq[d] = Float32(0.0)
                for u in range(m_joints):
                    self._ns_in_tier[u] = False

                # First pass: assemble coupled Jacobian rows `J_tier` [R x D] and residual vector `rhs` [R]
                # for ALL active effectors in `cur_tier` simultaneously.
                for ei in range(eff_count):
                    ref eff = eff_ptr[unsafe_offset=ei]
                    if eff.priority != cur_tier:
                        continue
                    var eb = eff.bone_node
                    if eb < 0 or eb >= n:
                        continue
                    var end_pos = skel.global_position(eb)
                    var end_rot = skel.global_rotation(eb)

                    var chain_len = 0
                    var cur = skel.parents[eb]
                    var stop_node = eff.chain_root_node
                    while cur >= 0 and cur < n and chain_len < len(self._scratch_ancestors):
                        self._scratch_ancestors[chain_len] = cur
                        chain_len += 1
                        if cur == stop_node:
                            break
                        cur = skel.parents[cur]

                    var e_pos = eff.target_pos - end_pos if eff.pos_weight > Float32(0.0) else Vec3()
                    var pe_len = e_pos.length() if eff.pos_weight > Float32(0.0) else Float32(0.0)
                    if pe_len > iter_pos_err:
                        iter_pos_err = pe_len

                    var e_ang = Vec3()
                    var ang_w = Float32(0.0)
                    if eff.rot_weight > Float32(0.0):
                        var dq_err = (eff.target_rot.normalized() * end_rot.conjugate()).normalized()
                        var ang_err = quat_to_scaled_angle_axis(dq_err)
                        var re_len = ang_err.length()
                        if re_len > iter_rot_err:
                            iter_rot_err = re_len
                        e_ang = e_ang + ang_err * eff.rot_weight
                        ang_w += eff.rot_weight
                    if eff.look_weight > Float32(0.0):
                        var cur_dir = end_rot.rotate(eff.look_axis_local).normalized()
                        var want_v = eff.look_target - end_pos
                        var wl = want_v.length()
                        if wl > Float32(1.0e-5):
                            var want_dir = want_v * (Float32(1.0) / wl)
                            var dot_d = max(Float32(-1.0), min(Float32(1.0), cur_dir.dot(want_dir)))
                            var ang_l = det_acos(dot_d)
                            if ang_l > iter_rot_err:
                                iter_rot_err = ang_l
                            var cross_d = cur_dir.cross(want_dir)
                            var cl = cross_d.length()
                            if cl > Float32(1.0e-6):
                                e_ang = e_ang + (cross_d * (ang_l / cl)) * eff.look_weight
                                ang_w += eff.look_weight

                    var need_pos = eff.pos_weight > Float32(0.0)
                    var need_rot = ang_w > Float32(0.0)
                    var add_rows = (3 if need_pos else 0) + (3 if need_rot else 0)
                    if add_rows > 0:
                        var new_rows = n_rows + add_rows
                        if len(self._ns_j_tier) < new_rows * d_dim:
                            self._ns_j_tier.resize(new_rows * d_dim, Float32(0.0))
                        if len(self._ns_rhs) < new_rows:
                            self._ns_rhs.resize(new_rows, Float32(0.0))
                        for rr in range(n_rows, new_rows):
                            var r_off = rr * d_dim
                            for d in range(d_dim):
                                self._ns_j_tier[r_off + d] = Float32(0.0)

                        if need_pos:
                            var pw = max(Float32(0.0), eff.pos_weight)
                            var r0 = n_rows * d_dim
                            var r1 = (n_rows + 1) * d_dim
                            var r2 = (n_rows + 2) * d_dim
                            self._ns_rhs[n_rows + 0] = e_pos.x * pw
                            self._ns_rhs[n_rows + 1] = e_pos.y * pw
                            self._ns_rhs[n_rows + 2] = e_pos.z * pw
                            for ci in range(chain_len):
                                var jn = self._scratch_ancestors[ci]
                                var col = self._ns_node_to_col[jn]
                                if col < 0:
                                    continue
                                self._ns_in_tier[col] = True
                                var rv = end_pos - skel.global_position(jn)
                                var c3 = col * 3
                                var lim_idx = self.node_to_limit[jn]
                                if (
                                    lim_idx >= 0
                                    and lim_idx < len(self.joint_limits)
                                    and _is_strict_hinge(self.joint_limits[lim_idx])
                                ):
                                    # True 1-DOF hinge Jacobian projected onto world hinge axis `hw`:
                                    # J_p * (hw hw^T) = ((hw x rv) * pw) * hw^T (zero out-of-plane energy)
                                    var hw = _world_hinge_axis(skel, jn, self.joint_limits[lim_idx])
                                    var g = hw.cross(rv) * pw
                                    self._ns_j_tier[r0 + c3 + 0] = g.x * hw.x
                                    self._ns_j_tier[r0 + c3 + 1] = g.x * hw.y
                                    self._ns_j_tier[r0 + c3 + 2] = g.x * hw.z
                                    self._ns_j_tier[r1 + c3 + 0] = g.y * hw.x
                                    self._ns_j_tier[r1 + c3 + 1] = g.y * hw.y
                                    self._ns_j_tier[r1 + c3 + 2] = g.y * hw.z
                                    self._ns_j_tier[r2 + c3 + 0] = g.z * hw.x
                                    self._ns_j_tier[r2 + c3 + 1] = g.z * hw.y
                                    self._ns_j_tier[r2 + c3 + 2] = g.z * hw.z
                                else:
                                    # d_p = d_omega x rv => row_x=(0, rz, -ry), row_y=(-rz, 0, rx), row_z=(ry, -rx, 0)
                                    self._ns_j_tier[r0 + c3 + 1] = rv.z * pw
                                    self._ns_j_tier[r0 + c3 + 2] = -rv.y * pw
                                    self._ns_j_tier[r1 + c3 + 0] = -rv.z * pw
                                    self._ns_j_tier[r1 + c3 + 2] = rv.x * pw
                                    self._ns_j_tier[r2 + c3 + 0] = rv.y * pw
                                    self._ns_j_tier[r2 + c3 + 1] = -rv.x * pw
                            n_rows += 3

                        if need_rot:
                            var rw_eff = max(Float32(0.0), ang_w)
                            var r0 = n_rows * d_dim
                            var r1 = (n_rows + 1) * d_dim
                            var r2 = (n_rows + 2) * d_dim
                            self._ns_rhs[n_rows + 0] = e_ang.x
                            self._ns_rhs[n_rows + 1] = e_ang.y
                            self._ns_rhs[n_rows + 2] = e_ang.z
                            for ci in range(-1, chain_len):
                                var jn = eb if ci < 0 else self._scratch_ancestors[ci]
                                var col = self._ns_node_to_col[jn]
                                if col < 0:
                                    continue
                                self._ns_in_tier[col] = True
                                var c3 = col * 3
                                var lim_idx = self.node_to_limit[jn]
                                if (
                                    lim_idx >= 0
                                    and lim_idx < len(self.joint_limits)
                                    and _is_strict_hinge(self.joint_limits[lim_idx])
                                ):
                                    # True 1-DOF hinge rotation Jacobian: rw_eff * (hw hw^T)
                                    var hw = _world_hinge_axis(skel, jn, self.joint_limits[lim_idx])
                                    self._ns_j_tier[r0 + c3 + 0] = rw_eff * hw.x * hw.x
                                    self._ns_j_tier[r0 + c3 + 1] = rw_eff * hw.x * hw.y
                                    self._ns_j_tier[r0 + c3 + 2] = rw_eff * hw.x * hw.z
                                    self._ns_j_tier[r1 + c3 + 0] = rw_eff * hw.y * hw.x
                                    self._ns_j_tier[r1 + c3 + 1] = rw_eff * hw.y * hw.y
                                    self._ns_j_tier[r1 + c3 + 2] = rw_eff * hw.y * hw.z
                                    self._ns_j_tier[r2 + c3 + 0] = rw_eff * hw.z * hw.x
                                    self._ns_j_tier[r2 + c3 + 1] = rw_eff * hw.z * hw.y
                                    self._ns_j_tier[r2 + c3 + 2] = rw_eff * hw.z * hw.z
                                else:
                                    self._ns_j_tier[r0 + c3 + 0] = rw_eff
                                    self._ns_j_tier[r1 + c3 + 1] = rw_eff
                                    self._ns_j_tier[r2 + c3 + 2] = rw_eff
                            n_rows += 3

                    # Per-chain pole-vector swivel hint accumulated into `_ns_dq` (projected via `P` below)
                    if eff.has_pole and eff.pole_weight > Float32(0.0) and chain_len >= 2:
                        var mid_node = self._scratch_ancestors[0]
                        var root_node = self._scratch_ancestors[chain_len - 1]
                        var p_root = skel.global_position(root_node)
                        var p_mid = skel.global_position(mid_node)
                        var axis_re = end_pos - p_root
                        var al = axis_re.length()
                        if al > Float32(1.0e-4):
                            var n_re = axis_re * (Float32(1.0) / al)
                            var cur_b = (p_mid - p_root) - n_re * (p_mid - p_root).dot(n_re)
                            var want_b = (eff.pole_pos - p_root) - n_re * (eff.pole_pos - p_root).dot(n_re)
                            if cur_b.length_squared() > Float32(1.0e-6) and want_b.length_squared() > Float32(1.0e-6):
                                var cb = cur_b.normalized()
                                var wb = want_b.normalized()
                                var ang_p = det_atan2(cb.cross(wb).dot(n_re), cb.dot(wb))
                                var r_col = self._ns_node_to_col[root_node]
                                if r_col >= 0:
                                    var sw_sqrt = _det_sqrt(self._ns_dof_comp[r_col * 3])
                                    var d_pole = n_re * (ang_p * eff.pole_weight * Float32(0.5) * sw_sqrt)
                                    var r_lim = self.node_to_limit[root_node]
                                    if (
                                        r_lim >= 0
                                        and r_lim < len(self.joint_limits)
                                        and _is_strict_hinge(self.joint_limits[r_lim])
                                    ):
                                        var hw_r = _world_hinge_axis(skel, root_node, self.joint_limits[r_lim])
                                        d_pole = hw_r * d_pole.dot(hw_r)
                                    self._ns_dq[r_col * 3 + 0] += d_pole.x
                                    self._ns_dq[r_col * 3 + 1] += d_pole.y
                                    self._ns_dq[r_col * 3 + 2] += d_pole.z
                            elif want_b.length_squared() > Float32(1.0e-6) and pe_len > tol:
                                # Straight-limb collinear break: nudge mid joint strictly toward `want_b`
                                var wb = want_b.normalized()
                                var bend_ax = n_re.cross(wb)
                                if bend_ax.length_squared() > Float32(1.0e-8):
                                    var b_unit = bend_ax.normalized()
                                    var r_col = self._ns_node_to_col[root_node]
                                    if r_col >= 0:
                                        var sw_sqrt = _det_sqrt(self._ns_dof_comp[r_col * 3])
                                        var d_nudge = b_unit * (Float32(0.08) * eff.pole_weight * sw_sqrt)
                                        var r_lim = self.node_to_limit[root_node]
                                        if (
                                            r_lim >= 0
                                            and r_lim < len(self.joint_limits)
                                            and _is_strict_hinge(self.joint_limits[r_lim])
                                        ):
                                            var hw_r = _world_hinge_axis(skel, root_node, self.joint_limits[r_lim])
                                            d_nudge = hw_r * d_nudge.dot(hw_r)
                                        self._ns_dq[r_col * 3 + 0] += d_nudge.x
                                        self._ns_dq[r_col * 3 + 1] += d_nudge.y
                                        self._ns_dq[r_col * 3 + 2] += d_nudge.z

                # W-consistent coupled DLS solve in whitened space `dq = W^(1/2) dq_tilde`:
                # `J_eff = (J_tier * W^(1/2)) * P_tilde`, `(J_eff * J_eff^T + lam2 * I) y = rhs`,
                # `dq_tilde = P_tilde * (J_eff^T * y + dq_pole_tilde)`, `dq = W^(1/2) * dq_tilde`
                if n_rows > 0:
                    if len(self._ns_j_eff) < n_rows * d_dim:
                        self._ns_j_eff.resize(n_rows * d_dim, Float32(0.0))
                    for rr in range(n_rows):
                        var r_off = rr * d_dim
                        for d in range(d_dim):
                            self._ns_j_eff[r_off + d] = self._ns_j_tier[r_off + d] * _det_sqrt(self._ns_dof_comp[d])
                        if tier_idx > 0 and self._ns_basis_count > 0:
                            Self._project_chain_nullspace(self._ns_basis_rows, self._ns_basis_count, self._ns_j_eff, r_off, d_dim)

                    if len(self._ns_gram) < n_rows * n_rows:
                        self._ns_gram.resize(n_rows * n_rows, Float32(0.0))
                    for r_a in range(n_rows):
                        var off_a = r_a * d_dim
                        for r_b in range(r_a + 1):
                            var off_b = r_b * d_dim
                            var s = Float32(0.0)
                            for d in range(d_dim):
                                s += self._ns_j_eff[off_a + d] * self._ns_j_eff[off_b + d]
                            if r_a == r_b:
                                s += lam2 + Float32(1.0e-5)
                            self._ns_gram[r_a * n_rows + r_b] = s
                            self._ns_gram[r_b * n_rows + r_a] = s

                    _solve_spd_nxn(
                        self._ns_gram, self._ns_rhs, n_rows, self._ns_chol, self._ns_z, self._ns_y
                    )
                    for rr in range(n_rows):
                        var yr = self._ns_y[rr]
                        if abs(yr) <= Float32(1.0e-12):
                            continue
                        var r_off = rr * d_dim
                        for d in range(d_dim):
                            self._ns_dq[d] += self._ns_j_eff[r_off + d] * yr

                # Exact W-consistent null-space projection `dq_tilde <- P_tilde dq_tilde`, then `dq = W^(1/2) dq_tilde`
                if tier_idx > 0 and self._ns_basis_count > 0:
                    Self._project_chain_nullspace(self._ns_basis_rows, self._ns_basis_count, self._ns_dq, 0, d_dim)
                for d in range(d_dim):
                    self._ns_dq[d] *= _det_sqrt(self._ns_dof_comp[d])

                # Apply coupled tier step to skeleton joints, clamp swing-twist cones, and mask
                # `_ns_dof_comp` to `0.0` for any joint clamped at its `JointConeLimit` bound.
                var tier_moved = False
                var tier_newly_clamped = False
                for u in range(m_joints):
                    var jn = self._ns_active_joints[u]
                    var d_w = Vec3(self._ns_dq[u * 3 + 0], self._ns_dq[u * 3 + 1], self._ns_dq[u * 3 + 2])
                    var d_mag = d_w.length()
                    var lim_idx = self.node_to_limit[jn]
                    if d_mag <= Float32(1.0e-8):
                        if self._ns_in_tier[u] and lim_idx >= 0 and lim_idx < len(self.joint_limits):
                            ref lim = self.joint_limits[lim_idx]
                            if _joint_was_clamped_at_bound(skel.pose.r[jn], skel.pose.r[jn], lim):
                                self._ns_dof_comp[u * 3 + 0] = Float32(0.0)
                                self._ns_dof_comp[u * 3 + 1] = Float32(0.0)
                                self._ns_dof_comp[u * 3 + 2] = Float32(0.0)
                                tier_newly_clamped = True
                        continue
                    if d_mag > self.max_step_rad:
                        d_w = d_w * (self.max_step_rad / d_mag)
                    var dq_w = quat_from_scaled_angle_axis(d_w)
                    var cur_w = skel.global_rotation(jn)
                    var new_w = (dq_w * cur_w).normalized()
                    var par = skel.parents[jn]
                    var new_local = (
                        (skel.global_rotation(par).conjugate() * new_w).normalized()
                        if par >= 0 and par < n
                        else new_w
                    )
                    if lim_idx >= 0 and lim_idx < len(self.joint_limits):
                        var clamped = clamp_swing_twist_cone(new_local, self.joint_limits[lim_idx])
                        if _joint_was_clamped_at_bound(new_local, clamped, self.joint_limits[lim_idx]):
                            self._ns_dof_comp[u * 3 + 0] = Float32(0.0)
                            self._ns_dof_comp[u * 3 + 1] = Float32(0.0)
                            self._ns_dof_comp[u * 3 + 2] = Float32(0.0)
                            tier_newly_clamped = True
                        new_local = clamped
                    skel.pose.r[jn] = new_local
                    tier_moved = True

                if tier_moved:
                    skel.update_matrices(model)

                # Update chain-level W-consistent constrained subspace `V_ns` with `J_tier * W^(1/2)` rows
                # (with newly clamped joint columns masked to 0.0) so all lower-priority tiers project
                # strictly onto `P_W = W^(1/2) (I - V_ns^T V_ns) W^(-1/2)`.
                if tier_idx + 1 < num_tiers:
                    if tier_newly_clamped and self._ns_basis_count > 0:
                        Self._mask_and_reorthonormalize_basis(
                            self._ns_basis_rows, self._ns_basis_count, self._ns_dof_comp, d_dim
                        )
                    for rr in range(n_rows):
                        var r_off = rr * d_dim
                        for d in range(d_dim):
                            self._ns_j_tier[r_off + d] *= _det_sqrt(self._ns_dof_comp[d])
                        Self._append_chain_nullspace_row(
                            self._ns_basis_rows, self._ns_basis_count, self._ns_j_tier, r_off, d_dim
                        )

            if iter_pos_err <= tol and iter_rot_err <= tol * Float32(2.0):
                break

        # Final residual check
        var max_pos_err = Float32(0.0)
        var max_rot_err = Float32(0.0)
        for ei in range(eff_count):
            ref eff = eff_ptr[unsafe_offset=ei]
            if eff.bone_node < 0 or eff.bone_node >= n:
                continue
            if eff.pos_weight > Float32(0.0):
                max_pos_err = max(max_pos_err, (eff.target_pos - skel.global_position(eff.bone_node)).length())
            if eff.rot_weight > Float32(0.0):
                var dq_f = (eff.target_rot.normalized() * skel.global_rotation(eff.bone_node).conjugate()).normalized()
                max_rot_err = max(max_rot_err, quat_to_scaled_angle_axis(dq_f).length())
            if eff.look_weight > Float32(0.0):
                var cur_d = skel.global_rotation(eff.bone_node).rotate(eff.look_axis_local).normalized()
                var want_v = eff.look_target - skel.global_position(eff.bone_node)
                if want_v.length() > Float32(1.0e-5):
                    var d_f = max(Float32(-1.0), min(Float32(1.0), cur_d.dot(want_v.normalized())))
                    max_rot_err = max(max_rot_err, det_acos(d_f))

        var pelvis_delta = (
            skel.pose.t[self.pelvis_node] - pelvis_init
            if self.pelvis_node >= 0 and self.pelvis_node < n
            else Vec3()
        )
        return FullBodyIkResult(
            converged=max_pos_err <= tol * Float32(5.0),
            iterations=iters,
            max_pos_err_m=max_pos_err,
            max_rot_err_rad=max_rot_err,
            com_pos=self.compute_com(skel),
            pelvis_delta=pelvis_delta,
        )


def solve_two_hand_grip_skeleton(
    mut solver: FullBodyIkSolver,
    mut skel: SkeletonInstance,
    model: NativeModel,
    main_hand_node: Int,
    off_hand_node: Int,
    weapon_origin: Vec3,
    weapon_rot: Quat,
    main_grip_local: Vec3,
    off_grip_local: Vec3,
    chain_root_node: Int = -1,
    max_iters: Int = 20,
    dominant_chain_root: Int = -1,
    off_shoulder_node: Int = -1,
    foregrip_local_rot: Quat = Quat.identity(),
    off_elbow_pole: Vec3 = Vec3(),
    has_off_pole: Bool = False,
    weight: Float32 = Float32(1.0),
) -> FullBodyIkResult:
    """Locks both hands onto weapon-local grip sockets directly on `SkeletonInstance` with
    separate `dominant_chain_root` / `off_shoulder_node`, `foregrip_local_rot` orientation
    matching, `off_elbow_pole` swivel constraint, and `weight` slerp blending."""
    var w = max(Float32(0.0), min(Float32(1.0), weight))
    if w <= Float32(1.0e-5):
        return FullBodyIkResult(True, 0, Float32(0.0), Float32(0.0), Vec3(), Vec3())
    skel.ensure_topology(model)
    var n = skel.node_count
    solver.prepare(n)
    if w < Float32(0.9999):
        for i in range(n):
            solver._scratch_saved_r[i] = skel.pose.r[i]
            solver._scratch_saved_t[i] = skel.pose.t[i]

    var dom_root = dominant_chain_root if dominant_chain_root >= 0 else chain_root_node
    var off_root = off_shoulder_node if off_shoulder_node >= 0 else chain_root_node
    var q = weapon_rot.normalized()
    var q_off = (q * foregrip_local_rot.normalized()).normalized()
    var effectors = List[IkEffectorTarget](capacity=2)
    if main_hand_node >= 0 and main_hand_node < n:
        effectors.append(
            IkEffectorTarget.position_rot(
                main_hand_node,
                weapon_origin + q.rotate(main_grip_local),
                q,
                pos_weight=Float32(1.0),
                rot_weight=Float32(0.5),
                chain_root_node=dom_root,
                priority=0,
            )
        )
    if off_hand_node >= 0 and off_hand_node < n:
        effectors.append(
            IkEffectorTarget.position_rot(
                off_hand_node,
                weapon_origin + q.rotate(off_grip_local),
                q_off,
                pos_weight=Float32(1.0),
                rot_weight=Float32(0.5),
                chain_root_node=off_root,
                has_pole=has_off_pole,
                pole_pos=off_elbow_pole,
                pole_weight=Float32(0.45) if has_off_pole else Float32(0.0),
                priority=1 if (main_hand_node >= 0 and dom_root != off_root) else 0,
            )
        )
    var res = solver.solve(skel, model, effectors, max_iters=max_iters)
    if w < Float32(0.9999):
        for i in range(n):
            skel.pose.r[i] = solver._scratch_saved_r[i].slerp(skel.pose.r[i], w).normalized()
            var dt_v = skel.pose.t[i] - solver._scratch_saved_t[i]
            if dt_v.length_squared() > Float32(1.0e-12):
                skel.pose.t[i] = solver._scratch_saved_t[i] + dt_v * w
        skel.update_matrices(model)
    return res
