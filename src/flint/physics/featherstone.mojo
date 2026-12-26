"""Zero-Allocation Articulated Featherstone Delassus Contact Workspace (`flint.physics.featherstone`).

Provides `FeatherstoneWorkspace` & `ArticulatedContact` so `PhysicsWorld.step` can:
1. Cache forward kinematics (`fk`, `x_up`), spatial link velocities (`v_links`), and
   external wrench buffers (`step_ext`) with zero per-solve `List` allocations.
2. Assemble the articulated Delassus / inverse-inertia operator `G = J M(q)^{-1} J^T`
   once per contact step from exact O(N) ABA unit-impulse responses (`M(q)^{-1} J^T`).
3. Solve coupled multi-contact normal + isotropic Coulomb friction impulses iteratively
   via Projected Gauss-Seidel (PGS) with live `v_links` updates and body recoil impulses.
"""
from std.collections import List
from std.math import abs, max, min, sqrt
from flint.core.math import Vec3
from flint.core.detmath import det_atan2, det_cos, det_sin
from flint.physics.articulation import (
    ARTIC_JOINT_SPHERICAL,
    FeatherstoneAbaScratch,
    FeatherstoneArticulation,
    FeatherstoneStepScratch,
    Mat3d,
    SpatialMat6,
    SpatialTransform,
    SpatialVec6,
    Vec3d,
    _run_aba_forward_dynamics_core,
)


comptime ARTIC_ACT_MOTOR: Int = 0
comptime ARTIC_ACT_POSITION: Int = 1
comptime ARTIC_ACT_VELOCITY: Int = 2
comptime ARTIC_ACT_GENERAL: Int = 3


@fieldwise_init
struct ArticPassiveSpring(Copyable, ImplicitlyCopyable, Movable):
    """Passive joint spring (`tau = -stiffness * (q - springref)`) imported from MJCF `<joint stiffness springref>` (#040)."""
    var link_idx: Int
    var dof_idx: Int
    var stiffness: Float64
    var springref: Float64


struct ArticActuator(Copyable, Movable):
    """Generalized joint actuator with `gear`, `ctrlrange`, and `forcerange` clamping
    (`tau = gear * clamp(force(clamp(ctrl, ctrlrange)), forcerange)`) (#040)."""
    var name: String
    var link_idx: Int
    var dof_idx: Int
    var kind: Int
    var gear: Float64
    var kp: Float64
    var kv: Float64
    var ctrl: Float64
    var ctrl_lower: Float64
    var ctrl_upper: Float64
    var ctrl_limited: Bool
    var force_lower: Float64
    var force_upper: Float64
    var force_limited: Bool
    var ctrl_active: Bool

    def __init__(
        out self,
        name: String = "",
        link_idx: Int = -1,
        dof_idx: Int = -1,
        kind: Int = ARTIC_ACT_MOTOR,
        gear: Float64 = 1.0,
        kp: Float64 = 0.0,
        kv: Float64 = 0.0,
        ctrl: Float64 = 0.0,
        ctrl_lower: Float64 = 0.0,
        ctrl_upper: Float64 = 0.0,
        ctrl_limited: Bool = False,
        force_lower: Float64 = 0.0,
        force_upper: Float64 = 0.0,
        force_limited: Bool = False,
        ctrl_active: Bool = False,
    ):
        self.name = name
        self.link_idx = link_idx
        self.dof_idx = dof_idx
        self.kind = kind
        self.gear = gear
        self.kp = kp
        self.kv = kv
        self.ctrl = ctrl
        self.ctrl_lower = ctrl_lower
        self.ctrl_upper = ctrl_upper
        self.ctrl_limited = ctrl_limited
        self.force_lower = force_lower
        self.force_upper = force_upper
        self.force_limited = force_limited
        self.ctrl_active = ctrl_active

    def clamped_ctrl(self) -> Float64:
        if self.ctrl_limited:
            return max(self.ctrl_lower, min(self.ctrl_upper, self.ctrl))
        return self.ctrl

    def compute_torque(self, q: Float64, qd: Float64) -> Float64:
        var u = self.clamped_ctrl()
        var f: Float64
        if self.kind == ARTIC_ACT_POSITION:
            f = self.kp * (u - q) - self.kv * qd
        elif self.kind == ARTIC_ACT_VELOCITY:
            f = self.kv * (u - qd)
        elif self.kind == ARTIC_ACT_GENERAL:
            if self.kp != 0.0 or self.kv != 0.0:
                f = self.kp * (u - q) - self.kv * qd
            else:
                f = u
        else:
            f = u
        if self.force_limited:
            f = max(self.force_lower, min(self.force_upper, f))
        return self.gear * f


struct ArticTendon(Copyable, Movable):
    """Fixed linear joint-coupling tendon `L = sum_i coef_i * q[dof_i]`, `Ld = sum_i coef_i * qd[dof_i]`
    applying spring-damper and range-limit forces `tau[dof_i] += coef_i * f_tendon` during
    Featherstone stepping (#040)."""
    var name: String
    var link_indices: List[Int]
    var dof_indices: List[Int]
    var coefs: List[Float64]
    var stiffness: Float64
    var damping: Float64
    var springlength: Float64
    var limited: Bool
    var lower: Float64
    var upper: Float64

    def __init__(
        out self,
        name: String = "",
        stiffness: Float64 = 0.0,
        damping: Float64 = 0.0,
        springlength: Float64 = 0.0,
        limited: Bool = False,
        lower: Float64 = 0.0,
        upper: Float64 = 0.0,
    ):
        self.name = name
        self.link_indices = List[Int]()
        self.dof_indices = List[Int]()
        self.coefs = List[Float64]()
        self.stiffness = stiffness
        self.damping = damping
        self.springlength = springlength
        self.limited = limited
        self.lower = lower
        self.upper = upper

    def add_term(mut self, link_idx: Int, dof_idx: Int, coef: Float64):
        self.link_indices.append(link_idx)
        self.dof_indices.append(dof_idx)
        self.coefs.append(coef)

    def length(self, q: List[Float64]) -> Float64:
        var s = 0.0
        var n = min(len(self.dof_indices), len(self.coefs))
        var nq = len(q)
        for i in range(n):
            var d = self.dof_indices[i]
            if d >= 0 and d < nq:
                s += self.coefs[i] * q[d]
        return s

    def velocity(self, qd: List[Float64]) -> Float64:
        var s = 0.0
        var n = min(len(self.dof_indices), len(self.coefs))
        var nqd = len(qd)
        for i in range(n):
            var d = self.dof_indices[i]
            if d >= 0 and d < nqd:
                s += self.coefs[i] * qd[d]
        return s

    def compute_force(self, q: List[Float64], qd: List[Float64]) -> Float64:
        """Computes the passive linear spring-damper tendon force. Range limits `[lower, upper]`
        (`limited == True`) are enforced via strictly passive unilateral Delassus rows inside the
        coupled Featherstone Delassus solver rather than stiff explicit penalty springs (#040)."""
        var L = self.length(q)
        var Ld = self.velocity(qd)
        return -self.stiffness * (L - self.springlength) - self.damping * Ld


def _assemble_effective_tau_into(
    art: FeatherstoneArticulation,
    q_vec: List[Float64],
    qd_vec: List[Float64],
    passive_springs: List[ArticPassiveSpring],
    actuators: List[ArticActuator],
    tendons: List[ArticTendon],
    mut eff_tau: List[Float64],
    mut last_actuator_torques: List[Float64],
):
    """Populates `eff_tau` in-place with `art.tau` + passive springs (`stiffness`/`springref`)
    + active actuators (`gear`/`ctrlrange`/`forcerange`) + fixed linear joint-coupling tendons (#040)."""
    var dof = art.total_dof
    if len(eff_tau) < dof:
        eff_tau.resize(dof, 0.0)
    else:
        eff_tau.shrink(dof)
    var n_tau = len(art.tau)
    for d in range(dof):
        eff_tau[d] = art.tau[d] if d < n_tau else 0.0

    # 1. Passive joint springs (`tau += -stiffness * (q - springref)`)
    for si in range(len(passive_springs)):
        var sp = passive_springs[si]
        if sp.stiffness > 0.0 and sp.dof_idx >= 0 and sp.dof_idx < dof:
            eff_tau[sp.dof_idx] += -sp.stiffness * (q_vec[sp.dof_idx] - sp.springref)

    # 2. Active actuators (`gear`, `ctrlrange`, `forcerange`)
    var n_act = len(actuators)
    if len(last_actuator_torques) < n_act:
        last_actuator_torques.resize(n_act, 0.0)
    else:
        last_actuator_torques.shrink(n_act)
    for ai in range(n_act):
        if not actuators[ai].ctrl_active:
            last_actuator_torques[ai] = 0.0
            continue
        var d = actuators[ai].dof_idx
        if d >= 0 and d < dof:
            var tau_a = actuators[ai].compute_torque(q_vec[d], qd_vec[d])
            eff_tau[d] += tau_a
            last_actuator_torques[ai] = tau_a
        else:
            last_actuator_torques[ai] = 0.0

    # 3. Fixed linear joint-coupling tendons (`tau[dof_k] += coef_k * f_tendon`)
    for ti in range(len(tendons)):
        var f_t = tendons[ti].compute_force(q_vec, qd_vec)
        if f_t != 0.0:
            var n_terms = min(len(tendons[ti].dof_indices), len(tendons[ti].coefs))
            for k in range(n_terms):
                var d = tendons[ti].dof_indices[k]
                if d >= 0 and d < dof:
                    eff_tau[d] += tendons[ti].coefs[k] * f_t


def _run_aba_stage_ext(
    art: FeatherstoneArticulation,
    q_vec: List[Float64],
    qd_vec: List[Float64],
    has_ext: Bool,
    passive_springs: List[ArticPassiveSpring],
    actuators: List[ArticActuator],
    tendons: List[ArticTendon],
    mut eff_tau: List[Float64],
    mut last_actuator_torques: List[Float64],
    gravity: Vec3d,
    use_step_ext: Bool,
    step_ext: List[SpatialVec6],
    implicit_dt: Float64,
    mut aba_scratch: FeatherstoneAbaScratch,
    mut out_qdd: List[Float64],
):
    if has_ext:
        _assemble_effective_tau_into(
            art, q_vec, qd_vec, passive_springs, actuators, tendons,
            eff_tau, last_actuator_torques,
        )
        if use_step_ext:
            _run_aba_forward_dynamics_core(
                art, q_vec, False, qd_vec, False, eff_tau, gravity, step_ext, implicit_dt, aba_scratch, out_qdd
            )
        else:
            _run_aba_forward_dynamics_core(
                art, q_vec, False, qd_vec, False, eff_tau, gravity, art.ext_forces, implicit_dt, aba_scratch, out_qdd
            )
    else:
        if use_step_ext:
            _run_aba_forward_dynamics_core(
                art, q_vec, False, qd_vec, False, art.tau, gravity, step_ext, implicit_dt, aba_scratch, out_qdd
            )
        else:
            _run_aba_forward_dynamics_core(
                art, q_vec, False, qd_vec, False, art.tau, gravity, art.ext_forces, implicit_dt, aba_scratch, out_qdd
            )


@fieldwise_init
struct ArticulatedContact(Copyable, ImplicitlyCopyable, Movable):
    """Single contact constraint between an articulation link and either a `PhysicsWorld` body
    (`link_idx_b < 0`) or a second link of the same articulation (`link_idx_b >= 0`, bilateral
    `J_a - J_b` self-collision)."""
    var link_idx: Int
    var link_idx_b: Int
    var body_slot: Int
    var b_is_static: Bool
    var b_inv_mass: Float64
    var point_w: Vec3d
    var point_local: Vec3d
    var point_local_b: Vec3d
    var normal_out: Vec3d
    var t1: Vec3d
    var t2: Vec3d
    var depth: Float64
    var friction: Float64
    var restitution: Float64
    var b_arm: Vec3
    var b_vel: Vec3d
    var b_inv_eff_n: Float64
    var b_inv_eff_t1: Float64
    var b_inv_eff_t2: Float64
    var lambda_n: Float64
    var lambda_t1: Float64
    var lambda_t2: Float64
    var inv_pt_weight: Float64
    var warm_key: Int

    def net_world_impulse(self) -> Vec3d:
        return self.normal_out * self.lambda_n + self.t1 * self.lambda_t1 + self.t2 * self.lambda_t2


@fieldwise_init
struct ArticSphericalLimit(Copyable, ImplicitlyCopyable, Movable):
    """Cone + axial-twist limit specification for a 3-DOF `ARTIC_JOINT_SPHERICAL` (`MJ_JNT_BALL`)
    joint enforced as passive unilateral rows inside the coupled Delassus matrix (#040)."""
    var link_idx: Int
    var twist_axis: Vec3d
    var swing_limit_rad: Float64
    var twist_min_rad: Float64
    var twist_max_rad: Float64
    var has_swing_limit: Bool
    var has_twist_limit: Bool


@fieldwise_init
struct _QuatD(Copyable, ImplicitlyCopyable, Movable):
    var x: Float64
    var y: Float64
    var z: Float64
    var w: Float64


@always_inline
def _quat_mul_d(a: _QuatD, b: _QuatD) -> _QuatD:
    return _QuatD(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    )


@always_inline
def _quat_rot_conj_d(q: _QuatD, v: Vec3d) -> Vec3d:
    """Computes `q^* * v * q` (passive rotation `E * v` mapping parent vector to child frame)."""
    var qv = Vec3d(-q.x, -q.y, -q.z)
    var t = qv.cross(v) * 2.0
    return v + t * q.w + qv.cross(t)


@always_inline
def _rotvec_to_quat_d(rv: Vec3d) -> _QuatD:
    """Converts passive Featherstone rotation vector `rv = axis * angle` to active unit quaternion
    (child -> parent) using `flint.core.detmath` only."""
    var ang = rv.length()
    if ang < 1.0e-12:
        var qx = 0.5 * rv.x
        var qy = 0.5 * rv.y
        var qz = 0.5 * rv.z
        var inv_n = 1.0 / sqrt(qx * qx + qy * qy + qz * qz + 1.0)
        return _QuatD(qx * inv_n, qy * inv_n, qz * inv_n, inv_n)
    var half = 0.5 * ang
    var s = det_sin(half) / ang
    var c = det_cos(half)
    return _QuatD(rv.x * s, rv.y * s, rv.z * s, c)


@always_inline
def _quat_to_rotvec_d(q_in: _QuatD) -> Vec3d:
    """Converts active unit quaternion back to shortest-arc rotation vector `rv = axis * angle`
    using `flint.core.detmath` only."""
    var q = _QuatD(-q_in.x, -q_in.y, -q_in.z, -q_in.w) if q_in.w < 0.0 else q_in
    var v = Vec3d(q.x, q.y, q.z)
    var vn = v.length()
    if vn < 1.0e-12:
        return v * 2.0
    var ang = 2.0 * det_atan2(vn, q.w)
    return v * (ang / vn)


@always_inline
def _swing_twist_decompose_d(q_in: _QuatD, axis_in: Vec3d) -> Tuple[Float64, Float64, _QuatD, _QuatD]:
    """Exact `detmath`-only swing-twist decomposition `q = q_swing * q_twist` about unit `axis_in`.
    Returns `(theta_swing in [0, pi], phi_twist in [-pi, pi], q_swing, q_twist)`."""
    var q = _QuatD(-q_in.x, -q_in.y, -q_in.z, -q_in.w) if q_in.w < 0.0 else q_in
    var a = axis_in.normalized()
    var v = Vec3d(q.x, q.y, q.z)
    var proj = v.dot(a)
    var tw_n = sqrt(proj * proj + q.w * q.w)
    var qt: _QuatD
    var phi_twist: Float64
    if tw_n > 1.0e-12:
        var inv_t = 1.0 / tw_n
        qt = _QuatD(a.x * proj * inv_t, a.y * proj * inv_t, a.z * proj * inv_t, q.w * inv_t)
        phi_twist = 2.0 * det_atan2(proj, q.w)
    else:
        qt = _QuatD(0.0, 0.0, 0.0, 1.0)
        phi_twist = 0.0
    var qt_conj = _QuatD(-qt.x, -qt.y, -qt.z, qt.w)
    var qs = _quat_mul_d(q, qt_conj)
    if qs.w < 0.0:
        qs = _QuatD(-qs.x, -qs.y, -qs.z, -qs.w)
    var v_sw = Vec3d(qs.x, qs.y, qs.z)
    var theta_swing = 2.0 * det_atan2(v_sw.length(), qs.w)
    return (theta_swing, phi_twist, qs, qt)


@fieldwise_init
struct ArticulatedJointLimit(Copyable, ImplicitlyCopyable, Movable):
    """Single active unilateral joint limit constraint (`J_l . qd >= target_v`) for either a
    1-DOF revolute/prismatic joint (`dof_count == 1`) or a 3-DOF `ARTIC_JOINT_SPHERICAL`
    (`MJ_JNT_BALL`) cone/twist limit (`dof_count == 3`) solved directly inside the coupled
    Featherstone Delassus matrix alongside contacts (#040)."""
    var link_idx: Int
    var dof_idx: Int
    var sign: Float64
    var dist: Float64
    var init_v: Float64
    var target_v: Float64
    var lambda_l: Float64
    var dof_count: Int
    var jx: Float64
    var jy: Float64
    var jz: Float64


@always_inline
def _limit_row_dot(lim: ArticulatedJointLimit, vec: List[Float64], base_off: Int = 0) -> Float64:
    var off = base_off + lim.dof_idx
    if lim.dof_count == 3:
        return lim.jx * vec[off] + lim.jy * vec[off + 1] + lim.jz * vec[off + 2]
    return lim.sign * vec[off]


@always_inline
def _orthonormal_basis_d(n: Vec3d) -> Tuple[Vec3d, Vec3d]:
    var ref_v = Vec3d(1.0, 0.0, 0.0) if abs(n.x) < 0.85 else Vec3d(0.0, 1.0, 0.0)
    var t1 = n.cross(ref_v)
    var l1 = t1.length()
    if l1 > 1.0e-9:
        t1 = t1 * (1.0 / l1)
    else:
        t1 = Vec3d(0.0, 0.0, 1.0)
    var t2 = n.cross(t1).normalized()
    return (t1, t2)


struct FeatherstoneWorkspace(Copyable, Movable):
    """Reusable preallocated scratch workspace for articulated kinematics, Delassus matrix
    assembly, and iterative multi-contact PGS impulse resolution (zero per-solve allocations)."""
    var fk: List[SpatialTransform]
    var x_up: List[SpatialTransform]
    var v_links: List[SpatialVec6]
    var dv_links: List[SpatialVec6]
    var step_ext: List[SpatialVec6]
    var unit_forces: List[SpatialVec6]
    var qd_zero: List[Float64]
    var tau_zero: List[Float64]
    var dq_accum: List[Float64]
    var contacts: List[ArticulatedContact]
    # Precomputed generalized impulse responses [k * dof + d] for normal & 2 tangents
    var contact_dq_n: List[Float64]
    var contact_dq_t1: List[Float64]
    var contact_dq_t2: List[Float64]
    # Exact KxK articulated Delassus matrix G_nn[i*K + j] + tangent diagonals & initial v_rel
    var delassus_nn: List[Float64]
    var delassus_nt1: List[Float64]
    var delassus_nt2: List[Float64]
    var delassus_t1t2: List[Float64]
    var delassus_t1t1: List[Float64]
    var delassus_t2t2: List[Float64]
    var init_vn: List[Float64]
    var init_vt1: List[Float64]
    var init_vt2: List[Float64]
    # Active 1-DOF joint limits solved directly inside the coupled Delassus matrix (#040)
    var active_limits: List[ArticulatedJointLimit]
    var limit_dq: List[Float64]
    var delassus_ll: List[Float64]
    var delassus_lcn: List[Float64]
    var delassus_lct1: List[Float64]
    var delassus_lct2: List[Float64]
    var limit_rows_solved: Int
    var last_limit_count: Int
    var cand_slots: List[Int]
    var solve_count: Int
    var aba_ws_calls: Int
    # Preallocated generalized state snapshots for zero-alloc drive torque recording (#040)
    var q_prev: List[Float64]
    var qd_prev: List[Float64]
    # Impulse warm-start cache keyed by `(link_idx, link_idx_b / body_slot, ordinal)` (#040)
    var warm_prev_keys: List[Int]
    var warm_prev_imp: List[Vec3d]
    var warm_cur_keys: List[Int]
    var warm_cur_imp: List[Vec3d]
    var warm_start_hits: Int
    var warm_start_scale: Float64
    # Preallocated ABA scratch workspace (zero heap allocations in Delassus assembly & step)
    var aba_qdd: List[Float64]
    var aba_scratch: FeatherstoneAbaScratch
    var step_scratch: FeatherstoneStepScratch
    # Extended MJCF dynamics: passive springs (`stiffness`/`springref`), actuators (`gear`/`ctrlrange`),
    # fixed tendons, & 3-DOF spherical cone/twist Delassus joint limits (#040)
    var passive_springs: List[ArticPassiveSpring]
    var actuators: List[ArticActuator]
    var tendons: List[ArticTendon]
    var spherical_limits: List[ArticSphericalLimit]
    var eff_tau: List[Float64]
    var last_actuator_torques: List[Float64]
    var _saved_link_kp: List[Float64]
    var _saved_link_kd: List[Float64]

    def __init__(out self):
        self.fk = List[SpatialTransform]()
        self.x_up = List[SpatialTransform]()
        self.v_links = List[SpatialVec6]()
        self.dv_links = List[SpatialVec6]()
        self.step_ext = List[SpatialVec6]()
        self.unit_forces = List[SpatialVec6]()
        self.qd_zero = List[Float64]()
        self.tau_zero = List[Float64]()
        self.dq_accum = List[Float64]()
        self.contacts = List[ArticulatedContact]()
        self.contact_dq_n = List[Float64]()
        self.contact_dq_t1 = List[Float64]()
        self.contact_dq_t2 = List[Float64]()
        self.delassus_nn = List[Float64]()
        self.delassus_nt1 = List[Float64]()
        self.delassus_nt2 = List[Float64]()
        self.delassus_t1t2 = List[Float64]()
        self.delassus_t1t1 = List[Float64]()
        self.delassus_t2t2 = List[Float64]()
        self.init_vn = List[Float64]()
        self.init_vt1 = List[Float64]()
        self.init_vt2 = List[Float64]()
        self.active_limits = List[ArticulatedJointLimit]()
        self.limit_dq = List[Float64]()
        self.delassus_ll = List[Float64]()
        self.delassus_lcn = List[Float64]()
        self.delassus_lct1 = List[Float64]()
        self.delassus_lct2 = List[Float64]()
        self.limit_rows_solved = 0
        self.last_limit_count = 0
        self.cand_slots = List[Int]()
        self.solve_count = 0
        self.aba_ws_calls = 0
        self.q_prev = List[Float64]()
        self.qd_prev = List[Float64]()
        self.warm_prev_keys = List[Int]()
        self.warm_prev_imp = List[Vec3d]()
        self.warm_cur_keys = List[Int]()
        self.warm_cur_imp = List[Vec3d]()
        self.warm_start_hits = 0
        self.warm_start_scale = 0.85
        self.aba_qdd = List[Float64]()
        self.aba_scratch = FeatherstoneAbaScratch()
        self.step_scratch = FeatherstoneStepScratch()
        self.passive_springs = List[ArticPassiveSpring]()
        self.actuators = List[ArticActuator]()
        self.tendons = List[ArticTendon]()
        self.spherical_limits = List[ArticSphericalLimit]()
        self.eff_tau = List[Float64]()
        self.last_actuator_torques = List[Float64]()
        self._saved_link_kp = List[Float64]()
        self._saved_link_kd = List[Float64]()

    def add_passive_spring(
        mut self, link_idx: Int, dof_idx: Int, stiffness: Float64, springref: Float64 = 0.0
    ):
        if stiffness > 0.0 and dof_idx >= 0:
            self.passive_springs.append(ArticPassiveSpring(link_idx, dof_idx, stiffness, springref))

    def add_actuator(mut self, var act: ArticActuator):
        self.actuators.append(act^)
        self.last_actuator_torques.append(0.0)

    def set_actuator_ctrl(mut self, act_idx: Int, ctrl: Float64):
        if act_idx >= 0 and act_idx < len(self.actuators):
            self.actuators[act_idx].ctrl = ctrl
            self.actuators[act_idx].ctrl_active = True

    def set_actuator_ctrls(mut self, ctrls: List[Float64]):
        var n = min(len(ctrls), len(self.actuators))
        for i in range(n):
            self.actuators[i].ctrl = ctrls[i]
            self.actuators[i].ctrl_active = True

    def clear_actuator_ctrl(mut self, act_idx: Int):
        if act_idx >= 0 and act_idx < len(self.actuators):
            self.actuators[act_idx].ctrl_active = False

    def add_tendon(mut self, var td: ArticTendon):
        self.tendons.append(td^)

    def set_spherical_limit(
        mut self,
        link_idx: Int,
        swing_limit_rad: Float64,
        twist_min_rad: Float64 = -3.141592653589793,
        twist_max_rad: Float64 = 3.141592653589793,
        twist_axis: Vec3d = Vec3d(0.0, 1.0, 0.0),
        has_swing_limit: Bool = True,
        has_twist_limit: Bool = True,
    ):
        """Registers or updates cone (`swing_limit_rad`) and axial-twist (`twist_min_rad`,
        `twist_max_rad`) Delassus joint limits for a 3-DOF `ARTIC_JOINT_SPHERICAL` link (#040)."""
        var ax = twist_axis.normalized() if twist_axis.length() > 1.0e-9 else Vec3d(0.0, 1.0, 0.0)
        var tmin = min(twist_min_rad, twist_max_rad)
        var tmax = max(twist_min_rad, twist_max_rad)
        var spec = ArticSphericalLimit(
            link_idx,
            ax,
            max(0.0, swing_limit_rad),
            tmin,
            tmax,
            has_swing_limit,
            has_twist_limit,
        )
        for i in range(len(self.spherical_limits)):
            if self.spherical_limits[i].link_idx == link_idx:
                self.spherical_limits[i] = spec
                return
        self.spherical_limits.append(spec)

    def _find_spherical_limit(self, link_idx: Int) -> Int:
        for i in range(len(self.spherical_limits)):
            if self.spherical_limits[i].link_idx == link_idx:
                return i
        return -1

    def has_extended_dynamics(self) -> Bool:
        if len(self.passive_springs) > 0 or len(self.tendons) > 0:
            return True
        for i in range(len(self.actuators)):
            if self.actuators[i].ctrl_active:
                return True
        return False

    def _assemble_effective_tau(
        mut self,
        art: FeatherstoneArticulation,
        q_vec: List[Float64],
        qd_vec: List[Float64],
    ):
        _assemble_effective_tau_into(
            art, q_vec, qd_vec, self.passive_springs, self.actuators, self.tendons,
            self.eff_tau, self.last_actuator_torques,
        )

    def ensure_aba_buffers(mut self, n_links: Int, total_dof: Int):
        """Sizes all ABA scratch buffers in-place without shrinking capacity."""
        if len(self.aba_qdd) < total_dof:
            self.aba_qdd.resize(total_dof, 0.0)
        else:
            self.aba_qdd.shrink(total_dof)
        self.aba_scratch.ensure_links(n_links)

    def ensure_links_and_dofs(mut self, n_links: Int, total_dof: Int):
        if len(self.fk) < n_links:
            self.fk.resize(n_links, SpatialTransform())
            self.x_up.resize(n_links, SpatialTransform())
            self.v_links.resize(n_links, SpatialVec6())
            self.dv_links.resize(n_links, SpatialVec6())
            self.step_ext.resize(n_links, SpatialVec6())
            self.unit_forces.resize(n_links, SpatialVec6())
        else:
            self.fk.shrink(n_links)
            self.x_up.shrink(n_links)
            self.v_links.shrink(n_links)
            self.dv_links.shrink(n_links)
            self.step_ext.shrink(n_links)
            self.unit_forces.shrink(n_links)
        if len(self.qd_zero) < total_dof:
            self.qd_zero.resize(total_dof, 0.0)
            self.tau_zero.resize(total_dof, 0.0)
            self.dq_accum.resize(total_dof, 0.0)
        else:
            self.qd_zero.shrink(total_dof)
            self.tau_zero.shrink(total_dof)
            self.dq_accum.shrink(total_dof)
        self.ensure_aba_buffers(n_links, total_dof)
        for i in range(n_links):
            self.step_ext[i] = SpatialVec6()
            self.unit_forces[i] = SpatialVec6()
        for d in range(total_dof):
            self.qd_zero[d] = 0.0
            self.tau_zero[d] = 0.0
            self.dq_accum[d] = 0.0

    def save_prev_state(mut self, art: FeatherstoneArticulation):
        """Copies `art.q` and `art.qd` into reusable `q_prev`/`qd_prev` buffers with zero heap allocations."""
        var nq = len(art.q)
        if len(self.q_prev) < nq:
            self.q_prev.resize(nq, 0.0)
        else:
            self.q_prev.shrink(nq)
        for i in range(nq):
            self.q_prev[i] = art.q[i]
        var nqd = len(art.qd)
        if len(self.qd_prev) < nqd:
            self.qd_prev.resize(nqd, 0.0)
        else:
            self.qd_prev.shrink(nqd)
        for i in range(nqd):
            self.qd_prev[i] = art.qd[i]

    def clear_warm_cache(mut self):
        """Clears cached contact warm-start impulses (used on reset / rollback)."""
        self.warm_prev_keys.clear()
        self.warm_prev_imp.clear()
        self.warm_cur_keys.clear()
        self.warm_cur_imp.clear()

    def _make_warm_key(self, link_idx: Int, link_idx_b: Int, body_slot: Int) -> Int:
        var partner_tag = ((link_idx_b + 1) * 2 + 1) if link_idx_b >= 0 else ((body_slot + 1) * 2)
        var base = ((link_idx & 0xFFFF) << 36) | ((partner_tag & 0xFFFFFF) << 12)
        var ord_idx = 0
        for i in range(len(self.contacts)):
            if (
                self.contacts[i].link_idx == link_idx
                and self.contacts[i].link_idx_b == link_idx_b
                and self.contacts[i].body_slot == body_slot
            ):
                ord_idx += 1
        return base | (ord_idx & 0xFFF)

    def _aba_forward_dynamics_core(
        mut self,
        art: FeatherstoneArticulation,
        q_vec: List[Float64],
        qd_is_zero: Bool,
        qd_vec: List[Float64],
        tau_is_zero: Bool,
        tau_vec: List[Float64],
        gravity: Vec3d,
        ext_source: Int,
        ext_forces: List[SpatialVec6],
        implicit_dt: Float64,
    ):
        """Zero-allocation 3-pass O(N) Featherstone ABA writing generalized accelerations
        into `self.aba_qdd`. `ext_source`: 0=ext_forces arg, 1=self.unit_forces, 2=self.step_ext."""
        if len(art.links) == 0:
            self.ensure_aba_buffers(0, art.total_dof)
            return
        self.aba_ws_calls += 1
        if ext_source == 1:
            _run_aba_forward_dynamics_core(
                art, q_vec, qd_is_zero, qd_vec, tau_is_zero, tau_vec, gravity,
                self.unit_forces, implicit_dt, self.aba_scratch, self.aba_qdd,
            )
        elif ext_source == 2:
            _run_aba_forward_dynamics_core(
                art, q_vec, qd_is_zero, qd_vec, tau_is_zero, tau_vec, gravity,
                self.step_ext, implicit_dt, self.aba_scratch, self.aba_qdd,
            )
        else:
            _run_aba_forward_dynamics_core(
                art, q_vec, qd_is_zero, qd_vec, tau_is_zero, tau_vec, gravity,
                ext_forces, implicit_dt, self.aba_scratch, self.aba_qdd,
            )

    def aba_forward_dynamics_ws(
        mut self,
        art: FeatherstoneArticulation,
        q_vec: List[Float64],
        qd_vec: List[Float64],
        tau_vec: List[Float64],
        gravity: Vec3d = Vec3d(0.0, -9.81, 0.0),
        ext_forces: List[SpatialVec6] = List[SpatialVec6](),
        implicit_dt: Float64 = 0.0,
    ):
        """Zero-allocation Featherstone ABA forward dynamics populating `self.aba_qdd`."""
        self._aba_forward_dynamics_core(
            art, q_vec, False, qd_vec, False, tau_vec, gravity, 0, ext_forces, implicit_dt
        )

    def _aba_unit_impulse_ws(mut self, art: FeatherstoneArticulation):
        """Zero-allocation ABA unit-impulse response `M(q)^{-1} J^T` reading `self.unit_forces`."""
        self._aba_forward_dynamics_core(
            art, art.q, True, art.qd, True, art.tau, Vec3d(), 1, art.ext_forces, 0.0
        )

    def _aba_unit_torque_ws(mut self, art: FeatherstoneArticulation, dof_idx: Int, sign: Float64):
        """Zero-allocation ABA unit-generalized-impulse response `M(q)^{-1} (sign * e_dof)`
        for Delassus joint-limit rows (with `unit_forces` all zero, `qd = 0`, `gravity = 0`) (#040)."""
        self._aba_unit_limit_ws(
            art, ArticulatedJointLimit(0, dof_idx, sign, 0.0, 0.0, 0.0, 0.0, 1, sign, 0.0, 0.0)
        )

    def _limit_row_dot_ws(self, lim: ArticulatedJointLimit, vec: List[Float64], base_off: Int = 0) -> Float64:
        """Evaluates `J_l . vec` for 1-DOF (`dof_count == 1`), 3-DOF spherical (`dof_count == 3`),
        or fixed linear `ArticTendon` (`dof_count < 0`, `dof_idx == tendon_idx`) Delassus rows (#040)."""
        if lim.dof_count < 0:
            var ti = lim.dof_idx
            if ti < 0 or ti >= len(self.tendons):
                return 0.0
            ref td = self.tendons[ti]
            var s = 0.0
            var n_terms = min(len(td.dof_indices), len(td.coefs))
            var vlen = len(vec)
            for k in range(n_terms):
                var d = td.dof_indices[k]
                var idx = base_off + d
                if d >= 0 and idx < vlen:
                    s += td.coefs[k] * vec[idx]
            return lim.sign * s
        return _limit_row_dot(lim, vec, base_off)

    def _aba_unit_limit_ws(mut self, art: FeatherstoneArticulation, lim: ArticulatedJointLimit):
        """Zero-allocation ABA unit-generalized-impulse response `M(q)^{-1} J_l^T` for 1-DOF,
        3-DOF spherical cone/twist, or fixed linear `ArticTendon` Delassus limit rows (#040)."""
        var n_links = len(art.links)
        var dof = art.total_dof
        if n_links == 0 or dof == 0:
            self.ensure_aba_buffers(n_links, dof)
            return
        if len(self.tau_zero) < dof:
            self.tau_zero.resize(dof, 0.0)
        else:
            self.tau_zero.shrink(dof)
        if len(self.unit_forces) < n_links:
            self.unit_forces.resize(n_links, SpatialVec6())
        var off = lim.dof_idx
        if lim.dof_count < 0:
            var ti = lim.dof_idx
            if ti >= 0 and ti < len(self.tendons):
                ref td = self.tendons[ti]
                var n_terms = min(len(td.dof_indices), len(td.coefs))
                for k in range(n_terms):
                    var d = td.dof_indices[k]
                    if d >= 0 and d < dof:
                        self.tau_zero[d] += lim.sign * td.coefs[k]
        elif lim.dof_count == 3 and off + 2 < dof:
            self.tau_zero[off] = lim.jx
            self.tau_zero[off + 1] = lim.jy
            self.tau_zero[off + 2] = lim.jz
        else:
            self.tau_zero[off] = lim.sign
        self.aba_ws_calls += 1
        _run_aba_forward_dynamics_core(
            art, art.q, True, art.qd, False, self.tau_zero, Vec3d(),
            self.unit_forces, 0.0, self.aba_scratch, self.aba_qdd,
        )
        if lim.dof_count < 0:
            var ti = lim.dof_idx
            if ti >= 0 and ti < len(self.tendons):
                ref td = self.tendons[ti]
                var n_terms = min(len(td.dof_indices), len(td.coefs))
                for k in range(n_terms):
                    var d = td.dof_indices[k]
                    if d >= 0 and d < dof:
                        self.tau_zero[d] = 0.0
        elif lim.dof_count == 3 and off + 2 < dof:
            self.tau_zero[off] = 0.0
            self.tau_zero[off + 1] = 0.0
            self.tau_zero[off + 2] = 0.0
        else:
            self.tau_zero[off] = 0.0

    def _propagate_aba_qdd_to_dv(mut self, art: FeatherstoneArticulation):
        """Propagates `self.aba_qdd` into `self.dv_links` using cached `self.x_up`."""
        var n_links = len(art.links)
        for i in range(n_links):
            ref lk = art.links[i]
            var v_j = SpatialVec6()
            if lk.dof == 1:
                v_j = art._joint_motion_subspace_1dof(i) * self.aba_qdd[lk.q_offset]
            elif lk.dof == 3:
                var off = lk.q_offset
                v_j = SpatialVec6(
                    Vec3d(self.aba_qdd[off], self.aba_qdd[off + 1], self.aba_qdd[off + 2]),
                    Vec3d(),
                )
            elif lk.dof == 6:
                var off = lk.q_offset
                v_j = SpatialVec6(
                    Vec3d(self.aba_qdd[off], self.aba_qdd[off + 1], self.aba_qdd[off + 2]),
                    Vec3d(self.aba_qdd[off + 3], self.aba_qdd[off + 4], self.aba_qdd[off + 5]),
                )
            if lk.parent < 0:
                self.dv_links[i] = v_j
            else:
                self.dv_links[i] = self.x_up[i].apply_motion(self.dv_links[lk.parent]) + v_j

    def operational_space_inv_mass_ws(
        mut self,
        art: FeatherstoneArticulation,
        link_idx: Int,
        world_point: Vec3d,
        unit_dir: Vec3d,
    ) -> Float64:
        """Zero-allocation projected operational-space inverse effective mass
        `n^T (J M(q)^{-1} J^T) n` at `world_point` on `link_idx` along `unit_dir`."""
        var n_links = len(art.links)
        if link_idx < 0 or link_idx >= n_links or art.total_dof == 0:
            return 0.0
        if len(self.fk) != n_links:
            self.prepare_kinematics(art)
        self.unit_forces[link_idx] = SpatialVec6(world_point.cross(unit_dir), unit_dir)
        self._aba_unit_impulse_ws(art)
        self.unit_forces[link_idx] = SpatialVec6()
        self._propagate_aba_qdd_to_dv(art)
        var local_off = self.fk[link_idx].E.mul_vec(world_point - self.fk[link_idx].r)
        var dv_pt_w = art.link_point_world_velocity(link_idx, local_off, self.fk, self.dv_links)
        var inv_m = dv_pt_w.dot(unit_dir)
        if inv_m < 1.0e-8:
            return 1.0 / max(0.25, art.links[link_idx].inertia.mass)
        return inv_m

    def apply_world_impulse_ws(
        mut self,
        mut art: FeatherstoneArticulation,
        link_idx: Int,
        world_point: Vec3d,
        world_impulse: Vec3d,
    ):
        """Zero-allocation instantaneous world-frame impulse at `world_point` on `link_idx`
        (`delta_qd = M(q)^{-1} J^T j`)."""
        var n_links = len(art.links)
        if link_idx < 0 or link_idx >= n_links or art.total_dof == 0:
            return
        if len(self.unit_forces) != n_links:
            self.ensure_links_and_dofs(n_links, art.total_dof)
        self.unit_forces[link_idx] = SpatialVec6(world_point.cross(world_impulse), world_impulse)
        self._aba_unit_impulse_ws(art)
        self.unit_forces[link_idx] = SpatialVec6()
        for j in range(art.total_dof):
            art.qd[j] += self.aba_qdd[j]

    def step_articulation_ws(
        mut self,
        mut art: FeatherstoneArticulation,
        dt: Float64,
        gravity: Vec3d = Vec3d(0.0, -9.81, 0.0),
        use_step_ext: Bool = True,
        substeps: Int = 1,
        use_rk4: Bool = False,
    ):
        """Zero-allocation articulation step (semi-implicit Euler or RK4) using `FeatherstoneWorkspace`'s
        reusable ABA & RK4 scratch buffers, including passive joint springs (`stiffness`/`springref`),
        `ArticActuator` (`gear`/`ctrlrange`/`forcerange`), and `ArticTendon` linear joint couplings (#040)."""
        if art.total_dof == 0 or dt <= 0.0:
            return
        var dof = art.total_dof
        var n_sub = max(1, substeps)
        var h = dt / Float64(n_sub)
        var has_ext = self.has_extended_dynamics()
        var n_links = len(art.links)
        var suppressed_pd = False
        if has_ext:
            for ai in range(len(self.actuators)):
                if self.actuators[ai].ctrl_active and self.actuators[ai].kind != ARTIC_ACT_MOTOR:
                    suppressed_pd = True
                    break
            if suppressed_pd:
                if len(self._saved_link_kp) < n_links:
                    self._saved_link_kp.resize(n_links, 0.0)
                    self._saved_link_kd.resize(n_links, 0.0)
                else:
                    self._saved_link_kp.shrink(n_links)
                    self._saved_link_kd.shrink(n_links)
                for li in range(n_links):
                    self._saved_link_kp[li] = art.links[li].kp
                    self._saved_link_kd[li] = art.links[li].kd
                for ai in range(len(self.actuators)):
                    if self.actuators[ai].ctrl_active and self.actuators[ai].kind != ARTIC_ACT_MOTOR:
                        var lidx = self.actuators[ai].link_idx
                        if lidx >= 0 and lidx < n_links:
                            art.links[lidx].kp = 0.0
                            art.links[lidx].kd = 0.0
        if use_rk4:
            self.step_scratch.ensure_dofs(dof)
        for _ in range(n_sub):
            if use_rk4:
                for j in range(dof):
                    self.step_scratch.rk_q0[j] = art.q[j]
                    self.step_scratch.rk_qd0[j] = art.qd[j]
                self.aba_ws_calls += 1
                _run_aba_stage_ext(
                    art, self.step_scratch.rk_q0, self.step_scratch.rk_qd0,
                    has_ext, self.passive_springs, self.actuators, self.tendons,
                    self.eff_tau, self.last_actuator_torques,
                    gravity, use_step_ext, self.step_ext, 0.0,
                    self.aba_scratch, self.step_scratch.rk_k1,
                )
                for j in range(dof):
                    self.step_scratch.rk_q1[j] = self.step_scratch.rk_q0[j] + 0.5 * h * self.step_scratch.rk_qd0[j]
                    self.step_scratch.rk_qd1[j] = self.step_scratch.rk_qd0[j] + 0.5 * h * self.step_scratch.rk_k1[j]
                self.aba_ws_calls += 1
                _run_aba_stage_ext(
                    art, self.step_scratch.rk_q1, self.step_scratch.rk_qd1,
                    has_ext, self.passive_springs, self.actuators, self.tendons,
                    self.eff_tau, self.last_actuator_torques,
                    gravity, use_step_ext, self.step_ext, 0.0,
                    self.aba_scratch, self.step_scratch.rk_k2,
                )
                for j in range(dof):
                    self.step_scratch.rk_q2[j] = self.step_scratch.rk_q0[j] + 0.5 * h * self.step_scratch.rk_qd1[j]
                    self.step_scratch.rk_qd2[j] = self.step_scratch.rk_qd0[j] + 0.5 * h * self.step_scratch.rk_k2[j]
                self.aba_ws_calls += 1
                _run_aba_stage_ext(
                    art, self.step_scratch.rk_q2, self.step_scratch.rk_qd2,
                    has_ext, self.passive_springs, self.actuators, self.tendons,
                    self.eff_tau, self.last_actuator_torques,
                    gravity, use_step_ext, self.step_ext, 0.0,
                    self.aba_scratch, self.step_scratch.rk_k3,
                )
                for j in range(dof):
                    self.step_scratch.rk_q3[j] = self.step_scratch.rk_q0[j] + h * self.step_scratch.rk_qd2[j]
                    self.step_scratch.rk_qd3[j] = self.step_scratch.rk_qd0[j] + h * self.step_scratch.rk_k3[j]
                self.aba_ws_calls += 1
                _run_aba_stage_ext(
                    art, self.step_scratch.rk_q3, self.step_scratch.rk_qd3,
                    has_ext, self.passive_springs, self.actuators, self.tendons,
                    self.eff_tau, self.last_actuator_torques,
                    gravity, use_step_ext, self.step_ext, 0.0,
                    self.aba_scratch, self.step_scratch.rk_k4,
                )
                for j in range(dof):
                    art.q[j] = self.step_scratch.rk_q0[j] + (h / 6.0) * (
                        self.step_scratch.rk_qd0[j]
                        + 2.0 * self.step_scratch.rk_qd1[j]
                        + 2.0 * self.step_scratch.rk_qd2[j]
                        + self.step_scratch.rk_qd3[j]
                    )
                    art.qd[j] = self.step_scratch.rk_qd0[j] + (h / 6.0) * (
                        self.step_scratch.rk_k1[j]
                        + 2.0 * self.step_scratch.rk_k2[j]
                        + 2.0 * self.step_scratch.rk_k3[j]
                        + self.step_scratch.rk_k4[j]
                    )
                    art.qdd[j] = self.step_scratch.rk_k1[j]
                _ = self.solve_joint_limits_delassus(art, h, 8)
            else:
                self.aba_ws_calls += 1
                _run_aba_stage_ext(
                    art, art.q, art.qd,
                    has_ext, self.passive_springs, self.actuators, self.tendons,
                    self.eff_tau, self.last_actuator_torques,
                    gravity, use_step_ext, self.step_ext, h,
                    self.aba_scratch, self.aba_qdd,
                )
                for j in range(dof):
                    var qdd_j = self.aba_qdd[j]
                    art.qdd[j] = qdd_j
                    art.qd[j] += qdd_j * h
                # Resolve active 1-DOF joint limits inside the Delassus matrix G_LL = J_L M(q)^{-1} J_L^T
                # BEFORE integrating q (eliminating post-hoc velocity-clamping energy drift, #040)
                _ = self.solve_joint_limits_delassus(art, h, 8)
                art._integrate_q_inplace(h)
            for i in range(n_links):
                ref lk = art.links[i]
                if lk.has_limits and lk.dof == 1:
                    var off = lk.q_offset
                    if art.q[off] < lk.q_min:
                        art.q[off] = lk.q_min
                    elif art.q[off] > lk.q_max:
                        art.q[off] = lk.q_max
                elif lk.joint_type == ARTIC_JOINT_SPHERICAL and lk.dof == 3:
                    self._project_spherical_link_q(art, i)
        if suppressed_pd:
            for li in range(n_links):
                art.links[li].kp = self._saved_link_kp[li]
                art.links[li].kd = self._saved_link_kd[li]

    def prepare_kinematics(mut self, art: FeatherstoneArticulation):
        """Computes `x_up`, `fk`, and `v_links` in-place with zero heap allocations."""
        var n_links = len(art.links)
        self.ensure_links_and_dofs(n_links, art.total_dof)
        for li in range(min(n_links, len(art.ext_forces))):
            self.step_ext[li] = art.ext_forces[li]
        var X_base = SpatialTransform(art.base_rot, art.base_pos)
        for i in range(n_links):
            ref lk = art.links[i]
            var X_j = art._joint_transform(i, art.q)
            var X_u = lk.parent_to_joint.compose(X_j)
            self.x_up[i] = X_u
            if lk.parent < 0:
                self.fk[i] = X_base.compose(X_u)
            else:
                self.fk[i] = self.fk[lk.parent].compose(X_u)
        self.refresh_velocities(art)
        self.contacts.clear()

    def refresh_velocities(mut self, art: FeatherstoneArticulation):
        """Updates `self.v_links` in-place from `art.qd` and cached `self.x_up`."""
        var n_links = len(art.links)
        for i in range(n_links):
            ref lk = art.links[i]
            var v_j = SpatialVec6()
            if lk.dof == 1:
                v_j = art._joint_motion_subspace_1dof(i) * art.qd[lk.q_offset]
            elif lk.dof == 3:
                var off = lk.q_offset
                v_j = SpatialVec6(Vec3d(art.qd[off], art.qd[off + 1], art.qd[off + 2]), Vec3d())
            elif lk.dof == 6:
                var off = lk.q_offset
                v_j = SpatialVec6(
                    Vec3d(art.qd[off], art.qd[off + 1], art.qd[off + 2]),
                    Vec3d(art.qd[off + 3], art.qd[off + 4], art.qd[off + 5]),
                )
            if lk.parent < 0:
                self.v_links[i] = v_j
            else:
                self.v_links[i] = self.x_up[i].apply_motion(self.v_links[lk.parent]) + v_j

    def _propagate_dq_to_dv(mut self, art: FeatherstoneArticulation, channel: Int, offset: Int):
        var n_links = len(art.links)
        for i in range(n_links):
            ref lk = art.links[i]
            var v_j = SpatialVec6()
            if lk.dof == 1:
                var val = (
                    self.contact_dq_n[offset + lk.q_offset]
                    if channel == 0
                    else (self.contact_dq_t1[offset + lk.q_offset] if channel == 1 else self.contact_dq_t2[offset + lk.q_offset])
                )
                v_j = art._joint_motion_subspace_1dof(i) * val
            elif lk.dof == 3:
                var off = offset + lk.q_offset
                if channel == 0:
                    v_j = SpatialVec6(Vec3d(self.contact_dq_n[off], self.contact_dq_n[off + 1], self.contact_dq_n[off + 2]), Vec3d())
                elif channel == 1:
                    v_j = SpatialVec6(Vec3d(self.contact_dq_t1[off], self.contact_dq_t1[off + 1], self.contact_dq_t1[off + 2]), Vec3d())
                else:
                    v_j = SpatialVec6(Vec3d(self.contact_dq_t2[off], self.contact_dq_t2[off + 1], self.contact_dq_t2[off + 2]), Vec3d())
            elif lk.dof == 6:
                var off = offset + lk.q_offset
                if channel == 0:
                    v_j = SpatialVec6(
                        Vec3d(self.contact_dq_n[off], self.contact_dq_n[off + 1], self.contact_dq_n[off + 2]),
                        Vec3d(self.contact_dq_n[off + 3], self.contact_dq_n[off + 4], self.contact_dq_n[off + 5]),
                    )
                elif channel == 1:
                    v_j = SpatialVec6(
                        Vec3d(self.contact_dq_t1[off], self.contact_dq_t1[off + 1], self.contact_dq_t1[off + 2]),
                        Vec3d(self.contact_dq_t1[off + 3], self.contact_dq_t1[off + 4], self.contact_dq_t1[off + 5]),
                    )
                else:
                    v_j = SpatialVec6(
                        Vec3d(self.contact_dq_t2[off], self.contact_dq_t2[off + 1], self.contact_dq_t2[off + 2]),
                        Vec3d(self.contact_dq_t2[off + 3], self.contact_dq_t2[off + 4], self.contact_dq_t2[off + 5]),
                    )
            if lk.parent < 0:
                self.dv_links[i] = v_j
            else:
                self.dv_links[i] = self.x_up[i].apply_motion(self.dv_links[lk.parent]) + v_j

    def add_contact(
        mut self,
        link_idx: Int,
        body_slot: Int,
        b_is_static: Bool,
        b_inv_mass: Float64,
        point_w: Vec3d,
        normal_out: Vec3d,
        depth: Float64,
        friction: Float64,
        restitution: Float64,
        b_arm: Vec3,
        b_vel: Vec3d,
        b_inv_eff_n: Float64,
        b_inv_eff_t1: Float64,
        b_inv_eff_t2: Float64,
        inv_pt_weight: Float64 = 1.0,
    ):
        var local_p = self.fk[link_idx].E.mul_vec(point_w - self.fk[link_idx].r)
        var basis = _orthonormal_basis_d(normal_out)
        var wkey = self._make_warm_key(link_idx, -1, body_slot)
        self.contacts.append(
            ArticulatedContact(
                link_idx=link_idx,
                link_idx_b=-1,
                body_slot=body_slot,
                b_is_static=b_is_static,
                b_inv_mass=b_inv_mass,
                point_w=point_w,
                point_local=local_p,
                point_local_b=Vec3d(),
                normal_out=normal_out,
                t1=basis[0],
                t2=basis[1],
                depth=depth,
                friction=friction,
                restitution=restitution,
                b_arm=b_arm,
                b_vel=b_vel,
                b_inv_eff_n=b_inv_eff_n,
                b_inv_eff_t1=b_inv_eff_t1,
                b_inv_eff_t2=b_inv_eff_t2,
                lambda_n=0.0,
                lambda_t1=0.0,
                lambda_t2=0.0,
                inv_pt_weight=inv_pt_weight,
                warm_key=wkey,
            )
        )

    def add_self_contact(
        mut self,
        link_idx_a: Int,
        link_idx_b: Int,
        point_w: Vec3d,
        normal_a: Vec3d,
        depth: Float64,
        friction: Float64,
        restitution: Float64,
        inv_pt_weight: Float64 = 1.0,
    ):
        """Appends a bilateral link-vs-link self-collision contact (`J_a - J_b`) solved directly
        inside the coupled Delassus matrix alongside all world contacts (#040)."""
        var local_a = self.fk[link_idx_a].E.mul_vec(point_w - self.fk[link_idx_a].r)
        var local_b = self.fk[link_idx_b].E.mul_vec(point_w - self.fk[link_idx_b].r)
        var basis = _orthonormal_basis_d(normal_a)
        var wkey = self._make_warm_key(link_idx_a, link_idx_b, -1)
        self.contacts.append(
            ArticulatedContact(
                link_idx=link_idx_a,
                link_idx_b=link_idx_b,
                body_slot=-1,
                b_is_static=True,
                b_inv_mass=0.0,
                point_w=point_w,
                point_local=local_a,
                point_local_b=local_b,
                normal_out=normal_a,
                t1=basis[0],
                t2=basis[1],
                depth=depth,
                friction=friction,
                restitution=restitution,
                b_arm=Vec3(),
                b_vel=Vec3d(),
                b_inv_eff_n=0.0,
                b_inv_eff_t1=0.0,
                b_inv_eff_t2=0.0,
                lambda_n=0.0,
                lambda_t1=0.0,
                lambda_t2=0.0,
                inv_pt_weight=inv_pt_weight,
                warm_key=wkey,
            )
        )

    def _ensure_contact_buffers(mut self, k: Int, dof: Int):
        var kd = k * dof
        var kk = k * k
        if len(self.contact_dq_n) < kd:
            self.contact_dq_n.resize(kd, 0.0)
            self.contact_dq_t1.resize(kd, 0.0)
            self.contact_dq_t2.resize(kd, 0.0)
        else:
            self.contact_dq_n.shrink(kd)
            self.contact_dq_t1.shrink(kd)
            self.contact_dq_t2.shrink(kd)
        if len(self.delassus_nn) < kk:
            self.delassus_nn.resize(kk, 0.0)
            self.delassus_nt1.resize(kk, 0.0)
            self.delassus_nt2.resize(kk, 0.0)
        else:
            self.delassus_nn.shrink(kk)
            self.delassus_nt1.shrink(kk)
            self.delassus_nt2.shrink(kk)
        self.delassus_t1t1.resize(kk, 0.0)
        self.delassus_t1t2.resize(kk, 0.0)
        self.delassus_t2t2.resize(kk, 0.0)
        if len(self.init_vn) < k:
            self.init_vn.resize(k, 0.0)
            self.init_vt1.resize(k, 0.0)
            self.init_vt2.resize(k, 0.0)
        else:
            self.init_vn.shrink(k)
            self.init_vt1.shrink(k)
            self.init_vt2.shrink(k)

    def _ensure_limit_buffers(mut self, l_cnt: Int, k: Int, dof: Int):
        var ld = l_cnt * dof
        var ll = l_cnt * l_cnt
        var lk = l_cnt * k
        if len(self.limit_dq) < ld:
            self.limit_dq.resize(ld, 0.0)
        else:
            self.limit_dq.shrink(ld)
        if len(self.delassus_ll) < ll:
            self.delassus_ll.resize(ll, 0.0)
        else:
            self.delassus_ll.shrink(ll)
        if len(self.delassus_lcn) < lk:
            self.delassus_lcn.resize(lk, 0.0)
            self.delassus_lct1.resize(lk, 0.0)
            self.delassus_lct2.resize(lk, 0.0)
        else:
            self.delassus_lcn.shrink(lk)
            self.delassus_lct1.shrink(lk)
            self.delassus_lct2.shrink(lk)

    def _resolve_spherical_limit_spec(
        self, art: FeatherstoneArticulation, link_idx: Int
    ) -> Tuple[Bool, ArticSphericalLimit]:
        """Returns `(has_limit, ArticSphericalLimit)` for a 3-DOF spherical link from either an
        explicit workspace `set_spherical_limit` registration or an MJCF `limited=true` ball joint."""
        var s_idx = self._find_spherical_limit(link_idx)
        if s_idx >= 0:
            var sp = self.spherical_limits[s_idx]
            return (sp.has_swing_limit or sp.has_twist_limit, sp)
        ref lk = art.links[link_idx]
        if lk.has_limits:
            var cone_lim = lk.q_max if lk.q_max > 0.0 else max(abs(lk.q_min), abs(lk.q_max))
            var ax = lk.axis.normalized() if lk.axis.length() > 1.0e-9 else Vec3d(0.0, 1.0, 0.0)
            return (True, ArticSphericalLimit(link_idx, ax, cone_lim, -cone_lim, cone_lim, True, True))
        return (False, ArticSphericalLimit(link_idx, Vec3d(0.0, 1.0, 0.0), 3.141592653589793, -3.141592653589793, 3.141592653589793, False, False))

    def _project_spherical_link_q(self, mut art: FeatherstoneArticulation, link_idx: Int):
        """Positional swing-twist projection onto `[0, swing_limit_rad]` x `[twist_min_rad, twist_max_rad]`
        after q-integration (eliminates drift without injecting kinetic energy, #040)."""
        var spec_res = self._resolve_spherical_limit_spec(art, link_idx)
        if not spec_res[0]:
            return
        var sp = spec_res[1]
        var off = art.links[link_idx].q_offset
        if off + 2 >= len(art.q):
            return
        var rv = Vec3d(art.q[off], art.q[off + 1], art.q[off + 2])
        var q = _rotvec_to_quat_d(rv)
        var st = _swing_twist_decompose_d(q, sp.twist_axis)
        var theta_sw = st[0]
        var phi_tw = st[1]
        var qs = st[2]
        var qt = st[3]
        var changed = False
        if sp.has_swing_limit and theta_sw > sp.swing_limit_rad + 1.0e-12:
            var v_sw = Vec3d(qs.x, qs.y, qs.z)
            var v_len = v_sw.length()
            if v_len > 1.0e-12:
                var half_cl = 0.5 * sp.swing_limit_rad
                var s_cl = det_sin(half_cl) / v_len
                qs = _QuatD(v_sw.x * s_cl, v_sw.y * s_cl, v_sw.z * s_cl, det_cos(half_cl))
            else:
                qs = _QuatD(0.0, 0.0, 0.0, 1.0)
            changed = True
        if sp.has_twist_limit and (phi_tw < sp.twist_min_rad - 1.0e-12 or phi_tw > sp.twist_max_rad + 1.0e-12):
            var phi_cl = max(sp.twist_min_rad, min(sp.twist_max_rad, phi_tw))
            var half_tw = 0.5 * phi_cl
            var s_tw = det_sin(half_tw)
            var a = sp.twist_axis
            qt = _QuatD(a.x * s_tw, a.y * s_tw, a.z * s_tw, det_cos(half_tw))
            changed = True
        if changed:
            var q_cl = _quat_mul_d(qs, qt)
            var rv_cl = _quat_to_rotvec_d(q_cl)
            art.q[off] = rv_cl.x
            art.q[off + 1] = rv_cl.y
            art.q[off + 2] = rv_cl.z

    def _collect_active_joint_limits(mut self, art: FeatherstoneArticulation, safe_h: Float64) -> Int:
        """Collects all currently violated or speculatively-crossed (within `safe_h`) 1-DOF and
        3-DOF `ARTIC_JOINT_SPHERICAL` (`MJ_JNT_BALL`) swing-cone / axial-twist joint limits into
        `self.active_limits` for coupled passive Delassus resolution (#040)."""
        self.active_limits.clear()
        var n_links = len(art.links)
        for i in range(n_links):
            ref lk = art.links[i]
            if lk.dof == 1:
                if not lk.has_limits:
                    continue
                var off = lk.q_offset
                var qi = art.q[off]
                var qdi = art.qd[off]
                var dist_lo = qi - lk.q_min
                if dist_lo < 0.0 or (dist_lo + safe_h * qdi) < 0.0:
                    var tv_lo = (-dist_lo / safe_h) if dist_lo >= 0.0 else (0.20 * (-dist_lo) / safe_h)
                    self.active_limits.append(ArticulatedJointLimit(i, off, 1.0, dist_lo, qdi, tv_lo, 0.0, 1, 1.0, 0.0, 0.0))
                var dist_hi = lk.q_max - qi
                if dist_hi < 0.0 or (dist_hi - safe_h * qdi) < 0.0:
                    var tv_hi = (-dist_hi / safe_h) if dist_hi >= 0.0 else (0.20 * (-dist_hi) / safe_h)
                    self.active_limits.append(ArticulatedJointLimit(i, off, -1.0, dist_hi, -qdi, tv_hi, 0.0, 1, -1.0, 0.0, 0.0))
            elif lk.joint_type == ARTIC_JOINT_SPHERICAL and lk.dof == 3:
                var spec_res = self._resolve_spherical_limit_spec(art, i)
                if not spec_res[0]:
                    continue
                var sp = spec_res[1]
                var off = lk.q_offset
                if off + 2 >= art.total_dof:
                    continue
                var rv = Vec3d(art.q[off], art.q[off + 1], art.q[off + 2])
                var w = Vec3d(art.qd[off], art.qd[off + 1], art.qd[off + 2])
                var q_rel = _rotvec_to_quat_d(rv)
                if q_rel.w < 0.0:
                    q_rel = _QuatD(-q_rel.x, -q_rel.y, -q_rel.z, -q_rel.w)
                var a = sp.twist_axis.normalized()
                var st = _swing_twist_decompose_d(q_rel, a)
                var theta_sw = st[0]
                var phi_tw = st[1]

                # 1. Swing-cone unilateral Delassus row: `theta_sw <= swing_limit_rad`
                if sp.has_swing_limit:
                    var u_child = _quat_rot_conj_d(q_rel, a)
                    var cone_dir = a.cross(u_child)
                    var cone_len = cone_dir.length()
                    var j_cone = Vec3d()
                    if cone_len > 1.0e-9:
                        j_cone = cone_dir * (1.0 / cone_len)
                    else:
                        var w_perp = w - a * w.dot(a)
                        var wp_len = w_perp.length()
                        if wp_len > 1.0e-9:
                            j_cone = w_perp * (-1.0 / wp_len)
                    if j_cone.dot(j_cone) > 0.5:
                        var dist_sw = sp.swing_limit_rad - theta_sw
                        var v_sw = j_cone.dot(w)
                        if (dist_sw < 0.0 and v_sw < 0.0) or (dist_sw >= 0.0 and (dist_sw + safe_h * v_sw) < 0.0):
                            # Strictly passive target velocity (`tv <= 0.0` => dKE <= 0 always)
                            var tv_sw = (-dist_sw / safe_h) if dist_sw >= 0.0 else 0.0
                            self.active_limits.append(
                                ArticulatedJointLimit(i, off, 1.0, dist_sw, v_sw, tv_sw, 0.0, 3, j_cone.x, j_cone.y, j_cone.z)
                            )

                # 2. Axial-twist unilateral Delassus rows: `twist_min_rad <= phi_tw <= twist_max_rad`
                if sp.has_twist_limit:
                    var qv = Vec3d(q_rel.x, q_rel.y, q_rel.z)
                    var proj = qv.dot(a)
                    var denom_tw = q_rel.w * q_rel.w + proj * proj
                    var j_tw = (
                        (a * (q_rel.w * q_rel.w) + a.cross(qv) * q_rel.w + qv * proj) * (1.0 / denom_tw)
                        if denom_tw > 1.0e-6
                        else a
                    )
                    var v_tw = j_tw.dot(w)
                    var dist_tw_lo = phi_tw - sp.twist_min_rad
                    if (dist_tw_lo < 0.0 and v_tw < 0.0) or (dist_tw_lo >= 0.0 and (dist_tw_lo + safe_h * v_tw) < 0.0):
                        var tv_tw_lo = (-dist_tw_lo / safe_h) if dist_tw_lo >= 0.0 else 0.0
                        self.active_limits.append(
                            ArticulatedJointLimit(i, off, 1.0, dist_tw_lo, v_tw, tv_tw_lo, 0.0, 3, j_tw.x, j_tw.y, j_tw.z)
                        )
                    var dist_tw_hi = sp.twist_max_rad - phi_tw
                    var v_tw_hi = -v_tw
                    if (dist_tw_hi < 0.0 and v_tw_hi < 0.0) or (dist_tw_hi >= 0.0 and (dist_tw_hi + safe_h * v_tw_hi) < 0.0):
                        var tv_tw_hi = (-dist_tw_hi / safe_h) if dist_tw_hi >= 0.0 else 0.0
                        self.active_limits.append(
                            ArticulatedJointLimit(i, off, -1.0, dist_tw_hi, v_tw_hi, tv_tw_hi, 0.0, 3, -j_tw.x, -j_tw.y, -j_tw.z)
                        )

        # 3. Unilateral Delassus range limits for fixed linear `ArticTendon`s (`lower <= L <= upper`, #040)
        var n_tendons = len(self.tendons)
        for ti in range(n_tendons):
            ref td = self.tendons[ti]
            if not td.limited or td.upper < td.lower:
                continue
            var n_terms = min(len(td.dof_indices), len(td.coefs))
            var j_norm2 = 0.0
            var first_link = -1
            for k in range(n_terms):
                var d = td.dof_indices[k]
                if d >= 0 and d < art.total_dof:
                    j_norm2 += td.coefs[k] * td.coefs[k]
                    if first_link < 0 and k < len(td.link_indices):
                        var li_k = td.link_indices[k]
                        if li_k >= 0 and li_k < n_links:
                            first_link = li_k
            if j_norm2 <= 1.0e-12:
                continue
            var L = td.length(art.q)
            var Ld = td.velocity(art.qd)
            # Lower range limit: L >= td.lower => J_lo = +sum_k coef_k * e_{q_k}, strictly passive tv <= 0
            var dist_lo = L - td.lower
            if (dist_lo < 0.0 and Ld < 0.0) or (dist_lo >= 0.0 and (dist_lo + safe_h * Ld) < 0.0):
                var tv_lo = (-dist_lo / safe_h) if dist_lo >= 0.0 else 0.0
                self.active_limits.append(
                    ArticulatedJointLimit(first_link, ti, 1.0, dist_lo, Ld, tv_lo, 0.0, -1, 0.0, 0.0, 0.0)
                )
            # Upper range limit: L <= td.upper => J_hi = -sum_k coef_k * e_{q_k}, strictly passive tv <= 0
            var dist_hi = td.upper - L
            var v_hi = -Ld
            if (dist_hi < 0.0 and v_hi < 0.0) or (dist_hi >= 0.0 and (dist_hi + safe_h * v_hi) < 0.0):
                var tv_hi = (-dist_hi / safe_h) if dist_hi >= 0.0 else 0.0
                self.active_limits.append(
                    ArticulatedJointLimit(first_link, ti, -1.0, dist_hi, v_hi, tv_hi, 0.0, -1, 0.0, 0.0, 0.0)
                )
        return len(self.active_limits)

    def solve_joint_limits_delassus(
        mut self,
        mut art: FeatherstoneArticulation,
        sub_h: Float64,
        pgs_iters: Int = 8,
    ) -> Int:
        """Assembles the exact active joint-limit Delassus block `G_LL = J_L M(q)^{-1} J_L^T`
        via zero-alloc ABA unit-torque responses (for both 1-DOF and 3-DOF spherical cone/twist
        limits), runs unilateral PGS (`lambda_l >= 0`), and applies coupled
        `delta_qd = M(q)^{-1} J_L^T lambda_L` to ALL DOFs without disturbing contact buffers (#040)."""
        var dof = art.total_dof
        if dof == 0 or len(art.links) == 0:
            return 0
        var safe_h = max(1.0e-4, sub_h)
        var l_cnt = self._collect_active_joint_limits(art, safe_h)
        if l_cnt == 0:
            return 0
        if len(self.dq_accum) < dof:
            self.dq_accum.resize(dof, 0.0)
        else:
            self.dq_accum.shrink(dof)
        for d in range(dof):
            self.dq_accum[d] = 0.0
        self._ensure_limit_buffers(l_cnt, 0, dof)
        for l in range(l_cnt):
            var lim_l = self.active_limits[l]
            self._aba_unit_limit_ws(art, lim_l)
            var base = l * dof
            for d in range(dof):
                self.limit_dq[base + d] = self.aba_qdd[d]
            for r in range(l_cnt):
                var g_rl = self._limit_row_dot_ws(self.active_limits[r], self.aba_qdd)
                if r == l and g_rl < 1.0e-8:
                    var r_li = self.active_limits[r].link_idx
                    g_rl = (1.0 / max(0.05, art.links[r_li].inertia.mass)) if (r_li >= 0 and r_li < len(art.links)) else 1.0
                self.delassus_ll[r * l_cnt + l] = g_rl

        var n_iters = max(1, pgs_iters)
        for _ in range(n_iters):
            for l in range(l_cnt):
                var diag_l = max(1.0e-7, self.delassus_ll[l * l_cnt + l])
                var vl_cur = self.active_limits[l].init_v
                for m in range(l_cnt):
                    vl_cur += self.delassus_ll[l * l_cnt + m] * self.active_limits[m].lambda_l
                var new_ll = max(0.0, self.active_limits[l].lambda_l + (self.active_limits[l].target_v - vl_cur) / diag_l)
                self.active_limits[l].lambda_l = new_ll

        for l in range(l_cnt):
            var ll = self.active_limits[l].lambda_l
            if ll > 0.0:
                var base = l * dof
                for d in range(dof):
                    self.dq_accum[d] += self.limit_dq[base + d] * ll
        for d in range(dof):
            art.qd[d] += self.dq_accum[d]
        if len(self.x_up) == len(art.links):
            self.refresh_velocities(art)
        self.limit_rows_solved += l_cnt
        self.last_limit_count = l_cnt
        return l_cnt

    def solve_contacts_delassus(
        mut self,
        mut art: FeatherstoneArticulation,
        sub_h: Float64,
        pgs_iters: Int = 8,
    ) -> Int:
        """Computes the coupled articulated Delassus matrix `G = J M(q)^{-1} J^T + W_body` once
        for all `K` collected contacts (including bilateral `J_a - J_b` self-collisions) AND all
        `L` active 1-DOF joint-limit rows (`G_cc`, `G_cL`, `G_Lc`, `G_LL`), warm-starts contact
        impulses from the previous substep cache keyed by `(link_idx, link_idx_b / body_slot)`,
        runs `pgs_iters` coupled Projected Gauss-Seidel normal + Coulomb friction + joint-limit
        impulse sweeps, updates `art.qd` & `self.v_links` in-place, and accumulates stabilization
        wrenches into `self.step_ext`. Returns the number of solved contacts `K` (#040)."""
        # The bias and the support wrench must use the same penetration
        # tolerance. Otherwise a resting point receives a force proportional
        # to 1/h² even while its position is inside the solver's slop.
        comptime contact_slop: Float64 = 0.002
        var k = len(self.contacts)
        var dof = art.total_dof
        var safe_h = max(1.0e-4, sub_h)
        if dof == 0:
            self.warm_prev_keys.clear()
            self.warm_prev_imp.clear()
            self.last_limit_count = 0
            return 0
        var l_cnt = self._collect_active_joint_limits(art, safe_h)
        if k == 0 and l_cnt == 0:
            self.warm_prev_keys.clear()
            self.warm_prev_imp.clear()
            self.last_limit_count = 0
            return 0
        var n_links = len(art.links)
        if len(self.dq_accum) < dof:
            self.dq_accum.resize(dof, 0.0)
        else:
            self.dq_accum.shrink(dof)
        for d in range(dof):
            self.dq_accum[d] = 0.0
        if k > 0:
            self._ensure_contact_buffers(k, dof)
        if l_cnt > 0:
            self._ensure_limit_buffers(l_cnt, k, dof)

        # 1. Compute unit-impulse ABA responses M(q)^{-1} J_c^T ONCE per contact step
        for c in range(k):
            var li = self.contacts[c].link_idx
            var lib = self.contacts[c].link_idx_b
            var pw = self.contacts[c].point_w
            var n_out = self.contacts[c].normal_out
            var t1 = self.contacts[c].t1
            var t2 = self.contacts[c].t2
            var inv_m_fallback = 1.0 / max(0.25, art.links[li].inertia.mass)
            if lib >= 0 and lib < n_links:
                inv_m_fallback += 1.0 / max(0.25, art.links[lib].inertia.mass)

            # Initial relative velocity at contact c (bilateral v_a - v_b for self-collision)
            var v_link = art.link_point_world_velocity(li, self.contacts[c].point_local, self.fk, self.v_links)
            var v_b = (
                art.link_point_world_velocity(lib, self.contacts[c].point_local_b, self.fk, self.v_links)
                if lib >= 0
                else self.contacts[c].b_vel
            )
            var v_rel = v_link - v_b
            self.init_vn[c] = v_rel.dot(n_out)
            self.init_vt1[c] = v_rel.dot(t1)
            self.init_vt2[c] = v_rel.dot(t2)

            # Normal bilateral unit test-impulse response (J_a - J_b)^T (zero-alloc ABA scratch)
            self.unit_forces[li] = SpatialVec6(pw.cross(n_out), n_out)
            if lib >= 0:
                self.unit_forces[lib] = SpatialVec6(pw.cross(-n_out), -n_out)
            self._aba_unit_impulse_ws(art)
            for d in range(dof):
                self.contact_dq_n[c * dof + d] = self.aba_qdd[d]
            self._propagate_dq_to_dv(art, 0, c * dof)
            for r in range(k):
                var r_li = self.contacts[r].link_idx
                var r_lib = self.contacts[r].link_idx_b
                var dv_r = art.link_point_world_velocity(r_li, self.contacts[r].point_local, self.fk, self.dv_links)
                if r_lib >= 0:
                    dv_r = dv_r - art.link_point_world_velocity(r_lib, self.contacts[r].point_local_b, self.fk, self.dv_links)
                var g_rn = dv_r.dot(self.contacts[r].normal_out)
                if r == c:
                    if g_rn < 1.0e-8:
                        g_rn = inv_m_fallback
                    g_rn += self.contacts[r].b_inv_eff_n
                self.delassus_nn[r * k + c] = g_rn

            # Tangent-1 bilateral unit test-impulse response
            self.unit_forces[li] = SpatialVec6(pw.cross(t1), t1)
            if lib >= 0:
                self.unit_forces[lib] = SpatialVec6(pw.cross(-t1), -t1)
            self._aba_unit_impulse_ws(art)
            for d in range(dof):
                self.contact_dq_t1[c * dof + d] = self.aba_qdd[d]
            self._propagate_dq_to_dv(art, 1, c * dof)
            for r in range(k):
                var r_li = self.contacts[r].link_idx
                var r_lib = self.contacts[r].link_idx_b
                var dv_r = art.link_point_world_velocity(r_li, self.contacts[r].point_local, self.fk, self.dv_links)
                if r_lib >= 0:
                    dv_r = dv_r - art.link_point_world_velocity(r_lib, self.contacts[r].point_local_b, self.fk, self.dv_links)
                self.delassus_nt1[r * k + c] = dv_r.dot(self.contacts[r].normal_out)
                var g_t1 = dv_r.dot(self.contacts[r].t1)
                if r == c:
                    if g_t1 < 1.0e-8:
                        g_t1 = inv_m_fallback
                    g_t1 += self.contacts[c].b_inv_eff_t1
                self.delassus_t1t1[r * k + c] = g_t1

            # Tangent-2 bilateral unit test-impulse response
            self.unit_forces[li] = SpatialVec6(pw.cross(t2), t2)
            if lib >= 0:
                self.unit_forces[lib] = SpatialVec6(pw.cross(-t2), -t2)
            self._aba_unit_impulse_ws(art)
            for d in range(dof):
                self.contact_dq_t2[c * dof + d] = self.aba_qdd[d]
            self._propagate_dq_to_dv(art, 2, c * dof)
            for r in range(k):
                var r_li = self.contacts[r].link_idx
                var r_lib = self.contacts[r].link_idx_b
                var dv_r = art.link_point_world_velocity(r_li, self.contacts[r].point_local, self.fk, self.dv_links)
                if r_lib >= 0:
                    dv_r = dv_r - art.link_point_world_velocity(r_lib, self.contacts[r].point_local_b, self.fk, self.dv_links)
                self.delassus_nt2[r * k + c] = dv_r.dot(self.contacts[r].normal_out)
                var g_t2 = dv_r.dot(self.contacts[r].t2)
                if r == c:
                    if g_t2 < 1.0e-8:
                        g_t2 = inv_m_fallback
                    g_t2 += self.contacts[c].b_inv_eff_t2
                self.delassus_t2t2[r * k + c] = g_t2
                self.delassus_t1t2[r * k + c] = dv_r.dot(self.contacts[r].t1)

            self.unit_forces[li] = SpatialVec6()
            if lib >= 0:
                self.unit_forces[lib] = SpatialVec6()

        # 1.25. Assemble active joint-limit Delassus rows G_LL and symmetric cross-blocks G_Lc = G_cL^T (#040)
        for l in range(l_cnt):
            var lim_l = self.active_limits[l]
            self._aba_unit_limit_ws(art, lim_l)
            var base_l = l * dof
            for d in range(dof):
                self.limit_dq[base_l + d] = self.aba_qdd[d]
            for r in range(l_cnt):
                var g_rl = self._limit_row_dot_ws(self.active_limits[r], self.aba_qdd)
                if r == l and g_rl < 1.0e-8:
                    var r_li = self.active_limits[r].link_idx
                    g_rl = (1.0 / max(0.05, art.links[r_li].inertia.mass)) if (r_li >= 0 and r_li < len(art.links)) else 1.0
                self.delassus_ll[r * l_cnt + l] = g_rl
            # Exact symmetry: (J_c M^{-1} J_l^T)[c, l] == (J_l M^{-1} J_c^T)[l, c] == J_l . contact_dq[c]
            for c in range(k):
                self.delassus_lcn[l * k + c] = self._limit_row_dot_ws(lim_l, self.contact_dq_n, c * dof)
                self.delassus_lct1[l * k + c] = self._limit_row_dot_ws(lim_l, self.contact_dq_t1, c * dof)
                self.delassus_lct2[l * k + c] = self._limit_row_dot_ws(lim_l, self.contact_dq_t2, c * dof)

        # 1.5. Warm-start PGS impulses from previous substep cache keyed by `(link_idx, link_idx_b / body_slot)`
        var n_prev_warm = len(self.warm_prev_keys)
        if k > 0 and n_prev_warm > 0 and self.warm_start_scale > 0.0:
            for c in range(k):
                var wkey = self.contacts[c].warm_key
                for wi in range(n_prev_warm):
                    if self.warm_prev_keys[wi] == wkey:
                        var j_prev = self.warm_prev_imp[wi] * self.warm_start_scale
                        var ln0 = max(0.0, j_prev.dot(self.contacts[c].normal_out))
                        var lt1_0 = j_prev.dot(self.contacts[c].t1)
                        var lt2_0 = j_prev.dot(self.contacts[c].t2)
                        var mu0 = self.contacts[c].friction
                        if mu0 > 0.0 and ln0 > 0.0:
                            var max_lt0 = mu0 * ln0
                            var lt_n0 = sqrt(lt1_0 * lt1_0 + lt2_0 * lt2_0)
                            if lt_n0 > max_lt0 and lt_n0 > 1.0e-12:
                                var s0 = max_lt0 / lt_n0
                                lt1_0 *= s0
                                lt2_0 *= s0
                        else:
                            lt1_0 = 0.0
                            lt2_0 = 0.0
                        self.contacts[c].lambda_n = ln0
                        self.contacts[c].lambda_t1 = lt1_0
                        self.contacts[c].lambda_t2 = lt2_0
                        self.warm_start_hits += 1
                        break

        # 2. Iterative coupled Projected Gauss-Seidel (PGS) over Contacts + Active Joint Limits
        var n_iters = max(1, pgs_iters)
        for _ in range(n_iters):
            for c in range(k):
                var diag_n = max(1.0e-7, self.delassus_nn[c * k + c])
                # Coupled normal velocity from all K contacts + all L active joint limits
                var vn_cur = self.init_vn[c]
                for j in range(k):
                    vn_cur += (
                        self.delassus_nn[c * k + j] * self.contacts[j].lambda_n
                        + self.delassus_nt1[c * k + j] * self.contacts[j].lambda_t1
                        + self.delassus_nt2[c * k + j] * self.contacts[j].lambda_t2
                    )
                for l in range(l_cnt):
                    vn_cur += self.delassus_lcn[l * k + c] * self.active_limits[l].lambda_l
                var bias_v = 0.25 * max(0.0, self.contacts[c].depth - contact_slop) / safe_h
                var rest_v = -self.contacts[c].restitution * self.init_vn[c] if self.init_vn[c] < -0.15 else 0.0
                var target_vn = max(bias_v, rest_v)
                var d_ln = (target_vn - vn_cur) / diag_n
                var old_ln = self.contacts[c].lambda_n
                var new_ln = max(0.0, old_ln + d_ln)
                self.contacts[c].lambda_n = new_ln

                # Isotropic Coulomb friction cone (|lambda_t| <= mu * lambda_n)
                var mu = self.contacts[c].friction
                if mu > 0.0 and new_ln > 0.0:
                    var diag_t1 = max(1.0e-7, self.delassus_t1t1[c * k + c])
                    var diag_t2 = max(1.0e-7, self.delassus_t2t2[c * k + c])
                    # Tangential impulses at other points on the same articulated
                    # body also change this point's slip. G is symmetric.
                    var vt1_cur = self.init_vt1[c]
                    var vt2_cur = self.init_vt2[c]
                    for j in range(k):
                        var row = c * k + j
                        var col = j * k + c
                        var ln_j = self.contacts[j].lambda_n
                        var lt1_j = self.contacts[j].lambda_t1
                        var lt2_j = self.contacts[j].lambda_t2
                        vt1_cur += self.delassus_nt1[col] * ln_j + self.delassus_t1t1[row] * lt1_j + self.delassus_t1t2[row] * lt2_j
                        vt2_cur += self.delassus_nt2[col] * ln_j + self.delassus_t1t2[col] * lt1_j + self.delassus_t2t2[row] * lt2_j
                    for l in range(l_cnt):
                        vt1_cur += self.delassus_lct1[l * k + c] * self.active_limits[l].lambda_l
                        vt2_cur += self.delassus_lct2[l * k + c] * self.active_limits[l].lambda_l
                    var lt1 = self.contacts[c].lambda_t1 - vt1_cur / diag_t1
                    var lt2 = self.contacts[c].lambda_t2 - vt2_cur / diag_t2
                    var max_lt = mu * new_ln
                    var lt_norm = sqrt(lt1 * lt1 + lt2 * lt2)
                    if lt_norm > max_lt and lt_norm > 1.0e-12:
                        var s = max_lt / lt_norm
                        lt1 *= s
                        lt2 *= s
                    self.contacts[c].lambda_t1 = lt1
                    self.contacts[c].lambda_t2 = lt2
                else:
                    self.contacts[c].lambda_t1 = 0.0
                    self.contacts[c].lambda_t2 = 0.0

            # Active 1-DOF joint-limit rows coupled with all K contacts & L limits in the same sweep
            for l in range(l_cnt):
                var diag_l = max(1.0e-7, self.delassus_ll[l * l_cnt + l])
                var vl_cur = self.active_limits[l].init_v
                var row_lc = l * k
                for j in range(k):
                    vl_cur += (
                        self.delassus_lcn[row_lc + j] * self.contacts[j].lambda_n
                        + self.delassus_lct1[row_lc + j] * self.contacts[j].lambda_t1
                        + self.delassus_lct2[row_lc + j] * self.contacts[j].lambda_t2
                    )
                var row_ll = l * l_cnt
                for m in range(l_cnt):
                    vl_cur += self.delassus_ll[row_ll + m] * self.active_limits[m].lambda_l
                var new_ll = max(
                    0.0,
                    self.active_limits[l].lambda_l + (self.active_limits[l].target_v - vl_cur) / diag_l,
                )
                self.active_limits[l].lambda_l = new_ll

        # 3. Apply converged contact + joint-limit generalized impulses to `art.qd`, refresh `v_links`,
        #    add steady support wrenches & cache warm impulses
        self.warm_cur_keys.clear()
        self.warm_cur_imp.clear()
        for c in range(k):
            var ln = self.contacts[c].lambda_n
            var lt1 = self.contacts[c].lambda_t1
            var lt2 = self.contacts[c].lambda_t2
            var base = c * dof
            for d in range(dof):
                self.dq_accum[d] += (
                    self.contact_dq_n[base + d] * ln
                    + self.contact_dq_t1[base + d] * lt1
                    + self.contact_dq_t2[base + d] * lt2
                )
            if ln > 1.0e-9:
                self.warm_cur_keys.append(self.contacts[c].warm_key)
                self.warm_cur_imp.append(self.contacts[c].net_world_impulse())
            # Mild continuous penalty support wrench for resting contact penetration stability
            var li = self.contacts[c].link_idx
            var lib = self.contacts[c].link_idx_b
            var diag_n = max(1.0e-6, self.delassus_nn[c * k + c])
            var eff_m = (1.0 / diag_n) * self.contacts[c].inv_pt_weight
            var f_pen = max(0.0, eff_m * (0.20 / (safe_h * safe_h)) * max(0.0, self.contacts[c].depth - contact_slop))
            if f_pen > 0.0:
                var fw = self.contacts[c].normal_out * f_pen
                var wrench = SpatialVec6(self.contacts[c].point_w.cross(fw), fw)
                self.step_ext[li] = self.step_ext[li] + wrench
                if lib >= 0:
                    self.step_ext[lib] = self.step_ext[lib] - wrench

        for l in range(l_cnt):
            var ll = self.active_limits[l].lambda_l
            if ll > 0.0:
                var base_l = l * dof
                for d in range(dof):
                    self.dq_accum[d] += self.limit_dq[base_l + d] * ll

        swap(self.warm_prev_keys, self.warm_cur_keys)
        swap(self.warm_prev_imp, self.warm_cur_imp)

        for d in range(dof):
            art.qd[d] += self.dq_accum[d]
        if len(self.x_up) == n_links:
            self.refresh_velocities(art)
        self.solve_count += 1
        self.limit_rows_solved += l_cnt
        self.last_limit_count = l_cnt
        return k


@fieldwise_init
struct ArticPairContact(Copyable, ImplicitlyCopyable, Movable):
    """Single bilateral contact between `link_idx_a` of articulation A and `link_idx_b` of
    articulation B, resolved via coupled Delassus `G = J_A M_A^{-1} J_A^T + J_B M_B^{-1} J_B^T` (#040)."""
    var link_idx_a: Int
    var link_idx_b: Int
    var point_w: Vec3d
    var point_local_a: Vec3d
    var point_local_b: Vec3d
    var normal_a: Vec3d
    var t1: Vec3d
    var t2: Vec3d
    var depth: Float64
    var friction: Float64
    var restitution: Float64
    var inv_pt_weight: Float64
    var lambda_n: Float64
    var lambda_t1: Float64
    var lambda_t2: Float64
    var warm_key: Int

    def net_world_impulse(self) -> Vec3d:
        return self.normal_a * self.lambda_n + self.t1 * self.lambda_t1 + self.t2 * self.lambda_t2


struct ArticPairWorkspace(Copyable, Movable):
    """Reusable zero-allocation pairwise articulation-vs-articulation Delassus PGS solver
    assembling exact `G = J_A M_A^{-1} J_A^T + J_B M_B^{-1} J_B^T` with cross-substep
    impulse warm-start caching across two interacting Featherstone robots/ragdolls (#040)."""
    var contacts: List[ArticPairContact]
    var dq_a_n: List[Float64]
    var dq_a_t1: List[Float64]
    var dq_a_t2: List[Float64]
    var dq_b_n: List[Float64]
    var dq_b_t1: List[Float64]
    var dq_b_t2: List[Float64]
    var dq_accum_a: List[Float64]
    var dq_accum_b: List[Float64]
    var delassus_nn: List[Float64]
    var delassus_nt1: List[Float64]
    var delassus_nt2: List[Float64]
    var delassus_t1t1: List[Float64]
    var delassus_t2t2: List[Float64]
    var init_vn: List[Float64]
    var init_vt1: List[Float64]
    var init_vt2: List[Float64]
    # Cross-substep impulse warm-start cache keyed by `(pair_id_a, pair_id_b, link_idx_a, link_idx_b, ord)` (#040)
    var warm_prev_keys: List[Int]
    var warm_prev_imp: List[Vec3d]
    var warm_cur_keys: List[Int]
    var warm_cur_imp: List[Vec3d]
    var warm_start_hits: Int
    var warm_start_scale: Float64
    var _in_substep: Bool
    var pair_solve_count: Int
    var pair_contacts_solved: Int

    def __init__(out self):
        self.contacts = List[ArticPairContact]()
        self.dq_a_n = List[Float64]()
        self.dq_a_t1 = List[Float64]()
        self.dq_a_t2 = List[Float64]()
        self.dq_b_n = List[Float64]()
        self.dq_b_t1 = List[Float64]()
        self.dq_b_t2 = List[Float64]()
        self.dq_accum_a = List[Float64]()
        self.dq_accum_b = List[Float64]()
        self.delassus_nn = List[Float64]()
        self.delassus_nt1 = List[Float64]()
        self.delassus_nt2 = List[Float64]()
        self.delassus_t1t1 = List[Float64]()
        self.delassus_t2t2 = List[Float64]()
        self.init_vn = List[Float64]()
        self.init_vt1 = List[Float64]()
        self.init_vt2 = List[Float64]()
        self.warm_prev_keys = List[Int]()
        self.warm_prev_imp = List[Vec3d]()
        self.warm_cur_keys = List[Int]()
        self.warm_cur_imp = List[Vec3d]()
        self.warm_start_hits = 0
        self.warm_start_scale = 0.85
        self._in_substep = False
        self.pair_solve_count = 0
        self.pair_contacts_solved = 0

    def clear_contacts(mut self):
        self.contacts.clear()

    def clear_warm_cache(mut self):
        """Clears cached pairwise warm-start impulses (used on reset / rollback)."""
        self.warm_prev_keys.clear()
        self.warm_prev_imp.clear()
        self.warm_cur_keys.clear()
        self.warm_cur_imp.clear()
        self._in_substep = False

    def begin_substep(mut self):
        """Starts a Phase 2 multi-pair substep sweep, preserving `warm_prev_*` from the prior substep."""
        self.warm_cur_keys.clear()
        self.warm_cur_imp.clear()
        self._in_substep = True

    def end_substep(mut self):
        """Commits all pairwise warm-start impulses accumulated during this substep for the next substep."""
        swap(self.warm_prev_keys, self.warm_cur_keys)
        swap(self.warm_prev_imp, self.warm_cur_imp)
        self._in_substep = False

    def _make_pair_warm_key(self, pair_id_a: Int, pair_id_b: Int, link_idx_a: Int, link_idx_b: Int) -> Int:
        var ord_idx = 0
        for i in range(len(self.contacts)):
            if self.contacts[i].link_idx_a == link_idx_a and self.contacts[i].link_idx_b == link_idx_b:
                ord_idx += 1
        return (
            ((pair_id_a & 0xFFF) << 50)
            | ((pair_id_b & 0xFFF) << 38)
            | ((link_idx_a & 0x3FFF) << 24)
            | ((link_idx_b & 0x3FFF) << 10)
            | (ord_idx & 0x3FF)
        )

    def add_pair_contact(
        mut self,
        link_idx_a: Int,
        link_idx_b: Int,
        point_w: Vec3d,
        normal_a: Vec3d,
        depth: Float64,
        friction: Float64,
        restitution: Float64,
        fk_a: List[SpatialTransform],
        fk_b: List[SpatialTransform],
        inv_pt_weight: Float64 = 1.0,
        pair_id_a: Int = 0,
        pair_id_b: Int = 1,
    ):
        var local_a = fk_a[link_idx_a].E.mul_vec(point_w - fk_a[link_idx_a].r)
        var local_b = fk_b[link_idx_b].E.mul_vec(point_w - fk_b[link_idx_b].r)
        var basis = _orthonormal_basis_d(normal_a)
        var wkey = self._make_pair_warm_key(pair_id_a, pair_id_b, link_idx_a, link_idx_b)
        self.contacts.append(
            ArticPairContact(
                link_idx_a=link_idx_a,
                link_idx_b=link_idx_b,
                point_w=point_w,
                point_local_a=local_a,
                point_local_b=local_b,
                normal_a=normal_a,
                t1=basis[0],
                t2=basis[1],
                depth=depth,
                friction=friction,
                restitution=restitution,
                inv_pt_weight=inv_pt_weight,
                lambda_n=0.0,
                lambda_t1=0.0,
                lambda_t2=0.0,
                warm_key=wkey,
            )
        )

    def _ensure_buffers(mut self, k: Int, dof_a: Int, dof_b: Int):
        var kda = k * dof_a
        var kdb = k * dof_b
        var kk = k * k
        if len(self.dq_a_n) < kda:
            self.dq_a_n.resize(kda, 0.0)
            self.dq_a_t1.resize(kda, 0.0)
            self.dq_a_t2.resize(kda, 0.0)
        else:
            self.dq_a_n.shrink(kda)
            self.dq_a_t1.shrink(kda)
            self.dq_a_t2.shrink(kda)
        if len(self.dq_b_n) < kdb:
            self.dq_b_n.resize(kdb, 0.0)
            self.dq_b_t1.resize(kdb, 0.0)
            self.dq_b_t2.resize(kdb, 0.0)
        else:
            self.dq_b_n.shrink(kdb)
            self.dq_b_t1.shrink(kdb)
            self.dq_b_t2.shrink(kdb)
        if len(self.dq_accum_a) < dof_a:
            self.dq_accum_a.resize(dof_a, 0.0)
        else:
            self.dq_accum_a.shrink(dof_a)
        if len(self.dq_accum_b) < dof_b:
            self.dq_accum_b.resize(dof_b, 0.0)
        else:
            self.dq_accum_b.shrink(dof_b)
        if len(self.delassus_nn) < kk:
            self.delassus_nn.resize(kk, 0.0)
            self.delassus_nt1.resize(kk, 0.0)
            self.delassus_nt2.resize(kk, 0.0)
        else:
            self.delassus_nn.shrink(kk)
            self.delassus_nt1.shrink(kk)
            self.delassus_nt2.shrink(kk)
        if len(self.delassus_t1t1) < k:
            self.delassus_t1t1.resize(k, 0.0)
            self.delassus_t2t2.resize(k, 0.0)
            self.init_vn.resize(k, 0.0)
            self.init_vt1.resize(k, 0.0)
            self.init_vt2.resize(k, 0.0)
        else:
            self.delassus_t1t1.shrink(k)
            self.delassus_t2t2.shrink(k)
            self.init_vn.shrink(k)
            self.init_vt1.shrink(k)
            self.init_vt2.shrink(k)

    def solve_pair_delassus(
        mut self,
        mut art_a: FeatherstoneArticulation,
        mut ws_a: FeatherstoneWorkspace,
        mut art_b: FeatherstoneArticulation,
        mut ws_b: FeatherstoneWorkspace,
        sub_h: Float64,
        pgs_iters: Int = 8,
    ) -> Int:
        """Assembles exact coupled pairwise articulation-vs-articulation Delassus matrix
        `G = J_A M_A^{-1} J_A^T + J_B M_B^{-1} J_B^T` using zero-alloc ABA unit-impulse
        responses on both `ws_a` and `ws_b`, runs `pgs_iters` coupled normal + Coulomb friction
        PGS sweeps, updates both `art_a.qd` & `art_b.qd`, refreshes `ws_a.v_links` & `ws_b.v_links`,
        and accumulates equal-and-opposite stabilization wrenches into `ws_a.step_ext` / `ws_b.step_ext`."""
        var k = len(self.contacts)
        var dof_a = art_a.total_dof
        var dof_b = art_b.total_dof
        if k == 0 or (dof_a == 0 and dof_b == 0):
            return 0
        self._ensure_buffers(k, dof_a, dof_b)
        for d in range(dof_a):
            self.dq_accum_a[d] = 0.0
        for d in range(dof_b):
            self.dq_accum_b[d] = 0.0

        # 1. Assemble coupled bilateral Delassus operator G = J_A M_A^-1 J_A^T + J_B M_B^-1 J_B^T
        for c in range(k):
            var la = self.contacts[c].link_idx_a
            var lb = self.contacts[c].link_idx_b
            var pw = self.contacts[c].point_w
            var n_a = self.contacts[c].normal_a
            var t1 = self.contacts[c].t1
            var t2 = self.contacts[c].t2
            var inv_m_fb = (
                (1.0 / max(0.25, art_a.links[la].inertia.mass) if dof_a > 0 else 0.0)
                + (1.0 / max(0.25, art_b.links[lb].inertia.mass) if dof_b > 0 else 0.0)
            )
            if inv_m_fb < 1.0e-8:
                inv_m_fb = 1.0

            var va = art_a.link_point_world_velocity(la, self.contacts[c].point_local_a, ws_a.fk, ws_a.v_links)
            var vb = art_b.link_point_world_velocity(lb, self.contacts[c].point_local_b, ws_b.fk, ws_b.v_links)
            var v_rel = va - vb
            self.init_vn[c] = v_rel.dot(n_a)
            self.init_vt1[c] = v_rel.dot(t1)
            self.init_vt2[c] = v_rel.dot(t2)

            # Normal unit bilateral impulse (+n_a on A, -n_a on B)
            if dof_a > 0:
                ws_a.unit_forces[la] = SpatialVec6(pw.cross(n_a), n_a)
                ws_a._aba_unit_impulse_ws(art_a)
                for d in range(dof_a):
                    self.dq_a_n[c * dof_a + d] = ws_a.aba_qdd[d]
                ws_a._propagate_aba_qdd_to_dv(art_a)
            if dof_b > 0:
                ws_b.unit_forces[lb] = SpatialVec6(pw.cross(-n_a), -n_a)
                ws_b._aba_unit_impulse_ws(art_b)
                for d in range(dof_b):
                    self.dq_b_n[c * dof_b + d] = ws_b.aba_qdd[d]
                ws_b._propagate_aba_qdd_to_dv(art_b)
            for r in range(k):
                var dva = (
                    art_a.link_point_world_velocity(
                        self.contacts[r].link_idx_a, self.contacts[r].point_local_a, ws_a.fk, ws_a.dv_links
                    )
                    if dof_a > 0
                    else Vec3d()
                )
                var dvb = (
                    art_b.link_point_world_velocity(
                        self.contacts[r].link_idx_b, self.contacts[r].point_local_b, ws_b.fk, ws_b.dv_links
                    )
                    if dof_b > 0
                    else Vec3d()
                )
                var g_rn = (dva - dvb).dot(self.contacts[r].normal_a)
                if r == c and g_rn < 1.0e-8:
                    g_rn = inv_m_fb
                self.delassus_nn[r * k + c] = g_rn

            # Tangent-1 unit bilateral impulse (+t1 on A, -t1 on B)
            if dof_a > 0:
                ws_a.unit_forces[la] = SpatialVec6(pw.cross(t1), t1)
                ws_a._aba_unit_impulse_ws(art_a)
                for d in range(dof_a):
                    self.dq_a_t1[c * dof_a + d] = ws_a.aba_qdd[d]
                ws_a._propagate_aba_qdd_to_dv(art_a)
            if dof_b > 0:
                ws_b.unit_forces[lb] = SpatialVec6(pw.cross(-t1), -t1)
                ws_b._aba_unit_impulse_ws(art_b)
                for d in range(dof_b):
                    self.dq_b_t1[c * dof_b + d] = ws_b.aba_qdd[d]
                ws_b._propagate_aba_qdd_to_dv(art_b)
            for r in range(k):
                var dva = (
                    art_a.link_point_world_velocity(
                        self.contacts[r].link_idx_a, self.contacts[r].point_local_a, ws_a.fk, ws_a.dv_links
                    )
                    if dof_a > 0
                    else Vec3d()
                )
                var dvb = (
                    art_b.link_point_world_velocity(
                        self.contacts[r].link_idx_b, self.contacts[r].point_local_b, ws_b.fk, ws_b.dv_links
                    )
                    if dof_b > 0
                    else Vec3d()
                )
                var dv_rel = dva - dvb
                self.delassus_nt1[r * k + c] = dv_rel.dot(self.contacts[r].normal_a)
                if r == c:
                    var g_t1 = dv_rel.dot(t1)
                    if g_t1 < 1.0e-8:
                        g_t1 = inv_m_fb
                    self.delassus_t1t1[c] = g_t1

            # Tangent-2 unit bilateral impulse (+t2 on A, -t2 on B)
            if dof_a > 0:
                ws_a.unit_forces[la] = SpatialVec6(pw.cross(t2), t2)
                ws_a._aba_unit_impulse_ws(art_a)
                for d in range(dof_a):
                    self.dq_a_t2[c * dof_a + d] = ws_a.aba_qdd[d]
                ws_a._propagate_aba_qdd_to_dv(art_a)
            if dof_b > 0:
                ws_b.unit_forces[lb] = SpatialVec6(pw.cross(-t2), -t2)
                ws_b._aba_unit_impulse_ws(art_b)
                for d in range(dof_b):
                    self.dq_b_t2[c * dof_b + d] = ws_b.aba_qdd[d]
                ws_b._propagate_aba_qdd_to_dv(art_b)
            for r in range(k):
                var dva = (
                    art_a.link_point_world_velocity(
                        self.contacts[r].link_idx_a, self.contacts[r].point_local_a, ws_a.fk, ws_a.dv_links
                    )
                    if dof_a > 0
                    else Vec3d()
                )
                var dvb = (
                    art_b.link_point_world_velocity(
                        self.contacts[r].link_idx_b, self.contacts[r].point_local_b, ws_b.fk, ws_b.dv_links
                    )
                    if dof_b > 0
                    else Vec3d()
                )
                var dv_rel = dva - dvb
                self.delassus_nt2[r * k + c] = dv_rel.dot(self.contacts[r].normal_a)
                if r == c:
                    var g_t2 = dv_rel.dot(t2)
                    if g_t2 < 1.0e-8:
                        g_t2 = inv_m_fb
                    self.delassus_t2t2[c] = g_t2

            if dof_a > 0:
                ws_a.unit_forces[la] = SpatialVec6()
            if dof_b > 0:
                ws_b.unit_forces[lb] = SpatialVec6()

        # 1.5. Warm-start pairwise PGS impulses from previous substep cache (#040)
        var n_prev_warm = len(self.warm_prev_keys)
        if n_prev_warm > 0 and self.warm_start_scale > 0.0:
            for c in range(k):
                var wkey = self.contacts[c].warm_key
                for wi in range(n_prev_warm):
                    if self.warm_prev_keys[wi] == wkey:
                        var j_prev = self.warm_prev_imp[wi] * self.warm_start_scale
                        var ln0 = max(0.0, j_prev.dot(self.contacts[c].normal_a))
                        var lt1_0 = j_prev.dot(self.contacts[c].t1)
                        var lt2_0 = j_prev.dot(self.contacts[c].t2)
                        var mu0 = self.contacts[c].friction
                        if mu0 > 0.0 and ln0 > 0.0:
                            var max_lt0 = mu0 * ln0
                            var lt_n0 = sqrt(lt1_0 * lt1_0 + lt2_0 * lt2_0)
                            if lt_n0 > max_lt0 and lt_n0 > 1.0e-12:
                                var s0 = max_lt0 / lt_n0
                                lt1_0 *= s0
                                lt2_0 *= s0
                        else:
                            lt1_0 = 0.0
                            lt2_0 = 0.0
                        self.contacts[c].lambda_n = ln0
                        self.contacts[c].lambda_t1 = lt1_0
                        self.contacts[c].lambda_t2 = lt2_0
                        self.warm_start_hits += 1
                        break

        # 2. Coupled Projected Gauss-Seidel (PGS) over G = J_A M_A^-1 J_A^T + J_B M_B^-1 J_B^T
        var safe_h = max(1.0e-4, sub_h)
        var n_iters = max(1, pgs_iters)
        for _ in range(n_iters):
            for c in range(k):
                var diag_n = max(1.0e-7, self.delassus_nn[c * k + c])
                var vn_cur = self.init_vn[c]
                for j in range(k):
                    vn_cur += (
                        self.delassus_nn[c * k + j] * self.contacts[j].lambda_n
                        + self.delassus_nt1[c * k + j] * self.contacts[j].lambda_t1
                        + self.delassus_nt2[c * k + j] * self.contacts[j].lambda_t2
                    )
                var bias_v = 0.25 * max(0.0, self.contacts[c].depth - 0.002) / safe_h
                var rest_v = -self.contacts[c].restitution * self.init_vn[c] if self.init_vn[c] < -0.15 else 0.0
                var target_vn = max(bias_v, rest_v)
                var d_ln = (target_vn - vn_cur) / diag_n
                var new_ln = max(0.0, self.contacts[c].lambda_n + d_ln)
                self.contacts[c].lambda_n = new_ln

                var mu = self.contacts[c].friction
                if mu > 0.0 and new_ln > 0.0:
                    var diag_t1 = max(1.0e-7, self.delassus_t1t1[c])
                    var diag_t2 = max(1.0e-7, self.delassus_t2t2[c])
                    var vt1_cur = self.init_vt1[c] + diag_t1 * self.contacts[c].lambda_t1
                    var vt2_cur = self.init_vt2[c] + diag_t2 * self.contacts[c].lambda_t2
                    for j in range(k):
                        vt1_cur += self.delassus_nt1[j * k + c] * self.contacts[j].lambda_n
                        vt2_cur += self.delassus_nt2[j * k + c] * self.contacts[j].lambda_n
                    var lt1 = self.contacts[c].lambda_t1 - vt1_cur / diag_t1
                    var lt2 = self.contacts[c].lambda_t2 - vt2_cur / diag_t2
                    var max_lt = mu * new_ln
                    var lt_norm = sqrt(lt1 * lt1 + lt2 * lt2)
                    if lt_norm > max_lt and lt_norm > 1.0e-12:
                        var s = max_lt / lt_norm
                        lt1 *= s
                        lt2 *= s
                    self.contacts[c].lambda_t1 = lt1
                    self.contacts[c].lambda_t2 = lt2
                else:
                    self.contacts[c].lambda_t1 = 0.0
                    self.contacts[c].lambda_t2 = 0.0

        # 3. Apply equal-and-opposite generalized impulses, cache warm impulses & add resting stabilization wrenches
        if not self._in_substep:
            self.warm_cur_keys.clear()
            self.warm_cur_imp.clear()
        for c in range(k):
            var ln = self.contacts[c].lambda_n
            var lt1 = self.contacts[c].lambda_t1
            var lt2 = self.contacts[c].lambda_t2
            var base_a = c * dof_a
            for d in range(dof_a):
                self.dq_accum_a[d] += (
                    self.dq_a_n[base_a + d] * ln
                    + self.dq_a_t1[base_a + d] * lt1
                    + self.dq_a_t2[base_a + d] * lt2
                )
            var base_b = c * dof_b
            for d in range(dof_b):
                self.dq_accum_b[d] += (
                    self.dq_b_n[base_b + d] * ln
                    + self.dq_b_t1[base_b + d] * lt1
                    + self.dq_b_t2[base_b + d] * lt2
                )
            if ln > 1.0e-9:
                self.warm_cur_keys.append(self.contacts[c].warm_key)
                self.warm_cur_imp.append(self.contacts[c].net_world_impulse())
            var diag_n = max(1.0e-6, self.delassus_nn[c * k + c])
            var eff_m = (1.0 / diag_n) * self.contacts[c].inv_pt_weight
            var f_pen = max(0.0, eff_m * (0.20 / (safe_h * safe_h)) * self.contacts[c].depth)
            if f_pen > 0.0:
                var fw = self.contacts[c].normal_a * f_pen
                var wrench = SpatialVec6(self.contacts[c].point_w.cross(fw), fw)
                ws_a.step_ext[self.contacts[c].link_idx_a] = ws_a.step_ext[self.contacts[c].link_idx_a] + wrench
                ws_b.step_ext[self.contacts[c].link_idx_b] = ws_b.step_ext[self.contacts[c].link_idx_b] - wrench

        if not self._in_substep:
            swap(self.warm_prev_keys, self.warm_cur_keys)
            swap(self.warm_prev_imp, self.warm_cur_imp)

        for d in range(dof_a):
            art_a.qd[d] += self.dq_accum_a[d]
        for d in range(dof_b):
            art_b.qd[d] += self.dq_accum_b[d]
        ws_a.refresh_velocities(art_a)
        ws_b.refresh_velocities(art_b)
        self.pair_solve_count += 1
        self.pair_contacts_solved += k
        return k
