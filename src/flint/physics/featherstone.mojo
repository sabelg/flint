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
from flint.physics.articulation import (
    FeatherstoneArticulation,
    Mat3d,
    SpatialMat6,
    SpatialTransform,
    SpatialVec6,
    Vec3d,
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
    var delassus_t1t1: List[Float64]
    var delassus_t2t2: List[Float64]
    var init_vn: List[Float64]
    var init_vt1: List[Float64]
    var init_vt2: List[Float64]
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
    # 18 preallocated ABA scratch buffers (zero heap allocations in Delassus assembly & step)
    var aba_qdd: List[Float64]
    var aba_x_up: List[SpatialTransform]
    var aba_x_w: List[SpatialTransform]
    var aba_v: List[SpatialVec6]
    var aba_c_bias: List[SpatialVec6]
    var aba_i_a: List[SpatialMat6]
    var aba_p_a: List[SpatialVec6]
    var aba_u1: List[SpatialVec6]
    var aba_d1: List[Float64]
    var aba_u1_s: List[Float64]
    var aba_u3_0: List[SpatialVec6]
    var aba_u3_1: List[SpatialVec6]
    var aba_u3_2: List[SpatialVec6]
    var aba_d3_inv: List[Mat3d]
    var aba_u3_v: List[Vec3d]
    var aba_d6: List[SpatialMat6]
    var aba_u6: List[SpatialVec6]
    var aba_a: List[SpatialVec6]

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
        self.delassus_t1t1 = List[Float64]()
        self.delassus_t2t2 = List[Float64]()
        self.init_vn = List[Float64]()
        self.init_vt1 = List[Float64]()
        self.init_vt2 = List[Float64]()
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
        self.aba_x_up = List[SpatialTransform]()
        self.aba_x_w = List[SpatialTransform]()
        self.aba_v = List[SpatialVec6]()
        self.aba_c_bias = List[SpatialVec6]()
        self.aba_i_a = List[SpatialMat6]()
        self.aba_p_a = List[SpatialVec6]()
        self.aba_u1 = List[SpatialVec6]()
        self.aba_d1 = List[Float64]()
        self.aba_u1_s = List[Float64]()
        self.aba_u3_0 = List[SpatialVec6]()
        self.aba_u3_1 = List[SpatialVec6]()
        self.aba_u3_2 = List[SpatialVec6]()
        self.aba_d3_inv = List[Mat3d]()
        self.aba_u3_v = List[Vec3d]()
        self.aba_d6 = List[SpatialMat6]()
        self.aba_u6 = List[SpatialVec6]()
        self.aba_a = List[SpatialVec6]()

    def ensure_aba_buffers(mut self, n_links: Int, total_dof: Int):
        """Sizes all 18 ABA scratch buffers in-place without shrinking capacity."""
        if len(self.aba_qdd) < total_dof:
            self.aba_qdd.resize(total_dof, 0.0)
        else:
            self.aba_qdd.shrink(total_dof)
        if len(self.aba_x_up) < n_links:
            self.aba_x_up.resize(n_links, SpatialTransform())
            self.aba_x_w.resize(n_links, SpatialTransform())
            self.aba_v.resize(n_links, SpatialVec6())
            self.aba_c_bias.resize(n_links, SpatialVec6())
            self.aba_i_a.resize(n_links, SpatialMat6())
            self.aba_p_a.resize(n_links, SpatialVec6())
            self.aba_u1.resize(n_links, SpatialVec6())
            self.aba_d1.resize(n_links, 1.0)
            self.aba_u1_s.resize(n_links, 0.0)
            self.aba_u3_0.resize(n_links, SpatialVec6())
            self.aba_u3_1.resize(n_links, SpatialVec6())
            self.aba_u3_2.resize(n_links, SpatialVec6())
            self.aba_d3_inv.resize(n_links, Mat3d.identity())
            self.aba_u3_v.resize(n_links, Vec3d())
            self.aba_d6.resize(n_links, SpatialMat6())
            self.aba_u6.resize(n_links, SpatialVec6())
            self.aba_a.resize(n_links, SpatialVec6())
        else:
            self.aba_x_up.shrink(n_links)
            self.aba_x_w.shrink(n_links)
            self.aba_v.shrink(n_links)
            self.aba_c_bias.shrink(n_links)
            self.aba_i_a.shrink(n_links)
            self.aba_p_a.shrink(n_links)
            self.aba_u1.shrink(n_links)
            self.aba_d1.shrink(n_links)
            self.aba_u1_s.shrink(n_links)
            self.aba_u3_0.shrink(n_links)
            self.aba_u3_1.shrink(n_links)
            self.aba_u3_2.shrink(n_links)
            self.aba_d3_inv.shrink(n_links)
            self.aba_u3_v.shrink(n_links)
            self.aba_d6.shrink(n_links)
            self.aba_u6.shrink(n_links)
            self.aba_a.shrink(n_links)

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
        var n = len(art.links)
        var dof = art.total_dof
        self.ensure_aba_buffers(n, dof)
        for d in range(dof):
            self.aba_qdd[d] = 0.0
        if n == 0:
            return
        self.aba_ws_calls += 1

        var X_base = SpatialTransform(art.base_rot, art.base_pos)
        var a_base = SpatialVec6(Vec3d(), -gravity)

        # Pass 1: Kinematics, velocity product bias c_i, initial articulated inertia I_A & bias p_A
        for i in range(n):
            ref lk = art.links[i]
            var X_j = art._joint_transform(i, q_vec)
            var x_i = lk.parent_to_joint.compose(X_j)
            self.aba_x_up[i] = x_i
            var x_wi = X_base.compose(x_i) if lk.parent < 0 else self.aba_x_w[lk.parent].compose(x_i)
            self.aba_x_w[i] = x_wi

            var v_j = SpatialVec6()
            if not qd_is_zero:
                if lk.dof == 1:
                    v_j = art._joint_motion_subspace_1dof(i) * qd_vec[lk.q_offset]
                elif lk.dof == 3:
                    var off = lk.q_offset
                    v_j = SpatialVec6(Vec3d(qd_vec[off], qd_vec[off + 1], qd_vec[off + 2]), Vec3d())
                elif lk.dof == 6:
                    var off = lk.q_offset
                    v_j = SpatialVec6(
                        Vec3d(qd_vec[off], qd_vec[off + 1], qd_vec[off + 2]),
                        Vec3d(qd_vec[off + 3], qd_vec[off + 4], qd_vec[off + 5]),
                    )

            if lk.parent < 0:
                self.aba_v[i] = v_j
                self.aba_c_bias[i] = SpatialVec6()
            else:
                var vi = x_i.apply_motion(self.aba_v[lk.parent]) + v_j
                self.aba_v[i] = vi
                self.aba_c_bias[i] = vi.cross_motion(v_j)

            var I_mat = lk.inertia.to_mat6()
            self.aba_i_a[i] = I_mat
            var p_i = self.aba_v[i].cross_force(I_mat.mul_vec(self.aba_v[i]))
            if ext_source == 1:
                if i < len(self.unit_forces):
                    p_i = p_i - x_wi.apply_force(self.unit_forces[i])
            elif ext_source == 2:
                if i < len(self.step_ext):
                    p_i = p_i - x_wi.apply_force(self.step_ext[i])
            else:
                if i < len(ext_forces):
                    p_i = p_i - x_wi.apply_force(ext_forces[i])
            self.aba_p_a[i] = p_i

        # Pass 2: Backward articulated-body inertia & bias force accumulation
        for i in range(n - 1, -1, -1):
            ref lk = art.links[i]
            var I_a = self.aba_i_a[i]
            var p_a = self.aba_p_a[i]
            if lk.dof == 0:
                if lk.parent >= 0:
                    var p_idx = lk.parent
                    var I_parent_add = self.aba_x_up[i].transform_inertia_to_parent(I_a)
                    var p_parent_add = self.aba_x_up[i].apply_inv_force(p_a + I_a.mul_vec(self.aba_c_bias[i]))
                    self.aba_i_a[p_idx] = self.aba_i_a[p_idx].add(I_parent_add)
                    self.aba_p_a[p_idx] = self.aba_p_a[p_idx] + p_parent_add
            elif lk.dof == 1:
                var off = lk.q_offset
                var S = art._joint_motion_subspace_1dof(i)
                var U = I_a.mul_vec(S)
                var d_extra = lk.armature
                var qd_i = 0.0 if qd_is_zero else qd_vec[off]
                var tau_i = 0.0 if tau_is_zero else tau_vec[off]
                var tau_eff = tau_i - lk.damping * qd_i
                if implicit_dt > 0.0:
                    var pd_tau = lk.kp * (lk.q_target - q_vec[off] - implicit_dt * qd_i) + lk.kd * (lk.qd_target - qd_i)
                    if lk.max_effort > 0.0:
                        pd_tau = max(-lk.max_effort, min(lk.max_effort, pd_tau))
                    tau_eff += pd_tau
                    d_extra += implicit_dt * (lk.damping + lk.kd) + implicit_dt * implicit_dt * lk.kp
                if lk.coulomb_friction > 0.0 and abs(qd_i) > 1.0e-5:
                    tau_eff -= lk.coulomb_friction * (1.0 if qd_i > 0.0 else -1.0)
                var D = S.dot(U) + d_extra
                if abs(D) < 1.0e-12:
                    D = 1.0e-12
                var u_val = tau_eff - S.dot(p_a)
                self.aba_u1[i] = U
                self.aba_d1[i] = D
                self.aba_u1_s[i] = u_val
                if lk.parent >= 0:
                    var inv_D = 1.0 / D
                    var I_red = I_a.sub(SpatialMat6.outer_product(U, U, inv_D))
                    var p_red = p_a + I_red.mul_vec(self.aba_c_bias[i]) + U * (u_val * inv_D)
                    var p_idx = lk.parent
                    self.aba_i_a[p_idx] = self.aba_i_a[p_idx].add(self.aba_x_up[i].transform_inertia_to_parent(I_red))
                    self.aba_p_a[p_idx] = self.aba_p_a[p_idx] + self.aba_x_up[i].apply_inv_force(p_red)
            elif lk.dof == 3:
                var off = lk.q_offset
                var s0 = SpatialVec6(Vec3d(1.0, 0.0, 0.0), Vec3d())
                var s1 = SpatialVec6(Vec3d(0.0, 1.0, 0.0), Vec3d())
                var s2 = SpatialVec6(Vec3d(0.0, 0.0, 1.0), Vec3d())
                var u0 = I_a.mul_vec(s0)
                var u1 = I_a.mul_vec(s1)
                var u2 = I_a.mul_vec(s2)
                var d_diag = lk.armature
                if implicit_dt > 0.0:
                    d_diag += implicit_dt * (lk.damping + lk.kd) + implicit_dt * implicit_dt * lk.kp
                var D3 = Mat3d.zero()
                D3.set(0, 0, u0.w.x + d_diag); D3.set(0, 1, u1.w.x); D3.set(0, 2, u2.w.x)
                D3.set(1, 0, u0.w.y); D3.set(1, 1, u1.w.y + d_diag); D3.set(1, 2, u2.w.y)
                D3.set(2, 0, u0.w.z); D3.set(2, 1, u1.w.z); D3.set(2, 2, u2.w.z + d_diag)
                var D3i = D3.inverse()
                var qd0 = 0.0 if qd_is_zero else qd_vec[off]
                var qd1 = 0.0 if qd_is_zero else qd_vec[off + 1]
                var qd2 = 0.0 if qd_is_zero else qd_vec[off + 2]
                var t0 = 0.0 if tau_is_zero else tau_vec[off]
                var t1 = 0.0 if tau_is_zero else tau_vec[off + 1]
                var t2 = 0.0 if tau_is_zero else tau_vec[off + 2]
                var tau3 = Vec3d(
                    t0 - lk.damping * qd0,
                    t1 - lk.damping * qd1,
                    t2 - lk.damping * qd2,
                )
                if implicit_dt > 0.0 and (lk.kp > 0.0 or lk.kd > 0.0):
                    tau3 = tau3 + Vec3d(
                        -lk.kp * (q_vec[off] + implicit_dt * qd0) - lk.kd * qd0,
                        -lk.kp * (q_vec[off + 1] + implicit_dt * qd1) - lk.kd * qd1,
                        -lk.kp * (q_vec[off + 2] + implicit_dt * qd2) - lk.kd * qd2,
                    )
                var u3 = tau3 - p_a.w
                self.aba_u3_0[i] = u0
                self.aba_u3_1[i] = u1
                self.aba_u3_2[i] = u2
                self.aba_d3_inv[i] = D3i
                self.aba_u3_v[i] = u3
                if lk.parent >= 0:
                    var I_red = I_a
                    var cols: Array[SpatialVec6, 3] = [u0, u1, u2]
                    for r in range(6):
                        for c in range(6):
                            var sub_v = 0.0
                            for a_k in range(3):
                                var ua = cols[a_k].at(r)
                                for b_k in range(3):
                                    sub_v += ua * D3i.get(a_k, b_k) * cols[b_k].at(c)
                            I_red.set(r, c, I_a.get(r, c) - sub_v)
                    var du = D3i.mul_vec(u3)
                    var U_du = u0 * du.x + u1 * du.y + u2 * du.z
                    var p_red = p_a + I_red.mul_vec(self.aba_c_bias[i]) + U_du
                    var p_idx = lk.parent
                    self.aba_i_a[p_idx] = self.aba_i_a[p_idx].add(self.aba_x_up[i].transform_inertia_to_parent(I_red))
                    self.aba_p_a[p_idx] = self.aba_p_a[p_idx] + self.aba_x_up[i].apply_inv_force(p_red)
            elif lk.dof == 6:
                var off = lk.q_offset
                var d_diag = lk.armature
                if implicit_dt > 0.0:
                    d_diag += implicit_dt * lk.damping
                var D6 = I_a
                if d_diag > 0.0:
                    for k in range(6):
                        D6.set(k, k, D6.get(k, k) + d_diag)
                var tau6 = SpatialVec6()
                if not tau_is_zero or not qd_is_zero:
                    var q0 = 0.0 if qd_is_zero else qd_vec[off]
                    var q1 = 0.0 if qd_is_zero else qd_vec[off + 1]
                    var q2 = 0.0 if qd_is_zero else qd_vec[off + 2]
                    var q3 = 0.0 if qd_is_zero else qd_vec[off + 3]
                    var q4 = 0.0 if qd_is_zero else qd_vec[off + 4]
                    var q5 = 0.0 if qd_is_zero else qd_vec[off + 5]
                    var t0 = 0.0 if tau_is_zero else tau_vec[off]
                    var t1 = 0.0 if tau_is_zero else tau_vec[off + 1]
                    var t2 = 0.0 if tau_is_zero else tau_vec[off + 2]
                    var t3 = 0.0 if tau_is_zero else tau_vec[off + 3]
                    var t4 = 0.0 if tau_is_zero else tau_vec[off + 4]
                    var t5 = 0.0 if tau_is_zero else tau_vec[off + 5]
                    tau6 = SpatialVec6(
                        Vec3d(t0 - lk.damping * q0, t1 - lk.damping * q1, t2 - lk.damping * q2),
                        Vec3d(t3 - lk.damping * q3, t4 - lk.damping * q4, t5 - lk.damping * q5),
                    )
                var u6 = tau6 - p_a
                self.aba_d6[i] = D6
                self.aba_u6[i] = u6
                if lk.parent >= 0:
                    var D6_inv = D6.inverse()
                    var I_red = I_a.sub(I_a.mul_mat(D6_inv.mul_mat(I_a)))
                    var p_red = p_a + I_red.mul_vec(self.aba_c_bias[i]) + I_a.mul_vec(D6_inv.mul_vec(u6))
                    var p_idx = lk.parent
                    self.aba_i_a[p_idx] = self.aba_i_a[p_idx].add(self.aba_x_up[i].transform_inertia_to_parent(I_red))
                    self.aba_p_a[p_idx] = self.aba_p_a[p_idx] + self.aba_x_up[i].apply_inv_force(p_red)

        # Pass 3: Forward spatial accelerations & generalized qdd
        for i in range(n):
            ref lk = art.links[i]
            var a_prime = (
                self.aba_x_w[i].apply_motion(a_base) + self.aba_c_bias[i]
                if lk.parent < 0
                else self.aba_x_up[i].apply_motion(self.aba_a[lk.parent]) + self.aba_c_bias[i]
            )
            if lk.dof == 0:
                self.aba_a[i] = a_prime
            elif lk.dof == 1:
                var off = lk.q_offset
                var qdd_i = (self.aba_u1_s[i] - self.aba_u1[i].dot(a_prime)) / self.aba_d1[i]
                self.aba_qdd[off] = qdd_i
                self.aba_a[i] = a_prime + art._joint_motion_subspace_1dof(i) * qdd_i
            elif lk.dof == 3:
                var off = lk.q_offset
                var ua_p = Vec3d(
                    self.aba_u3_0[i].dot(a_prime),
                    self.aba_u3_1[i].dot(a_prime),
                    self.aba_u3_2[i].dot(a_prime),
                )
                var qdd3 = self.aba_d3_inv[i].mul_vec(self.aba_u3_v[i] - ua_p)
                self.aba_qdd[off] = qdd3.x
                self.aba_qdd[off + 1] = qdd3.y
                self.aba_qdd[off + 2] = qdd3.z
                self.aba_a[i] = a_prime + SpatialVec6(qdd3, Vec3d())
            elif lk.dof == 6:
                var off = lk.q_offset
                var qdd6 = self.aba_d6[i].solve(self.aba_u6[i] - self.aba_i_a[i].mul_vec(a_prime))
                self.aba_qdd[off] = qdd6.w.x
                self.aba_qdd[off + 1] = qdd6.w.y
                self.aba_qdd[off + 2] = qdd6.w.z
                self.aba_qdd[off + 3] = qdd6.v.x
                self.aba_qdd[off + 4] = qdd6.v.y
                self.aba_qdd[off + 5] = qdd6.v.z
                self.aba_a[i] = a_prime + qdd6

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

    def step_articulation_ws(
        mut self,
        mut art: FeatherstoneArticulation,
        dt: Float64,
        gravity: Vec3d = Vec3d(0.0, -9.81, 0.0),
        use_step_ext: Bool = True,
        substeps: Int = 1,
    ):
        """Zero-allocation articulation step using `FeatherstoneWorkspace`'s 18 ABA scratch buffers."""
        if art.total_dof == 0 or dt <= 0.0:
            return
        var n_sub = max(1, substeps)
        var h = dt / Float64(n_sub)
        var ext_src = 2 if use_step_ext else 0
        for _ in range(n_sub):
            self._aba_forward_dynamics_core(
                art, art.q, False, art.qd, False, art.tau, gravity, ext_src, art.ext_forces, h
            )
            for j in range(art.total_dof):
                var qdd_j = self.aba_qdd[j]
                art.qdd[j] = qdd_j
                art.qd[j] += qdd_j * h
            art._integrate_q_inplace(h)
            for i in range(len(art.links)):
                ref lk = art.links[i]
                if lk.has_limits and lk.dof == 1:
                    var off = lk.q_offset
                    if art.q[off] < lk.q_min:
                        art.q[off] = lk.q_min
                        if art.qd[off] < 0.0:
                            art.qd[off] = 0.0
                    elif art.q[off] > lk.q_max:
                        art.q[off] = lk.q_max
                        if art.qd[off] > 0.0:
                            art.qd[off] = 0.0

    def prepare_kinematics(mut self, art: FeatherstoneArticulation):
        """Computes `x_up`, `fk`, and `v_links` in-place with zero heap allocations."""
        var n_links = len(art.links)
        self.ensure_links_and_dofs(n_links, art.total_dof)
        for li in range(min(n_links, len(art.ext_forces))):
            self.step_ext[li] = art.ext_forces[li]
        for i in range(n_links):
            ref lk = art.links[i]
            var X_j = art._joint_transform(i, art.q)
            var X_u = lk.parent_to_joint.compose(X_j)
            self.x_up[i] = X_u
            if lk.parent < 0:
                self.fk[i] = X_u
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

    def solve_contacts_delassus(
        mut self,
        mut art: FeatherstoneArticulation,
        sub_h: Float64,
        pgs_iters: Int = 8,
    ) -> Int:
        """Computes the articulated Delassus matrix `G = J M(q)^{-1} J^T + W_body` once for
        all `K` collected contacts (including bilateral `J_a - J_b` self-collisions), warm-starts
        impulses from the previous substep cache keyed by `(link_idx, link_idx_b / body_slot)`,
        runs `pgs_iters` coupled Projected Gauss-Seidel normal + Coulomb friction impulse sweeps,
        updates `art.qd` & `self.v_links` in-place, and accumulates stabilization wrenches into
        `self.step_ext`. Returns the number of solved contacts."""
        var k = len(self.contacts)
        var dof = art.total_dof
        if k == 0 or dof == 0:
            self.warm_prev_keys.clear()
            self.warm_prev_imp.clear()
            return 0
        var n_links = len(art.links)
        self._ensure_contact_buffers(k, dof)
        for d in range(dof):
            self.dq_accum[d] = 0.0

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
                if r == c:
                    var g_t1 = dv_r.dot(t1)
                    if g_t1 < 1.0e-8:
                        g_t1 = inv_m_fallback
                    self.delassus_t1t1[c] = g_t1 + self.contacts[c].b_inv_eff_t1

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
                if r == c:
                    var g_t2 = dv_r.dot(t2)
                    if g_t2 < 1.0e-8:
                        g_t2 = inv_m_fallback
                    self.delassus_t2t2[c] = g_t2 + self.contacts[c].b_inv_eff_t2

            self.unit_forces[li] = SpatialVec6()
            if lib >= 0:
                self.unit_forces[lib] = SpatialVec6()

        # 1.5. Warm-start PGS impulses from previous substep cache keyed by `(link_idx, link_idx_b / body_slot)`
        var n_prev_warm = len(self.warm_prev_keys)
        if n_prev_warm > 0 and self.warm_start_scale > 0.0:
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

        # 2. Iterative Projected Gauss-Seidel (PGS) solve over the articulated Delassus matrix
        var safe_h = max(1.0e-4, sub_h)
        var n_iters = max(1, pgs_iters)
        for _ in range(n_iters):
            for c in range(k):
                var diag_n = max(1.0e-7, self.delassus_nn[c * k + c])
                # Coupled normal velocity from all K contacts via Delassus row c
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
                var old_ln = self.contacts[c].lambda_n
                var new_ln = max(0.0, old_ln + d_ln)
                self.contacts[c].lambda_n = new_ln

                # Isotropic Coulomb friction cone (|lambda_t| <= mu * lambda_n)
                var mu = self.contacts[c].friction
                if mu > 0.0 and new_ln > 0.0:
                    var diag_t1 = max(1.0e-7, self.delassus_t1t1[c])
                    var diag_t2 = max(1.0e-7, self.delassus_t2t2[c])
                    # Include normal-to-tangent cross coupling using symmetric Delassus transpose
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

        # 3. Apply converged generalized impulses to `art.qd`, refresh `v_links`, add steady support wrenches & cache warm impulses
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
            var f_pen = max(0.0, eff_m * (0.20 / (safe_h * safe_h)) * self.contacts[c].depth)
            if f_pen > 0.0:
                var fw = self.contacts[c].normal_out * f_pen
                var wrench = SpatialVec6(self.contacts[c].point_w.cross(fw), fw)
                self.step_ext[li] = self.step_ext[li] + wrench
                if lib >= 0:
                    self.step_ext[lib] = self.step_ext[lib] - wrench

        swap(self.warm_prev_keys, self.warm_cur_keys)
        swap(self.warm_prev_imp, self.warm_cur_imp)

        for d in range(dof):
            art.qd[d] += self.dq_accum[d]
        self.refresh_velocities(art)
        self.solve_count += 1
        _ = n_links
        return k
