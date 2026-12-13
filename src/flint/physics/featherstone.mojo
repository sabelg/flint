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
    SpatialTransform,
    SpatialVec6,
    Vec3d,
)


@fieldwise_init
struct ArticulatedContact(Copyable, ImplicitlyCopyable, Movable):
    """Single contact constraint between an articulation link and a `PhysicsWorld` body."""
    var link_idx: Int
    var body_slot: Int
    var b_is_static: Bool
    var b_inv_mass: Float64
    var point_w: Vec3d
    var point_local: Vec3d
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
        for i in range(n_links):
            self.step_ext[i] = SpatialVec6()
            self.unit_forces[i] = SpatialVec6()
        for d in range(total_dof):
            self.qd_zero[d] = 0.0
            self.tau_zero[d] = 0.0
            self.dq_accum[d] = 0.0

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
        self.contacts.append(
            ArticulatedContact(
                link_idx=link_idx,
                body_slot=body_slot,
                b_is_static=b_is_static,
                b_inv_mass=b_inv_mass,
                point_w=point_w,
                point_local=local_p,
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
        all `K` collected contacts, runs `pgs_iters` coupled Projected Gauss-Seidel normal +
        Coulomb friction impulse sweeps, updates `art.qd` & `self.v_links` in-place, and
        accumulates compliance/Baumgarte stabilization wrenches into `self.step_ext`.
        Returns the number of solved contacts."""
        var k = len(self.contacts)
        var dof = art.total_dof
        if k == 0 or dof == 0:
            return 0
        var n_links = len(art.links)
        self._ensure_contact_buffers(k, dof)
        for d in range(dof):
            self.dq_accum[d] = 0.0

        # 1. Compute unit-impulse ABA responses M(q)^{-1} J_c^T ONCE per contact step
        for c in range(k):
            var li = self.contacts[c].link_idx
            var pw = self.contacts[c].point_w
            var n_out = self.contacts[c].normal_out
            var t1 = self.contacts[c].t1
            var t2 = self.contacts[c].t2

            # Initial relative velocity at contact c
            var v_link = art.link_point_world_velocity(li, self.contacts[c].point_local, self.fk, self.v_links)
            var v_rel = v_link - self.contacts[c].b_vel
            self.init_vn[c] = v_rel.dot(n_out)
            self.init_vt1[c] = v_rel.dot(t1)
            self.init_vt2[c] = v_rel.dot(t2)

            # Normal unit test-impulse response
            self.unit_forces[li] = SpatialVec6(pw.cross(n_out), n_out)
            var dqn = art.aba_forward_dynamics(art.q, self.qd_zero, self.tau_zero, Vec3d(), self.unit_forces, 0.0)
            for d in range(dof):
                self.contact_dq_n[c * dof + d] = dqn[d]
            self._propagate_dq_to_dv(art, 0, c * dof)
            for r in range(k):
                var r_li = self.contacts[r].link_idx
                var dv_r = art.link_point_world_velocity(r_li, self.contacts[r].point_local, self.fk, self.dv_links)
                var g_rn = dv_r.dot(self.contacts[r].normal_out)
                if r == c:
                    if g_rn < 1.0e-8:
                        g_rn = 1.0 / max(0.25, art.links[li].inertia.mass)
                    g_rn += self.contacts[r].b_inv_eff_n
                self.delassus_nn[r * k + c] = g_rn

            # Tangent-1 unit test-impulse response
            self.unit_forces[li] = SpatialVec6(pw.cross(t1), t1)
            var dqt1 = art.aba_forward_dynamics(art.q, self.qd_zero, self.tau_zero, Vec3d(), self.unit_forces, 0.0)
            for d in range(dof):
                self.contact_dq_t1[c * dof + d] = dqt1[d]
            self._propagate_dq_to_dv(art, 1, c * dof)
            for r in range(k):
                var r_li = self.contacts[r].link_idx
                var dv_r = art.link_point_world_velocity(r_li, self.contacts[r].point_local, self.fk, self.dv_links)
                self.delassus_nt1[r * k + c] = dv_r.dot(self.contacts[r].normal_out)
                if r == c:
                    var g_t1 = dv_r.dot(t1)
                    if g_t1 < 1.0e-8:
                        g_t1 = 1.0 / max(0.25, art.links[li].inertia.mass)
                    self.delassus_t1t1[c] = g_t1 + self.contacts[c].b_inv_eff_t1

            # Tangent-2 unit test-impulse response
            self.unit_forces[li] = SpatialVec6(pw.cross(t2), t2)
            var dqt2 = art.aba_forward_dynamics(art.q, self.qd_zero, self.tau_zero, Vec3d(), self.unit_forces, 0.0)
            for d in range(dof):
                self.contact_dq_t2[c * dof + d] = dqt2[d]
            self._propagate_dq_to_dv(art, 2, c * dof)
            for r in range(k):
                var r_li = self.contacts[r].link_idx
                var dv_r = art.link_point_world_velocity(r_li, self.contacts[r].point_local, self.fk, self.dv_links)
                self.delassus_nt2[r * k + c] = dv_r.dot(self.contacts[r].normal_out)
                if r == c:
                    var g_t2 = dv_r.dot(t2)
                    if g_t2 < 1.0e-8:
                        g_t2 = 1.0 / max(0.25, art.links[li].inertia.mass)
                    self.delassus_t2t2[c] = g_t2 + self.contacts[c].b_inv_eff_t2

            self.unit_forces[li] = SpatialVec6()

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

        # 3. Apply converged generalized impulses to `art.qd`, refresh `v_links`, and add steady support wrenches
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
            # Mild continuous penalty support wrench for resting contact penetration stability
            var li = self.contacts[c].link_idx
            var diag_n = max(1.0e-6, self.delassus_nn[c * k + c])
            var eff_m = (1.0 / diag_n) * self.contacts[c].inv_pt_weight
            var f_pen = max(0.0, eff_m * (0.20 / (safe_h * safe_h)) * self.contacts[c].depth)
            if f_pen > 0.0:
                var fw = self.contacts[c].normal_out * f_pen
                self.step_ext[li] = self.step_ext[li] + SpatialVec6(self.contacts[c].point_w.cross(fw), fw)

        for d in range(dof):
            art.qd[d] += self.dq_accum[d]
        self.refresh_velocities(art)
        self.solve_count += 1
        _ = n_links
        return k
