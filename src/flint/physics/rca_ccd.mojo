"""Rotational Conservative Advancement (RCA) Swept CCD & Mechanical XPBD Couplers (`flint.physics.rca_ccd`).

100% Pure Mojo 1.2 continuous collision detection & mechanical robotics constraints:
  - `swept_convex_rca`: Mirtich / Coumans Rotational Conservative Advancement for translating
    + rotating convex hulls (`toi` in `[0, 1]`, contact point, unit normal) using the exact
    angular motion upper bound `v_bound = max(0, v_rel . n) + |omega_a|*r_max_a + |omega_b|*r_max_b`.
  - `xpbd_gear_couple`: exact tooth-ratio angular constraint `theta_b - ratio * theta_a = 0`.
  - `xpbd_piston_actuator`: telescoping hydraulic piston enforcing axial extension in `[min, max]`
    plus transverse rail lock.
  - `xpbd_spatial_tendon`: multi-pulley tension-only cable constraint `sum(|seg_k|) <= max_length`.
"""
from std.collections import List
from std.math import abs, max, min, sqrt

from flint.anim.inertialize import quat_from_scaled_angle_axis
from flint.core.math import Quat, Vec3
from flint.physics.narrowphase import ConvexHull, SupportShape, gjk_distance_support


@fieldwise_init
struct RcaHit(Copyable, ImplicitlyCopyable, Movable):
    var hit: Bool
    var toi: Float32
    var iterations: Int
    var point: Vec3
    var normal: Vec3
    var min_distance: Float32

    @staticmethod
    def miss(min_d: Float32 = Float32(1e9), iters: Int = 0) -> Self:
        return Self(False, Float32(1.0), iters, Vec3(), Vec3(0.0, 1.0, 0.0), min_d)


def swept_support_rca(
    shape_a: SupportShape,
    pos_a0: Vec3,
    rot_a0: Quat,
    vel_a: Vec3,
    ang_vel_a: Vec3,
    shape_b: SupportShape,
    pos_b0: Vec3,
    rot_b0: Quat,
    vel_b: Vec3,
    ang_vel_b: Vec3,
    dt: Float32 = 1.0,
    contact_eps: Float32 = 1e-3,
    max_iters: Int = 64,
    max_toi: Float32 = 1.0,
) -> RcaHit:
    """Zero-allocation bilateral Rotational Conservative Advancement (RCA) for any two
    stack-only `SupportShape`s (`Point`/`Sphere`, `Segment`, `Capsule`, `Box`, `Triangle`,
    `ConvexHull`) using exact GJK closest-point distance with persisted hill-climbing hints
    and exact bilateral angular motion upper bound."""
    if not shape_a.is_valid() or not shape_b.is_valid() or dt <= Float32(0.0):
        return RcaHit.miss()
    var clamped_max_toi = max(Float32(0.0), min(Float32(1.0), max_toi))
    var r_a = shape_a.max_radius()
    var r_b = shape_b.max_radius()
    var margins = shape_a.radius + shape_b.radius
    var rot_bound = ang_vel_a.length() * r_a + ang_vel_b.length() * r_b
    var rel_vel = vel_b - vel_a  # velocity of B toward A along n (pointing B -> A)
    var t = Float32(0.0)
    var min_d = Float32(1e9)
    var qa0 = rot_a0.normalized()
    var qb0 = rot_b0.normalized()
    var last_n = Vec3(0.0, 1.0, 0.0)
    var hint_a = 0
    var hint_b = 0

    for it in range(max_iters):
        var t_sec = t * dt
        var pa = pos_a0 + vel_a * t_sec
        var pb = pos_b0 + vel_b * t_sec
        var qa = (quat_from_scaled_angle_axis(ang_vel_a * t_sec) * qa0).normalized()
        var qb = (quat_from_scaled_angle_axis(ang_vel_b * t_sec) * qb0).normalized()
        var gjk = gjk_distance_support(
            shape_a, pa, qa, shape_b, pb, qb, hint_a, hint_b, use_margin=False
        )
        var d_core = Float32(0.0) if gjk.overlapping else gjk.distance
        var d = d_core - margins
        var n_b_to_a = -gjk.normal_a_to_b if (not gjk.overlapping and d_core > Float32(1.0e-6)) else last_n
        var pt = gjk.point_b + n_b_to_a * shape_b.radius
        if margins <= Float32(0.0):
            pt = (gjk.point_a + gjk.point_b) * Float32(0.5)
        if d < min_d:
            min_d = d
        if gjk.overlapping or d <= contact_eps:
            return RcaHit(True, t, it + 1, pt, n_b_to_a, max(Float32(0.0), d))
        last_n = n_b_to_a
        var v_close = rel_vel.dot(n_b_to_a) + rot_bound
        if v_close <= Float32(1e-6):
            return RcaHit.miss(min_d, it + 1)
        var step_t = (d / v_close) / dt
        t += max(step_t, Float32(1e-4))
        if t > clamped_max_toi:
            return RcaHit.miss(min_d, it + 1)
    return RcaHit.miss(min_d, max_iters)


def swept_hull_rca(
    hull_a: ConvexHull,
    pos_a0: Vec3,
    rot_a0: Quat,
    vel_a: Vec3,
    ang_vel_a: Vec3,
    hull_b: ConvexHull,
    pos_b0: Vec3,
    rot_b0: Quat,
    vel_b: Vec3,
    ang_vel_b: Vec3,
    dt: Float32 = 1.0,
    contact_eps: Float32 = 1e-3,
    max_iters: Int = 64,
) -> RcaHit:
    """Zero-allocation bilateral Rotational Conservative Advancement (RCA) for two
    `ConvexHull`s delegating directly to `swept_support_rca`."""
    if len(hull_a.vertices) == 0 or len(hull_b.vertices) == 0 or dt <= Float32(0.0):
        return RcaHit.miss()
    var hit = swept_support_rca(
        SupportShape.hull(hull_a), pos_a0, rot_a0, vel_a, ang_vel_a,
        SupportShape.hull(hull_b), pos_b0, rot_b0, vel_b, ang_vel_b,
        dt, contact_eps, max_iters,
    )
    _ = len(hull_a.vertices)
    _ = len(hull_b.vertices)
    return hit


def swept_convex_rca(
    verts_a: List[Vec3],
    pos_a0: Vec3,
    rot_a0: Quat,
    vel_a: Vec3,
    ang_vel_a: Vec3,
    verts_b: List[Vec3],
    pos_b0: Vec3,
    rot_b0: Quat,
    vel_b: Vec3,
    ang_vel_b: Vec3,
    dt: Float32 = 1.0,
    contact_eps: Float32 = 1e-3,
    max_iters: Int = 64,
) -> RcaHit:
    """Compatibility wrapper forwarding vertex-list RCA queries straight to `swept_hull_rca`."""
    if len(verts_a) == 0 or len(verts_b) == 0 or dt <= Float32(0.0):
        return RcaHit.miss()
    var ha = ConvexHull(verts_a)
    var hb = ConvexHull(verts_b)
    return swept_hull_rca(
        ha, pos_a0, rot_a0, vel_a, ang_vel_a,
        hb, pos_b0, rot_b0, vel_b, ang_vel_b,
        dt, contact_eps, max_iters,
    )


# ---------------------------------------------------------------------------
# Mechanical XPBD Couplers (Gear, Hydraulic Piston, Spatial Pulley Tendon)
# ---------------------------------------------------------------------------

def xpbd_gear_couple(
    mut theta_a: Float32,
    mut theta_b: Float32,
    inv_i_a: Float32,
    inv_i_b: Float32,
    ratio_b_over_a: Float32,
    compliance: Float32 = 0.0,
    dt: Float32 = 1.0 / 60.0,
) -> Float32:
    """XPBD angular gear coupler enforcing `C = theta_b - ratio * theta_a = 0`. Returns residual."""
    var c = theta_b - ratio_b_over_a * theta_a
    var ga = -ratio_b_over_a
    var gb = Float32(1.0)
    var alpha = compliance / max(Float32(1e-10), dt * dt)
    var w = inv_i_a * ga * ga + inv_i_b * gb * gb + alpha
    if w <= Float32(1e-12):
        return abs(c)
    var dl = -c / w
    theta_a += inv_i_a * ga * dl
    theta_b += inv_i_b * gb * dl
    return abs(theta_b - ratio_b_over_a * theta_a)


def xpbd_piston_actuator(
    mut pos_a: Vec3,
    mut pos_b: Vec3,
    inv_m_a: Float32,
    inv_m_b: Float32,
    axis: Vec3,
    target_ext: Float32,
    min_ext: Float32,
    max_ext: Float32,
    compliance: Float32 = 0.0,
    dt: Float32 = 1.0 / 60.0,
) -> Float32:
    """Telescoping hydraulic piston enforcing axial extension in `[min_ext, max_ext]` + rail lock."""
    var ax = axis.normalized()
    var tgt = max(min_ext, min(max_ext, target_ext))
    var delta = pos_b - pos_a
    var cur_ext = delta.dot(ax)
    var err_vec = (delta - ax * cur_ext) + ax * (cur_ext - tgt)
    var alpha = compliance / max(Float32(1e-10), dt * dt)
    var w = inv_m_a + inv_m_b + alpha
    if w <= Float32(1e-12):
        return err_vec.length()
    var corr = err_vec * (Float32(1.0) / w)
    pos_a = pos_a + corr * inv_m_a
    pos_b = pos_b - corr * inv_m_b
    var after = (pos_b - pos_a) - ax * tgt
    return after.length()


def xpbd_spatial_tendon(
    mut anchor_a: Vec3,
    mut anchor_b: Vec3,
    inv_m_a: Float32,
    inv_m_b: Float32,
    pulleys: List[Vec3],
    max_length: Float32,
    compliance: Float32 = 0.0,
    dt: Float32 = 1.0 / 60.0,
) -> Float32:
    """Tension-only routed pulley tendon enforcing `total_path_length <= max_length`. Returns residual."""
    var total = Float32(0.0)
    var dir_a: Vec3
    var dir_b: Vec3
    if len(pulleys) == 0:
        var ab = anchor_b - anchor_a
        total = ab.length()
        if total <= max_length or total < Float32(1e-7):
            return Float32(0.0)
        dir_a = ab * (Float32(1.0) / total)
        dir_b = dir_a * Float32(-1.0)
    else:
        var v0 = pulleys[0] - anchor_a
        var l0 = v0.length()
        total += l0
        dir_a = v0 * (Float32(1.0) / l0) if l0 > Float32(1e-7) else Vec3()
        for i in range(len(pulleys) - 1):
            total += (pulleys[i + 1] - pulleys[i]).length()
        var vn = pulleys[len(pulleys) - 1] - anchor_b
        var ln = vn.length()
        total += ln
        dir_b = vn * (Float32(1.0) / ln) if ln > Float32(1e-7) else Vec3()

    var excess = total - max_length
    if excess <= Float32(0.0):
        return Float32(0.0)
    var alpha = compliance / max(Float32(1e-10), dt * dt)
    var w = inv_m_a + inv_m_b + alpha
    if w <= Float32(1e-12):
        return excess
    var step = excess / w
    anchor_a = anchor_a + dir_a * (inv_m_a * step)
    anchor_b = anchor_b + dir_b * (inv_m_b * step)
    return max(Float32(0.0), excess - (inv_m_a + inv_m_b) * step)
