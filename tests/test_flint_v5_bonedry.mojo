"""Flint Engine v5 BoneDry-Inspired Rigging, Kinematics & Exact Inertia Suite (`test_flint_v5_bonedry.mojo`).

Verifies all 5 Pure-Mojo 1.2 capabilities adapted from wrong-nebula/bonedry (MIT License):
  1. Blow & Binstock exact watertight polyhedral mass, COM & Jacobi principal inertia tensor
  2. Buss & Kim SDLS Jacobian IK + SVD null-space stacking, Swing-Cone FABRIK & Two-Hand Grip
  3. Bollo quintic zero-overshoot inertialization & Holden exact R^3 / SO(3) semigroup springs
  4. Rotational Conservative Advancement (RCA) swept convex CCD & XPBD gear/piston/tendon couplers
  5. Declarative Rig-Pipe DSL & Zero-GPU 8-frame contact-sheet PNG renderer
"""
from std.collections import List
from std.math import abs
from std.testing import assert_equal, assert_false, assert_true

from flint.anim.inertialize import (
    InertializeQuat,
    InertializeScalar,
    InertializeVec3,
    quat_from_scaled_angle_axis,
    spring_damper_exact_f32,
    spring_damper_exact_quat,
    spring_damper_exact_vec3,
)
from flint.anim.jacobian_ik import (
    IkChain,
    IkJoint,
    solve_ik_fabrik,
    solve_ik_sdls,
    solve_two_hand_grip,
)
from flint.anim.rig_pipe import (
    eval_rig_pipe,
    render_rig_contact_sheet_png,
    rig_pipe_spec,
)
from flint.core.math import Quat, Vec3
from flint.physics.narrowphase import ConvexHull
from flint.physics.poly_inertia import compute_brep_inertia
from flint.physics.rca_ccd import (
    swept_hull_rca,
    xpbd_gear_couple,
    xpbd_piston_actuator,
    xpbd_spatial_tendon,
)
from flint.procedural.brep import brep_box, brep_transformed


def _box_hull_verts(hx: Float32, hy: Float32, hz: Float32) -> List[Vec3]:
    var v = List[Vec3]()
    v.append(Vec3(-hx, -hy, -hz)); v.append(Vec3(hx, -hy, -hz))
    v.append(Vec3(-hx, hy, -hz));  v.append(Vec3(hx, hy, -hz))
    v.append(Vec3(-hx, -hy, hz));  v.append(Vec3(hx, -hy, hz))
    v.append(Vec3(-hx, hy, hz));   v.append(Vec3(hx, hy, hz))
    return v^


def test_blow_binstock_exact_inertia() raises:
    # 2 x 3 x 4 box, density 1000 => M = 24000 kg
    # Analytical principal moments: M/12 * (4+9, 4+16, 9+16) = (26000, 40000, 50000)
    var rot = quat_from_scaled_angle_axis(Vec3(0.4, 0.7, -0.3))
    var box = brep_transformed(brep_box(Float32(2.0), Float32(3.0), Float32(4.0)), Vec3(5.0, -3.0, 2.0), rot)
    var iner = compute_brep_inertia(box, 1000.0)
    assert_true(iner.valid)
    assert_true(abs(iner.mass - 24000.0) < 1e-2)
    assert_true((iner.center_of_mass - Vec3(5.0, -3.0, 2.0)).length() < Float32(1e-3))
    assert_true(abs(Float64(iner.principal_moments.x) - 26000.0) < 1.0)
    assert_true(abs(Float64(iner.principal_moments.y) - 40000.0) < 1.0)
    assert_true(abs(Float64(iner.principal_moments.z) - 50000.0) < 1.0)


def test_sdls_jacobian_fabrik_and_two_hand_grip() raises:
    # 1. 5-DOF redundant serial robot arm with SDLS + null-space posture stacking
    var chain = IkChain(Vec3(0.0, 0.0, 0.0))
    chain.joints.append(IkJoint.make(Vec3(0.0, 1.0, 0.0), Vec3(0.45, 0.0, 0.0), -140.0, 140.0, 0.0))
    chain.joints.append(IkJoint.make(Vec3(0.0, 0.0, 1.0), Vec3(0.45, 0.0, 0.0), -130.0, 130.0, 15.0))
    chain.joints.append(IkJoint.make(Vec3(0.0, 0.0, 1.0), Vec3(0.40, 0.0, 0.0), -130.0, 130.0, -15.0))
    chain.joints.append(IkJoint.make(Vec3(0.0, 1.0, 0.0), Vec3(0.35, 0.0, 0.0), -130.0, 130.0, 0.0))
    chain.joints.append(IkJoint.make(Vec3(0.0, 0.0, 1.0), Vec3(0.30, 0.0, 0.0), -120.0, 120.0, 0.0))

    var sol = solve_ik_sdls(chain, Vec3(1.05, 0.65, 0.35), max_iters=60, tol=Float32(5e-4))
    assert_true(sol.converged)
    assert_true(sol.residual_m < Float32(1e-3))
    for i in range(len(chain.joints)):
        assert_true(chain.joints[i].angle >= chain.joints[i].min_angle - Float32(1e-5))
        assert_true(chain.joints[i].angle <= chain.joints[i].max_angle + Float32(1e-5))

    # 2. Swing-cone FABRIK preserving exact bone lengths
    var pts = List[Vec3]()
    for i in range(5):
        pts.append(Vec3(Float32(i) * Float32(0.4), 0.0, 0.0))
    var fsol = solve_ik_fabrik(pts, Vec3(0.95, 0.72, 0.25), max_cone_deg=Float32(75.0))
    assert_true(fsol.converged)
    assert_true(fsol.residual_m < Float32(1e-3))
    for i in range(4):
        assert_true(abs((pts[i + 1] - pts[i]).length() - Float32(0.4)) < Float32(1e-4))

    # 3. Two-hand weapon grip solver
    var w_rot = quat_from_scaled_angle_axis(Vec3(0.15, 0.3, -0.2))
    var grip = solve_two_hand_grip(
        weapon_origin=Vec3(0.05, 1.15, 0.38),
        weapon_rot=w_rot,
        main_grip_local=Vec3(0.0, -0.05, 0.0),
        off_grip_local=Vec3(0.0, -0.22, 0.0),
        shoulder_r=Vec3(0.20, 1.40, 0.0), upper_r=Float32(0.34), lower_r=Float32(0.32),
        shoulder_l=Vec3(-0.20, 1.40, 0.0), upper_l=Float32(0.34), lower_l=Float32(0.32),
    )
    assert_true(grip.main_residual_m < Float32(1e-3))
    assert_true(grip.off_residual_m < Float32(1e-3))


def test_bollo_inertialize_and_holden_semigroup_springs() raises:
    # 1. Holden exact closed-form semigroup invariance: step(dt) == step(dt/2) o step(dt/2)
    var s1 = spring_damper_exact_f32(Float32(2.5), Float32(-1.3), Float32(0.4), Float32(0.15), Float32(0.20))
    var sh = spring_damper_exact_f32(Float32(2.5), Float32(-1.3), Float32(0.4), Float32(0.15), Float32(0.10))
    var s2 = spring_damper_exact_f32(sh[0], sh[1], Float32(0.4), Float32(0.15), Float32(0.10))
    assert_true(abs(s1[0] - s2[0]) < Float32(1e-5))
    assert_true(abs(s1[1] - s2[1]) < Float32(1e-5))

    var v1 = spring_damper_exact_vec3(Vec3(1.0, -2.0, 0.5), Vec3(0.4, 0.8, -0.2), Vec3(), Float32(0.12), Float32(0.16))
    var vh = spring_damper_exact_vec3(Vec3(1.0, -2.0, 0.5), Vec3(0.4, 0.8, -0.2), Vec3(), Float32(0.12), Float32(0.08))
    var v2 = spring_damper_exact_vec3(vh[0], vh[1], Vec3(), Float32(0.12), Float32(0.08))
    assert_true((v1[0] - v2[0]).length() < Float32(1e-4))

    var q0 = quat_from_scaled_angle_axis(Vec3(0.4, -0.6, 0.2))
    var qg = quat_from_scaled_angle_axis(Vec3(-0.1, 0.3, 0.1))
    var w0 = Vec3(0.5, -0.4, 0.3)
    var q1 = spring_damper_exact_quat(q0, w0, qg, Float32(0.18), Float32(0.16))
    var qh = spring_damper_exact_quat(q0, w0, qg, Float32(0.18), Float32(0.08))
    var q2 = spring_damper_exact_quat(qh[0], qh[1], qg, Float32(0.18), Float32(0.08))
    assert_true(abs(q1[0].dot(q2[0])) > Float32(0.9999))

    # 2. Bollo quintic inertializer: guaranteed zero overshoot across velocity cases
    var iz = InertializeScalar()
    iz.start(Float32(1.5), Float32(-12.0), Float32(0.5))
    assert_true(abs(iz.evaluate_at(Float32(0.0)) - Float32(1.5)) < Float32(1e-4))
    for k in range(51):
        var t = Float32(k) * Float32(0.01)
        var val = iz.evaluate_at(t)
        assert_true(val >= Float32(-1e-6))  # Strictly zero overshoot below 0!
    assert_true(abs(iz.evaluate_at(Float32(0.5))) < Float32(1e-6))

    var izv = InertializeVec3()
    izv.start(Vec3(1.0, 0.5, -0.2), Vec3(-2.0, 0.0, 0.0), Float32(0.3))
    assert_true(izv.evaluate_at(Float32(0.3)).length() < Float32(1e-5))

    var izq = InertializeQuat()
    izq.start(q0, qg, w0, Float32(0.3))
    var q_done = izq.apply(qg, Float32(0.35))
    assert_true(abs(q_done.dot(qg)) > Float32(0.9999))


def test_rca_swept_ccd_and_mechanical_xpbd_couplers() raises:
    # 1. Fast spinning long bar sweeps into a stationary target block mid-frame (RCA catches it!)
    var bar = ConvexHull(_box_hull_verts(Float32(1.2), Float32(0.06), Float32(0.06)))
    var blk = ConvexHull(_box_hull_verts(Float32(0.15), Float32(0.15), Float32(0.15)))
    # Bar starts aligned with +X (misses target at (0, 0, 0.85)), spins 180 deg around Y in dt=1s -> strikes target near t~0.5!
    var hit = swept_hull_rca(
        bar, Vec3(0.0, 0.0, 0.0), Quat.identity(), Vec3(), Vec3(0.0, 3.14159, 0.0),
        blk, Vec3(0.0, 0.0, 0.85), Quat.identity(), Vec3(), Vec3(),
        dt=Float32(1.0),
    )
    assert_true(hit.hit)
    assert_true(hit.toi > Float32(0.1) and hit.toi < Float32(0.9))

    # Distant miss returns hit=False
    var miss = swept_hull_rca(
        bar, Vec3(0.0, 0.0, 0.0), Quat.identity(), Vec3(), Vec3(0.0, 3.14159, 0.0),
        blk, Vec3(0.0, 0.0, 3.5), Quat.identity(), Vec3(), Vec3(),
        dt=Float32(1.0),
    )
    assert_false(miss.hit)

    # 2. Mechanical XPBD couplers: gear, piston, spatial pulley tendon
    var ta = Float32(1.0)
    var tb = Float32(0.0)
    var g_res = xpbd_gear_couple(ta, tb, Float32(0.0), Float32(1.0), Float32(2.0))
    assert_true(g_res < Float32(1e-5))
    assert_true(abs(tb - Float32(2.0)) < Float32(1e-5))

    var pa = Vec3(0.0, 0.0, 0.0)
    var pb = Vec3(0.2, 0.3, -0.1)
    var p_res = xpbd_piston_actuator(pa, pb, Float32(0.0), Float32(1.0), Vec3(1.0, 0.0, 0.0), Float32(0.85), Float32(0.3), Float32(1.2))
    assert_true(p_res < Float32(1e-5))
    assert_true(abs(pb.x - Float32(0.85)) < Float32(1e-5) and abs(pb.y) < Float32(1e-5))

    var aa = Vec3(0.0, 0.0, 0.0)
    var ab = Vec3(2.0, 0.0, 0.0)
    var pulleys = List[Vec3]()
    pulleys.append(Vec3(0.5, 0.5, 0.0))
    pulleys.append(Vec3(1.5, 0.5, 0.0))
    var t_res = xpbd_spatial_tendon(aa, ab, Float32(0.0), Float32(1.0), pulleys, Float32(2.0))
    assert_true(t_res < Float32(1e-4))


def test_rig_pipe_dsl_and_zero_gpu_contact_sheet_png() raises:
    assert_true(rig_pipe_spec().find("ik_sdls").or_else(-1) >= 0)

    var r1 = eval_rig_pipe("chain 4 0.45 | ik_sdls 0.85 0.55 0.15")
    assert_true(r1.ok and r1.residual < Float32(1e-3))

    var r2 = eval_rig_pipe("chain 4 0.40 | ik_fabrik 1.05 0.55 0.15 95")
    assert_true(r2.ok and r2.residual < Float32(1e-3))

    var r3 = eval_rig_pipe("quadruped_gait gallop 0.25")
    assert_true(r3.ok and len(r3.joints) == 19 and len(r3.edges_a) == 18)

    var r4 = eval_rig_pipe("gear 2.5 40 | piston 0.9 0.3 1.2 | inertia box 2 2 2 1000")
    assert_true(r4.ok and abs(r4.mass_kg - 8000.0) < 1e-2)

    # Zero-GPU 8-frame PNG contact sheet verification
    var png = render_rig_contact_sheet_png("quadruped_gallop", 640, 320)
    assert_true(len(png) > 1500)
    assert_equal(Int(png[0]), 0x89)
    assert_equal(Int(png[1]), 0x50)  # 'P'
    assert_equal(Int(png[2]), 0x4E)  # 'N'
    assert_equal(Int(png[3]), 0x47)  # 'G'

    var png_ik = render_rig_contact_sheet_png("ik_sweep", 640, 320)
    assert_true(len(png_ik) > 1500)


def main() raises:
    test_blow_binstock_exact_inertia()
    print("  [PASS] test_blow_binstock_exact_inertia")
    test_sdls_jacobian_fabrik_and_two_hand_grip()
    print("  [PASS] test_sdls_jacobian_fabrik_and_two_hand_grip")
    test_bollo_inertialize_and_holden_semigroup_springs()
    print("  [PASS] test_bollo_inertialize_and_holden_semigroup_springs")
    test_rca_swept_ccd_and_mechanical_xpbd_couplers()
    print("  [PASS] test_rca_swept_ccd_and_mechanical_xpbd_couplers")
    test_rig_pipe_dsl_and_zero_gpu_contact_sheet_png()
    print("  [PASS] test_rig_pipe_dsl_and_zero_gpu_contact_sheet_png")
    print("ALL 5 BONEDRY RIGGING, KINEMATICS & INERTIA TESTS PASSED")
