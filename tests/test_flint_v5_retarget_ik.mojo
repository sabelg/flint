"""Flint v5 IK retargeting suite (`test_flint_v5_retarget_ik.mojo`), synthetic skeletons only.

A procedural walk on a source humanoid (planted stance foot, arms hanging close to the body, the
head nodding past its cone every other step) is retargeted onto a target with shorter legs, a
wider body and narrower shoulders, once with every correction off (rotation transfer + foot IK)
and once with ground fit, split root scaling, collision and joint limits. `retarget_report` is
the gate: soles on / above the floor, arms out of the body, no limit violations, bounded jitter
and skating, small effector direction error. Also: swing-twist limits on single rotations, and
`retarget_body_from_model` on a boxed skinned model.
"""
from std.math import abs, sin, cos
from std.testing import assert_true, assert_equal
from flint.core.math import Quat, Vec3
from flint.assets.model import NativeModel, NativeNode, NativeMesh, NativeSkin
from flint.anim.retarget import (
    RetargetSkeleton, RetargetClip, detect_humanoid_roles, skeleton_from_model, ROLE_COUNT,
    R_NECK, R_L_LOWER_LEG, R_L_FOOT, R_L_TOES, R_R_FOOT, R_R_TOES, R_HIPS, R_SPINE, R_CHEST, R_HEAD,
)
from flint.anim.retarget_ik import (
    RetargetIkConfig, RetargetBody, SolePoint, BodyCapsule, retarget_ik, retarget_report, humanoid_limits,
    limit_rotation, retarget_body_from_model, contact_phases,
)


def humanoid(leg: Float32, shoulder: Float32, hip_w: Float32) -> RetargetSkeleton:
    """A T-pose humanoid facing +Z with Mixamo names; ankles `0.09` above the floor."""
    var s = RetargetSkeleton()
    var hips = s.add("Hips", -1, Vec3(0, 0.09 + 2 * leg + 0.05, 0))
    var spine = s.add("Spine", hips, Vec3(0, 0.1, 0))
    var chest = s.add("Spine2", spine, Vec3(0, 0.2, 0))
    var neck = s.add("Neck", chest, Vec3(0, 0.2, 0))
    var head = s.add("Head", neck, Vec3(0, 0.1, 0))
    _ = s.add("HeadTop_End", head, Vec3(0, 0.2, 0))
    for side in range(2):
        var sx = Float32(1) if side == 0 else Float32(-1)
        var pre = String("Left") if side == 0 else String("Right")
        var sh = s.add(pre + "Shoulder", chest, Vec3(sx * 0.04, 0.15, 0))
        var ua = s.add(pre + "Arm", sh, Vec3(sx * shoulder, 0, 0))
        var fa = s.add(pre + "ForeArm", ua, Vec3(sx * 0.27, 0, 0))
        _ = s.add(pre + "Hand", fa, Vec3(sx * 0.25, 0, 0))
    for side in range(2):
        var sx = Float32(1) if side == 0 else Float32(-1)
        var pre = String("Left") if side == 0 else String("Right")
        var ul = s.add(pre + "UpLeg", hips, Vec3(sx * hip_w, -0.05, 0))
        var ll = s.add(pre + "Leg", ul, Vec3(0, -leg, 0.0))
        var ft = s.add(pre + "Foot", ll, Vec3(0, -leg, 0))
        _ = s.add(pre + "ToeBase", ft, Vec3(0, -0.07, 0.12))
    return s^


def _rx(a: Float32) -> Quat:
    return Quat.from_axis_angle(Vec3(1, 0, 0), a)


def _rz(a: Float32) -> Quat:
    return Quat.from_axis_angle(Vec3(0, 0, 1), a)


def synthetic_walk(skel: RetargetSkeleton, frames: Int, rate: Float32, slide: Float32 = 0,
                   twist: Float32 = 0) -> RetargetClip:
    """One step cycle per second: thighs swing +-0.45 rad, knees flex in swing, arms hang 3 deg
    from vertical and swing against the legs, the head nods 70 deg down every other step. The
    root moves so the lower ankle stays planted and the lowest sole point touches y = 0. With
    `slide` (m/s) or `twist` (rad) the feet are kept level, the planted ankle drifts forward and
    the feet yaw back and forth, the way noisy mocap skates."""
    var clip = RetargetClip(skel.copy(), rate)
    var n = skel.count()
    var idx = List[Int]()
    for name in ["LeftUpLeg", "LeftLeg", "RightUpLeg", "RightLeg", "LeftArm", "RightArm", "Neck", "LeftFoot", "RightFoot",
                 "LeftToeBase", "RightToeBase"]:
        idx.append(skel.index_of(name))
    var root = Vec3(0, skel.rest_t[0].y, 0)
    var prev_stance = -1
    var prev_ankle = Vec3(0, 0, 0)
    var wp = List[Vec3]()
    var wr = List[Quat]()
    for f in range(frames):
        var ph = Float32(6.2831853) * Float32(f) / rate
        var local = skel.rest_r.copy()
        for side in range(2):
            var p = ph + (Float32(0) if side == 0 else Float32(3.14159265))
            local[idx[side * 2]] = _rx(-0.45 * sin(p))
            var k = sin(p + 0.9)
            local[idx[side * 2 + 1]] = _rx(0.9 * max(Float32(0), k) * max(Float32(0), k))
            var down = Float32(-1.52) if side == 0 else Float32(1.52)
            local[idx[4 + side]] = _rx(0.35 * sin(p)).multiply(_rz(down))
        var nod = sin(ph * 0.5)
        local[idx[6]] = _rx(1.22 * max(Float32(0), nod) * max(Float32(0), nod))
        if slide != 0 or twist != 0:
            # level feet (counter-rotated against thigh and knee), twisting about +Y
            for side in range(2):
                var leg = local[idx[side * 2]].multiply(local[idx[side * 2 + 1]]).normalized()
                var tw = Quat.from_axis_angle(Vec3(0, 1, 0), twist * sin(ph * 2.0 + Float32(side)))
                local[idx[7 + side]] = leg.conjugate().multiply(tw).normalized()
        skel.world(local, root, wp, wr)
        # lowest sole point on the floor
        var low: Float32 = 1e9
        for side in range(2):
            low = min(low, wp[idx[7 + side]].y - 0.09)
            low = min(low, wp[idx[9 + side]].y - 0.02)
        root.y -= low
        skel.world(local, root, wp, wr)
        # the lower ankle stays where it was
        var stance = 0 if wp[idx[7]].y <= wp[idx[8]].y else 1
        if stance == prev_stance:
            var d = prev_ankle - wp[idx[7 + stance]]
            root = Vec3(root.x + d.x, root.y, root.z + d.z + slide / rate)
            skel.world(local, root, wp, wr)
        prev_stance = stance
        prev_ankle = wp[idx[7 + stance]]
        clip.rotations.append(local^)
        clip.root.append(root)
    _ = n
    return clip^


def target_body(skel: RetargetSkeleton) -> RetargetBody:
    """Soles (heel under the ankle, tip under the toes), a wide torso and a head capsule."""
    var b = RetargetBody()
    b.valid = True
    b.floor = 0
    for side in range(2):
        var pre = String("Left") if side == 0 else String("Right")
        var ft = skel.index_of(pre + "Foot")
        var toe = skel.index_of(pre + "ToeBase")
        b.soles.append(SolePoint(side, ft, Vec3(0, -0.09, -0.05)))
        b.soles.append(SolePoint(side, toe, Vec3(0, -0.02, 0.05)))
        b.sole_height[side] = 0.09
    b.capsules.append(BodyCapsule(skel.index_of("Hips"), Vec3(0, -0.05, 0), Vec3(0, 0.1, 0), 0.17))
    b.capsules.append(BodyCapsule(skel.index_of("Spine"), Vec3(0, 0, 0), Vec3(0, 0.2, 0), 0.16))
    b.capsules.append(BodyCapsule(skel.index_of("Spine2"), Vec3(0, 0, 0), Vec3(0, 0.2, 0), 0.16))
    b.capsules.append(BodyCapsule(skel.index_of("Head"), Vec3(0, 0, 0), Vec3(0, 0.12, 0), 0.1))
    for k in range(4):
        b.limb_radius[k] = 0.04
    return b^


def test_synthetic_walk_gate() raises:
    var src_skel = humanoid(0.43, 0.13, 0.1)
    var tgt = humanoid(0.36, 0.1, 0.12)
    var src = synthetic_walk(src_skel, 240, 60)
    var sm = detect_humanoid_roles(src.skeleton)
    var tm = detect_humanoid_roles(tgt)
    assert_equal(sm.mapped(), ROLE_COUNT, "source roles " + String(sm))
    assert_equal(tm.mapped(), ROLE_COUNT, "target roles " + String(tm))
    var body = target_body(tgt)
    var plain_cfg = RetargetIkConfig.plain()
    var plain = retarget_ik(src, tgt, sm, tm, List[Int](), body, plain_cfg)
    var rp = retarget_report(src, plain, body)
    var cfg = RetargetIkConfig()
    var full = retarget_ik(src, tgt, sm, tm, List[Int](), body, cfg)
    var rf = retarget_report(src, full, body)
    print("  plain:", rp)
    print("  full: ", rf)
    print("  full: hip_drop_max", full.hip_drop_max, "collision_frames", full.collision_frames,
          "limit_corrections", full.limit_corrections, "scale", full.scale, "scale_h", full.scale_h)
    # split root scale: horizontal by the leg chain (0.72 / 0.86), vertical by hip height
    assert_true(abs(full.scale_h - Float32(0.72 / 0.86)) < 1e-4, "leg-chain ratio " + String(full.scale_h))
    assert_true(abs(full.scale - plain.scale) < 1e-6 and abs(full.scale - full.scale_h) > 1e-3)
    # the plain transfer shows every problem the corrections are for
    assert_true(rp.arm_penetration_max > 0.02, "plain arms sink into the wide torso")
    assert_true(rp.limit_violations > 0, "plain head nod passes the neck cone")
    # gate
    assert_true(rf.penetration_max <= 0.005, "soles above the floor: " + String(rf.penetration_max))
    assert_true(rf.float_mean <= 0.01, "planted soles on the floor: " + String(rf.float_mean))
    assert_true(rf.arm_penetration_max <= 0.005, "arms out of the body: " + String(rf.arm_penetration_max))
    assert_equal(rf.limit_violations, 0, "no joint-limit violations")
    # the procedural source drags its swing foot near the floor; planted (pinned) feet must
    # skate well below both the plain transfer and the scaled source
    assert_true(rf.skate <= 0.5 * rp.skate and rf.skate <= 0.5 * rf.skate_source, "foot skating: " + String(rf.skate))
    assert_true(rf.jerk_ratio <= 2.5, "jitter: " + String(rf.jerk_ratio))
    assert_true(full.lock_phases >= 6, "foot-lock phases on both feet: " + String(full.lock_phases))
    assert_true(rf.knee_jump_max <= rp.knee_jump_max + 1, "no knee snaps beyond the plain IK: " + String(rf.knee_jump_max))
    assert_true(rf.direction_error_mean <= 12, "effector direction error: " + String(rf.direction_error_mean))
    print("  synthetic walk gate ok")


def test_foot_lock_gate() raises:
    """A source whose planted feet drift 6 cm/s and twist +-0.2 rad: foot locking holds the
    planted point (ankle, or the toes once the heel is up) and the heading, the old pin-only
    path (`foot_lock` off) lets the toes swing with the twist."""
    var src_skel = humanoid(0.43, 0.13, 0.1)
    var tgt = humanoid(0.36, 0.1, 0.12)
    var src = synthetic_walk(src_skel, 240, 60, 0.06, 0.2)
    var sm = detect_humanoid_roles(src.skeleton)
    var tm = detect_humanoid_roles(tgt)
    var body = target_body(tgt)
    var old_cfg = RetargetIkConfig()
    old_cfg.foot_lock = False
    var old = retarget_ik(src, tgt, sm, tm, List[Int](), body, old_cfg)
    var ro = retarget_report(src, old, body)
    var cfg = RetargetIkConfig()
    var res = retarget_ik(src, tgt, sm, tm, List[Int](), body, cfg)
    var rl = retarget_report(src, res, body)
    print("  pin only:", ro)
    print("  locked:  ", rl)
    print("  lock phases", res.lock_phases, "hip_drop_max", res.hip_drop_max)
    assert_true(res.lock_phases >= 6, "contact phases on both feet: " + String(res.lock_phases))
    assert_true(rl.planted_slide_source > 0.03, "the source's planted feet slide: " + String(rl.planted_slide_source))
    assert_true(rl.planted_slide <= 0.1 * rl.planted_slide_source, "locked feet hold still: " + String(rl.planted_slide))
    assert_true(rl.planted_slide <= 0.5 * ro.planted_slide, "better than pinning the ankle only: " + String(ro.planted_slide))
    # what is left is the swing foot dragging near the floor, which the source does too
    assert_true(rl.skate_floor <= 0.75 * rl.skate_floor_source and rl.skate_floor < ro.skate_floor,
                "skating below the source and the pin-only path: " + String(rl.skate_floor))
    assert_true(rl.penetration_max <= 0.005 and rl.float_mean <= 0.01, "soles on / above the floor")
    assert_true(rl.jerk_ratio <= 2.5, "no pops at lock boundaries: " + String(rl.jerk_ratio))
    # the knee's fastest frames come from early swing (shorter target legs), with or without
    # locking: the lock must not add to them
    assert_true(rl.knee_jump_max <= ro.knee_jump_max + 1, "no knee snaps from locking: " + String(rl.knee_jump_max))
    print("  foot lock gate ok")


def test_contact_phases() raises:
    """Hysteresis, gap filling and the minimum duration of `contact_phases`."""
    var h = List[Float32]()
    var v = List[Float32]()
    # 0-9 high, 10-29 down (frame 20 a small hop to 1.3 x h_on: stays on by hysteresis),
    # 30-31 up (a 2-frame gap: filled), 32-49 down, 50-59 high, 60-61 down (too short)
    for f in range(70):
        var hh: Float32 = 1.0
        if (f >= 10 and f < 30) or (f >= 32 and f < 50) or (f >= 60 and f < 62):
            hh = 0.0
        if f == 20:
            hh = 0.13
        h.append(hh)
        v.append(0.0)
    var c = contact_phases(h, v, 0.1, 1.0, 1.6, 4, 2)
    for f in range(70):
        var want = f >= 10 and f < 50
        assert_equal(c[f], want, "frame " + String(f))
    print("  contact phases (hysteresis, gaps, minimum duration) ok")


def test_limits() raises:
    var s = humanoid(0.4, 0.12, 0.1)
    var m = detect_humanoid_roles(s)
    var lims = humanoid_limits(s, m)
    assert_equal(len(lims), 6, "neck, head, 2 knees, 2 elbows")
    var knee = -1
    var neck = -1
    for k in range(len(lims)):
        if lims[k].joint == m.joint[R_L_LOWER_LEG]:
            knee = k
        if lims[k].joint == m.joint[R_NECK]:
            neck = k
    assert_true(knee >= 0 and neck >= 0)
    # knee: flexion (shin backward, +x rotation) passes, hyperextension and sideways bend clamp
    var ok = limit_rotation(lims[knee], _rx(1.0), Quat())
    assert_true(ok[1] < 1e-3, "flexion within range")
    var back = limit_rotation(lims[knee], _rx(-0.5), Quat())
    assert_true(back[1] > 0.4, "hyperextension clamped")
    var side = limit_rotation(lims[knee], _rz(0.6), Quat())
    assert_true(side[1] > 0.3, "sideways bend clamped to the off-axis tolerance")
    # neck: 70 deg nod -> 50 deg cone
    var nod = limit_rotation(lims[neck], _rx(1.22), Quat())
    assert_true(abs(nod[1] - (1.22 - 50 * 0.017453292)) < 0.01, "cone clamp " + String(nod[1]))
    print("  swing-twist limits ok")


def _box(mut m: NativeMesh, lo: Vec3, hi: Vec3, joint: Int):
    var base = len(m.positions) // 3
    for k in range(8):
        m.positions.append(hi.x if k & 1 else lo.x)
        m.positions.append(hi.y if k & 2 else lo.y)
        m.positions.append(hi.z if k & 4 else lo.z)
        m.joints.append(UInt16(joint)); m.joints.append(0); m.joints.append(0); m.joints.append(0)
        m.weights.append(1); m.weights.append(0); m.weights.append(0); m.weights.append(0)
    var q: List[Int] = [0, 1, 3, 0, 3, 2, 4, 7, 5, 4, 6, 7]
    for i in q:
        m.indices.append(base + i)


def test_body_from_model() raises:
    var s = humanoid(0.4, 0.12, 0.1)
    var model = NativeModel()
    var skin = NativeSkin()
    for j in range(s.count()):
        var nd = NativeNode()
        nd.name = s.names[j]
        nd.base_translation = s.rest_t[j]
        nd.translation = s.rest_t[j]
        model.nodes.append(nd^)
        skin.joints.append(j)
        if s.parents[j] >= 0:
            model.nodes[s.parents[j]].children.append(j)
    model.roots.append(0)
    model.skins.append(skin^)
    var t = skeleton_from_model(model, 0)
    var tm = detect_humanoid_roles(t)
    var p = List[Vec3]()
    var r = List[Quat]()
    t.rest_world(p, r)
    var mesh = NativeMesh()
    mesh.skin = 0
    for side in range(2):
        var a = p[tm.joint[R_L_FOOT if side == 0 else R_R_FOOT]]
        _box(mesh, Vec3(a.x - 0.04, a.y - 0.09, a.z - 0.06), Vec3(a.x + 0.04, a.y + 0.02, a.z + 0.06),
             t.node_of_joint[tm.joint[R_L_FOOT if side == 0 else R_R_FOOT]])
        var to = p[tm.joint[R_L_TOES if side == 0 else R_R_TOES]]
        _box(mesh, Vec3(to.x - 0.04, to.y - 0.02, to.z - 0.02), Vec3(to.x + 0.04, to.y + 0.02, to.z + 0.08),
             t.node_of_joint[tm.joint[R_L_TOES if side == 0 else R_R_TOES]])
    var h = p[tm.joint[R_HIPS]]
    _box(mesh, Vec3(h.x - 0.15, h.y - 0.1, h.z - 0.1), Vec3(h.x + 0.15, h.y + 0.1, h.z + 0.1), t.node_of_joint[tm.joint[R_HIPS]])
    var sp = p[tm.joint[R_SPINE]]
    _box(mesh, Vec3(sp.x - 0.15, sp.y, sp.z - 0.1), Vec3(sp.x + 0.15, sp.y + 0.2, sp.z + 0.1), t.node_of_joint[tm.joint[R_SPINE]])
    model.meshes.append(mesh^)
    var body = retarget_body_from_model(model, t, tm)
    print("  body:", body.summary())
    assert_true(body.valid, "both feet found")
    assert_true(abs(body.floor - (p[tm.joint[R_L_FOOT]].y - 0.09)) < 1e-5, "floor = lowest sole vertex")
    assert_true(abs(body.sole_height[0] - 0.09) < 1e-5, "sole height under the ankle")
    var left = 0
    for sp_ in body.soles:
        if sp_.foot == 0:
            left += 1
    assert_true(left >= 2, "heel and toe points")
    assert_true(len(body.capsules) >= 2, "hips and spine capsules")
    for c in body.capsules:
        assert_true(c.radius > 0.08 and c.radius < 0.25, "capsule radius from the box: " + String(c.radius))
    _ = R_CHEST
    _ = R_HEAD
    print("  body fit from a skinned model ok")


def main() raises:
    print("=== Flint v5 IK retargeting ===")
    test_limits()
    test_body_from_model()
    test_synthetic_walk_gate()
    test_contact_phases()
    test_foot_lock_gate()
    print("=== IK retargeting: all passed ===")
