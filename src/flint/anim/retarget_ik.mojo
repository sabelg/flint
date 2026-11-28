"""IK retargeting with ground fit, self-collision and joint limits (`flint.anim.retarget_ik`).

`retarget_ik` is `flint.anim.retarget.retarget` with explicit role maps (plus optional extra
joint pairs such as fingers or extra spine joints) and four corrections on top of the per-role
rotation transfer and two-bone foot / hand IK:

  1. Root scaling split: the root path's horizontal offsets scale by the leg-chain length ratio
     (thigh + shin), heights by the hip-height ratio, so stride length follows the legs and the
     hips keep their height above the floor.
  2. Ground fit (`RetargetBody` from the skinned rest mesh): sole points (the lowest vertices of
     each foot and toe bone, stored in the bone's rest frame) are kept at or above the floor on
     every frame and put on it during the source's contact phases; when a foot goal is out of the
     leg's reach the hips are lowered instead of hyperextending the knee.
  3. Self-collision: capsules fitted to the torso / hips / head vertices; elbows, forearms and
     wrists that sink into them swing the upper arm out about the shoulder, then the hand IK
     (when enabled) is solved again for a goal pushed out of the body.
  4. Joint limits (`humanoid_limits`): swing-twist cones on the neck and head, single-axis
     hinges on knees and elbows (the parent bone is twisted about its own axis first so the
     bend lies in the hinge plane, which keeps the ankle / wrist where the IK put it).

`retarget_report` measures a result: foot skating (horizontal foot speed near the ground,
weighted by 2 - 2^(h/H) as in GMD / PhysDiff), ground penetration and float, arm-vs-body
penetration, joint-limit violations, jitter (target jerk over scaled source jerk) and
end-effector direction error against the source.
"""
from std.math import abs, max, min, sqrt
from flint.core.math import Quat, Vec3
from flint.core.detmath import det_atan2, det_acos, det_asin, det_pow, det_sin, det_cos
from flint.core.ik import shortest_arc_quat
from flint.assets.model import NativeModel
from flint.anim.retarget import (
    RetargetSkeleton, RetargetClip, RetargetResult, RetargetConfig, HumanoidMap, detect_humanoid_roles,
    _bone_dir, _foot_height, _two_bone,
    R_HIPS, R_SPINE, R_CHEST, R_NECK, R_HEAD,
    R_L_UPPER_ARM, R_L_LOWER_ARM, R_L_HAND, R_R_UPPER_ARM, R_R_LOWER_ARM, R_R_HAND,
    R_L_UPPER_LEG, R_L_LOWER_LEG, R_L_FOOT, R_L_TOES, R_R_UPPER_LEG, R_R_LOWER_LEG, R_R_FOOT, R_R_TOES,
    ROLE_COUNT,
)

comptime _DEG: Float32 = 0.017453292


# ------------------------------------------------------------------------------- body fit

@fieldwise_init
struct SolePoint(Copyable, ImplicitlyCopyable, Movable):
    var foot: Int       # 0 = left, 1 = right
    var joint: Int      # target joint the point rides on (foot or toes)
    var offset: Vec3    # in that joint's rest frame


@fieldwise_init
struct BodyCapsule(Copyable, ImplicitlyCopyable, Movable):
    var joint: Int      # the capsule rides on this joint
    var a: Vec3         # segment ends in the joint's rest frame
    var b: Vec3
    var radius: Float32


struct RetargetBody(Copyable, Movable):
    """What the retargeter knows of the target's skin: the floor (lowest sole vertex at rest),
    sole points per foot, per-foot sole height (rest ankle above its lowest vertex), body
    capsules (hips, spine chain, head) and limb radii [left upper, left fore, right upper, right
    fore]. `valid` is False when the model has no skinned vertices on the feet."""
    var valid: Bool
    var floor: Float32
    var sole_height: List[Float32]
    var soles: List[SolePoint]
    var capsules: List[BodyCapsule]
    var limb_radius: List[Float32]
    var vertices: Int

    def __init__(out self):
        self.valid = False
        self.floor = 0
        self.sole_height = List[Float32](length=2, fill=0)
        self.soles = List[SolePoint]()
        self.capsules = List[BodyCapsule]()
        self.limb_radius = List[Float32](length=4, fill=0)
        self.vertices = 0

    def summary(self) -> String:
        var s = String("floor=") + String(self.floor) + " soles=" + String(len(self.soles)) + " (sole height L "
        s += String(self.sole_height[0]) + " R " + String(self.sole_height[1]) + ") capsules="
        s += String(len(self.capsules)) + " ["
        for k in range(len(self.capsules)):
            if k > 0:
                s += " "
            s += String(self.capsules[k].radius)
        s += "] limb radii " + String(self.limb_radius[0]) + "/" + String(self.limb_radius[1])
        return s


def _segment_closest(p: Vec3, a: Vec3, b: Vec3) -> Vec3:
    var ab = b - a
    var l2 = ab.dot(ab)
    if l2 < 1e-12:
        return a
    var t = max(Float32(0), min(Float32(1), (p - a).dot(ab) / l2))
    return a + ab * t


def _quantile(var xs: List[Float32], q: Float32) -> Float32:
    if len(xs) == 0:
        return 0
    sort(xs)
    var i = Int(Float32(len(xs) - 1) * q + 0.5)
    return xs[max(0, min(len(xs) - 1, i))]


def _local_offset(tp0: List[Vec3], tr0: List[Quat], j: Int, p: Vec3) -> Vec3:
    return tr0[j].conjugate().rotate(p - tp0[j])


def _world_offset(wp: List[Vec3], wr: List[Quat], j: Int, o: Vec3) -> Vec3:
    return wp[j] + wr[j].rotate(o)


def retarget_body_from_model(model: NativeModel, skel: RetargetSkeleton, tm: HumanoidMap,
                             capsule_quantile: Float32 = 0.4) -> RetargetBody:
    """Fits a `RetargetBody` from the model's skinned meshes, which must be bound in the
    skeleton's rest pose (Make-It-Animatable `rest=True`, UniRig): mesh positions are taken as
    rest world positions and each vertex goes to its dominant joint. Capsule radii are the
    `capsule_quantile` of vertex distances to the bone segment (below the median so loose
    cloth does not inflate the body); limb radii are the median."""
    var body = RetargetBody()
    var nj = skel.count()
    if nj == 0:
        return body^
    var tp0 = List[Vec3]()
    var tr0 = List[Quat]()
    skel.rest_world(tp0, tr0)
    var joint_of_node = List[Int](length=len(model.nodes), fill=-1)
    for j in range(nj):
        var nd = skel.node_of_joint[j]
        if nd >= 0 and nd < len(model.nodes):
            joint_of_node[nd] = j
    var groups = List[List[Vec3]]()
    for _ in range(nj):
        groups.append(List[Vec3]())
    for ref m in model.meshes:
        if m.skin < 0 or m.skin >= len(model.skins) or len(m.weights) == 0:
            continue
        ref sj = model.skins[m.skin].joints
        var nv = len(m.positions) // 3
        if len(m.weights) < nv * 4 or len(m.joints) < nv * 4:
            continue
        for i in range(nv):
            var best = -1
            var bw: Float32 = 0
            for k in range(4):
                var w = m.weights[i * 4 + k]
                if w > bw:
                    bw = w
                    best = Int(m.joints[i * 4 + k])
            if best < 0 or best >= len(sj) or bw < 0.5:
                continue
            var j = joint_of_node[sj[best]]
            if j < 0:
                continue
            groups[j].append(Vec3(m.positions[i * 3], m.positions[i * 3 + 1], m.positions[i * 3 + 2]))
            body.vertices += 1
    var up = Vec3(0, 1, 0)
    var fwd = Vec3(tm.forward.x, 0, tm.forward.z)
    if fwd.length() < 1e-6:
        fwd = Vec3(0, 0, 1)
    fwd = fwd.normalized()
    var left = up.cross(fwd).normalized()
    # ---- soles
    var floor: Float32 = 3.0e38
    var have_feet = 0
    for fi in range(2):
        var fj = tm.joint[R_L_FOOT if fi == 0 else R_R_FOOT]
        var tj = tm.joint[R_L_TOES if fi == 0 else R_R_TOES]
        if fj < 0:
            continue
        var ymin: Float32 = 3.0e38
        var ymax: Float32 = -3.0e38
        for j in [fj, tj]:
            if j < 0:
                continue
            for p in groups[j]:
                ymin = min(ymin, p.y)
                ymax = max(ymax, p.y)
        if ymin > 1.0e38:
            continue
        have_feet += 1
        floor = min(floor, ymin)
        body.sole_height[fi] = tp0[fj].y - ymin
        var band = max(Float32(0.004), (ymax - ymin) * 0.12)
        # extremes of the bottom band: toe tip, heel, both sides, the lowest
        var best = List[Float32](length=5, fill=-3.0e38)
        var bj = List[Int](length=5, fill=-1)
        var bp = List[Vec3](length=5, fill=Vec3(0, 0, 0))
        for j in [fj, tj]:
            if j < 0:
                continue
            for p in groups[j]:
                if p.y > ymin + band:
                    continue
                var score: List[Float32] = [p.dot(fwd), -p.dot(fwd), p.dot(left), -p.dot(left), -p.y]
                for k in range(5):
                    if score[k] > best[k]:
                        best[k] = score[k]
                        bj[k] = j
                        bp[k] = p
        for k in range(5):
            if bj[k] >= 0:
                body.soles.append(SolePoint(fi, bj[k], _local_offset(tp0, tr0, bj[k], bp[k])))
    body.floor = floor if floor < 1.0e38 else 0
    body.valid = have_feet == 2
    # ---- capsules: hips -> ... -> head chain (joints between spine roles included)
    var chain = List[Int]()
    var hj = tm.joint[R_HEAD]
    var hips = tm.joint[R_HIPS]
    if hj >= 0 and hips >= 0:
        var cur = hj
        var guard = 0
        while cur >= 0 and guard < nj:
            chain.append(cur)
            if cur == hips:
                break
            cur = skel.parents[cur]
            guard += 1
        chain.reverse()
        if chain[0] != hips:
            chain = List[Int]()
    for k in range(len(chain)):
        var j = chain[k]
        if len(groups[j]) < 8:
            continue
        var a = tp0[j]
        var b: Vec3
        if k + 1 < len(chain):
            b = tp0[chain[k + 1]]
        else:
            # head: from the joint up to 60% of the way to the top of its vertices
            var top: Float32 = a.y
            for p in groups[j]:
                top = max(top, p.y)
            b = a + up * ((top - a.y) * 0.6)
        var d = List[Float32](capacity=len(groups[j]))
        for p in groups[j]:
            d.append((p - _segment_closest(p, a, b)).length())
        var r = _quantile(d^, capsule_quantile)
        if r > 1e-4:
            body.capsules.append(BodyCapsule(j, _local_offset(tp0, tr0, j, a), _local_offset(tp0, tr0, j, b), r))
    # ---- limb radii
    for side in range(2):
        var base = R_L_UPPER_ARM if side == 0 else R_R_UPPER_ARM
        for seg in range(2):
            var ja = tm.joint[base + seg]
            var jb = tm.joint[base + seg + 1]
            if ja < 0 or jb < 0:
                continue
            var d = List[Float32]()
            for p in groups[ja]:
                d.append((p - _segment_closest(p, tp0[ja], tp0[jb])).length())
            body.limb_radius[side * 2 + seg] = _quantile(d^, 0.5)
    return body^


# ------------------------------------------------------------------------------- joint limits

@fieldwise_init
struct JointLimit(Copyable, ImplicitlyCopyable, Movable):
    """A swing-twist limit on `joint`'s local rotation relative to its rest. `axis` is the rest
    bone direction (toward `child`) in the parent's frame (the twist axis). A hinge keeps only
    the swing about `hinge_axis` (parent frame, positive = flexion) within [swing_min, swing_max];
    a cone keeps swing <= swing_max. Twist stays within +-twist_max, a hinge's swing out of its
    plane within +-off_axis (radians)."""
    var joint: Int
    var child: Int
    var hinge: Bool
    var axis: Vec3
    var hinge_axis: Vec3
    var swing_min: Float32
    var swing_max: Float32
    var twist_max: Float32
    var off_axis: Float32   # hinge: allowed swing out of the hinge plane


def _first_child(skel: RetargetSkeleton, j: Int) -> Int:
    for c in range(skel.count()):
        if skel.parents[c] == j:
            return c
    return -1


def humanoid_limits(skel: RetargetSkeleton, tm: HumanoidMap) -> List[JointLimit]:
    """Neck / head cones and knee / elbow hinges for a humanoid map (knees flex backward,
    elbows forward, relative to `tm.forward`)."""
    var out = List[JointLimit]()
    var tp0 = List[Vec3]()
    var tr0 = List[Quat]()
    skel.rest_world(tp0, tr0)
    var fwd = Vec3(tm.forward.x, 0, tm.forward.z)
    fwd = fwd.normalized() if fwd.length() > 1e-6 else Vec3(0, 0, 1)
    var specs: List[Int] = [R_NECK, R_HEAD, R_L_LOWER_LEG, R_R_LOWER_LEG, R_L_LOWER_ARM, R_R_LOWER_ARM]
    for r in specs:
        var j = tm.joint[r]
        if j < 0:
            continue
        var c: Int
        if r == R_NECK:
            c = tm.joint[R_HEAD]
        elif r == R_HEAD:
            c = _first_child(skel, j)
        else:
            c = tm.joint[r + 1]
        var dw: Vec3
        if c >= 0 and (tp0[c] - tp0[j]).length() > 1e-6:
            dw = (tp0[c] - tp0[j]).normalized()
        elif r == R_HEAD or r == R_NECK:
            dw = Vec3(0, 1, 0)
        else:
            continue
        var p = skel.parents[j]
        var pr = tr0[p] if p >= 0 else Quat()
        var axis = pr.conjugate().rotate(dw)
        if r == R_NECK or r == R_HEAD:
            var cone = Float32(50) if r == R_NECK else Float32(45)
            out.append(JointLimit(j, c, False, axis, Vec3(0, 0, 0), 0, cone * _DEG, 60 * _DEG, 0))
        else:
            var knee = r == R_L_LOWER_LEG or r == R_R_LOWER_LEG
            var flex = fwd * (Float32(-1) if knee else Float32(1))
            var h = dw.cross(flex)
            if h.length() < 1e-4:
                continue
            h = h.normalized()
            # angles are relative to the rest pose: measure the rest bend so that 0 deg of
            # flexion (a straight limb) maps to -rest_flex
            var rest_flex: Float32 = 0
            if p >= 0 and (tp0[j] - tp0[p]).length() > 1e-6:
                var up_dir = (tp0[j] - tp0[p]).normalized()
                var vp = dw - h * dw.dot(h)
                if vp.length() > 1e-6:
                    rest_flex = det_atan2(up_dir.cross(vp).dot(h), up_dir.dot(vp))
            out.append(JointLimit(j, c, True, axis, pr.conjugate().rotate(h), -rest_flex - 3 * _DEG, 155 * _DEG - rest_flex,
                                  Float32(20 if knee else 100) * _DEG, Float32(10 if knee else 20) * _DEG))
    return out^


def _twist_about(d: Quat, t: Vec3) -> Quat:
    var proj = d.x * t.x + d.y * t.y + d.z * t.z
    var tw = Quat(t.x * proj, t.y * proj, t.z * proj, d.w)
    if tw.length() < 1e-8:
        return Quat()
    return tw.normalized()


def limit_rotation(lim: JointLimit, local: Quat, rest: Quat) -> Tuple[Quat, Float32]:
    """`local` clamped by `lim` (rest = the joint's rest local rotation) and the correction angle
    in radians."""
    var d = local.multiply(rest.conjugate()).normalized()
    if d.w < 0:
        d = Quat(-d.x, -d.y, -d.z, -d.w)
    var t = lim.axis
    var tw = _twist_about(d, t)
    var sw = d.multiply(tw.conjugate()).normalized()
    var tproj = tw.x * t.x + tw.y * t.y + tw.z * t.z
    var tw_ang = 2.0 * det_atan2(tproj, tw.w)
    if tw_ang > 3.14159265:
        tw_ang -= 6.2831853
    var new_tw = Quat.from_axis_angle(t, max(-lim.twist_max, min(lim.twist_max, tw_ang)))
    var v = sw.rotate(t)
    var new_sw = sw
    if lim.hinge:
        # in-plane flexion about the hinge axis, plus a small out-of-plane tolerance (the rest
        # pose's own valgus / carrying angle)
        var h = lim.hinge_axis
        var vp = v - h * v.dot(h)
        var ang: Float32 = 0
        if vp.length() > 1e-6:
            ang = det_atan2(t.cross(vp).dot(h), t.dot(vp))
        var off = det_asin(max(Float32(-1), min(Float32(1), v.dot(h))))
        var a2 = max(lim.swing_min, min(lim.swing_max, ang))
        var o2 = max(-lim.off_axis, min(lim.off_axis, off))
        if abs(a2 - ang) > 1e-6 or abs(o2 - off) > 1e-6:
            var inplane = Quat.from_axis_angle(h, a2).rotate(t)
            var v2 = inplane * det_cos(o2) + h * det_sin(o2)
            new_sw = shortest_arc_quat(t, v2)
    else:
        var c = max(Float32(-1), min(Float32(1), t.dot(v)))
        var ang = det_acos(c)
        if ang > lim.swing_max:
            var ax = t.cross(v)
            if ax.length() > 1e-6:
                new_sw = Quat.from_axis_angle(ax.normalized(), lim.swing_max)
    var nd = new_sw.multiply(new_tw).normalized()
    var dd = abs(nd.dot(d))
    var corr = 2.0 * det_acos(min(Float32(1), dd))
    return (nd.multiply(rest).normalized(), corr)


def _set_world(skel: RetargetSkeleton, mut local: List[Quat], j: Int, world: Quat, wr: List[Quat]):
    var p = skel.parents[j]
    local[j] = wr[p].conjugate().multiply(world).normalized() if p >= 0 else world.normalized()


def _hinge_fix(skel: RetargetSkeleton, mut local: List[Quat], root_t: Vec3, lim: JointLimit, max_twist: Float32,
               mut wp: List[Vec3], mut wr: List[Quat]) -> Float32:
    """Twists the hinge's parent bone about its own axis so the current bend lies in the hinge
    plane (positions unchanged), then clamps the hinge and restores the end joint's world
    rotation. Returns the clamp's correction angle."""
    var b = lim.joint
    var c = lim.child
    var a = skel.parents[b]
    if a < 0 or c < 0:
        return 0
    var keep_c = wr[c]
    var u = wp[b] - wp[a]
    var s = wp[c] - wp[b]
    if u.length() > 1e-6 and s.length() > 1e-6:
        u = u.normalized()
        var n = u.cross(s)
        if n.length() > 0.08 * s.length():
            n = n.normalized()
            var hw = wr[a].rotate(lim.hinge_axis)
            var hp = hw - u * hw.dot(u)
            if hp.length() > 1e-6:
                var ang = det_atan2(hp.cross(n).dot(u), hp.dot(n))
                ang = max(-max_twist, min(max_twist, ang))
                var keep_b = wr[b]
                _set_world(skel, local, a, Quat.from_axis_angle(u, ang).multiply(wr[a]), wr)
                skel.world(local, root_t, wp, wr)
                _set_world(skel, local, b, keep_b, wr)
                skel.world(local, root_t, wp, wr)
    var r = limit_rotation(lim, local[b], skel.rest_r[b])
    local[b] = r[0]
    skel.world(local, root_t, wp, wr)
    _set_world(skel, local, c, keep_c, wr)
    skel.world(local, root_t, wp, wr)
    return r[1]


def _two_bone_pole(skel: RetargetSkeleton, mut local: List[Quat], root_t: Vec3, a: Int, b: Int, c: Int, goal: Vec3,
                   pole: Vec3, mut wp: List[Vec3], mut wr: List[Quat]):
    """`flint.anim.retarget._two_bone` with a bend hint: the middle joint bends toward `pole`
    (a world direction) when the FK bend points away from it or the chain is straight, so a
    knee never folds backward and an elbow never forward."""
    var pa = wp[a]
    var pb = wp[b]
    var l1 = (pb - pa).length()
    var l2 = (wp[c] - pb).length()
    if l1 < 1e-6 or l2 < 1e-6:
        return
    var to = goal - pa
    var d = to.length()
    if d < 1e-6:
        return
    var dir = to * (1.0 / d)
    d = min(max(d, abs(l1 - l2) + 1e-5), l1 + l2 - 1e-5)
    var x = (l1 * l1 - l2 * l2 + d * d) / (2.0 * d)
    var h = sqrt(max(Float32(0), l1 * l1 - x * x))
    var bend = (pb - pa) - dir * (pb - pa).dot(dir)
    var pp = pole - dir * pole.dot(dir)
    if pp.length() > 1e-6:
        pp = pp.normalized()
        if bend.length() < 0.05 * l1 or bend.normalized().dot(pp) < 0.25:
            bend = pp
    if bend.length() < 1e-6:
        bend = (pb - pa).cross(Vec3(1, 0, 0)).cross(dir)
        if bend.length() < 1e-6:
            bend = Vec3(0, 0, 1)
    bend = bend.normalized()
    var knee = pa + dir * x + bend * h
    var end_ = pa + dir * d
    var keep_c = wr[c]
    _set_world(skel, local, a, shortest_arc_quat(pb - pa, knee - pa).multiply(wr[a]), wr)
    skel.world(local, root_t, wp, wr)
    _set_world(skel, local, b, shortest_arc_quat(wp[c] - wp[b], end_ - wp[b]).multiply(wr[b]), wr)
    skel.world(local, root_t, wp, wr)
    _set_world(skel, local, c, keep_c, wr)
    skel.world(local, root_t, wp, wr)


def _hinge_pole(skel: RetargetSkeleton, lim: JointLimit, goal: Vec3, wp: List[Vec3], wr: List[Quat]) -> Vec3:
    """The bend direction a hinge wants: perpendicular to root -> goal, opposite to flexion."""
    var p = skel.parents[lim.joint]
    if p < 0:
        return Vec3(0, 0, 0)
    var dir = goal - wp[p]
    if dir.length() < 1e-6:
        return Vec3(0, 0, 0)
    return dir.normalized().cross(wr[p].rotate(lim.hinge_axis))


def _limit_of(limits: List[JointLimit], j: Int) -> Int:
    for k in range(len(limits)):
        if limits[k].joint == j:
            return k
    return -1


def _solve_arm(skel: RetargetSkeleton, mut local: List[Quat], root_t: Vec3, a: Int, b: Int, c: Int, goal: Vec3,
               limits: List[JointLimit], elbow: Int, mut wp: List[Vec3], mut wr: List[Quat]):
    if elbow >= 0:
        _two_bone_pole(skel, local, root_t, a, b, c, goal, _hinge_pole(skel, limits[elbow], goal, wp, wr), wp, wr)
    else:
        _two_bone(skel, local, root_t, a, b, c, goal, wp, wr)


# ------------------------------------------------------------------------------- collision

def _capsule_world(cap: BodyCapsule, wp: List[Vec3], wr: List[Quat]) -> Tuple[Vec3, Vec3]:
    return (_world_offset(wp, wr, cap.joint, cap.a), _world_offset(wp, wr, cap.joint, cap.b))


def _penetration(body: RetargetBody, p: Vec3, radius: Float32, wp: List[Vec3], wr: List[Quat]) -> Tuple[Float32, Vec3]:
    """Deepest capsule penetration of a sphere and the push-out direction."""
    var worst: Float32 = 0
    var n = Vec3(0, 0, 0)
    for cap in body.capsules:
        var e = _capsule_world(cap, wp, wr)
        var q = _segment_closest(p, e[0], e[1])
        var d = p - q
        var l = d.length()
        var pen = cap.radius + radius - l
        if pen > worst:
            worst = pen
            if l > 1e-6:
                n = d * (1.0 / l)
            else:
                n = Vec3(0, 0, 1)
    return (worst, n)


def _arm_penetration(body: RetargetBody, b: Vec3, c: Vec3, ru: Float32, rf: Float32,
                     wp: List[Vec3], wr: List[Quat]) -> Tuple[Float32, Vec3, Vec3]:
    """Worst of elbow / mid-forearm / wrist: (depth, point, push direction)."""
    var pts: List[Vec3] = [b, (b + c) * 0.5, c]
    var rad: List[Float32] = [ru, rf, rf]
    var worst: Float32 = 0
    var wpnt = b
    var wn = Vec3(0, 0, 0)
    for k in range(3):
        var r = _penetration(body, pts[k], rad[k], wp, wr)
        if r[0] > worst:
            worst = r[0]
            wpnt = pts[k]
            wn = r[1]
    return (worst, wpnt, wn)


def _push_arm(skel: RetargetSkeleton, mut local: List[Quat], root_t: Vec3, a: Int, b: Int, c: Int,
              ru: Float32, rf: Float32, body: RetargetBody, iterations: Int,
              mut wp: List[Vec3], mut wr: List[Quat]) -> Float32:
    """Swings the upper arm about the shoulder until elbow, forearm and wrist clear the body
    capsules. Returns the initial penetration depth."""
    var first: Float32 = -1
    for _ in range(iterations):
        var pen = _arm_penetration(body, wp[b], wp[c], ru, rf, wp, wr)
        if first < 0:
            first = pen[0]
        if pen[0] <= 1e-4:
            break
        var p = pen[1]
        var goal = p + pen[2] * (pen[0] + 0.002)
        var q = shortest_arc_quat(p - wp[a], goal - wp[a])
        _set_world(skel, local, a, q.multiply(wr[a]), wr)
        skel.world(local, root_t, wp, wr)
    return max(first, Float32(0))


def _push_point(body: RetargetBody, p: Vec3, radius: Float32, wp: List[Vec3], wr: List[Quat]) -> Vec3:
    var q = p
    for _ in range(4):
        var r = _penetration(body, q, radius, wp, wr)
        if r[0] <= 1e-4:
            break
        q = q + r[1] * (r[0] + 0.002)
    return q


# ------------------------------------------------------------------------------- retarget

struct RetargetIkConfig(Copyable, Movable):
    var foot_ik: Bool
    var hand_ik: Bool
    var contact_height: Float32     # fraction of source hip height
    var contact_speed: Float32      # source hip heights per second
    var pin_contacts: Bool
    var align_bones: Bool           # per-role shortest-arc rest alignment (A-pose <-> T-pose)
    var anchor_first_frame: Bool    # root path starts under the target's rest hips
    var split_root_scale: Bool      # horizontal by leg-chain ratio, vertical by hip height ratio
    var ground_fit: Bool            # soles >= floor, on it during contacts; hips drop on overreach
    var max_hip_drop: Float32       # fraction of target hip height
    var collision: Bool
    var collision_iterations: Int
    var limits: Bool
    var hinge_twist_max: Float32    # radians the hinge parent may twist to align the bend plane

    def __init__(out self):
        self.foot_ik = True
        self.hand_ik = False
        self.contact_height = 0.06
        self.contact_speed = 0.35
        self.pin_contacts = True
        self.align_bones = True
        self.anchor_first_frame = False
        self.split_root_scale = True
        self.ground_fit = True
        self.max_hip_drop = 0.15
        self.collision = True
        self.collision_iterations = 6
        self.limits = True
        self.hinge_twist_max = 1.2

    @staticmethod
    def plain() -> Self:
        """Everything new off: the behaviour of `retarget` (rotation transfer + foot IK)."""
        var c = Self()
        c.split_root_scale = False
        c.ground_fit = False
        c.collision = False
        c.limits = False
        return c^

    @staticmethod
    def from_config(cfg: RetargetConfig) -> Self:
        var c = Self()
        c.foot_ik = cfg.foot_ik
        c.hand_ik = cfg.hand_ik
        c.contact_height = cfg.contact_height
        c.contact_speed = cfg.contact_speed
        c.pin_contacts = cfg.pin_contacts
        return c^


def _leg_length(m: HumanoidMap, p: List[Vec3]) -> Float32:
    var tot: Float32 = 0
    var n = 0
    for base in [R_L_UPPER_LEG, R_R_UPPER_LEG]:
        var a = m.joint[base]
        var b = m.joint[base + 1]
        var c = m.joint[base + 2]
        if a < 0 or b < 0 or c < 0:
            continue
        tot += (p[b] - p[a]).length() + (p[c] - p[b]).length()
        n += 1
    return tot / Float32(n) if n > 0 else 0


def _sole_min(body: RetargetBody, fi: Int, wp: List[Vec3], wr: List[Quat]) -> Float32:
    var h: Float32 = 3.0e38
    for s in body.soles:
        if s.foot == fi:
            h = min(h, _world_offset(wp, wr, s.joint, s.offset).y)
    return h


def retarget_humanoid(src: RetargetClip, target: RetargetSkeleton, cfg: RetargetIkConfig,
                      body: RetargetBody = RetargetBody()) -> RetargetResult:
    """`retarget_ik` with detected role maps and no extra joint pairs."""
    var sm = detect_humanoid_roles(src.skeleton)
    var tm = detect_humanoid_roles(target)
    return retarget_ik(src, target, sm, tm, List[Int](), body, cfg)


def retarget_ik(src: RetargetClip, target: RetargetSkeleton, sm: HumanoidMap, tm: HumanoidMap,
                extra: List[Int], body: RetargetBody, cfg: RetargetIkConfig) -> RetargetResult:
    """Retargets `src` onto `target` with the given role maps. `extra[target joint]` names a
    source joint for target joints outside the roles (empty or -1 = follow the parent); those
    take the source's world delta without rest alignment."""
    var nt = target.count()
    var out = RetargetResult(RetargetClip(target.copy(), src.sample_rate))
    out.source_map = sm.copy()
    out.target_map = tm.copy()
    var up = Vec3(0, 1, 0)
    var sp0 = List[Vec3]()
    var sr0 = List[Quat]()
    src.skeleton.rest_world(sp0, sr0)
    var tp0 = List[Vec3]()
    var tr0 = List[Quat]()
    target.rest_world(tp0, tr0)
    var sh = sm.joint[R_HIPS]
    var th = tm.joint[R_HIPS]
    var nf = src.frame_count()
    if sh < 0 or th < 0 or nf == 0:
        return out^
    var s_ground = _foot_height(sm, sp0, up)
    var t_ground = _foot_height(tm, tp0, up)
    if sm.joint[R_L_FOOT] < 0 and sm.joint[R_R_FOOT] < 0 and sm.joint[R_L_TOES] < 0 and sm.joint[R_R_TOES] < 0:
        t_ground = 0   # no source feet: both hip heights are measured from y = 0
    var s_hip_h = max(Float32(1e-4), sp0[sh].dot(up) - s_ground)
    var t_hip_h = max(Float32(1e-4), tp0[th].dot(up) - t_ground)
    var scale = t_hip_h / s_hip_h
    out.scale = scale
    out.scale_h = scale
    if cfg.split_root_scale:
        var sl = _leg_length(sm, sp0)
        var tl = _leg_length(tm, tp0)
        if sl > 1e-4 and tl > 1e-4:
            out.scale_h = tl / sl
    var src_of = List[Int](length=nt, fill=-1)
    var align = List[Quat](length=nt, fill=Quat())
    for j in range(min(nt, len(extra))):
        if extra[j] >= 0 and extra[j] < src.skeleton.count():
            src_of[j] = extra[j]
    for r in range(ROLE_COUNT):
        var tj = tm.joint[r]
        var sj = sm.joint[r]
        if tj < 0 or sj < 0:
            continue
        src_of[tj] = sj
        if cfg.align_bones and r != R_HIPS:
            var ds = _bone_dir(sm, sp0, r)
            var dt = _bone_dir(tm, tp0, r)
            if ds[0] and dt[0]:
                align[tj] = shortest_arc_quat(dt[1], ds[1])
    var face = shortest_arc_quat(Vec3(sm.forward.x, 0, sm.forward.z), Vec3(tm.forward.x, 0, tm.forward.z))
    var face_inv = face.conjugate()
    var sp = List[Vec3]()
    var sr = List[Quat]()
    var feet = [R_L_FOOT, R_R_FOOT]
    var src_feet = List[List[Vec3]]()
    var src_hands = List[List[Vec3]]()
    for _ in range(2):
        out.contacts.append(List[Bool](length=nf, fill=False))
        src_feet.append(List[Vec3](length=nf, fill=Vec3(0, 0, 0)))
        src_hands.append(List[Vec3](length=nf, fill=Vec3(0, 0, 0)))
    var src_hips = List[Vec3](length=nf, fill=Vec3(0, 0, 0))
    var floor_s: Float32 = 3.0e38
    for f in range(nf):
        src.world(f, sp, sr)
        src_hips[f] = sp[sh]
        for r in [R_L_FOOT, R_R_FOOT, R_L_TOES, R_R_TOES]:
            if sm.joint[r] >= 0:
                floor_s = min(floor_s, sp[sm.joint[r]].dot(up))
        for fi in range(2):
            var j = sm.joint[feet[fi]]
            if j >= 0:
                src_feet[fi][f] = sp[j]
            var hj = sm.joint[R_L_HAND if fi == 0 else R_R_HAND]
            if hj >= 0:
                src_hands[fi][f] = sp[hj]
    if floor_s > 1.0e38:
        floor_s = s_ground
    var s_anchor = src_hips[0] if cfg.anchor_first_frame else sp0[sh]
    out.src_origin = Vec3(s_anchor.x, floor_s, s_anchor.z)
    out.tgt_origin = Vec3(tp0[th].x, t_ground, tp0[th].z)
    out.face = face
    var dt_s = 1.0 / max(Float32(1e-3), src.sample_rate)
    for fi in range(2):
        if sm.joint[feet[fi]] < 0:
            continue
        var rest_clear = sp0[sm.joint[feet[fi]]].dot(up) - s_ground
        for f in range(nf):
            var a = src_feet[fi][max(0, f - 1)]
            var b = src_feet[fi][min(nf - 1, f + 1)]
            var span = Float32(min(nf - 1, f + 1) - max(0, f - 1)) * dt_s
            var v = Vec3(b.x - a.x, 0, b.z - a.z).length() / max(span, Float32(1e-6))
            var h = src_feet[fi][f].dot(up) - floor_s - rest_clear
            out.contacts[fi][f] = h < cfg.contact_height * s_hip_h and v < cfg.contact_speed * s_hip_h
    out.ground_offset = t_ground - floor_s * scale
    var fit = cfg.ground_fit and body.valid
    var floor_t = body.floor if fit else t_ground
    var limits = humanoid_limits(target, tm) if cfg.limits else List[JointLimit]()
    var collide = cfg.collision and len(body.capsules) > 0
    var tw_r = List[Quat](length=nt, fill=Quat())
    var tw_p = List[Vec3](length=nt, fill=Vec3(0, 0, 0))
    var pin = List[Vec3](length=2, fill=Vec3(0, 0, 0))
    var pinned = List[Bool](length=2, fill=False)
    var kr = max(1, Int(0.08 * src.sample_rate + 0.5))   # release blend: 80 ms
    var since = List[Int](length=2, fill=kr)
    var root0 = Vec3(0, 0, 0)
    for j in range(nt):
        if target.parents[j] < 0:
            root0 = target.rest_t[j]
            break
    # contact weights: the contact flags box-filtered over +-50 ms
    var cw = List[List[Float32]]()
    var kc = max(1, Int(0.05 * src.sample_rate + 0.5))
    for fi in range(2):
        cw.append(List[Float32](length=nf, fill=0))
        for f in range(nf):
            var tot: Float32 = 0
            var n = 0
            for k in range(max(0, f - kc), min(nf, f + kc + 1)):
                n += 1
                if out.contacts[fi][k]:
                    tot += 1
            cw[fi][f] = tot / Float32(max(n, 1))
    # hip drop: pass 0 measures what each frame needs, the last pass applies it max-filtered
    # then box-filtered over +-100 ms so the hips ease down instead of dipping per frame
    var passes = 2 if cfg.ground_fit and cfg.foot_ik and tm.has_legs() and sm.has_legs() else 1
    var drop_need = List[Float32](length=nf, fill=0)
    var drop_s = List[Float32](length=nf, fill=0)
    for pass_ in range(passes):
        if pass_ + 1 == passes and passes > 1:
            var kd = max(1, Int(0.1 * src.sample_rate + 0.5))
            var mx = List[Float32](length=nf, fill=0)
            for f in range(nf):
                for k in range(max(0, f - kd), min(nf, f + kd + 1)):
                    mx[f] = max(mx[f], drop_need[k])
            for f in range(nf):
                var tot: Float32 = 0
                var n = 0
                for k in range(max(0, f - kd), min(nf, f + kd + 1)):
                    tot += mx[k]
                    n += 1
                drop_s[f] = tot / Float32(max(n, 1))
        pinned[0] = False
        pinned[1] = False
        since[0] = kr
        since[1] = kr
        out.limit_corrections = 0
        for f in range(nf):
            src.world(f, sp, sr)
            for j in range(nt):
                var pj = target.parents[j]
                var parent_r = tw_r[pj] if pj >= 0 else Quat()
                var sj = src_of[j]
                if sj >= 0:
                    var delta = sr[sj].multiply(sr0[sj].conjugate()).normalized()
                    delta = face.multiply(delta).multiply(face_inv).normalized()
                    tw_r[j] = delta.multiply(align[j]).multiply(tr0[j]).normalized()
                else:
                    tw_r[j] = parent_r.multiply(target.rest_r[j]).normalized()
            var hips_world = out.map_point(src_hips[f])
            var local = List[Quat](length=nt, fill=Quat())
            for j in range(nt):
                var pj = target.parents[j]
                local[j] = tw_r[pj].conjugate().multiply(tw_r[j]).normalized() if pj >= 0 else tw_r[j]
            var root_t = root0
            target.world(local, root_t, tw_p, tw_r)
            root_t = root_t + (hips_world - tw_p[th])
            target.world(local, root_t, tw_p, tw_r)
            # neck / head cones on the transferred pose
            for lim in limits:
                if not lim.hinge:
                    var r = limit_rotation(lim, local[lim.joint], target.rest_r[lim.joint])
                    if r[1] > 1e-3:
                        local[lim.joint] = r[0]
                        out.limit_corrections += 1
            if len(limits) > 0:
                target.world(local, root_t, tw_p, tw_r)
            # legs
            if cfg.foot_ik and tm.has_legs() and sm.has_legs():
                var goals = List[Vec3](length=2, fill=Vec3(0, 0, 0))
                for fi in range(2):
                    var base = R_L_UPPER_LEG if fi == 0 else R_R_UPPER_LEG
                    var goal = out.map_point(src_feet[fi][f])
                    goal = goal + up * ((tp0[tm.joint[base + 2]].dot(up) - t_ground) - (sp0[sm.joint[base + 2]].dot(up) - s_ground) * scale)
                    if cfg.pin_contacts:
                        if out.contacts[fi][f]:
                            if not pinned[fi]:
                                pin[fi] = goal
                                pinned[fi] = True
                            goal = Vec3(pin[fi].x, goal.y, pin[fi].z)
                        else:
                            if pinned[fi]:
                                pinned[fi] = False
                                since[fi] = 0
                            if since[fi] < kr:
                                # ease from the planted spot back onto the source path
                                var w = Float32(since[fi] + 1) / Float32(kr + 1)
                                w = w * w * (3 - 2 * w)
                                goal = Vec3(pin[fi].x + (goal.x - pin[fi].x) * w, goal.y, pin[fi].z + (goal.z - pin[fi].z) * w)
                                since[fi] += 1
                    if fit:
                        # the IK keeps the foot's world rotation: sole points move with the ankle;
                        # soles stay above the floor and are drawn onto it while planted (eased in
                        # and out over the contact weight so lift-off does not jump)
                        var rel = _sole_min(body, fi, tw_p, tw_r) - tw_p[tm.joint[base + 2]].y
                        if rel < 1.0e37:
                            var lo = floor_t - rel
                            goal.y = max(goal.y, lo)
                            goal.y = goal.y + (lo - goal.y) * cw[fi][f]
                    goals[fi] = goal
                if cfg.ground_fit:
                    # hyperextension guard: lower the hips until both goals are in reach
                    var drop: Float32 = 0
                    for fi in range(2):
                        var base = R_L_UPPER_LEG if fi == 0 else R_R_UPPER_LEG
                        var a = tm.joint[base]
                        var b = tm.joint[base + 1]
                        var c = tm.joint[base + 2]
                        var reach = (tw_p[b] - tw_p[a]).length() + (tw_p[c] - tw_p[b]).length()
                        var rv = goals[fi] - tw_p[a]
                        if rv.length() <= reach * 1.0005:
                            continue
                        var h2 = rv.x * rv.x + rv.z * rv.z
                        var need: Float32
                        if h2 < reach * reach:
                            need = -sqrt(reach * reach - h2) - rv.y
                        else:
                            need = -rv.y
                        drop = max(drop, need)
                    drop = min(drop, cfg.max_hip_drop * t_hip_h)
                    if pass_ + 1 < passes:
                        drop_need[f] = drop
                    else:
                        drop = drop_s[f]
                    if drop > 1e-6:
                        root_t = root_t - up * drop
                        target.world(local, root_t, tw_p, tw_r)
                        if pass_ + 1 == passes:
                            out.hip_drop_max = max(out.hip_drop_max, drop)
                for fi in range(2):
                    var base = R_L_UPPER_LEG if fi == 0 else R_R_UPPER_LEG
                    var knee = _limit_of(limits, tm.joint[base + 1])
                    if knee >= 0:
                        _two_bone_pole(target, local, root_t, tm.joint[base], tm.joint[base + 1], tm.joint[base + 2], goals[fi],
                                       _hinge_pole(target, limits[knee], goals[fi], tw_p, tw_r), tw_p, tw_r)
                    else:
                        _two_bone(target, local, root_t, tm.joint[base], tm.joint[base + 1], tm.joint[base + 2], goals[fi], tw_p, tw_r)
            for lim in limits:
                if lim.hinge and (lim.joint == tm.joint[R_L_LOWER_LEG] or lim.joint == tm.joint[R_R_LOWER_LEG]):
                    if _hinge_fix(target, local, root_t, lim, cfg.hinge_twist_max, tw_p, tw_r) > 1e-3:
                        out.limit_corrections += 1
            # arms
            var pushed = False
            for fi in range(2):
                var base = R_L_UPPER_ARM if fi == 0 else R_R_UPPER_ARM
                var a = tm.joint[base]
                var b = tm.joint[base + 1]
                var c = tm.joint[base + 2]
                if a < 0 or b < 0 or c < 0:
                    continue
                var ru = body.limb_radius[fi * 2]
                var rf = body.limb_radius[fi * 2 + 1]
                var elbow = -1
                for k in range(len(limits)):
                    if limits[k].joint == b:
                        elbow = k
                var goal = Vec3(0, 0, 0)
                var do_hand = cfg.hand_ik and sm.joint[base] >= 0 and sm.joint[base + 2] >= 0
                if do_hand:
                    goal = out.map_point(src_hands[fi][f])
                    if collide:
                        goal = _push_point(body, goal, rf, tw_p, tw_r)
                    _solve_arm(target, local, root_t, a, b, c, goal, limits, elbow, tw_p, tw_r)
                if elbow >= 0:
                    if _hinge_fix(target, local, root_t, limits[elbow], cfg.hinge_twist_max, tw_p, tw_r) > 1e-3:
                        out.limit_corrections += 1
                if collide:
                    var pen = _push_arm(target, local, root_t, a, b, c, ru, rf, body, cfg.collision_iterations, tw_p, tw_r)
                    if pen > 1e-4:
                        pushed = True
                        if do_hand:
                            _solve_arm(target, local, root_t, a, b, c, _push_point(body, goal, rf, tw_p, tw_r), limits, elbow, tw_p, tw_r)
                            if elbow >= 0:
                                _ = _hinge_fix(target, local, root_t, limits[elbow], cfg.hinge_twist_max, tw_p, tw_r)
                            _ = _push_arm(target, local, root_t, a, b, c, ru, rf, body, cfg.collision_iterations, tw_p, tw_r)
            if pass_ + 1 < passes:
                continue
            if pushed:
                out.collision_frames += 1
            out.clip.rotations.append(local^)
            out.clip.root.append(root_t)
    return out^


# ------------------------------------------------------------------------------- report

@fieldwise_init
struct RetargetReport(Copyable, ImplicitlyCopyable, Movable, Writable):
    var frames: Int
    var skate: Float32              # m/s, GMD-weighted horizontal foot speed near the ground
    var skate_source: Float32       # the same on the source, scaled to the target (horizontal scale)
    var penetration_max: Float32    # m, deepest sole below the floor
    var penetration_frames: Int     # foot-frames more than 5 mm below
    var float_mean: Float32         # m, sole above the floor during source contacts
    var float_max: Float32
    var arm_penetration_max: Float32  # m, elbow / forearm / wrist into the body capsules
    var arm_penetration_frames: Int   # frames more than 5 mm in
    var limit_violations: Int       # joint-frames past a limit by more than 2 degrees
    var limit_violation_max: Float32  # degrees
    var jerk: Float32               # mean target effector jerk, m/s^3
    var jerk_ratio: Float32         # jerk / (scaled source jerk)
    var direction_error_mean: Float32  # degrees, limb root -> effector vs the source
    var direction_error_max: Float32

    def write_to[W: Writer](self, mut writer: W):
        writer.write("frames=", self.frames, " skate=", self.skate, " m/s (source ", self.skate_source,
                     ") pen_max=", self.penetration_max, " pen_frames=", self.penetration_frames,
                     " float_mean=", self.float_mean, " float_max=", self.float_max,
                     " arm_pen_max=", self.arm_penetration_max, " arm_pen_frames=", self.arm_penetration_frames,
                     " limit_viol=", self.limit_violations, " (max ", self.limit_violation_max,
                     " deg) jerk=", self.jerk, " jerk_ratio=", self.jerk_ratio,
                     " dir_err=", self.direction_error_mean, "/", self.direction_error_max, " deg")


def _gmd_weight(h: Float32, H: Float32) -> Float32:
    if h >= H:
        return 0
    return max(Float32(0), min(Float32(1), 2.0 - det_pow(2.0, max(h, Float32(0)) / H)))


def _skate(heights: List[List[Float32]], pos: List[List[Vec3]], H: Float32, rate: Float32) -> Float32:
    """Mean over joints and frames of horizontal speed x (2 - 2^(h/H)) for h < H."""
    var tot: Float32 = 0
    var n = 0
    for k in range(len(pos)):
        var nf = len(pos[k])
        for f in range(nf):
            n += 1
            if f == 0:
                continue
            var d = pos[k][f] - pos[k][f - 1]
            var v = Vec3(d.x, 0, d.z).length() * rate
            tot += v * _gmd_weight(heights[k][f], H)
    return tot / Float32(max(n, 1))


def _jerk(pos: List[List[Vec3]], rate: Float32) -> Float32:
    var tot: Float32 = 0
    var n = 0
    for k in range(len(pos)):
        for f in range(1, len(pos[k]) - 2):
            var j = pos[k][f + 2] - pos[k][f + 1] * 3.0 + pos[k][f] * 3.0 - pos[k][f - 1]
            tot += j.length() * rate * rate * rate
            n += 1
    return tot / Float32(max(n, 1))


def retarget_report(src: RetargetClip, res: RetargetResult, body: RetargetBody = RetargetBody(),
                    skate_height: Float32 = 0.03) -> RetargetReport:
    """Quality metrics of a retarget result (see the module docstring). `skate_height` (H) is a
    fraction of the target hip height; the source uses the same fraction of its own."""
    ref sm = res.source_map
    ref tm = res.target_map
    ref tsk = res.clip.skeleton
    var up = Vec3(0, 1, 0)
    var nf = res.clip.frame_count()
    var rate = src.sample_rate
    var sp0 = List[Vec3]()
    var sr0 = List[Quat]()
    src.skeleton.rest_world(sp0, sr0)
    var tp0 = List[Vec3]()
    var tr0 = List[Quat]()
    tsk.rest_world(tp0, tr0)
    var s_ground = _foot_height(sm, sp0, up)
    var t_ground = _foot_height(tm, tp0, up)
    var t_hip_h = max(Float32(1e-4), tp0[max(0, tm.joint[R_HIPS])].dot(up) - t_ground)
    var s_hip_h = max(Float32(1e-4), sp0[max(0, sm.joint[R_HIPS])].dot(up) - s_ground)
    var use_body = body.valid
    var floor_t = body.floor if use_body else t_ground
    var limits = humanoid_limits(tsk, tm)
    # effectors: [L hand, R hand, L foot, R foot, head], limb roots for direction error
    var eff: List[Int] = [R_L_HAND, R_R_HAND, R_L_FOOT, R_R_FOOT, R_HEAD]
    var roots: List[Int] = [R_L_UPPER_ARM, R_R_UPPER_ARM, R_L_UPPER_LEG, R_R_UPPER_LEG, R_HIPS]
    var t_eff = List[List[Vec3]]()
    var s_eff = List[List[Vec3]]()
    for _ in range(5):
        t_eff.append(List[Vec3]())
        s_eff.append(List[Vec3]())
    # skating samples: [L ankle, L toes, R ankle, R toes]
    var foot_roles: List[Int] = [R_L_FOOT, R_L_TOES, R_R_FOOT, R_R_TOES]
    var t_fp = List[List[Vec3]]()
    var t_fh = List[List[Float32]]()
    var s_fp = List[List[Vec3]]()
    var s_fh = List[List[Float32]]()
    for _ in range(4):
        t_fp.append(List[Vec3]())
        t_fh.append(List[Float32]())
        s_fp.append(List[Vec3]())
        s_fh.append(List[Float32]())
    var floor_s: Float32 = 3.0e38
    var sp = List[Vec3]()
    var sr = List[Quat]()
    for f in range(nf):
        src.world(f, sp, sr)
        for r in foot_roles:
            if sm.joint[r] >= 0:
                floor_s = min(floor_s, sp[sm.joint[r]].y)
    if floor_s > 1.0e38:
        floor_s = s_ground
    var pen_max: Float32 = 0
    var pen_frames = 0
    var float_sum: Float32 = 0
    var float_n = 0
    var float_max: Float32 = 0
    var arm_max: Float32 = 0
    var arm_frames = 0
    var viol = 0
    var viol_max: Float32 = 0
    var dir_sum: Float32 = 0
    var dir_n = 0
    var dir_max: Float32 = 0
    var tp = List[Vec3]()
    var tr = List[Quat]()
    for f in range(nf):
        src.world(f, sp, sr)
        res.clip.world(f, tp, tr)
        for k in range(4):
            var tj = tm.joint[foot_roles[k]]
            var sj = sm.joint[foot_roles[k]]
            if tj >= 0:
                t_fp[k].append(tp[tj])
                t_fh[k].append(tp[tj].y - tp0[tj].y)   # standing at rest height = on the floor
            if sj >= 0:
                s_fp[k].append(sp[sj])
                s_fh[k].append(sp[sj].y - floor_s - (sp0[sj].y - s_ground))
        for k in range(5):
            var tj = tm.joint[eff[k]]
            var sj = sm.joint[eff[k]]
            if tj >= 0 and sj >= 0:
                t_eff[k].append(tp[tj])
                s_eff[k].append(sp[sj])
                var ta = tm.joint[roots[k]]
                var sa = sm.joint[roots[k]]
                if ta >= 0 and sa >= 0:
                    var dt = tp[tj] - tp[ta]
                    var ds = res.face.rotate(sp[sj] - sp[sa])
                    if dt.length() > 1e-6 and ds.length() > 1e-6:
                        var c = max(Float32(-1), min(Float32(1), dt.normalized().dot(ds.normalized())))
                        var ang = det_acos(c) / _DEG
                        dir_sum += ang
                        dir_n += 1
                        dir_max = max(dir_max, ang)
        # ground
        for fi in range(2):
            var sole: Float32
            if use_body:
                sole = _sole_min(body, fi, tp, tr)
            else:
                var j = tm.joint[R_L_FOOT if fi == 0 else R_R_FOOT]
                if j < 0:
                    continue
                sole = tp[j].y - (tp0[j].y - t_ground)
            if sole > 1.0e37:
                continue
            var below = floor_t - sole
            pen_max = max(pen_max, below)
            if below > 0.005:
                pen_frames += 1
            if fi < len(res.contacts) and f < len(res.contacts[fi]) and res.contacts[fi][f]:
                var above = max(Float32(0), sole - floor_t)
                float_sum += above
                float_n += 1
                float_max = max(float_max, above)
        # arms
        if len(body.capsules) > 0:
            var worst: Float32 = 0
            for fi in range(2):
                var base = R_L_UPPER_ARM if fi == 0 else R_R_UPPER_ARM
                var b = tm.joint[base + 1]
                var c = tm.joint[base + 2]
                if b < 0 or c < 0:
                    continue
                var pen = _arm_penetration(body, tp[b], tp[c], body.limb_radius[fi * 2], body.limb_radius[fi * 2 + 1], tp, tr)
                worst = max(worst, pen[0])
            arm_max = max(arm_max, worst)
            if worst > 0.005:
                arm_frames += 1
        # limits
        ref loc = res.clip.rotations[f]
        for lim in limits:
            var r = limit_rotation(lim, loc[lim.joint], tsk.rest_r[lim.joint])
            var deg = r[1] / _DEG
            viol_max = max(viol_max, deg)
            if deg > 2:
                viol += 1
    var H_t = skate_height * t_hip_h
    var H_s = skate_height * s_hip_h
    var skate_t = _skate(t_fh, t_fp, H_t, rate)
    var skate_s = _skate(s_fh, s_fp, H_s, rate) * res.scale_h
    var jt = _jerk(t_eff, rate)
    var js = _jerk(s_eff, rate) * res.scale
    return RetargetReport(nf, skate_t, skate_s, pen_max, pen_frames, float_sum / Float32(max(float_n, 1)), float_max,
                          arm_max, arm_frames, viol, viol_max, jt, jt / max(js, Float32(1e-6)),
                          dir_sum / Float32(max(dir_n, 1)), dir_max)
