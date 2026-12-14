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
from flint.anim.mocap_types import (
    MbClip,
    MbQuat,
    MbSkeleton,
    MbXform,
    soma78_joint_names,
    soma78_parents,
    soma78_t_pose_orient,
)
from flint.anim.retarget import (
    RetargetSkeleton, RetargetClip, RetargetResult, RetargetConfig, HumanoidMap, detect_humanoid_roles,
    skeleton_from_model,
    _bone_dir, _foot_height, _two_bone, _role_parent,
    R_HIPS, R_SPINE, R_CHEST, R_NECK, R_HEAD,
    R_L_UPPER_ARM, R_L_LOWER_ARM, R_L_HAND, R_R_UPPER_ARM, R_R_LOWER_ARM, R_R_HAND,
    R_L_UPPER_LEG, R_L_LOWER_LEG, R_L_FOOT, R_L_TOES, R_R_UPPER_LEG, R_R_LOWER_LEG, R_R_FOOT, R_R_TOES,
    ROLE_COUNT, style_name, facing_yaw,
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


def _find_root(mut parent: List[Int], x0: Int) -> Int:
    var x = x0
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _components(nv: Int, indices: List[Int]) -> List[Int]:
    """Connected-component label (a representative vertex) per vertex, from the triangles."""
    var parent = List[Int](capacity=nv)
    for i in range(nv):
        parent.append(i)
    for k in range(len(indices)):
        if k % 3 == 0:
            continue
        var a = indices[k - (k % 3)]
        var b = indices[k]
        if a < 0 or b < 0 or a >= nv or b >= nv:
            continue
        var ra = _find_root(parent, a)
        var rb = _find_root(parent, b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    var out = List[Int](capacity=nv)
    for i in range(nv):
        out.append(_find_root(parent, i))
    return out^


def _foot_footprint_filter(mut groups: List[List[Vec3]], mut comps: List[List[Int]], fj: Int, tj: Int,
                           tp0: List[Vec3], fwd: Vec3):
    """Drops mesh components skinned to the foot / toe joints that mostly lie outside the
    foot's footprint (a scabbard or staff tip reaching the floor next to the foot): along the
    horizontal ankle -> toe axis from 0.7 L behind the ankle to 0.9 L past the toes, and within
    0.75 L of the axis sideways (L = horizontal ankle -> toe length). A component goes when more
    than 20% of its vertices are outside; nothing is dropped if that would empty a bone."""
    var ank = tp0[fj]
    var ax = fwd
    var L: Float32 = 0
    if tj >= 0:
        var d = tp0[tj] - ank
        var dh = Vec3(d.x, 0, d.z)
        if dh.length() > 1e-4:
            ax = dh.normalized()
            L = dh.length()
    if L < 1e-4:
        return
    var lat = Vec3(0, 1, 0).cross(ax)
    var ids = List[Int]()
    var tot = List[Int]()
    var bad = List[Int]()
    for j in [fj, tj]:
        if j < 0:
            continue
        for i in range(len(groups[j])):
            var r = groups[j][i] - ank
            var al = r.dot(ax)
            var inside = al >= -0.7 * L and al <= 1.9 * L and abs(r.dot(lat)) <= 0.75 * L
            var c = comps[j][i]
            var k = -1
            for q in range(len(ids)):
                if ids[q] == c:
                    k = q
                    break
            if k < 0:
                ids.append(c)
                tot.append(0)
                bad.append(0)
                k = len(ids) - 1
            tot[k] += 1
            if not inside:
                bad[k] += 1
    var drop = List[Bool](length=len(ids), fill=False)
    var any = False
    for k in range(len(ids)):
        if Float32(bad[k]) > 0.2 * Float32(tot[k]):
            drop[k] = True
            any = True
    if not any:
        return
    var kept = List[List[Vec3]]()
    var kept_c = List[List[Int]]()
    var js = [fj, tj]
    for j in js:
        kept.append(List[Vec3]())
        kept_c.append(List[Int]())
        if j < 0:
            continue
        for i in range(len(groups[j])):
            var c = comps[j][i]
            var dropped = False
            for k in range(len(ids)):
                if ids[k] == c:
                    dropped = drop[k]
                    break
            if not dropped:
                kept[len(kept) - 1].append(groups[j][i])
                kept_c[len(kept_c) - 1].append(c)
    for q in range(2):
        var j = js[q]
        if j >= 0 and (len(kept[q]) > 0 or len(groups[j]) == 0):
            groups[j] = kept[q].copy()
            comps[j] = kept_c[q].copy()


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
    var comps = List[List[Int]]()   # connected-component id of each grouped vertex
    for _ in range(nj):
        groups.append(List[Vec3]())
        comps.append(List[Int]())
    var comp_base = 0
    for ref m in model.meshes:
        if m.skin < 0 or m.skin >= len(model.skins) or len(m.weights) == 0:
            continue
        ref sj = model.skins[m.skin].joints
        var nv = len(m.positions) // 3
        if len(m.weights) < nv * 4 or len(m.joints) < nv * 4:
            continue
        var label = _components(nv, m.indices)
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
            comps[j].append(comp_base + label[i])
            body.vertices += 1
        comp_base += nv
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
        # keep the foot's own surface: a prop skinned to the foot (a scabbard or staff tip
        # reaching the floor) is made of mesh pieces that leave the foot's footprint
        _foot_footprint_filter(groups, comps, fj, tj, tp0, fwd)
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
        # a bone whose vertices all sit above the bottom band (toes curled up at rest) still
        # gets its lowest and its lowest-front vertex, so it cannot sink when the foot pitches
        for j in [fj, tj]:
            if j < 0 or len(groups[j]) == 0:
                continue
            var have = False
            for k in range(5):
                if bj[k] == j:
                    have = True
            if have:
                continue
            var jmin: Float32 = 3.0e38
            for p in groups[j]:
                jmin = min(jmin, p.y)
            var jband = max(Float32(0.004), (ymax - ymin) * 0.12)
            var low = groups[j][0]
            var front = groups[j][0]
            var fbest: Float32 = -3.0e38
            for p in groups[j]:
                if p.y <= jmin + 1e-7:
                    low = p
                if p.y <= jmin + jband and p.dot(fwd) > fbest:
                    fbest = p.dot(fwd)
                    front = p
            body.soles.append(SolePoint(fi, j, _local_offset(tp0, tr0, j, low)))
            body.soles.append(SolePoint(fi, j, _local_offset(tp0, tr0, j, front)))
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
        # blend continuously from the FK bend (current pose) to the hint as the FK bend gets
        # small or turns away from it, so the knee never snaps between the two
        var bl = bend.length()
        if bl < 1e-6:
            bend = pp
        else:
            var bn = bend * (1.0 / bl)
            var wa = max(Float32(0), min(Float32(1), (bl / l1 - 0.02) / 0.1))
            var wd = max(Float32(0), min(Float32(1), bn.dot(pp) / 0.5))
            var wf = wa * wd
            wf = wf * wf * (3 - 2 * wf)
            bend = bn * wf + pp * (1 - wf)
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


# ------------------------------------------------------------------------------- foot locking

def contact_phases(heights: List[Float32], speeds: List[Float32], h_on: Float32, v_on: Float32, release: Float32,
                   min_len: Int, max_gap: Int) -> List[Bool]:
    """Contact flags from a joint's height above its floor and horizontal speed: a phase starts
    when both are below (h_on, v_on) and lasts until either passes `release` times that
    (hysteresis); gaps of at most `max_gap` frames are filled, then phases shorter than
    `min_len` frames dropped."""
    var n = len(heights)
    var out = List[Bool](length=n, fill=False)
    var on = False
    for f in range(n):
        if on:
            on = heights[f] <= h_on * release and speeds[f] <= v_on * release
        else:
            on = heights[f] < h_on and speeds[f] < v_on
        out[f] = on
    _fill_gaps(out, max_gap)
    _drop_short(out, min_len)
    return out^


def _fill_gaps(mut c: List[Bool], max_gap: Int):
    var n = len(c)
    var last = -1
    for f in range(n):
        if c[f]:
            if last >= 0 and f - last - 1 > 0 and f - last - 1 <= max_gap:
                for k in range(last + 1, f):
                    c[k] = True
            last = f


def _drop_short(mut c: List[Bool], min_len: Int):
    var n = len(c)
    var f = 0
    while f < n:
        if not c[f]:
            f += 1
            continue
        var s = f
        while f < n and c[f]:
            f += 1
        if f - s < min_len:
            for k in range(s, f):
                c[k] = False


struct FootLockPlan(Copyable, Movable):
    """Per frame of one foot: lock weight (1 inside a contact phase, eased 0..1 in the blend
    windows around it), pivot (0 ankle, 1 toes), the locked world point of the pivot (x, z) and
    the yaw correction (radians about +Y) applied to the foot's world rotation."""
    var weight: List[Float32]
    var pivot: List[Int]
    var anchor: List[Vec3]
    var yaw: List[Float32]
    var phases: Int

    def __init__(out self, nf: Int):
        self.weight = List[Float32](length=nf, fill=0)
        self.pivot = List[Int](length=nf, fill=0)
        self.anchor = List[Vec3](length=nf, fill=Vec3(0, 0, 0))
        self.yaw = List[Float32](length=nf, fill=0)
        self.phases = 0


def _wrap_pi(a: Float32) -> Float32:
    var x = a
    while x > 3.14159265:
        x -= 6.2831853
    while x < -3.14159265:
        x += 6.2831853
    return x


def _foot_yaw(r: Quat, left_local: Vec3) -> Float32:
    """Heading of a foot rotation from its lateral axis (stays horizontal while the foot
    pitches): forward = left x up."""
    var l = r.rotate(left_local)
    var f = l.cross(Vec3(0, 1, 0))
    return det_atan2(f.x, f.z)


def _smoothstep(x: Float32) -> Float32:
    var t = max(Float32(0), min(Float32(1), x))
    return t * t * (3 - 2 * t)


def _xz(v: Vec3) -> Vec3:
    return Vec3(v.x, 0, v.z)


def plan_foot_locks(contact: List[Bool], pivot: List[Int], goals: List[Vec3], rots: List[Quat], toe_off: Vec3,
                    left_local: Vec3, blend: Int, lock_yaw: Bool) -> FootLockPlan:
    """Lock plan of one foot from its contact flags, pivot per frame, free ankle goals and FK
    foot world rotations. The yaw is held at the phase's mean heading; the first pivot's anchor
    is the mean of that pivot's free path over its run, a pivot switch inside a phase re-anchors
    so the locked ankle is continuous. Blend windows (at most `blend` frames, at most half the
    gap to the neighbouring phase) ease the weight with a smoothstep, so the foot decelerates
    onto the lock and accelerates off it."""
    var nf = len(contact)
    var plan = FootLockPlan(nf)
    var up = Vec3(0, 1, 0)
    var starts = List[Int]()
    var ends = List[Int]()
    var f = 0
    while f < nf:
        if not contact[f]:
            f += 1
            continue
        var s = f
        while f < nf and contact[f]:
            f += 1
        starts.append(s)
        ends.append(f - 1)
    plan.phases = len(starts)
    for i in range(len(starts)):
        var s = starts[i]
        var e = ends[i]
        var y0 = _foot_yaw(rots[s], left_local)
        var acc: Float32 = 0
        for k in range(s, e + 1):
            acc += _wrap_pi(_foot_yaw(rots[k], left_local) - y0)
        var ylock = y0 + acc / Float32(e - s + 1)
        var ph = pivot[s]
        var run_end = s
        while run_end + 1 <= e and pivot[run_end + 1] == ph:
            run_end += 1
        var a = Vec3(0, 0, 0)
        for k in range(s, run_end + 1):
            var d = _wrap_pi(ylock - _foot_yaw(rots[k], left_local)) if lock_yaw else Float32(0)
            var rq = Quat.from_axis_angle(up, d).multiply(rots[k])
            var p = goals[k] if ph == 0 else goals[k] + rq.rotate(toe_off)
            a = a + _xz(p)
        a = a * (1.0 / Float32(run_end - s + 1))
        for k in range(s, e + 1):
            var d = _wrap_pi(ylock - _foot_yaw(rots[k], left_local)) if lock_yaw else Float32(0)
            var rq = Quat.from_axis_angle(up, d).multiply(rots[k])
            if pivot[k] != ph:
                var to = _xz(rq.rotate(toe_off))
                var locked_ankle = a if ph == 0 else a - to
                a = locked_ankle + to if pivot[k] == 1 else locked_ankle
                ph = pivot[k]
            plan.weight[k] = 1
            plan.pivot[k] = ph
            plan.anchor[k] = a
            plan.yaw[k] = d
        # blend windows
        var kin = blend
        if i > 0:
            kin = min(kin, (s - ends[i - 1] - 1) // 2)
        var kout = blend
        if i + 1 < len(starts):
            kout = min(kout, (starts[i + 1] - e - 1) // 2)
        for k in range(1, kin + 1):
            var g = s - k
            if g < 0:
                break
            var w = _smoothstep(1.0 - Float32(k) / Float32(kin + 1))
            plan.weight[g] = w
            plan.pivot[g] = plan.pivot[s]
            plan.anchor[g] = plan.anchor[s]
            plan.yaw[g] = w * _wrap_pi(ylock - _foot_yaw(rots[g], left_local)) if lock_yaw else Float32(0)
        for k in range(1, kout + 1):
            var g = e + k
            if g >= nf:
                break
            var w = _smoothstep(1.0 - Float32(k) / Float32(kout + 1))
            plan.weight[g] = w
            plan.pivot[g] = plan.pivot[e]
            plan.anchor[g] = plan.anchor[e]
            plan.yaw[g] = w * _wrap_pi(ylock - _foot_yaw(rots[g], left_local)) if lock_yaw else Float32(0)
    return plan^


def _locked_ankle(plan: FootLockPlan, f: Int, rq: Quat, toe_off: Vec3) -> Vec3:
    return plan.anchor[f] if plan.pivot[f] == 0 else plan.anchor[f] - _xz(rq.rotate(toe_off))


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
    # foot locking (replaces `pin_contacts` when on): contact phases per foot joint from the
    # source with hysteresis, the foot's world position and yaw held during each phase
    var foot_lock: Bool
    var lock_height: Float32        # enter: joint within this many source hip heights of its floor
    var lock_speed: Float32         # enter: horizontal speed below this many hip heights / s
    var lock_release: Float32       # exit thresholds = enter thresholds x this
    var lock_min_duration: Float32  # s; shorter phases are dropped
    var lock_max_gap: Float32       # s; shorter gaps between phases are filled
    var lock_blend: Float32         # s; blend in before / out after each phase
    var lock_yaw: Bool
    var toe_pivot: Bool             # heel up, toes down: lock the toes and roll the foot about them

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
        self.foot_lock = True
        self.lock_height = 0.035
        self.lock_speed = 0.25
        self.lock_release = 1.6
        self.lock_min_duration = 0.06
        self.lock_max_gap = 0.04
        self.lock_blend = 0.1
        self.lock_yaw = True
        self.toe_pivot = True

    @staticmethod
    def plain() -> Self:
        """Everything new off: the behaviour of `retarget` (rotation transfer + foot IK)."""
        var c = Self()
        c.split_root_scale = False
        c.ground_fit = False
        c.collision = False
        c.limits = False
        c.foot_lock = False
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


def _height_above_floor(path: List[Vec3]) -> List[Float32]:
    """Heights of a joint path above the joint's own floor: its 2nd-percentile height."""
    var ys = List[Float32](capacity=len(path))
    for p in path:
        ys.append(p.y)
    var base = _quantile(ys^, 0.02)
    var out = List[Float32](capacity=len(path))
    for p in path:
        out.append(p.y - base)
    return out^


def _source_contacts(src_joint: List[Vec3], rate: Float32, hip_h: Float32, cfg: RetargetIkConfig) -> List[Bool]:
    """`contact_phases` of one source joint path: height above the joint's own floor and
    horizontal speed over +-~17 ms."""
    var nf = len(src_joint)
    var ks = max(1, Int(0.017 * rate + 0.5))
    var dt = 1.0 / max(Float32(1e-3), rate)
    var hs = _height_above_floor(src_joint)
    var vs = List[Float32](length=nf, fill=0)
    for f in range(nf):
        var a = max(0, f - ks)
        var b = min(nf - 1, f + ks)
        var d = src_joint[b] - src_joint[a]
        vs[f] = Vec3(d.x, 0, d.z).length() / max(Float32(b - a) * dt, Float32(1e-6))
    var min_len = max(1, Int(cfg.lock_min_duration * rate + 0.5))
    var gap = max(0, Int(cfg.lock_max_gap * rate + 0.5))
    return contact_phases(hs, vs, cfg.lock_height * hip_h, cfg.lock_speed * hip_h, cfg.lock_release, min_len, gap)


def _sole_min_joint(body: RetargetBody, fi: Int, joint: Int, wp: List[Vec3], wr: List[Quat]) -> Float32:
    var h: Float32 = 3.0e38
    for s in body.soles:
        if s.foot == fi and s.joint == joint:
            h = min(h, _world_offset(wp, wr, s.joint, s.offset).y)
    return h


def _transfer_pose(target: RetargetSkeleton, src_of: List[Int], align: List[Quat], face: Quat, face_inv: Quat,
                   sr: List[Quat], sr0: List[Quat], tr0: List[Quat], root0: Vec3, hips_world: Vec3, th: Int,
                   limits: List[JointLimit], mut local: List[Quat], mut tw_p: List[Vec3], mut tw_r: List[Quat]) -> Tuple[Vec3, Int]:
    """Rotation transfer of one frame (world delta from rest, re-faced, rest-aligned), the hips
    put on `hips_world`, neck / head cones applied. Returns (root translation, cone clamps)."""
    var nt = target.count()
    tw_r = List[Quat](length=nt, fill=Quat())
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
    local = List[Quat](length=nt, fill=Quat())
    for j in range(nt):
        var pj = target.parents[j]
        local[j] = tw_r[pj].conjugate().multiply(tw_r[j]).normalized() if pj >= 0 else tw_r[j]
    var root_t = root0
    target.world(local, root_t, tw_p, tw_r)
    root_t = root_t + (hips_world - tw_p[th])
    target.world(local, root_t, tw_p, tw_r)
    var clamps = 0
    for lim in limits:
        if not lim.hinge:
            var r = limit_rotation(lim, local[lim.joint], target.rest_r[lim.joint])
            if r[1] > 1e-3:
                local[lim.joint] = r[0]
                clamps += 1
    if len(limits) > 0:
        target.world(local, root_t, tw_p, tw_r)
    return (root_t, clamps)


def _toe_roll(goal: Vec3, rq: Quat, toe_off: Vec3, left_local: Vec3, hip: Vec3, reach: Float32) -> Tuple[Vec3, Quat]:
    """Raises the heel about the locked toes (rotation about the foot's lateral axis through the
    toe joint) until the ankle is within `reach` of `hip`, at most 60 degrees."""
    var t = goal + rq.rotate(toe_off)
    var v = goal - t
    var ax = rq.rotate(left_local)
    ax = Vec3(ax.x, 0, ax.z)
    if ax.length() < 1e-6:
        return (goal, rq)
    ax = ax.normalized()
    var lim = reach * 0.999
    var hi: Float32 = 60 * _DEG
    if (t + Quat.from_axis_angle(ax, hi).rotate(v) - hip).length() > lim:
        var qh = Quat.from_axis_angle(ax, hi)
        return (t + qh.rotate(v), qh.multiply(rq).normalized())
    var lo: Float32 = 0
    for _ in range(18):
        var mid = (lo + hi) * 0.5
        if (t + Quat.from_axis_angle(ax, mid).rotate(v) - hip).length() > lim:
            lo = mid
        else:
            hi = mid
    var q = Quat.from_axis_angle(ax, hi)
    return (t + q.rotate(v), q.multiply(rq).normalized())


def retarget_ik(
    src: RetargetClip,
    target: RetargetSkeleton,
    sm: HumanoidMap,
    tm: HumanoidMap,
    extra: List[Int],
    body: RetargetBody,
    cfg: RetargetIkConfig,
    explicit_contacts: List[List[Bool]] = List[List[Bool]](),
) -> RetargetResult:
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
    var face = facing_yaw(sm.forward, tm.forward)
    var face_inv = face.conjugate()
    var role_align = List[Quat](length=ROLE_COUNT, fill=Quat())
    var role_has = List[Bool](length=ROLE_COUNT, fill=False)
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
                # onto the re-faced source bone: a target facing elsewhere (VRM 0.x faces -Z)
                # gets its turn from `face`, not from the alignment
                role_align[r] = shortest_arc_quat(dt[1], face.rotate(ds[1]))
                role_has[r] = True
    if cfg.align_bones:
        # end roles without a bone of their own (hands, head, toes) take their parent role's
        # alignment, so an A-pose hand stays in line with its forearm
        for r in range(ROLE_COUNT):
            if not role_has[r]:
                var pr = _role_parent(r)
                while pr >= 0 and not role_has[pr]:
                    pr = _role_parent(pr)
                if pr >= 0 and r != R_HIPS:
                    role_align[r] = role_align[pr]
        for r in range(ROLE_COUNT):
            var tj = tm.joint[r]
            if tj >= 0 and sm.joint[r] >= 0:
                align[tj] = role_align[r]
    var sp = List[Vec3]()
    var sr = List[Quat]()
    var feet = [R_L_FOOT, R_R_FOOT]
    var src_feet = List[List[Vec3]]()
    var src_toes = List[List[Vec3]]()
    var src_hands = List[List[Vec3]]()
    for _ in range(2):
        out.contacts.append(List[Bool](length=nf, fill=False))
        src_feet.append(List[Vec3](length=nf, fill=Vec3(0, 0, 0)))
        src_toes.append(List[Vec3](length=nf, fill=Vec3(0, 0, 0)))
        src_hands.append(List[Vec3](length=nf, fill=Vec3(0, 0, 0)))
    var src_hips = List[Vec3](length=nf, fill=Vec3(0, 0, 0))
    # source leg extension per frame: hip joint -> ankle over the rest leg length
    var src_ext = List[List[Float32]]()
    for _ in range(2):
        src_ext.append(List[Float32](length=nf, fill=1))
    var floor_s: Float32 = 3.0e38
    for f in range(nf):
        src.world(f, sp, sr)
        src_hips[f] = sp[sh]
        for fi in range(2):
            var base = R_L_UPPER_LEG if fi == 0 else R_R_UPPER_LEG
            var a = sm.joint[base]
            var b = sm.joint[base + 1]
            var c = sm.joint[base + 2]
            if a >= 0 and b >= 0 and c >= 0:
                var ll = (sp0[b] - sp0[a]).length() + (sp0[c] - sp0[b]).length()
                if ll > 1e-6:
                    src_ext[fi][f] = (sp[c] - sp[a]).length() / ll
        for r in [R_L_FOOT, R_R_FOOT, R_L_TOES, R_R_TOES]:
            if sm.joint[r] >= 0:
                floor_s = min(floor_s, sp[sm.joint[r]].dot(up))
        for fi in range(2):
            var j = sm.joint[feet[fi]]
            if j >= 0:
                src_feet[fi][f] = sp[j]
            var tj = sm.joint[R_L_TOES if fi == 0 else R_R_TOES]
            if tj >= 0:
                src_toes[fi][f] = sp[tj]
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
    var legs = cfg.foot_ik and tm.has_legs() and sm.has_legs()
    var locking = cfg.foot_lock and legs
    # contact phases: foot locking uses hysteresis per joint (ankle, toes); the pivot is the
    # ankle while it is down, the toes while only they are
    var pivots = List[List[Int]]()
    var toe_offs = List[Vec3](length=2, fill=Vec3(0, 0, 0))
    var lefts = List[Vec3](length=2, fill=Vec3(1, 0, 0))
    var fwd_t = Vec3(tm.forward.x, 0, tm.forward.z)
    fwd_t = fwd_t.normalized() if fwd_t.length() > 1e-6 else Vec3(0, 0, 1)
    var left_w = up.cross(fwd_t).normalized()
    for fi in range(2):
        pivots.append(List[Int](length=nf, fill=0))
        if sm.joint[feet[fi]] < 0:
            continue
        var has_explicit = fi < len(explicit_contacts) and len(explicit_contacts[fi]) == nf
        if locking:
            var fj = tm.joint[feet[fi]]
            var toe_t = tm.joint[R_L_TOES if fi == 0 else R_R_TOES]
            lefts[fi] = tr0[fj].conjugate().rotate(left_w)
            var use_toe = cfg.toe_pivot and toe_t >= 0 and sm.joint[R_L_TOES if fi == 0 else R_R_TOES] >= 0
            if use_toe:
                toe_offs[fi] = tr0[fj].conjugate().rotate(tp0[toe_t] - tp0[fj])
            if has_explicit:
                for f in range(nf):
                    out.contacts[fi][f] = explicit_contacts[fi][f]
                    pivots[fi][f] = 0
            else:
                var ca = _source_contacts(src_feet[fi], src.sample_rate, s_hip_h, cfg)
                var ct = _source_contacts(src_toes[fi], src.sample_rate, s_hip_h, cfg) if use_toe else List[Bool](length=nf, fill=False)
                var u = List[Bool](length=nf, fill=False)
                for f in range(nf):
                    u[f] = ca[f] or ct[f]
                _fill_gaps(u, max(0, Int(cfg.lock_max_gap * src.sample_rate + 0.5)))
                _drop_short(u, max(1, Int(cfg.lock_min_duration * src.sample_rate + 0.5)))
                # heel-off: once the ankle has risen past a third of the contact height while the
                # toes are down, the toes carry the foot even though the ankle is still flagged
                var ha = _height_above_floor(src_feet[fi])
                var heel_up = cfg.lock_height * s_hip_h * 0.35
                var last = 0
                for f in range(nf):
                    out.contacts[fi][f] = u[f]
                    if ct[f] and (not ca[f] or ha[f] > heel_up):
                        last = 1
                    elif ca[f]:
                        last = 0
                    pivots[fi][f] = last
        else:
            if has_explicit:
                for f in range(nf):
                    out.contacts[fi][f] = explicit_contacts[fi][f]
            else:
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
    # passes: [record free goals + foot rotations for the lock plan], [measure the hip drop each
    # frame needs], final (the drop max-filtered then box-filtered over +-100 ms so the hips
    # ease down instead of dipping per frame)
    var first = 1 if locking else 0
    var measure = cfg.ground_fit and legs
    var passes = first + (2 if measure else 1)
    var drop_need = List[Float32](length=nf, fill=0)
    var drop_s = List[Float32](length=nf, fill=0)
    var free_goals = List[List[Vec3]]()
    var free_rots = List[List[Quat]]()
    for _ in range(2):
        free_goals.append(List[Vec3](length=nf, fill=Vec3(0, 0, 0)))
        free_rots.append(List[Quat](length=nf, fill=Quat()))
    var plans = List[FootLockPlan]()
    var local = List[Quat]()
    for pass_ in range(passes):
        var last = pass_ + 1 == passes
        if locking and pass_ == first:
            var kb = max(1, Int(cfg.lock_blend * src.sample_rate + 0.5))
            for fi in range(2):
                plans.append(plan_foot_locks(out.contacts[fi], pivots[fi], free_goals[fi], free_rots[fi], toe_offs[fi],
                                             lefts[fi], kb, cfg.lock_yaw))
        if last and measure:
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
            var tr = _transfer_pose(target, src_of, align, face, face_inv, sr, sr0, tr0, root0, out.map_point(src_hips[f]),
                                    th, limits, local, tw_p, tw_r)
            var root_t = tr[0]
            out.limit_corrections += tr[1]
            # legs
            if legs:
                if last and measure and drop_s[f] > 1e-6:
                    root_t = root_t - up * drop_s[f]
                    target.world(local, root_t, tw_p, tw_r)
                    out.hip_drop_max = max(out.hip_drop_max, drop_s[f])
                var goals = List[Vec3](length=2, fill=Vec3(0, 0, 0))
                var foot_rot = List[Quat](length=2, fill=Quat())
                var rot_set = List[Bool](length=2, fill=False)
                for fi in range(2):
                    var base = R_L_UPPER_LEG if fi == 0 else R_R_UPPER_LEG
                    var fj = tm.joint[base + 2]
                    var goal = out.map_point(src_feet[fi][f])
                    goal = goal + up * ((tp0[fj].dot(up) - t_ground) - (sp0[sm.joint[base + 2]].dot(up) - s_ground) * scale)
                    if locking and pass_ < first:
                        free_goals[fi][f] = goal
                        free_rots[fi][f] = tw_r[fj]
                        continue
                    if locking:
                        var w = plans[fi].weight[f]
                        if w > 0:
                            var rq = Quat.from_axis_angle(up, plans[fi].yaw[f]).multiply(tw_r[fj]).normalized()
                            var lk = _locked_ankle(plans[fi], f, rq, toe_offs[fi])
                            goal = Vec3(goal.x + (lk.x - goal.x) * w, goal.y, goal.z + (lk.z - goal.z) * w)
                            foot_rot[fi] = rq
                            rot_set[fi] = True
                    elif cfg.pin_contacts:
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
                        # the IK keeps the foot's world rotation (a yaw lock turns it about +Y,
                        # which leaves heights alone): sole points move with the ankle; soles
                        # stay above the floor and are drawn onto it while planted (eased in
                        # and out over the contact weight so lift-off does not jump)
                        var rel = _sole_min(body, fi, tw_p, tw_r) - tw_p[fj].y
                        if rel < 1.0e37:
                            var lo = floor_t - rel
                            goal.y = max(goal.y, lo)
                            goal.y = goal.y + (lo - goal.y) * cw[fi][f]
                    if locking and rot_set[fi] and plans[fi].pivot[f] == 1:
                        # toes locked: roll the foot about them when the ankle is out of reach
                        var a = tm.joint[base]
                        var b = tm.joint[base + 1]
                        # roll the heel up until the leg is no straighter than the source's,
                        # so the knee keeps its flexion through toe-off instead of locking
                        # straight and snapping when the toes let go
                        var reach = (tw_p[b] - tw_p[a]).length() + (tw_p[fj] - tw_p[b]).length()
                        reach = reach * min(Float32(1), max(Float32(0.85), src_ext[fi][f] + 0.01))
                        if (goal - tw_p[a]).length() > reach * 0.999:
                            var rr = _toe_roll(goal, foot_rot[fi], toe_offs[fi], lefts[fi], tw_p[a], reach)
                            var wl = plans[fi].weight[f]
                            goal = goal + (rr[0] - goal) * wl
                            foot_rot[fi] = rr[1] if wl >= 1 else foot_rot[fi].slerp(rr[1], wl)
                    goals[fi] = goal
                if locking and pass_ < first:
                    continue
                if measure and not last:
                    # hyperextension guard: how far the hips must drop for both goals to be in reach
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
                    drop_need[f] = min(drop, cfg.max_hip_drop * t_hip_h)
                    continue
                for fi in range(2):
                    var base = R_L_UPPER_LEG if fi == 0 else R_R_UPPER_LEG
                    var knee = _limit_of(limits, tm.joint[base + 1])
                    if knee >= 0:
                        _two_bone_pole(target, local, root_t, tm.joint[base], tm.joint[base + 1], tm.joint[base + 2], goals[fi],
                                       _hinge_pole(target, limits[knee], goals[fi], tw_p, tw_r), tw_p, tw_r)
                    else:
                        _two_bone(target, local, root_t, tm.joint[base], tm.joint[base + 1], tm.joint[base + 2], goals[fi], tw_p, tw_r)
                    if rot_set[fi]:
                        _set_world(target, local, tm.joint[base + 2], foot_rot[fi], tw_r)
                        target.world(local, root_t, tw_p, tw_r)
            elif pass_ < passes - 1:
                continue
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
            if not last:
                continue
            if pushed:
                out.collision_frames += 1
            out.clip.rotations.append(local.copy())
            out.clip.root.append(root_t)
    if locking:
        out.lock_phases = plans[0].phases + plans[1].phases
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
    var knee_jump_max: Float32      # degrees, largest knee-angle change in one frame
    var knee_jump_source: Float32   # the same on the source
    var skate_floor: Float32        # `skate` with each joint's height taken above its own standing
                                    # height (2nd percentile over the clip) instead of its rest
                                    # height, on both sides (a rig whose feet float at rest or
                                    # stand pitched is measured the same way as the source)
    var skate_floor_source: Float32
    var planted_slide: Float32      # m/s, over the result's contact frames: the fastest of the
                                    # foot's joints that are down (within H of their standing
                                    # height), i.e. how fast the planted part of the foot moves
    var planted_slide_source: Float32  # the same on the source over the same frames, scaled
    var map_style: Int              # target naming style (flint.anim.retarget STYLE_*)
    var roles_mapped: Int           # target roles found (of ROLE_COUNT)
    var roles_by_name: Int          # ... settled by the style table or name tokens
    var roles_by_topology: Int      # ... settled by hierarchy / rest geometry

    def write_to[W: Writer](self, mut writer: W):
        writer.write("frames=", self.frames, " skate=", self.skate, " m/s (source ", self.skate_source,
                     ") pen_max=", self.penetration_max, " pen_frames=", self.penetration_frames,
                     " float_mean=", self.float_mean, " float_max=", self.float_max,
                     " arm_pen_max=", self.arm_penetration_max, " arm_pen_frames=", self.arm_penetration_frames,
                     " limit_viol=", self.limit_violations, " (max ", self.limit_violation_max,
                     " deg) jerk=", self.jerk, " jerk_ratio=", self.jerk_ratio,
                     " dir_err=", self.direction_error_mean, "/", self.direction_error_max, " deg",
                     " knee_jump=", self.knee_jump_max, " (source ", self.knee_jump_source, ") deg/frame",
                     " skate_floor=", self.skate_floor, " (source ", self.skate_floor_source, ")",
                     " planted_slide=", self.planted_slide, " (source ", self.planted_slide_source, ")",
                     " map=", style_name(self.map_style), " ", self.roles_mapped, "/", ROLE_COUNT, " (names ",
                     self.roles_by_name, ", topology ", self.roles_by_topology, ")")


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


def _planted_slide(pos: List[List[Vec3]], heights: List[List[Float32]], H: Float32, contacts: List[List[Bool]],
                   rate: Float32) -> Float32:
    """Mean over contact frames of the fastest horizontal speed among the foot's joints that are
    down (height above their own floor below H); pos / heights = [L ankle, L toes, R ankle,
    R toes] (empty toes paths are skipped)."""
    var tot: Float32 = 0
    var n = 0
    for fi in range(min(2, len(contacts))):
        for f in range(1, len(contacts[fi])):
            if not (contacts[fi][f] and contacts[fi][f - 1]):
                continue
            var worst: Float32 = -1
            for k in [fi * 2, fi * 2 + 1]:
                if f >= len(pos[k]) or heights[k][f] >= H:
                    continue
                var d = pos[k][f] - pos[k][f - 1]
                worst = max(worst, Vec3(d.x, 0, d.z).length() * rate)
            if worst >= 0:
                tot += worst
                n += 1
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


def _knee_angle(m: HumanoidMap, p: List[Vec3], base: Int) -> Float32:
    var a = m.joint[base]
    var b = m.joint[base + 1]
    var c = m.joint[base + 2]
    if a < 0 or b < 0 or c < 0:
        return 0
    var u = p[b] - p[a]
    var v = p[c] - p[b]
    if u.length() < 1e-6 or v.length() < 1e-6:
        return 0
    return det_acos(max(Float32(-1), min(Float32(1), u.normalized().dot(v.normalized())))) / _DEG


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
    var knee_t = List[Float32](length=2, fill=0)
    var knee_s = List[Float32](length=2, fill=0)
    var kj_t: Float32 = 0
    var kj_s: Float32 = 0
    for f in range(nf):
        src.world(f, sp, sr)
        res.clip.world(f, tp, tr)
        for k in range(2):
            var base = R_L_UPPER_LEG if k == 0 else R_R_UPPER_LEG
            var at = _knee_angle(tm, tp, base)
            var as_ = _knee_angle(sm, sp, base)
            if f > 0:
                kj_t = max(kj_t, abs(at - knee_t[k]))
                kj_s = max(kj_s, abs(as_ - knee_s[k]))
            knee_t[k] = at
            knee_s[k] = as_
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
    var t_fh2 = List[List[Float32]]()
    for k in range(len(t_fp)):
        t_fh2.append(_height_above_floor(t_fp[k]))
    var s_fh2 = List[List[Float32]]()
    for k in range(len(s_fp)):
        s_fh2.append(_height_above_floor(s_fp[k]))
    var skate_t2 = _skate(t_fh2, t_fp, H_t, rate)
    var ps = _planted_slide(t_fp, t_fh2, H_t, res.contacts, rate)
    var ps_s = _planted_slide(s_fp, s_fh2, H_s, res.contacts, rate) * res.scale_h
    var skate_s2 = _skate(s_fh2, s_fp, H_s, rate) * res.scale_h
    var jt = _jerk(t_eff, rate)
    var js = _jerk(s_eff, rate) * res.scale
    return RetargetReport(nf, skate_t, skate_s, pen_max, pen_frames, float_sum / Float32(max(float_n, 1)), float_max,
                          arm_max, arm_frames, viol, viol_max, jt, jt / max(js, Float32(1e-6)),
                          dir_sum / Float32(max(dir_n, 1)), dir_max, kj_t, kj_s, skate_t2, skate_s2, ps, ps_s,
                          tm.style, tm.mapped(), tm.from_names, tm.from_topology)


# ------------------------------------------------------------------------------- unified 30-bone finger & MbClip bridge (#53)

def _norm_bone_key(name: String) -> String:
    var b = name.as_bytes()
    var out = List[UInt8](capacity=len(b))
    for i in range(len(b)):
        var c = b[i]
        if c >= 65 and c <= 90:
            out.append(c + 32)
        elif (c >= 97 and c <= 122) or (c >= 48 and c <= 57):
            out.append(c)
    return String(unsafe_from_utf8=out)


def match_finger_extra(src: RetargetSkeleton, dst: RetargetSkeleton) -> List[Int]:
    """Builds `extra[dst_joint] = src_joint` for up to 30 humanoid finger bones across
    SOMA (`LeftHandThumb1..LeftHandPinky3`), Mixamo (`mixamorig:LeftHandIndex1`), VRM, and UE naming."""
    var extra = List[Int](length=dst.count(), fill=-1)
    var fingers: List[String] = ["thumb", "index", "middle", "ring", "pinky"]
    var sides: List[String] = ["left", "right"]
    var short_sides: List[String] = ["l", "r"]
    for si in range(2):
        var side_full = sides[si]
        var side_short = short_sides[si]
        for fi in range(5):
            var fing = fingers[fi]
            for seg in range(1, 4):
                var seg_s = String(seg)
                var s_match = -1
                var d_match = -1
                for j in range(src.count()):
                    var k = _norm_bone_key(src.names[j])
                    var has_side = (side_full in k) or (k.startswith(side_short + fing)) or (k.endswith(side_short + seg_s))
                    if has_side and (fing in k) and (seg_s in k):
                        s_match = j
                        break
                if s_match < 0:
                    continue
                for j in range(dst.count()):
                    var k = _norm_bone_key(dst.names[j])
                    var has_side = (side_full in k) or (k.startswith(side_short + fing)) or (k.endswith(side_short + seg_s))
                    if has_side and (fing in k) and (seg_s in k):
                        d_match = j
                        break
                if d_match >= 0:
                    extra[d_match] = s_match
    return extra^


def soma_rest_local(skeleton: MbSkeleton) -> List[MbXform]:
    """Return local transforms for the source T-pose of SOMA-30 and SOMA-77 skeletons.

    SOMA-30 BVH skeletons store world-aligned T-pose offsets where identity local
    rotations form the T-pose. SOMA-77 skeletons (`soma77_skeleton()` or
    MotionBricks/GEM-X BVH files) store bone offsets in each parent's T-pose-
    oriented local frame (where Spine1 points along +X rather than +Y), so the
    true T-pose applies `orient[parent]^-1 * orient[joint]` per joint.
    """
    var nj = skeleton.num_joints()
    var spine1 = skeleton.joint_index("Spine1")
    if (
        nj == 77
        and spine1 >= 0
        and abs(skeleton.reference[spine1].p.x) > abs(skeleton.reference[spine1].p.y)
    ):
        var names = soma78_joint_names()
        var parents = soma78_parents()
        var oq = soma78_t_pose_orient()
        var orient = List[MbQuat](capacity=78)
        for j in range(78):
            orient.append(
                MbQuat(oq[4 * j], oq[4 * j + 1], oq[4 * j + 2], oq[4 * j + 3]).normalized()
            )
        var rest = List[MbXform](capacity=nj)
        for j in range(nj):
            var x = skeleton.reference[j]
            var s = -1
            for k in range(1, 78):
                if names[k] == skeleton.names[j]:
                    s = k
                    break
            if s == 1:
                x.q = orient[1]
            elif s >= 2:
                x.q = (orient[parents[s]].inverse() * orient[s]).normalized()
            rest.append(x)
        return rest^
    return skeleton.reference.copy()


def retarget_mb_clip_ik(
    clip: MbClip,
    model: NativeModel,
    map_fingers: Bool = True,
    preserve_contacts: Bool = True,
) -> RetargetResult:
    """Unified `MbClip` -> `NativeModel` IK retargeter using `retarget_ik` (SOMA rest-pose
    orientation via `soma_rest_local`, root scaling split, `RetargetBody` ground fit +
    self-collision, `humanoid_limits`, 30-bone finger mapping, and pre-IK `MbClip` foot-contact
    flag propagation into foot locking & ground fitting)."""
    var nj = clip.skeleton.num_joints()
    var rest_local = soma_rest_local(clip.skeleton)
    var ssk = RetargetSkeleton()
    for j in range(nj):
        var r = rest_local[j]
        ssk.names.append(clip.skeleton.names[j])
        ssk.parents.append(clip.skeleton.parents[j])
        ssk.rest_t.append(Vec3(r.p.x, r.p.y, r.p.z))
        ssk.rest_r.append(Quat(r.q.x, r.q.y, r.q.z, r.q.w).normalized())

    var rclip = RetargetClip(ssk.copy(), clip.sample_rate)
    for fi in range(clip.num_frames()):
        ref fr = clip.frames[fi]
        var rots = List[Quat](capacity=nj)
        for j in range(nj):
            rots.append(Quat(fr[j].q.x, fr[j].q.y, fr[j].q.z, fr[j].q.w).normalized())
        var rt = Vec3(fr[0].p.x, fr[0].p.y, fr[0].p.z) if nj > 0 else Vec3()
        rclip.root.append(rt)
        rclip.rotations.append(rots^)

    var tsk = skeleton_from_model(model)
    var sm = detect_humanoid_roles(ssk)
    var tm = detect_humanoid_roles(tsk)
    var extra = match_finger_extra(ssk, tsk) if map_fingers else List[Int]()
    var body = retarget_body_from_model(model, tsk, tm)
    var cfg = RetargetIkConfig()
    cfg.ground_fit = preserve_contacts
    var exp_contacts = List[List[Bool]]()
    if preserve_contacts and len(clip.left_foot_contacts) == clip.num_frames():
        exp_contacts.append(clip.left_foot_contacts.copy())
        if len(clip.right_foot_contacts) == clip.num_frames():
            exp_contacts.append(clip.right_foot_contacts.copy())
        else:
            exp_contacts.append(List[Bool](length=clip.num_frames(), fill=False))
    return retarget_ik(rclip, tsk, sm, tm, extra, body, cfg, exp_contacts)
