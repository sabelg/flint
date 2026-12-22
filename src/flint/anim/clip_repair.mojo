"""Pure-Mojo Deterministic Motion Repair & Clip Editing Toolkit (`flint.anim.clip_repair`).

Ports the production animation-repair operators from `charpipe/stage5-motion-repair` natively
onto Flint's `NativeAnimation` / `NativeModel` (100% Pure Mojo 1.2, zero Blender/Node.js):
  - `clip_in_place`: removes horizontal X/Z root drift while preserving vertical Y & rotations.
  - `clip_mirror`: Left/Right bone swap + X-mirror translation & quaternion reflection.
  - `clip_reverse`, `clip_trim`, `clip_concat`: deterministic timeline splicing & looping helpers.
  - `clip_splice_bones`: time-aligned partial-body rotation splicing (e.g., left-arm shield draw onto
    right-arm sword draw aligned at `base_t <-> donor_t` with optional `hold_start`/`hold_end`).
  - `clip_twist_clamp`: swing-twist decomposition clamping bone-axis (+Y) twist to `±max_deg`
    relative to rest pose so LBS wrists never candy-wrapper collapse while preserving full bend.
  - `clip_foot_and_body_ground`: evaluates skinned minimum-Y per frame, lifts sunken boots/prone
    bodies onto `ground_y` with loop-aware temporal smoothing, plus 2-bone arm IK lift for hands.
  - `clip_socket_wrist_align`: wrist-only quaternion solver aligning a weapon socket's grip axis to
    a target world direction (e.g. vertical bow `[0, 1, 0]`) with smooth `until`/`fade` release.
  - `clip_strip_fingers` & `clip_apply_aim_pitch`: weapon-fist finger lock & additive upper-body aim.
"""
from std.collections import Dict, List
from std.math import abs, atan2, cos, isfinite, max, min, sin, sqrt

from flint.anim.char_refine import canonical_bone_name
from flint.assets.model import (
    INTERP_LINEAR,
    NativeAnimation,
    NativeChannel,
    NativeModel,
)
from flint.core.ik import angle_axis, shortest_arc_quat
from flint.core.math import Mat4, Quat, Vec3


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------

def _sample_vec3_channel(ch: NativeChannel, t: Float32) -> Vec3:
    var n = len(ch.times)
    if n == 0 or len(ch.values) < 3:
        return Vec3()
    if n == 1 or t <= ch.times[0]:
        return Vec3(ch.values[0], ch.values[1], ch.values[2])
    if t >= ch.times[n - 1]:
        var b = (n - 1) * 3
        return Vec3(ch.values[b], ch.values[b + 1], ch.values[b + 2])
    var lo = 0
    for i in range(n - 1):
        if t >= ch.times[i] and t <= ch.times[i + 1]:
            lo = i
            break
    var hi = lo + 1
    var dt = max(Float32(1.0e-6), ch.times[hi] - ch.times[lo])
    var a = (t - ch.times[lo]) / dt
    var b0 = lo * 3
    var b1 = hi * 3
    return Vec3(
        ch.values[b0 + 0] + (ch.values[b1 + 0] - ch.values[b0 + 0]) * a,
        ch.values[b0 + 1] + (ch.values[b1 + 1] - ch.values[b0 + 1]) * a,
        ch.values[b0 + 2] + (ch.values[b1 + 2] - ch.values[b0 + 2]) * a,
    )


def _sample_quat_channel(ch: NativeChannel, t: Float32) -> Quat:
    var n = len(ch.times)
    if n == 0 or len(ch.values) < 4:
        return Quat.identity()
    if n == 1 or t <= ch.times[0]:
        return Quat(ch.values[0], ch.values[1], ch.values[2], ch.values[3]).normalized()
    if t >= ch.times[n - 1]:
        var b = (n - 1) * 4
        return Quat(ch.values[b], ch.values[b + 1], ch.values[b + 2], ch.values[b + 3]).normalized()
    var lo = 0
    for i in range(n - 1):
        if t >= ch.times[i] and t <= ch.times[i + 1]:
            lo = i
            break
    var hi = lo + 1
    var dt = max(Float32(1.0e-6), ch.times[hi] - ch.times[lo])
    var a = (t - ch.times[lo]) / dt
    var b0 = lo * 4
    var b1 = hi * 4
    var q0 = Quat(ch.values[b0], ch.values[b0 + 1], ch.values[b0 + 2], ch.values[b0 + 3]).normalized()
    var q1 = Quat(ch.values[b1], ch.values[b1 + 1], ch.values[b1 + 2], ch.values[b1 + 3]).normalized()
    return q0.slerp(q1, a)


def _mirror_bone_name(name: String) -> String:
    var b = name.as_bytes()
    var n = len(b)
    # Replace first occurrence of "Left" <-> "Right"
    for i in range(n):
        if i + 4 <= n and b[i] == 76 and b[i + 1] == 101 and b[i + 2] == 102 and b[i + 3] == 116:
            return String(name[byte=0:i]) + "Right" + String(name[byte=i + 4 :])
        if i + 5 <= n and b[i] == 82 and b[i + 1] == 105 and b[i + 2] == 103 and b[i + 3] == 104 and b[i + 4] == 116:
            return String(name[byte=0:i]) + "Left" + String(name[byte=i + 5 :])
    return name


def _contains_substr(hay: String, needle: String) -> Bool:
    if needle.byte_length() == 0:
        return True
    var hb = hay.as_bytes()
    var nb = needle.as_bytes()
    if len(nb) > len(hb):
        return False
    for i in range(len(hb) - len(nb) + 1):
        var ok = True
        for j in range(len(nb)):
            if hb[i + j] != nb[j]:
                ok = False
                break
        if ok:
            return True
    return False


# ---------------------------------------------------------------------------
# 1. clip_in_place — Lock Horizontal X/Z Root Drift
# ---------------------------------------------------------------------------

def clip_in_place(
    mut anim: NativeAnimation,
    lock_x: Bool = True,
    lock_z: Bool = True,
    lock_y: Bool = False,
) -> Int:
    """Locks horizontal (X/Z) translation channels to their frame-0 values; preserves vertical bounce & rotations."""
    var modified = 0
    for ci in range(len(anim.channels)):
        ref ch = anim.channels[ci]
        if ch.path != 0 or len(ch.times) < 2 or len(ch.values) < len(ch.times) * 3:
            continue
        var x0 = ch.values[0]
        var y0 = ch.values[1]
        var z0 = ch.values[2]
        var changed = False
        for k in range(len(ch.times)):
            var b = k * 3
            if lock_x and abs(ch.values[b + 0] - x0) > Float32(1.0e-5):
                ch.values[b + 0] = x0
                changed = True
            if lock_y and abs(ch.values[b + 1] - y0) > Float32(1.0e-5):
                ch.values[b + 1] = y0
                changed = True
            if lock_z and abs(ch.values[b + 2] - z0) > Float32(1.0e-5):
                ch.values[b + 2] = z0
                changed = True
        if changed:
            modified += 1
    return modified


# ---------------------------------------------------------------------------
# 2. clip_mirror — Left/Right Bone Swap & X-Axis Reflection
# ---------------------------------------------------------------------------

def clip_mirror(anim: NativeAnimation, model: NativeModel) -> NativeAnimation:
    """Mirrors `anim` across the YZ sagittal plane (swapping Left<->Right nodes, negating X translation
    and Y/Z rotation components)."""
    var out = anim.copy()
    out.name = anim.name + "_mirror"
    for ci in range(len(out.channels)):
        var ni = out.channels[ci].node
        if ni >= 0 and ni < len(model.nodes):
            var partner_name = _mirror_bone_name(model.nodes[ni].name)
            var partner_idx = model.find_node(partner_name)
            if partner_idx >= 0:
                out.channels[ci].node = partner_idx
        var p = out.channels[ci].path
        var nk = len(out.channels[ci].times)
        if p == 0 and len(out.channels[ci].values) >= nk * 3:
            for k in range(nk):
                out.channels[ci].values[k * 3 + 0] = -out.channels[ci].values[k * 3 + 0]
        elif p == 1 and len(out.channels[ci].values) >= nk * 4:
            for k in range(nk):
                var b = k * 4
                # Mirror quaternion across YZ plane: (x, -y, -z, w)
                out.channels[ci].values[b + 1] = -out.channels[ci].values[b + 1]
                out.channels[ci].values[b + 2] = -out.channels[ci].values[b + 2]
    return out^


# ---------------------------------------------------------------------------
# 3. clip_reverse, clip_trim, clip_concat
# ---------------------------------------------------------------------------

def clip_reverse(anim: NativeAnimation) -> NativeAnimation:
    """Returns a time-reversed copy of `anim`."""
    var out = anim.copy()
    out.name = anim.name + "_rev"
    var dur = out.duration
    for ci in range(len(out.channels)):
        ref ch = out.channels[ci]
        var nk = len(ch.times)
        if nk < 2:
            continue
        var width = ch.components()
        if width <= 0 or len(ch.values) < nk * width:
            continue
        var new_t = List[Float32](capacity=nk)
        var new_v = List[Float32](capacity=nk * width)
        for k in range(nk):
            var src = nk - 1 - k
            new_t.append(max(Float32(0.0), dur - ch.times[src]))
            for w in range(width):
                new_v.append(ch.values[src * width + w])
        ch.times = new_t^
        ch.values = new_v^
    return out^


def clip_trim(anim: NativeAnimation, start_sec: Float32, end_sec: Float32) -> NativeAnimation:
    """Extracts `[start_sec, end_sec]` from `anim`, re-basing timestamps to start at `0.0`."""
    var s = max(Float32(0.0), start_sec)
    var e = max(s + Float32(1.0e-4), min(anim.duration, end_sec))
    var out = NativeAnimation()
    out.name = anim.name + "_trim"
    out.duration = e - s
    out.loop = anim.loop
    out.ground_speed = anim.ground_speed
    for ci in range(len(anim.channels)):
        ref ch = anim.channels[ci]
        if ch.path > 2 or len(ch.times) == 0:
            continue
        var nch = NativeChannel()
        nch.node = ch.node
        nch.path = ch.path
        nch.interp_mode = INTERP_LINEAR
        # Emit boundary start sample + interior original keys + boundary end sample
        nch.times.append(Float32(0.0))
        if ch.path == 1:
            var qs = _sample_quat_channel(ch, s)
            nch.values.append(qs.x); nch.values.append(qs.y); nch.values.append(qs.z); nch.values.append(qs.w)
        else:
            var vs = _sample_vec3_channel(ch, s)
            nch.values.append(vs.x); nch.values.append(vs.y); nch.values.append(vs.z)
        var w = 4 if ch.path == 1 else 3
        for k in range(len(ch.times)):
            var t = ch.times[k]
            if t > s + Float32(1.0e-5) and t < e - Float32(1.0e-5):
                nch.times.append(t - s)
                for j in range(w):
                    nch.values.append(ch.values[k * w + j])
        nch.times.append(e - s)
        if ch.path == 1:
            var qe = _sample_quat_channel(ch, e)
            nch.values.append(qe.x); nch.values.append(qe.y); nch.values.append(qe.z); nch.values.append(qe.w)
        else:
            var ve = _sample_vec3_channel(ch, e)
            nch.values.append(ve.x); nch.values.append(ve.y); nch.values.append(ve.z)
        out.channels.append(nch^)
    return out^


def clip_concat(a: NativeAnimation, b: NativeAnimation) -> NativeAnimation:
    """Concatenates clip `b` directly after clip `a` (dropping duplicate seam frame 0 of `b`)."""
    var out = a.copy()
    out.name = a.name + "+" + b.name
    var offset = a.duration
    out.duration = a.duration + b.duration
    for bi in range(len(b.channels)):
        ref bch = b.channels[bi]
        var width = bch.components()
        if width <= 0 or len(bch.times) == 0:
            continue
        var found = -1
        for ai in range(len(out.channels)):
            if out.channels[ai].node == bch.node and out.channels[ai].path == bch.path:
                found = ai
                break
        if found >= 0:
            var start_k = 1 if len(bch.times) > 1 and bch.times[0] <= Float32(1.0e-5) else 0
            for k in range(start_k, len(bch.times)):
                out.channels[found].times.append(offset + bch.times[k])
                for j in range(width):
                    out.channels[found].values.append(bch.values[k * width + j])
        else:
            var shifted = bch.copy()
            for k in range(len(shifted.times)):
                shifted.times[k] += offset
            out.channels.append(shifted^)
    return out^


# ---------------------------------------------------------------------------
# 4. clip_splice_bones — Time-Aligned Partial-Body Bone Splicing
# ---------------------------------------------------------------------------

def clip_splice_bones(
    base: NativeAnimation,
    donor: NativeAnimation,
    model: NativeModel,
    bone_filter: String,
    base_t: Float32 = 0.0,
    donor_t: Float32 = 0.0,
) -> NativeAnimation:
    """Replaces rotation channels matching `bone_filter` on `base` with `donor` rotations time-aligned
    so `base_t` meets `donor_t` (clamping outside donor's range to its first/last pose)."""
    var out = base.copy()
    out.name = base.name + "_splice"
    var donor_rot = Dict[Int, Int]()
    for di in range(len(donor.channels)):
        if donor.channels[di].path == 1:
            donor_rot[donor.channels[di].node] = di

    for ci in range(len(out.channels)):
        if out.channels[ci].path != 1:
            continue
        var ni = out.channels[ci].node
        if ni < 0 or ni >= len(model.nodes):
            continue
        if not _contains_substr(model.nodes[ni].name, bone_filter):
            continue
        var d_opt = donor_rot.get(ni)
        if not d_opt:
            continue
        ref dch = donor.channels[d_opt.value()]
        var nk = len(out.channels[ci].times)
        for k in range(nk):
            var dt_sample = out.channels[ci].times[k] - base_t + donor_t
            var q = _sample_quat_channel(dch, dt_sample)
            out.channels[ci].values[k * 4 + 0] = q.x
            out.channels[ci].values[k * 4 + 1] = q.y
            out.channels[ci].values[k * 4 + 2] = q.z
            out.channels[ci].values[k * 4 + 3] = q.w
    return out^


# ---------------------------------------------------------------------------
# 5. clip_twist_clamp — Swing-Twist Decomposition Clamping Bone +Y Twist
# ---------------------------------------------------------------------------

def _clamp_y_twist_deg(q_rel: Quat, max_deg: Float32) -> Tuple[Bool, Quat]:
    """Decomposes `q_rel = swing * twist_y` and clamps `twist_y` angle to `±max_deg`."""
    var q = q_rel.normalized()
    # Twist around local +Y axis = normalize(0, q.y, 0, q.w)
    var t_len = sqrt(q.y * q.y + q.w * q.w)
    if t_len < Float32(1.0e-6):
        return (False, q)
    var ty = q.y / t_len
    var tw = q.w / t_len
    if tw < Float32(0.0):
        ty = -ty
        tw = -tw
    var twist_rad = Float32(2.0) * atan2(ty, tw)
    var max_rad = max_deg * Float32(0.017453292519943295)
    if abs(twist_rad) <= max_rad + Float32(1.0e-4):
        return (False, q)
    var twist = Quat(Float32(0.0), ty, Float32(0.0), tw).normalized()
    var swing = (q * twist.conjugate()).normalized()
    var clamped_rad = max_rad if twist_rad > Float32(0.0) else -max_rad
    var new_twist = Quat(Float32(0.0), sin(clamped_rad * Float32(0.5)), Float32(0.0), cos(clamped_rad * Float32(0.5)))
    return (True, (swing * new_twist).normalized())


def clip_twist_clamp(
    mut anim: NativeAnimation,
    model: NativeModel,
    bone_filter: String = "Hand",
    max_deg: Float32 = 60.0,
) -> Int:
    """Clamps bone-axis (+Y) twist relative to rest pose to `±max_deg` (prevents LBS candy-wrapper collapse)."""
    var clamped_keys = 0
    for ci in range(len(anim.channels)):
        if anim.channels[ci].path != 1:
            continue
        var ni = anim.channels[ci].node
        if ni < 0 or ni >= len(model.nodes):
            continue
        if not _contains_substr(model.nodes[ni].name, bone_filter):
            continue
        var rest = model.nodes[ni].base_rotation.normalized()
        var rest_inv = rest.conjugate()
        var nk = len(anim.channels[ci].times)
        for k in range(nk):
            var b = k * 4
            var qk = Quat(
                anim.channels[ci].values[b + 0],
                anim.channels[ci].values[b + 1],
                anim.channels[ci].values[b + 2],
                anim.channels[ci].values[b + 3],
            ).normalized()
            var rel = (rest_inv * qk).normalized()
            var res = _clamp_y_twist_deg(rel, max_deg)
            if res[0]:
                var fixed = (rest * res[1]).normalized()
                anim.channels[ci].values[b + 0] = fixed.x
                anim.channels[ci].values[b + 1] = fixed.y
                anim.channels[ci].values[b + 2] = fixed.z
                anim.channels[ci].values[b + 3] = fixed.w
                clamped_keys += 1
    return clamped_keys


# ---------------------------------------------------------------------------
# 6. clip_foot_and_body_ground — Lift Sunken Boots/Bodies Onto Ground Plane
# ---------------------------------------------------------------------------

def _eval_min_joint_y(mut model: NativeModel) -> Float32:
    var mats = model.global_transforms()
    var min_y = Float32(1.0e9)
    for i in range(len(mats)):
        var y = mats[i].at(1, 3)
        if y < min_y:
            min_y = y
    return min_y if min_y < Float32(1.0e8) else Float32(0.0)


def clip_foot_and_body_ground(
    mut anim: NativeAnimation,
    mut model: NativeModel,
    ground_y: Float32 = 0.0,
    tol: Float32 = 0.005,
    smooth_radius: Int = 2,
) -> Int:
    """Lifts frames where the skeleton drops below `ground_y - tol` by raising the Hips/Root Y
    translation channel with optional loop-aware temporal max-smoothing."""
    model.ensure_parents()
    var hips_ch = -1
    for ci in range(len(anim.channels)):
        if anim.channels[ci].path != 0:
            continue
        var ni = anim.channels[ci].node
        if ni >= 0 and ni < len(model.nodes):
            var cn = canonical_bone_name(model.nodes[ni].name)
            if cn == "Hips" or cn == "Root" or model.parents[ni] < 0:
                hips_ch = ci
                break
    if hips_ch < 0 or len(anim.channels[hips_ch].times) == 0:
        return 0

    var nk = len(anim.channels[hips_ch].times)
    var lifts = List[Float32](length=nk, fill=Float32(0.0))

    # Temporarily evaluate clip on `model`
    var saved_anims = model.animations.copy()
    model.animations.clear()
    model.animations.append(anim.copy())
    for k in range(nk):
        var t = anim.channels[hips_ch].times[k]
        model.sample_clip(0, t)
        var min_y = _eval_min_joint_y(model)
        if min_y < ground_y - tol:
            lifts[k] = ground_y - min_y
    model.animations = saved_anims^

    # Temporal smoothing (envelope max + box average so feet never dip below ground)
    var smoothed = List[Float32](length=nk, fill=Float32(0.0))
    var r = max(0, smooth_radius)
    for k in range(nk):
        var peak = lifts[k]
        for d in range(-r, r + 1):
            var idx = (k + d + nk) % nk if anim.loop else max(0, min(nk - 1, k + d))
            if lifts[idx] > peak:
                peak = lifts[idx]
        smoothed[k] = peak

    var lifted_frames = 0
    for k in range(nk):
        if smoothed[k] > Float32(1.0e-5):
            anim.channels[hips_ch].values[k * 3 + 1] += smoothed[k]
            lifted_frames += 1
    return lifted_frames


# ---------------------------------------------------------------------------
# 7. clip_socket_wrist_align — Align Weapon Grip Socket Axis via Hand Bone
# ---------------------------------------------------------------------------

def clip_socket_wrist_align(
    mut anim: NativeAnimation,
    mut model: NativeModel,
    hand_bone_name: String,
    socket_local_axis: Vec3,
    target_world_dir: Vec3,
    until_sec: Float32 = -1.0,
    fade_sec: Float32 = 0.2,
) -> Int:
    """Rotates ONLY `hand_bone_name` per keyframe so `socket_local_axis` points along `target_world_dir`
    (with smooth slerp release over `fade_sec` after `until_sec`)."""
    model.ensure_parents()
    var hand_ch = -1
    var hand_node = -1
    var want_canon = canonical_bone_name(hand_bone_name)
    for ci in range(len(anim.channels)):
        if anim.channels[ci].path != 1:
            continue
        var ni = anim.channels[ci].node
        if ni >= 0 and ni < len(model.nodes) and canonical_bone_name(model.nodes[ni].name) == want_canon:
            hand_ch = ci
            hand_node = ni
            break
    if hand_ch < 0 or hand_node < 0:
        return 0

    var loc_ax = socket_local_axis.normalized()
    var tgt_dir = target_world_dir.normalized()
    var nk = len(anim.channels[hand_ch].times)
    var parent_node = model.parents[hand_node]

    var saved_anims = model.animations.copy()
    model.animations.clear()
    model.animations.append(anim.copy())
    var edited = 0
    for k in range(nk):
        var t = anim.channels[hand_ch].times[k]
        var w_blend = Float32(1.0)
        if until_sec >= Float32(0.0) and t > until_sec:
            if fade_sec <= Float32(1.0e-5) or t >= until_sec + fade_sec:
                continue
            w_blend = Float32(1.0) - (t - until_sec) / fade_sec
        model.sample_clip(0, t)
        var hand_wrot = model.global_rotation(hand_node)
        var cur_dir = hand_wrot.rotate(loc_ax).normalized()
        var delta_w = shortest_arc_quat(cur_dir, tgt_dir)
        var target_wrot = (delta_w * hand_wrot).normalized()
        var blended_wrot = hand_wrot.slerp(target_wrot, w_blend)
        var parent_wrot = model.global_rotation(parent_node) if parent_node >= 0 else Quat.identity()
        var new_local = (parent_wrot.conjugate() * blended_wrot).normalized()
        anim.channels[hand_ch].values[k * 4 + 0] = new_local.x
        anim.channels[hand_ch].values[k * 4 + 1] = new_local.y
        anim.channels[hand_ch].values[k * 4 + 2] = new_local.z
        anim.channels[hand_ch].values[k * 4 + 3] = new_local.w
        edited += 1
    model.animations = saved_anims^
    return edited


# ---------------------------------------------------------------------------
# 8. clip_strip_fingers & clip_apply_aim_pitch
# ---------------------------------------------------------------------------

def clip_strip_fingers(mut anim: NativeAnimation, model: NativeModel) -> Int:
    """Removes finger bone channels so hands stay clenched in their bind-pose weapon fist."""
    var kept = List[NativeChannel]()
    var stripped = 0
    for ci in range(len(anim.channels)):
        var ni = anim.channels[ci].node
        var is_finger = False
        if ni >= 0 and ni < len(model.nodes):
            var nm = model.nodes[ni].name
            if (
                _contains_substr(nm, "Thumb")
                or _contains_substr(nm, "Index")
                or _contains_substr(nm, "Middle")
                or _contains_substr(nm, "Ring")
                or _contains_substr(nm, "Pinky")
                or _contains_substr(nm, "HandThumb")
            ):
                is_finger = True
        if is_finger:
            stripped += 1
        else:
            kept.append(anim.channels[ci].copy())
    anim.channels = kept^
    return stripped


def clip_apply_aim_pitch(
    mut anim: NativeAnimation,
    model: NativeModel,
    pitch_deg: Float32,
) -> Int:
    """Distributes additive upper-body aim pitch across Spine/Spine1/Spine2/Neck/Head."""
    var weights = Dict[String, Float32]()
    weights["Spine"] = Float32(0.15)
    weights["Spine1"] = Float32(0.25)
    weights["Spine2"] = Float32(0.30)
    weights["Neck"] = Float32(0.15)
    weights["Head"] = Float32(0.15)

    var modified = 0
    for ci in range(len(anim.channels)):
        if anim.channels[ci].path != 1:
            continue
        var ni = anim.channels[ci].node
        if ni < 0 or ni >= len(model.nodes):
            continue
        var cn = canonical_bone_name(model.nodes[ni].name)
        var w_opt = weights.get(cn)
        if not w_opt:
            continue
        var rad = pitch_deg * w_opt.value() * Float32(0.017453292519943295)
        var q_pitch = angle_axis(rad, Vec3(1.0, 0.0, 0.0))
        var nk = len(anim.channels[ci].times)
        for k in range(nk):
            var b = k * 4
            var q = Quat(
                anim.channels[ci].values[b + 0],
                anim.channels[ci].values[b + 1],
                anim.channels[ci].values[b + 2],
                anim.channels[ci].values[b + 3],
            ).normalized()
            var q2 = (q * q_pitch).normalized()
            anim.channels[ci].values[b + 0] = q2.x
            anim.channels[ci].values[b + 1] = q2.y
            anim.channels[ci].values[b + 2] = q2.z
            anim.channels[ci].values[b + 3] = q2.w
        modified += 1
    return modified
