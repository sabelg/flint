"""Make-It-Animatable v1 (`flint.ml.make_it_animatable`): fast humanoid auto-rigging onto a fixed
52-joint Mixamo skeleton, with skin weights and a pose-to-rest (T-pose) normalisation.

A port of the inference pipeline of Make-It-Animatable (Guo et al., CVPR 2025;
https://github.com/jasongzy/Make-It-Animatable, code MIT, weights Apache-2.0; see
licenses/make-it-animatable-LICENSE.txt). Only v1 is ported; v2 depends on the Hunyuan3D 2.1
ShapeVAE, whose licence is territory-restricted.

The five networks run on `flint.ml.onnx` (GPU when present) from graphs converted by
`tools/make_it_animatable/export.py` (kept outside the repo):
`mia_coarse.onnx`, `mia_joints.onnx`, `mia_pose.onnx`, `mia_bw_trunk.onnx`, `mia_bw_head.onnx`.
Everything around them is here, following upstream `app.py`:

  1. 32768 surface samples, bounding-box normalised; coarse joints from them;
  2. the "Hips frame": the pelvis plane (Hips, RightUpLeg, LeftUpLeg) turned to face +Z with
     the right-to-left axis on +X (Y up, glTF / Mixamo facing); 16384 uniform samples plus 8192
     in a box around each hand, normalised by the largest |coordinate|;
  3. skin weights for every vertex, joints (head + tail per bone, kinematic-causal decoder) and
     per-joint global rotations that take the input pose to the rest pose (ortho6d);
  4. upstream's skin-weight clean-up (`bw_post_process`: head above the head joint, mutually
     exclusive limbs / fingers, 4 influences), the rest transforms (`pose_rot_to_global`) and
     linear blend skinning into the rest pose.

Farthest point sampling starts at the first point (upstream's torch_cluster call starts at a
random one); `tools/make_it_animatable/shims/torch_cluster` does the same, so the latent points
match the PyTorch reference exactly.

`rig_native_model` takes a loaded glTF scene, rigs all its meshes together and returns a skinned
copy whose 52 joints are named `mixamorig:<Joint>`. With `rest=True` (the default) the mesh is
baked into the predicted T-pose and the skeleton is bound there, upright, facing +Z, feet on
y = 0, in the input's units: the layout Mixamo clips and `retarget_clip` expect. With
`rest=False` the mesh keeps its input pose and placement.

`retarget_clip` maps a MotionBricks / GEM-X SOMA clip (`flint.ml.motionbricks.MbClip`, e.g. from
`load_bvh` or `gemx_clip`) or a Mixamo-named BVH onto such a rig as a `NativeAnimation`
(`mia_soma_name` is the joint correspondence).
"""

from std.math import sqrt, atan2, sin, cos
from std.time import perf_counter_ns
from flint.core.math import Vec3, Quat
from flint.core.transform import Mat4
from flint.anim.skinning import compute_cor
from flint.anim.skin_cleanup import SkinCleanupConfig, SkinCleanupReport, cleanup_skin_weights
from flint.anim.prop_socket import (
    attach_prop, append_textures, baked_meshes, bind_global, choose_prop_bone, mesh_center,
)
from flint.assets.manifest import ManifestSocket
from flint.assets.model import NativeModel, NativeMesh, NativeNode, NativeSkin, NativeAnimation, NativeChannel, bake_mesh_instance
from flint.ml.tensor import Tensor
from flint.ml.onnx import OnnxModel
from flint.ml.unirig import UrRng
from flint.anim.retarget import (
    RetargetSkeleton, RetargetClip, RetargetResult, HumanoidMap, skeleton_from_model, detect_humanoid_roles, role_map_json,
    table_name, ROLE_COUNT, R_HIPS, MAP_TABLE, STYLE_MIXAMORIG,
)
from flint.anim.retarget_ik import RetargetIkConfig, RetargetBody, RetargetReport, retarget_ik, retarget_report, retarget_body_from_model
from flint.ml.motionbricks import MbClip, MbXform, MbQuat, world_pose
from flint.ml.gemx import soma78_joint_names, soma78_t_pose_orient

comptime MIA_JOINTS: Int = 52
comptime MIA_POINTS: Int = 32768
comptime MIA_LATENTS: Int = 512
comptime MIA_HANDS_RATIO: Float64 = 0.5
comptime MIA_HAND_BOX: Float64 = 0.15     # upstream attn_rel_radius
comptime MIA_INFLUENCES: Int = 4
comptime MIA_BW_CHUNK: Int = 32768
comptime MIA_PREFIX = "mixamorig:"
comptime MIA_SKIN_T_POSE = "mixamorig:t-pose"
"""Skin name of a rig bound in the predicted T-pose (`rig_native_model(rest=True)`)."""
comptime MIA_SKIN_INPUT_POSE = "mixamorig:input-pose"
"""Skin name of a rig bound in the mesh's input pose (`rest=False`); `retarget_clip` refuses it."""


# ------------------------------------------------------------------------------- skeleton

def mia_joint_names() -> List[String]:
    """The 52 joints in network order (upstream MIXAMO_JOINTS without the "mixamorig:" prefix)."""
    return [
        "Hips", "Spine", "Spine1", "Spine2", "Neck", "Head",
        "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
        "LeftHandThumb1", "LeftHandThumb2", "LeftHandThumb3",
        "LeftHandIndex1", "LeftHandIndex2", "LeftHandIndex3",
        "LeftHandMiddle1", "LeftHandMiddle2", "LeftHandMiddle3",
        "LeftHandRing1", "LeftHandRing2", "LeftHandRing3",
        "LeftHandPinky1", "LeftHandPinky2", "LeftHandPinky3",
        "RightShoulder", "RightArm", "RightForeArm", "RightHand",
        "RightHandThumb1", "RightHandThumb2", "RightHandThumb3",
        "RightHandIndex1", "RightHandIndex2", "RightHandIndex3",
        "RightHandMiddle1", "RightHandMiddle2", "RightHandMiddle3",
        "RightHandRing1", "RightHandRing2", "RightHandRing3",
        "RightHandPinky1", "RightHandPinky2", "RightHandPinky3",
        "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
        "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase",
    ]


def _strip_prefix(name: String) -> String:
    if name.startswith(MIA_PREFIX):
        return String(name[byte=MIA_PREFIX.byte_length():])
    return name


def mia_joint_index(name: String) -> Int:
    """Index of a joint by name, with or without the "mixamorig:" prefix; -1 if unknown."""
    var n = _strip_prefix(name)
    var names = mia_joint_names()
    for j in range(len(names)):
        if names[j] == n:
            return j
    return -1


def mia_parents() -> List[Int]:
    """Parent of each joint (-1 for Hips): the Mixamo hierarchy."""
    var names = mia_joint_names()
    var out = List[Int](length=MIA_JOINTS, fill=-1)
    for j in range(MIA_JOINTS):
        ref n = names[j]
        var p = String()
        if n == "Hips":
            continue
        if n == "Spine":
            p = "Hips"
        elif n == "Spine1":
            p = "Spine"
        elif n == "Spine2":
            p = "Spine1"
        elif n == "Neck" or n.endswith("Shoulder"):
            p = "Spine2"
        elif n == "Head":
            p = "Neck"
        elif n.endswith("UpLeg"):
            p = "Hips"
        else:
            var side = "Left" if n.startswith("Left") else "Right"
            var rest = String(n[byte=side.byte_length():])
            if rest == "Arm":
                p = side + "Shoulder"
            elif rest == "ForeArm":
                p = side + "Arm"
            elif rest == "Hand":
                p = side + "ForeArm"
            elif rest == "Leg":
                p = side + "UpLeg"
            elif rest == "Foot":
                p = side + "Leg"
            elif rest == "ToeBase":
                p = side + "Foot"
            elif rest.startswith("Hand"):
                var digit = Int(rest.as_bytes()[rest.byte_length() - 1]) - 48
                if digit == 1:
                    p = side + "Hand"
                else:
                    p = String(n[byte=0:n.byte_length() - 1]) + String(digit - 1)
        if p.byte_length() > 0:
            out[j] = mia_joint_index(p)
    return out^


def mia_soma_name(name: String) -> String:
    """The SOMA joint (MotionBricks / GEM-X skeletons, `soma_joint_names`, `soma78_joint_names`)
    playing the same role as a Mixamo joint. SOMA has three spine joints and two neck joints
    where Mixamo has Spine/Spine1/Spine2 and Neck, and calls the thigh "Leg" and the shin "Shin"."""
    var n = _strip_prefix(name)
    if n == "Spine":
        return "Spine1"
    if n == "Spine1":
        return "Spine2"
    if n == "Spine2":
        return "Chest"
    if n == "Neck":
        return "Neck1"
    for side in ["Left", "Right"]:
        if n == side + "UpLeg":
            return side + "Leg"
        if n == side + "Leg":
            return side + "Shin"
    return n


def mia_depths() -> List[Int]:
    var par = mia_parents()
    var d = List[Int](length=MIA_JOINTS, fill=0)
    for j in range(MIA_JOINTS):
        var p = par[j]
        while p >= 0:
            d[j] += 1
            p = par[p]
    return d^


# ------------------------------------------------------------------------------- sampling

def _tri_area(v: List[Float32], a: Int, b: Int, c: Int) -> Float64:
    var e1x = Float64(v[b * 3]) - Float64(v[a * 3])
    var e1y = Float64(v[b * 3 + 1]) - Float64(v[a * 3 + 1])
    var e1z = Float64(v[b * 3 + 2]) - Float64(v[a * 3 + 2])
    var e2x = Float64(v[c * 3]) - Float64(v[a * 3])
    var e2y = Float64(v[c * 3 + 1]) - Float64(v[a * 3 + 1])
    var e2z = Float64(v[c * 3 + 2]) - Float64(v[a * 3 + 2])
    var nx = e1y * e2z - e1z * e2y
    var ny = e1z * e2x - e1x * e2z
    var nz = e1x * e2y - e1y * e2x
    return 0.5 * sqrt(nx * nx + ny * ny + nz * nz)


def _sample_triangles(tv: List[Float32], tf: List[Int], n: Int, mut rng: UrRng, mut out: List[Float32]):
    """`n` area-uniform points on a triangle soup (trimesh.sample.sample_surface's scheme)."""
    var nf = len(tf) // 3
    if nf == 0 or n <= 0:
        return
    var cum = List[Float64](length=nf, fill=0.0)
    var acc: Float64 = 0
    for t in range(nf):
        acc += _tri_area(tv, tf[t * 3], tf[t * 3 + 1], tf[t * 3 + 2])
        cum[t] = acc
    if acc <= 0:
        return
    for _ in range(n):
        var pick = rng.uniform() * acc
        var lo = 0
        var hi = nf - 1
        while lo < hi:
            var mid = (lo + hi) // 2
            if cum[mid] < pick:
                lo = mid + 1
            else:
                hi = mid
        var r0 = rng.uniform()
        var r1 = rng.uniform()
        if r0 + r1 > 1.0:
            r0 = 1.0 - r0
            r1 = 1.0 - r1
        var a = tf[lo * 3]
        var b = tf[lo * 3 + 1]
        var c = tf[lo * 3 + 2]
        for k in range(3):
            var pa = Float64(tv[a * 3 + k])
            out.append(Float32(pa + r0 * (Float64(tv[b * 3 + k]) - pa) + r1 * (Float64(tv[c * 3 + k]) - pa)))


def clip_to_box(v: List[Float32], f: List[Int], center: List[Float64], half: Float64,
                mut cv: List[Float32], mut cf: List[Int]):
    """The part of a triangle mesh inside an axis-aligned cube (upstream: trimesh slice_plane by
    the six faces of a box of side 2 * half), as a triangle soup."""
    cv = List[Float32]()
    cf = List[Int]()
    var nf = len(f) // 3
    for t in range(nf):
        var poly = List[Float64]()
        var inside = True
        var outside = False
        for k in range(3):
            var vi = f[t * 3 + k]
            for c in range(3):
                var x = Float64(v[vi * 3 + c])
                poly.append(x)
                if abs(x - center[c]) > half:
                    inside = False
        # quick reject: all three on the far side of one plane
        for c in range(3):
            var lo_all = True
            var hi_all = True
            for k in range(3):
                var x = poly[k * 3 + c] - center[c]
                if x >= -half:
                    lo_all = False
                if x <= half:
                    hi_all = False
            if lo_all or hi_all:
                outside = True
        if outside:
            continue
        if not inside:
            # Sutherland-Hodgman against the six planes
            for c in range(3):
                for s in range(2):
                    var sign: Float64 = 1.0 if s == 0 else -1.0
                    var lim = center[c] + sign * half
                    var np = len(poly) // 3
                    if np == 0:
                        break
                    var res = List[Float64]()
                    for i in range(np):
                        var j = (i + 1) % np
                        var di = sign * (lim - poly[i * 3 + c])
                        var dj = sign * (lim - poly[j * 3 + c])
                        if di >= 0:
                            for e in range(3):
                                res.append(poly[i * 3 + e])
                        if (di >= 0) != (dj >= 0):
                            var u = di / (di - dj)
                            for e in range(3):
                                res.append(poly[i * 3 + e] + u * (poly[j * 3 + e] - poly[i * 3 + e]))
                    poly = res^
        var np = len(poly) // 3
        if np < 3:
            continue
        var base = len(cv) // 3
        for e in range(np * 3):
            cv.append(Float32(poly[e]))
        for i in range(1, np - 1):
            cf.append(base)
            cf.append(base + i)
            cf.append(base + i + 1)


def sample_points(v: List[Float32], f: List[Int], n: Int, mut rng: UrRng) -> List[Float32]:
    var out = List[Float32](capacity=n * 3)
    _sample_triangles(v, f, n, rng, out)
    return out^


def sample_points_hands(v: List[Float32], f: List[Int], n: Int, hands: List[Float64], mut rng: UrRng) -> List[Float32]:
    """Upstream sample_mesh(attn_ratio=0.5, attn_centers=hands): n/2 uniform points, then n/4 in
    a box of side 0.15 * (max - min of all vertex coordinates) around each hand centre (flat
    xyz, LeftHand first), topped up with uniform points when a box holds no surface."""
    var n_attn = Int(Float64(n) * MIA_HANDS_RATIO)
    var out = sample_points(v, f, n - n_attn, rng)
    var nc = len(hands) // 3
    var lo: Float64 = 1e300
    var hi: Float64 = -1e300
    for x in v:
        lo = min(lo, Float64(x))
        hi = max(hi, Float64(x))
    var side = MIA_HAND_BOX * (hi - lo)
    for c in range(nc):
        var k = n_attn // nc if c < nc - 1 else n_attn - (n_attn // nc) * (nc - 1)
        var cv = List[Float32]()
        var cf = List[Int]()
        clip_to_box(v, f, [hands[c * 3], hands[c * 3 + 1], hands[c * 3 + 2]], side / 2, cv, cf)
        _sample_triangles(cv, cf, k, rng, out)
    if len(out) // 3 < n:
        _sample_triangles(v, f, n - len(out) // 3, rng, out)
    return out^


def normalize_points(pts: List[Float32], recenter: Bool) -> Tuple[Float32, List[Float32]]:
    """Upstream get_normalize_transform(keep_ratio=True) as (scale s, translation t): p -> p s + t.
    recenter: the bounding box centre goes to the origin, its longest side to 2; otherwise only
    scaled so the largest |coordinate| along the widest axis is 1."""
    var mn = List[Float32](length=3, fill=Float32(1e30))
    var mx = List[Float32](length=3, fill=Float32(-1e30))
    for i in range(len(pts) // 3):
        for c in range(3):
            mn[c] = min(mn[c], pts[i * 3 + c])
            mx[c] = max(mx[c], pts[i * 3 + c])
    if not recenter:
        for c in range(3):
            mx[c] = max(abs(mx[c]), abs(mn[c]))
            mn[c] = -mx[c]
    var ext = max(max(mx[0] - mn[0], mx[1] - mn[1]), mx[2] - mn[2])
    var s = Float32(2.0) / ext
    var t = List[Float32](length=3, fill=0.0)
    if recenter:
        for c in range(3):
            t[c] = -(mx[c] + mn[c]) / Float32(2.0) * s
    return (s, t^)


def apply_scale_shift(pts: List[Float32], s: Float32, t: List[Float32]) -> List[Float32]:
    var out = List[Float32](length=len(pts), fill=0.0)
    for i in range(len(pts) // 3):
        for c in range(3):
            out[i * 3 + c] = pts[i * 3 + c] * s + t[c]
    return out^


def farthest_points(pts: List[Float32], start: Int, n: Int, m: Int) -> List[Int]:
    """Farthest point sampling of `m` of the points start..start+n-1 (flat xyz), beginning with
    the first: float32 squared distances summed x + y + z, ties to the lowest index (exactly the
    shim's torch_cluster.fps)."""
    var sel = List[Int](capacity=m)
    var dist = List[Float32](length=n, fill=Float32(3.0e38))
    var cur = 0
    for _ in range(m):
        sel.append(start + cur)
        var cx = pts[(start + cur) * 3]
        var cy = pts[(start + cur) * 3 + 1]
        var cz = pts[(start + cur) * 3 + 2]
        var best: Float32 = -1
        var arg = 0
        for i in range(n):
            var b = (start + i) * 3
            var dx = pts[b] - cx
            var dy = pts[b + 1] - cy
            var dz = pts[b + 2] - cz
            var d = dx * dx + dy * dy + dz * dz
            if d < dist[i]:
                dist[i] = d
            if dist[i] > best:
                best = dist[i]
                arg = i
        cur = arg
    return sel^


def latent_indices(pts: List[Float32], hands_ratio: Float64) -> List[Int]:
    """PCAE.fps: the 512 latent points, split between the uniform and the hand samples."""
    var n = len(pts) // 3
    var n_h = Int(Float64(n) * hands_ratio)
    var l_h = Int(Float64(MIA_LATENTS) * hands_ratio)
    var out = farthest_points(pts, 0, n - n_h, MIA_LATENTS - l_h)
    if n_h > 0:
        for i in farthest_points(pts, n - n_h, n_h, l_h):
            out.append(i)
    return out^


def gather_points(pts: List[Float32], idx: List[Int]) -> List[Float32]:
    var out = List[Float32](capacity=len(idx) * 3)
    for i in idx:
        for c in range(3):
            out.append(pts[i * 3 + c])
    return out^


# ------------------------------------------------------------------------------- 3D math (row-major 4x4, Float64)

def _ident() -> List[Float64]:
    var m = List[Float64](length=16, fill=0.0)
    m[0] = 1
    m[5] = 1
    m[10] = 1
    m[15] = 1
    return m^


def mat_mul(a: List[Float64], b: List[Float64]) -> List[Float64]:
    var o = List[Float64](length=16, fill=0.0)
    for i in range(4):
        for j in range(4):
            var s: Float64 = 0
            for k in range(4):
                s += a[i * 4 + k] * b[k * 4 + j]
            o[i * 4 + j] = s
    return o^


def mat_point(m: List[Float64], x: Float64, y: Float64, z: Float64) -> Tuple[Float64, Float64, Float64]:
    return (m[0] * x + m[1] * y + m[2] * z + m[3],
            m[4] * x + m[5] * y + m[6] * z + m[7],
            m[8] * x + m[9] * y + m[10] * z + m[11])


def hips_transform(hips: List[Float64], rup: List[Float64], lup: List[Float64]) -> List[Float64]:
    """Upstream get_hips_transform: moves Hips to the origin and turns the pelvis plane normal
    cross(RightUpLeg - Hips, LeftUpLeg - Hips) to +Z, then spins about Z so RightUpLeg -> LeftUpLeg
    points along +X."""
    var a = [rup[0] - hips[0], rup[1] - hips[1], rup[2] - hips[2]]
    var b = [lup[0] - hips[0], lup[1] - hips[1], lup[2] - hips[2]]
    var nx = a[1] * b[2] - a[2] * b[1]
    var ny = a[2] * b[0] - a[0] * b[2]
    var nz = a[0] * b[1] - a[1] * b[0]
    var nl = max(sqrt(nx * nx + ny * ny + nz * nz), 1e-12)
    nx /= nl
    ny /= nl
    nz /= nl
    # Rodrigues: rotate n onto (0, 0, 1)
    var cx = ny       # n x z = (ny, -nx, 0)
    var cy = -nx
    var dot = nz
    var cn2 = cx * cx + cy * cy
    var r = List[Float64](length=9, fill=0.0)
    if cn2 < 1e-24:
        r[0] = 1
        r[4] = 1 if dot > 0 else -1
        r[8] = 1 if dot > 0 else -1
    else:
        var sk = [0.0, 0.0, cy, 0.0, 0.0, -cx, -cy, cx, 0.0]
        var k = (1 - dot) / cn2
        for i in range(3):
            for j in range(3):
                var s2: Float64 = 0
                for e in range(3):
                    s2 += sk[i * 3 + e] * sk[e * 3 + j]
                r[i * 3 + j] = (1.0 if i == j else 0.0) + sk[i * 3 + j] + s2 * k
    var m = _ident()
    for i in range(3):
        for j in range(3):
            m[i * 4 + j] = r[i * 3 + j]
        m[i * 4 + 3] = -(r[i * 3] * hips[0] + r[i * 3 + 1] * hips[1] + r[i * 3 + 2] * hips[2])
    var tx = lup[0] - rup[0]
    var ty = lup[1] - rup[1]
    var tz = lup[2] - rup[2]
    var ang = atan2(r[3] * tx + r[4] * ty + r[5] * tz, r[0] * tx + r[1] * ty + r[2] * tz)
    var r2 = _ident()
    r2[0] = cos(-ang)
    r2[1] = -sin(-ang)
    r2[4] = sin(-ang)
    r2[5] = cos(-ang)
    return mat_mul(r2, m)


def ortho6d_matrix(o: List[Float32], j: Int) -> List[Float64]:
    """Upstream ortho6d_to_matrix of row j of a [*, 6] array: 3x3 row-major, columns x, y, z."""
    var xr = [Float64(o[j * 6]), Float64(o[j * 6 + 1]), Float64(o[j * 6 + 2])]
    var yr = [Float64(o[j * 6 + 3]), Float64(o[j * 6 + 4]), Float64(o[j * 6 + 5])]
    var xl = max(sqrt(xr[0] * xr[0] + xr[1] * xr[1] + xr[2] * xr[2]), 1e-12)
    var x = [xr[0] / xl, xr[1] / xl, xr[2] / xl]
    var z = [x[1] * yr[2] - x[2] * yr[1], x[2] * yr[0] - x[0] * yr[2], x[0] * yr[1] - x[1] * yr[0]]
    var zl = max(sqrt(z[0] * z[0] + z[1] * z[1] + z[2] * z[2]), 1e-12)
    for c in range(3):
        z[c] /= zl
    var y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]]
    var m = List[Float64](length=9, fill=0.0)
    for r in range(3):
        m[r * 3] = x[r]
        m[r * 3 + 1] = y[r]
        m[r * 3 + 2] = z[r]
    return m^


def rest_transforms(pose6: List[Float32], joints: List[Float32]) -> List[Float64]:
    """Upstream pose_rot_to_global (then pose[0] = I): per joint a row-major 4x4 taking the input
    pose to the rest pose; `joints` is [52, 6] (heads used)."""
    var par = mia_parents()
    var g = List[Float64](length=MIA_JOINTS * 16, fill=0.0)
    for j in range(MIA_JOINTS):
        var r = ortho6d_matrix(pose6, j)
        var jx = Float64(joints[j * 6])
        var jy = Float64(joints[j * 6 + 1])
        var jz = Float64(joints[j * 6 + 2])
        var m = _ident()
        for a in range(3):
            for b in range(3):
                m[a * 4 + b] = r[a * 3 + b]
            m[a * 4 + 3] = [jx, jy, jz][a] - (r[a * 3] * jx + r[a * 3 + 1] * jy + r[a * 3 + 2] * jz)
        var p = par[j]
        if p >= 0:
            var pm = List[Float64](g[p * 16:(p + 1) * 16])
            var posed = mat_point(pm, jx, jy, jz)
            m[3] += posed[0] - jx
            m[7] += posed[1] - jy
            m[11] += posed[2] - jz
        for e in range(16):
            g[j * 16 + e] = m[e]
    var id = _ident()
    for e in range(16):
        g[e] = id[e]
    return g^


# ------------------------------------------------------------------------------- skin-weight clean-up

def _has_any(name: String, parts: List[String]) -> Bool:
    for p in parts:
        if p in name:
            return True
    return False


def _conflict(mut bw: List[Float32], dominant: List[Int], names: List[String], a: List[String], b: List[String]):
    """Rows whose dominant joint's name contains any of `a`: zero the columns containing any of `b`."""
    var in_a = List[Bool](length=MIA_JOINTS, fill=False)
    var cols = List[Int]()
    for j in range(MIA_JOINTS):
        in_a[j] = _has_any(names[j], a)
        if _has_any(names[j], b):
            cols.append(j)
    if len(cols) == 0:
        return
    for i in range(len(dominant)):
        if in_a[dominant[i]]:
            for c in cols:
                bw[i * MIA_JOINTS + c] = 0


def clean_weights(bw_in: List[Float32], verts_y: List[Float32], head_tail_y: Float32) -> List[Float32]:
    """Upstream bw_post_process (no extra bones, fingers kept): vertices above the head joint's
    tail go to Head, a vertex dominated by one limb / finger loses the weights of the mutually
    exclusive ones, rows renormalised, then only weights >= the 4th largest kept."""
    var J = MIA_JOINTS
    var nv = len(bw_in) // J
    var names = List[String]()
    for n in mia_joint_names():
        names.append(MIA_PREFIX + n)
    var bw = bw_in.copy()
    var head = mia_joint_index("Head")
    for i in range(nv):
        if verts_y[i] >= head_tail_y:
            bw[i * J + head] = 1e5
    var dominant = List[Int](length=nv, fill=0)
    for i in range(nv):
        var best = bw[i * J]
        for j in range(1, J):
            if bw[i * J + j] > best:
                best = bw[i * J + j]
                dominant[i] = j
    var fingers: List[String] = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
    for hs in range(2):
        var hand = String("Left") if hs == 0 else String("Right")
        var other = String("Right") if hs == 0 else String("Left")
        _conflict(bw, dominant, names, [hand], [other])
        for fi in range(5):
            var others = List[String]()
            for fo in range(5):
                if fo != fi:
                    others.append(hand + "Hand" + fingers[fo])
            # upstream: dominant contains hand and finger; columns contain hand and another finger
            var in_a = List[Bool](length=J, fill=False)
            var cols = List[Int]()
            for j in range(J):
                in_a[j] = hand in names[j] and fingers[fi] in names[j]
                var hit = False
                if hand in names[j]:
                    for fo in range(5):
                        if fo != fi and fingers[fo] in names[j]:
                            hit = True
                if hit:
                    cols.append(j)
            for i in range(nv):
                if in_a[dominant[i]]:
                    for c in cols:
                        bw[i * J + c] = 0
    var sets = List[List[List[String]]]()
    sets.append([["Neck", "Head", "RabbitEar"], ["LeftLeg", "LeftFoot", "LeftToeBase"],
                 ["RightLeg", "RightFoot", "RightToeBase"],
                 ["LeftArm", "LeftForeArm", "LeftHand"], ["RightArm", "RightForeArm", "RightHand"]])
    sets.append([["Hips", "Spine", "Neck", "Head", "LeftShoulder", "RightShoulder", "RightUpLeg", "RightLeg",
                  "RightFoot", "RightToeBase", "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase", "RabbitEar",
                  "FoxTail"],
                 ["RightForeArm", "RightHand", "LeftForeArm", "LeftHand"]])
    sets.append([["LRabbitEar"], ["RRabbitEar"]])
    sets.append([["FoxTail"], ["Neck", "Head", "RabbitEar"], ["RightFoot", "RightToeBase", "LeftFoot", "LeftToeBase"]])
    # (upstream lists every finger joint inside the arm parts; the "LeftHand" / "RightHand"
    # substrings above match exactly those names, and "Spine" matches Spine1 / Spine2)
    for s in range(len(sets)):
        for p in range(len(sets[s])):
            var others = List[String]()
            for q in range(len(sets[s])):
                if q != p:
                    for x in sets[s][q]:
                        others.append(x)
            _conflict(bw, dominant, names, sets[s][p], others)
    for i in range(nv):
        var tot: Float32 = 0
        for j in range(J):
            tot += bw[i * J + j]
        for j in range(J):
            bw[i * J + j] = bw[i * J + j] / (tot + Float32(1e-10))
        # 4th largest value
        var top = List[Float32](length=MIA_INFLUENCES, fill=Float32(-1))
        for j in range(J):
            var w = bw[i * J + j]
            var slot = MIA_INFLUENCES
            while slot > 0 and top[slot - 1] < w:
                slot -= 1
            if slot < MIA_INFLUENCES:
                var k = MIA_INFLUENCES - 1
                while k > slot:
                    top[k] = top[k - 1]
                    k -= 1
                top[slot] = w
        var thr = top[MIA_INFLUENCES - 1]
        for j in range(J):
            if bw[i * J + j] < thr:
                bw[i * J + j] = 0
    return bw^


def skin_to_rest(v: List[Float32], bw: List[Float32], pose: List[Float64]) -> List[Float32]:
    """Linear blend skinning of points (flat xyz) with [V, 52] weights and the rest transforms.
    Each row is divided by its sum, as Blender's armature deform does with upstream's (not
    renormalised) top-4 weights."""
    var nv = len(v) // 3
    var out = List[Float32](length=nv * 3, fill=0.0)
    for i in range(nv):
        var x = Float64(v[i * 3])
        var y = Float64(v[i * 3 + 1])
        var z = Float64(v[i * 3 + 2])
        var acc = List[Float64](length=3, fill=0.0)
        var tot: Float64 = 0
        for j in range(MIA_JOINTS):
            tot += Float64(bw[i * MIA_JOINTS + j])
        if tot <= 0:
            for r in range(3):
                out[i * 3 + r] = v[i * 3 + r]
            continue
        for j in range(MIA_JOINTS):
            var w = Float64(bw[i * MIA_JOINTS + j]) / tot
            if w == 0:
                continue
            var b = j * 16
            for r in range(3):
                acc[r] += w * (pose[b + r * 4] * x + pose[b + r * 4 + 1] * y + pose[b + r * 4 + 2] * z + pose[b + r * 4 + 3])
        for r in range(3):
            out[i * 3 + r] = Float32(acc[r])
    return out^


# ------------------------------------------------------------------------------- the networks

struct MiaRig(Movable):
    """Everything one run predicts, in the network frame (`to_net` maps the input frame there:
    uniform scale `scale`, a rotation and a shift) unless noted.
    joints [52, 6] (head xyz, tail xyz), weights [V, 52] (cleaned, <= 4 per row), weights_raw
    [V, 52], pose6 [52, 6], rest [52 x 16] row-major input-pose -> rest-pose transforms,
    rest_joints [52, 3], rest_verts [V, 3]."""
    var joints: List[Float32]
    var coarse: List[Float32]
    var weights: List[Float32]
    var weights_raw: List[Float32]
    var pose6: List[Float32]
    var rest: List[Float64]
    var rest_joints: List[Float32]
    var rest_verts: List[Float32]
    var to_net: List[Float64]
    var scale: Float64
    var seconds_networks: Float64

    def __init__(out self):
        self.joints = List[Float32]()
        self.coarse = List[Float32]()
        self.weights = List[Float32]()
        self.weights_raw = List[Float32]()
        self.pose6 = List[Float32]()
        self.rest = List[Float64]()
        self.rest_joints = List[Float32]()
        self.rest_verts = List[Float32]()
        self.to_net = _ident()
        self.scale = 1
        self.seconds_networks = 0


struct MakeItAnimatable(Movable):
    var coarse_net: OnnxModel
    var joints_net: OnnxModel
    var pose_net: OnnxModel
    var bw_trunk: OnnxModel
    var bw_head: OnnxModel
    var gpu: Bool
    var verbose: Bool

    def __init__(out self, var c: OnnxModel, var j: OnnxModel, var p: OnnxModel, var t: OnnxModel, var h: OnnxModel,
                 gpu: Bool):
        self.coarse_net = c^
        self.joints_net = j^
        self.pose_net = p^
        self.bw_trunk = t^
        self.bw_head = h^
        self.gpu = gpu
        self.verbose = False

    @staticmethod
    def load(dir: String, gpu: Bool = True) raises -> MakeItAnimatable:
        var c = OnnxModel.load(dir + "/mia_coarse.onnx")
        var j = OnnxModel.load(dir + "/mia_joints.onnx")
        var p = OnnxModel.load(dir + "/mia_pose.onnx")
        var t = OnnxModel.load(dir + "/mia_bw_trunk.onnx")
        var h = OnnxModel.load(dir + "/mia_bw_head.onnx")
        var on = False
        if gpu:
            on = c.use_gpu()
            if on:
                _ = j.use_gpu()
                _ = p.use_gpu()
                _ = t.use_gpu()
                _ = h.use_gpu()
        return MakeItAnimatable(c^, j^, p^, t^, h^, on)

    def device(self) raises -> String:
        return self.coarse_net.gpu_name() if self.gpu else String("CPU")

    def _log(self, what: String, t0: Int):
        if self.verbose:
            print("[make-it-animatable]", what, Float64(perf_counter_ns() - t0) / 1e9, "s")

    @staticmethod
    def _inputs(mut m: OnnxModel, pts: List[Float32], idx: List[Int]) raises:
        var n = len(pts) // 3
        m.set_input("pc", Tensor.floats([1, n, 3], pts.copy()))
        m.set_input("latent_pc", Tensor.floats([1, len(idx), 3], gather_points(pts, idx)))

    def coarse_joints(mut self, pts1: List[Float32], idx: List[Int]) raises -> List[Float32]:
        """[52, 6] joints from stage-1 points (bounding-box normalised) and their 512 FPS picks."""
        Self._inputs(self.coarse_net, pts1, idx)
        self.coarse_net.run()
        return self.coarse_net.output("joints").owned_floats()

    def fine_joints(mut self, pts2: List[Float32], idx: List[Int]) raises -> List[Float32]:
        Self._inputs(self.joints_net, pts2, idx)
        self.joints_net.run()
        return self.joints_net.output("joints").owned_floats()

    def rest_pose(mut self, pts2: List[Float32], idx: List[Int], joints: List[Float32]) raises -> List[Float32]:
        Self._inputs(self.pose_net, pts2, idx)
        self.pose_net.set_input("joints", Tensor.floats([1, MIA_JOINTS, 6], joints.copy()))
        self.pose_net.run()
        return self.pose_net.output("pose").owned_floats()

    def skin_weights(mut self, pts2: List[Float32], idx: List[Int], queries: List[Float32]) raises -> List[Float32]:
        """Softmax skin weights [V, 52] for query points (flat xyz, network frame)."""
        Self._inputs(self.bw_trunk, pts2, idx)
        self.bw_trunk.run()
        var lat = self.bw_trunk.output("latents")
        var nq = len(queries) // 3
        var out = List[Float32](capacity=nq * MIA_JOINTS)
        var s = 0
        while s < nq:
            var e = min(nq, s + MIA_BW_CHUNK)
            self.bw_head.set_input("latents", lat.copy())
            self.bw_head.set_input("queries", Tensor.floats([1, e - s, 3], List[Float32](queries[s * 3:e * 3])))
            self.bw_head.run()
            for x in self.bw_head.output("bw").owned_floats():
                out.append(x)
            s = e
        return out^

    def rig(mut self, v: List[Float32], f: List[Int], seed: UInt64 = 0) raises -> MiaRig:
        """The whole upstream pipeline on one Y-up triangle mesh (flat xyz, flat indices)."""
        var nv = len(v) // 3
        if nv == 0 or len(f) < 3:
            raise Error("Make-It-Animatable: empty mesh")
        var r = MiaRig()
        var rng = UrRng(seed * 0x9E3779B97F4A7C15 + 7)
        var t0 = perf_counter_ns()
        var t_net = 0
        var pts = sample_points(v, f, MIA_POINTS, rng)
        var n1 = normalize_points(pts, True)
        var pts1 = apply_scale_shift(pts, n1[0], n1[1])
        var tn = perf_counter_ns()
        r.coarse = self.coarse_joints(pts1, latent_indices(pts1, 0.0))
        t_net += perf_counter_ns() - tn
        self._log("coarse joints", t0)
        var hi = mia_joint_index("Hips") * 6
        var ri = mia_joint_index("RightUpLeg") * 6
        var li = mia_joint_index("LeftUpLeg") * 6
        var H = hips_transform([Float64(r.coarse[hi]), Float64(r.coarse[hi + 1]), Float64(r.coarse[hi + 2])],
                               [Float64(r.coarse[ri]), Float64(r.coarse[ri + 1]), Float64(r.coarse[ri + 2])],
                               [Float64(r.coarse[li]), Float64(r.coarse[li + 1]), Float64(r.coarse[li + 2])])
        var N1 = _ident()
        for c in range(3):
            N1[c * 5] = Float64(n1[0])
            N1[c * 4 + 3] = Float64(n1[1][c])
        var G = mat_mul(H, N1)
        var vh = List[Float32](length=nv * 3, fill=0.0)
        for i in range(nv):
            var p = mat_point(G, Float64(v[i * 3]), Float64(v[i * 3 + 1]), Float64(v[i * 3 + 2]))
            vh[i * 3] = Float32(p[0])
            vh[i * 3 + 1] = Float32(p[1])
            vh[i * 3 + 2] = Float32(p[2])
        var hands = List[Float64]()
        for name in ["LeftHand", "RightHand"]:
            var k = mia_joint_index(name) * 6
            var p = mat_point(H, Float64(r.coarse[k + 3]), Float64(r.coarse[k + 4]), Float64(r.coarse[k + 5]))
            hands.append(p[0])
            hands.append(p[1])
            hands.append(p[2])
        t0 = perf_counter_ns()
        var raw2 = sample_points_hands(vh, f, MIA_POINTS, hands, rng)
        var n2 = normalize_points(raw2, False)
        var pts2 = apply_scale_shift(raw2, n2[0], n2[1])
        var qv = apply_scale_shift(vh, n2[0], n2[1])
        var idx2 = latent_indices(pts2, MIA_HANDS_RATIO)
        self._log("hands re-sampling + FPS", t0)
        var N2 = _ident()
        for c in range(3):
            N2[c * 5] = Float64(n2[0])
        r.to_net = mat_mul(N2, G)
        r.scale = Float64(n1[0]) * Float64(n2[0])
        t0 = perf_counter_ns()
        tn = perf_counter_ns()
        r.weights_raw = self.skin_weights(pts2, idx2, qv)
        self._log("skin weights (" + String(nv) + " vertices)", t0)
        t0 = perf_counter_ns()
        r.joints = self.fine_joints(pts2, idx2)
        r.pose6 = self.rest_pose(pts2, idx2, r.joints)
        t_net += perf_counter_ns() - tn
        self._log("joints + rest pose", t0)
        r.seconds_networks = Float64(t_net) / 1e9
        t0 = perf_counter_ns()
        var ys = List[Float32](length=nv, fill=0.0)
        for i in range(nv):
            ys[i] = qv[i * 3 + 1]
        r.weights = clean_weights(r.weights_raw, ys, r.joints[mia_joint_index("Head") * 6 + 4])
        r.rest = rest_transforms(r.pose6, r.joints)
        r.rest_verts = skin_to_rest(qv, r.weights, r.rest)
        var heads = List[Float32](length=MIA_JOINTS * 3, fill=0.0)
        for j in range(MIA_JOINTS):
            for c in range(3):
                heads[j * 3 + c] = r.joints[j * 6 + c]
        r.rest_joints = List[Float32](length=MIA_JOINTS * 3, fill=0.0)
        for j in range(MIA_JOINTS):
            var m = List[Float64](r.rest[j * 16:(j + 1) * 16])
            var p = mat_point(m, Float64(heads[j * 3]), Float64(heads[j * 3 + 1]), Float64(heads[j * 3 + 2]))
            r.rest_joints[j * 3] = Float32(p[0])
            r.rest_joints[j * 3 + 1] = Float32(p[1])
            r.rest_joints[j * 3 + 2] = Float32(p[2])
        self._log("weight clean-up + rest pose", t0)
        return r^


# ------------------------------------------------------------------------------- glTF in / out

def top_influences(weights: List[Float32], mut joints: List[UInt16], mut out_w: List[Float32]):
    """[V, 52] weights -> the 4 largest per vertex, renormalised (a vertex with none: Hips)."""
    var J = MIA_JOINTS
    var nv = len(weights) // J
    joints = List[UInt16](length=nv * MIA_INFLUENCES, fill=0)
    out_w = List[Float32](length=nv * MIA_INFLUENCES, fill=0.0)
    for i in range(nv):
        var best = List[Int](length=MIA_INFLUENCES, fill=-1)
        for j in range(J):
            var wj = weights[i * J + j]
            if wj <= 0:
                continue
            var slot = MIA_INFLUENCES
            while slot > 0 and (best[slot - 1] < 0 or weights[i * J + best[slot - 1]] < wj):
                slot -= 1
            if slot < MIA_INFLUENCES:
                var k = MIA_INFLUENCES - 1
                while k > slot:
                    best[k] = best[k - 1]
                    k -= 1
                best[slot] = j
        var tot: Float32 = 0
        for s in range(MIA_INFLUENCES):
            if best[s] >= 0:
                tot += weights[i * J + best[s]]
        if tot <= 0:
            out_w[i * MIA_INFLUENCES] = 1.0
            continue
        for s in range(MIA_INFLUENCES):
            if best[s] >= 0:
                joints[i * MIA_INFLUENCES + s] = UInt16(best[s])
                out_w[i * MIA_INFLUENCES + s] = weights[i * J + best[s]] / tot


def _unit(v: Vec3) -> Vec3:
    var l = sqrt(v.x * v.x + v.y * v.y + v.z * v.z)
    if l <= 1e-20:
        return Vec3(0, 1, 0)
    return Vec3(v.x / l, v.y / l, v.z / l)


def _mul3(m: List[Float64], v: List[Float32], at: Int) -> Vec3:
    """Row-major 3x3 `m` times v[at : at + 3]."""
    var x = Float64(v[at])
    var y = Float64(v[at + 1])
    var z = Float64(v[at + 2])
    return Vec3(Float32(m[0] * x + m[1] * y + m[2] * z), Float32(m[3] * x + m[4] * y + m[5] * z),
                Float32(m[6] * x + m[7] * y + m[8] * z))


def _invert_similarity(m: List[Float64], scale: Float64) -> List[Float64]:
    """Inverse of p -> s R p + t (row-major 4x4)."""
    var o = _ident()
    var s2 = scale * scale
    for i in range(3):
        for j in range(3):
            o[i * 4 + j] = m[j * 4 + i] / s2
    for i in range(3):
        o[i * 4 + 3] = -(o[i * 4] * m[3] + o[i * 4 + 1] * m[7] + o[i * 4 + 2] * m[11])
    return o^


def mia_cleanup_weights(mut r: MiaRig, v: List[Float32], f: List[Int], cfg: SkinCleanupConfig) raises -> SkinCleanupReport:
    """`flint.anim.skin_cleanup` on a rig's weights (geodesic leaks, rigid props, top 4) in the
    input frame, then the rest-pose vertices re-skinned with them."""
    var back = _invert_similarity(r.to_net, r.scale)
    var heads = List[Float32](length=MIA_JOINTS * 3, fill=0.0)
    var tails = List[Float32](length=MIA_JOINTS * 3, fill=0.0)
    for j in range(MIA_JOINTS):
        var h = mat_point(back, Float64(r.joints[j * 6]), Float64(r.joints[j * 6 + 1]), Float64(r.joints[j * 6 + 2]))
        var t = mat_point(back, Float64(r.joints[j * 6 + 3]), Float64(r.joints[j * 6 + 4]), Float64(r.joints[j * 6 + 5]))
        heads[j * 3] = Float32(h[0])
        heads[j * 3 + 1] = Float32(h[1])
        heads[j * 3 + 2] = Float32(h[2])
        tails[j * 3] = Float32(t[0])
        tails[j * 3 + 1] = Float32(t[1])
        tails[j * 3 + 2] = Float32(t[2])
    var report = cleanup_skin_weights(v, f, r.weights, MIA_JOINTS, heads, tails, cfg)
    var nv = len(v) // 3
    var qv = List[Float32](length=nv * 3, fill=0.0)
    for i in range(nv):
        var p = mat_point(r.to_net, Float64(v[i * 3]), Float64(v[i * 3 + 1]), Float64(v[i * 3 + 2]))
        qv[i * 3] = Float32(p[0])
        qv[i * 3 + 1] = Float32(p[1])
        qv[i * 3 + 2] = Float32(p[2])
    r.rest_verts = skin_to_rest(qv, r.weights, r.rest)
    return report^


def rig_native_model(mut mia: MakeItAnimatable, mut src: NativeModel, rest: Bool = True, seed: UInt64 = 0,
                     centers: Bool = True, cleanup: Bool = True) raises -> NativeModel:
    """See `rig_native_model_with`; the network outputs are dropped."""
    var r = MiaRig()
    return rig_native_model_with(mia, src, r, rest, seed, centers, cleanup)


def rig_native_model_with(mut mia: MakeItAnimatable, mut src: NativeModel, mut rig_out: MiaRig, rest: Bool = True,
                          seed: UInt64 = 0, centers: Bool = True, cleanup: Bool = True) raises -> NativeModel:
    """Rigs every mesh instance of a glTF scene together (baked to world space, one node each)
    and returns a skinned copy: 52 joint nodes `mixamorig:<Joint>` (translations only), one skin,
    4 influences per vertex. rest=True: mesh and skeleton in the predicted rest (T) pose, facing
    +Z, Hips above the origin, feet on y = 0, input units; rest=False: input pose and placement.
    The skin is named `MIA_SKIN_T_POSE` / `MIA_SKIN_INPUT_POSE` after the bind pose. Morph targets
    are kept (in rest mode their deltas follow each vertex's blended rest rotation).
    centers=True computes the centers of rotation (`compute_cor`, for SKIN_COR) for in-process
    use; callers that only write a GLB can skip it (the loader computes them again).
    cleanup=True runs `flint.anim.skin_cleanup` (geodesic leak removal, rigid props such as a
    bow fused into the hand) before the four largest weights are kept."""
    var inst_mesh = List[Int]()
    var inst_node = List[Int]()
    var inst_xf = List[Mat4]()
    if len(src.nodes) == 0:
        for mi in range(len(src.meshes)):
            inst_mesh.append(mi)
            inst_node.append(-1)
            inst_xf.append(Mat4())
    else:
        var world = src.global_transforms()
        for n in range(len(src.nodes)):
            var ms = src.nodes[n].mesh_indices.copy()
            if len(ms) == 0 and src.nodes[n].mesh >= 0:
                ms.append(src.nodes[n].mesh)
            for mi in ms:
                if mi >= 0 and mi < len(src.meshes):
                    inst_mesh.append(mi)
                    inst_node.append(n)
                    inst_xf.append(world[n].copy())
    var out = NativeModel()
    out.textures = src.textures.copy()
    out.morph_names = src.morph_names.copy()
    var v = List[Float32]()
    var f = List[Int]()
    var base = List[Int]()
    for k in range(len(inst_mesh)):
        ref m = src.meshes[inst_mesh[k]]
        var nv = m.vertex_count()
        base.append(len(v) // 3)
        var mesh = bake_mesh_instance(m, inst_xf[k])
        for i in range(nv * 3):
            v.append(mesh.positions[i])
        for idx in mesh.indices:
            f.append(base[k] + idx)
        mesh.centers = List[Float32]()
        mesh.bounds_verts = 0
        out.meshes.append(mesh^)
    if len(v) == 0:
        raise Error("Make-It-Animatable: the model has no mesh vertices")

    var r = mia.rig(v, f, seed)
    if cleanup:
        var ccfg = SkinCleanupConfig()
        ccfg.verbose = mia.verbose
        _ = mia_cleanup_weights(r, v, f, ccfg)
    var jt = List[UInt16]()
    var jw = List[Float32]()
    top_influences(r.weights, jt, jw)

    # final joint positions and (rest mode) vertex positions / normals
    var jpos = List[Vec3]()
    if rest:
        var inv_s = 1.0 / r.scale
        var lo_y: Float64 = 1e300
        var ntot = len(r.rest_verts) // 3
        for i in range(ntot):
            lo_y = min(lo_y, Float64(r.rest_verts[i * 3 + 1]))
        var ox = Float64(r.rest_joints[0])
        var oz = Float64(r.rest_joints[2])
        for j in range(MIA_JOINTS):
            jpos.append(Vec3(Float32((Float64(r.rest_joints[j * 3]) - ox) * inv_s),
                             Float32((Float64(r.rest_joints[j * 3 + 1]) - lo_y) * inv_s),
                             Float32((Float64(r.rest_joints[j * 3 + 2]) - oz) * inv_s)))
        # rotation of each vertex's blended rest transform, for the normals
        var rot_net = List[Float64](length=9, fill=0.0)
        for i in range(3):
            for j in range(3):
                rot_net[i * 3 + j] = r.to_net[i * 4 + j] / r.scale
        for k in range(len(out.meshes)):
            var nv = out.meshes[k].vertex_count()
            var b = base[k]
            var has_n = len(out.meshes[k].normals) >= nv * 3
            var morphs = out.meshes[k].morph_count
            if len(out.meshes[k].morph_positions) != morphs * nv * 3:
                morphs = 0
            var morph_n = morphs > 0 and len(out.meshes[k].morph_normals) == morphs * nv * 3
            for i in range(nv):
                var g = b + i
                out.meshes[k].positions[i * 3] = Float32((Float64(r.rest_verts[g * 3]) - ox) * inv_s)
                out.meshes[k].positions[i * 3 + 1] = Float32((Float64(r.rest_verts[g * 3 + 1]) - lo_y) * inv_s)
                out.meshes[k].positions[i * 3 + 2] = Float32((Float64(r.rest_verts[g * 3 + 2]) - oz) * inv_s)
                if not has_n and morphs == 0:
                    continue
                # this vertex's blended rest rotation (row-normalised weights) after the frame
                # rotation: normals and morph deltas follow it
                var tot: Float64 = 0
                for j in range(MIA_JOINTS):
                    tot += Float64(r.weights[g * MIA_JOINTS + j])
                var blend = List[Float64](length=9, fill=0.0)
                if tot <= 0:
                    for e in range(3):
                        blend[e * 4] = 1
                else:
                    for j in range(MIA_JOINTS):
                        var w = Float64(r.weights[g * MIA_JOINTS + j]) / tot
                        if w == 0:
                            continue
                        for e in range(3):
                            for c in range(3):
                                blend[e * 3 + c] += w * r.rest[j * 16 + e * 4 + c]
                var mtx = List[Float64](length=9, fill=0.0)
                for e in range(3):
                    for c in range(3):
                        mtx[e * 3 + c] = blend[e * 3] * rot_net[c] + blend[e * 3 + 1] * rot_net[3 + c] + blend[e * 3 + 2] * rot_net[6 + c]
                if has_n:
                    var un = _unit(_mul3(mtx, out.meshes[k].normals, i * 3))
                    out.meshes[k].normals[i * 3] = un.x
                    out.meshes[k].normals[i * 3 + 1] = un.y
                    out.meshes[k].normals[i * 3 + 2] = un.z
                for t in range(morphs):
                    var at = (t * nv + i) * 3
                    var dp = _mul3(mtx, out.meshes[k].morph_positions, at)
                    out.meshes[k].morph_positions[at] = dp.x
                    out.meshes[k].morph_positions[at + 1] = dp.y
                    out.meshes[k].morph_positions[at + 2] = dp.z
                    if morph_n:
                        var dn = _mul3(mtx, out.meshes[k].morph_normals, at)
                        out.meshes[k].morph_normals[at] = dn.x
                        out.meshes[k].morph_normals[at + 1] = dn.y
                        out.meshes[k].morph_normals[at + 2] = dn.z
    else:
        var back = _invert_similarity(r.to_net, r.scale)
        for j in range(MIA_JOINTS):
            var p = mat_point(back, Float64(r.joints[j * 6]), Float64(r.joints[j * 6 + 1]), Float64(r.joints[j * 6 + 2]))
            jpos.append(Vec3(Float32(p[0]), Float32(p[1]), Float32(p[2])))

    for k in range(len(inst_mesh)):
        var node = NativeNode()
        node.name = src.nodes[inst_node[k]].name if inst_node[k] >= 0 else "mesh_" + String(k)
        node.mesh = k
        out.nodes.append(node^)
        out.roots.append(k)
        var nv = out.meshes[k].vertex_count()
        var b = base[k]
        out.meshes[k].joints = List[UInt16](length=nv * MIA_INFLUENCES, fill=0)
        out.meshes[k].weights = List[Float32](length=nv * MIA_INFLUENCES, fill=0.0)
        out.meshes[k].joints_extra.clear()
        out.meshes[k].weights_extra.clear()
        for e in range(nv * MIA_INFLUENCES):
            out.meshes[k].joints[e] = jt[b * MIA_INFLUENCES + e]
            out.meshes[k].weights[e] = jw[b * MIA_INFLUENCES + e]
        out.meshes[k].skin = 0
        if centers:
            out.meshes[k].centers = compute_cor(out.meshes[k].positions, out.meshes[k].indices, out.meshes[k].joints, out.meshes[k].weights)
    add_skeleton(out, jpos)
    out.skins[len(out.skins) - 1].name = MIA_SKIN_T_POSE if rest else MIA_SKIN_INPUT_POSE
    out.max_influences = MIA_INFLUENCES
    rig_out = r^
    return out^


def add_skeleton(mut out: NativeModel, jpos: List[Vec3]):
    """Appends the 52 `mixamorig:` joint nodes (identity rotations, bound at `jpos`) and a skin."""
    var names = mia_joint_names()
    var par = mia_parents()
    var first = len(out.nodes)
    var skin = NativeSkin()
    for j in range(MIA_JOINTS):
        var node = NativeNode()
        node.name = MIA_PREFIX + names[j]
        var p = par[j]
        var wp = jpos[j]
        node.translation = Vec3(wp.x - jpos[p].x, wp.y - jpos[p].y, wp.z - jpos[p].z) if p >= 0 else wp
        node.base_translation = node.translation
        out.nodes.append(node^)
        skin.joints.append(first + j)
        var ib = Mat4()
        for c in range(16):
            skin.inverse_bind.append(ib.values[c])
        skin.inverse_bind[j * 16 + 12] = -wp.x
        skin.inverse_bind[j * 16 + 13] = -wp.y
        skin.inverse_bind[j * 16 + 14] = -wp.z
    for j in range(MIA_JOINTS):
        if par[j] >= 0:
            out.nodes[first + par[j]].children.append(first + j)
        else:
            out.roots.append(first + j)
    out.skins.append(skin^)


# ------------------------------------------------------------------------------- props

def mia_bone_move(r: MiaRig, mut model: NativeModel, joint: Int, rest: Bool) -> Mat4:
    """The rigid map from the input frame to the rig's bind space of anything that follows
    joint `joint` (a Mixamo index): identity for an input-pose rig; for a T-pose rig the
    joint's input-to-rest rotation about its head, landing on its bind position."""
    if not rest:
        return Mat4()
    var back = _invert_similarity(r.to_net, r.scale)
    var h = mat_point(back, Float64(r.joints[joint * 6]), Float64(r.joints[joint * 6 + 1]), Float64(r.joints[joint * 6 + 2]))
    var node = model.find_node(MIA_PREFIX + mia_joint_names()[joint])
    var g = bind_global(model, node)
    var m = Mat4()
    for i in range(3):
        for k in range(3):
            # (R_j * R_net)[i][k], R_net = to_net / scale
            var acc: Float64 = 0
            for e in range(3):
                acc += r.rest[joint * 16 + i * 4 + e] * r.to_net[e * 4 + k] / r.scale
            m.set(i, k, Float32(acc))
    var hx = Float32(h[0])
    var hy = Float32(h[1])
    var hz = Float32(h[2])
    for i in range(3):
        m.set(i, 3, g.at(i, 3) - (m.at(i, 0) * hx + m.at(i, 1) * hy + m.at(i, 2) * hz))
    return m^


struct PropRig(Movable):
    """A rigged body with socketed props: the model (props as child nodes of their bones) and
    one socket per prop, named after the prop."""
    var model: NativeModel
    var sockets: List[ManifestSocket]

    def __init__(out self, var model: NativeModel, var sockets: List[ManifestSocket]):
        self.model = model^
        self.sockets = sockets^


def rig_with_props(mut mia: MakeItAnimatable, mut body: NativeModel, mut props: List[NativeModel], kinds: List[String],
                   rest: Bool = True, seed: UInt64 = 0, dominant_right: Bool = True) raises -> PropRig:
    """Rigs `body` alone and hangs each prop (same frame as the body, e.g. generated next to it;
    `kinds[i]` names it: "bow", "quiver", "hat", ...) off the bone `choose_prop_bone` picks, moved
    with that bone into the rig's bind pose. Props never get skin weights."""
    if len(kinds) != len(props):
        raise Error("rig_with_props: one kind per prop")
    var r = MiaRig()
    var model = rig_native_model_with(mia, body, r, rest, seed)
    var back = _invert_similarity(r.to_net, r.scale)
    var sockets = List[ManifestSocket]()
    for p in range(len(props)):
        var meshes = baked_meshes(props[p])
        var tmp = NativeModel()
        for ref m in meshes:
            tmp.meshes.append(m.copy())
        var c_in = mesh_center(tmp)
        # the prop centre in bind space, moved with the input-frame joint nearest it
        var near = 0
        var bd: Float64 = 1e300
        for j in range(MIA_JOINTS):
            var h = mat_point(back, Float64(r.joints[j * 6]), Float64(r.joints[j * 6 + 1]), Float64(r.joints[j * 6 + 2]))
            var dx = h[0] - Float64(c_in.x)
            var dy = h[1] - Float64(c_in.y)
            var dz = h[2] - Float64(c_in.z)
            var d = dx * dx + dy * dy + dz * dz
            if d < bd:
                bd = d
                near = j
        var c_out = mia_bone_move(r, model, near, rest).transform_point(c_in)
        var bone_node = choose_prop_bone(model, kinds[p], c_out, dominant_right)
        var joint = mia_joint_index(model.nodes[bone_node].name)
        var move = mia_bone_move(r, model, joint, rest)
        var moved = List[NativeMesh]()
        for ref m in meshes:
            moved.append(bake_mesh_instance(m, move))
        append_textures(model, props[p].textures, moved)
        sockets.append(attach_prop(model, moved^, bone_node, kinds[p] + "_" + String(p)))
    return PropRig(model^, sockets^)


# ------------------------------------------------------------------------------- retargeting

struct RetargetClipOptions(Copyable, Movable):
    """Options of `retarget_clip_with`: the animation name, the `RetargetIkConfig` (root path
    anchored under the rig's rest Hips, no bone re-alignment since both sides are T-poses) and
    whether to fit the ground / collision body from the rig's skinned mesh."""
    var name: String
    var ik: RetargetIkConfig
    var use_body: Bool

    def __init__(out self, name: String = "retargeted"):
        self.name = name
        self.ik = RetargetIkConfig()
        self.ik.anchor_first_frame = True
        self.ik.align_bones = False
        self.use_body = True


struct RetargetClipOutput(Movable):
    var anim: NativeAnimation
    var report: RetargetReport
    var body: RetargetBody
    var result: RetargetResult
    var source: RetargetClip
    var role_map: String     # `flint.anim.retarget.role_map_json` of the rig (style, joint and method per role)

    def __init__(out self, var anim: NativeAnimation, report: RetargetReport, var body: RetargetBody,
                 var result: RetargetResult, var source: RetargetClip, role_map: String = ""):
        self.anim = anim^
        self.report = report
        self.body = body^
        self.result = result^
        self.source = source^
        self.role_map = role_map


def _mb_quat(q: MbQuat) -> Quat:
    return Quat(q.x, q.y, q.z, q.w)


def mb_clip_to_retarget(clip: MbClip, ref_q: List[MbQuat]) raises -> RetargetClip:
    """A MotionBricks / BVH clip as a `RetargetClip` whose rest pose is the reference T-pose:
    joint offsets from the skeleton reference, rest world orientations `ref_q` (so world
    rotations relative to rest are `world * ref_q^-1`), frame rotations as they are and the
    root joint's frame translation. One root joint (index 0) is supported."""
    ref sk = clip.skeleton
    var n = sk.num_joints()
    if n == 0 or len(ref_q) != n:
        raise Error("mb_clip_to_retarget: empty skeleton or ref_q size mismatch")
    var rs = RetargetSkeleton()
    for j in range(n):
        var p = sk.parents[j]
        if p < 0 and j != 0:
            raise Error("mb_clip_to_retarget: more than one root joint")
        var r = ref_q[j] if p < 0 else (ref_q[p].inverse() * ref_q[j]).normalized()
        var t = sk.reference[j].p
        _ = rs.add(sk.names[j], p, Vec3(t.x, t.y, t.z), _mb_quat(r))
    var out = RetargetClip(rs^, clip.sample_rate)
    for f in range(clip.num_frames()):
        var rot = List[Quat](capacity=n)
        for j in range(n):
            rot.append(_mb_quat(clip.frames[f][j].q))
        out.rotations.append(rot^)
        var rp = clip.frames[f][0].p
        out.root.append(Vec3(rp.x, rp.y, rp.z))
    return out^


def _mia_role_joints() -> List[String]:
    """The MIA joint playing each `flint.anim.retarget` role (role order)."""
    return [
        "Hips", "Spine", "Spine2", "Neck", "Head",
        "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
        "RightShoulder", "RightArm", "RightForeArm", "RightHand",
        "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
        "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase",
    ]


def retarget_clip(clip: MbClip, model: NativeModel, name: String = "retargeted") raises -> NativeAnimation:
    """`retarget_clip_with` with default options (foot IK, ground fit, split root scaling,
    arm-vs-body collision and joint limits)."""
    var o = RetargetClipOptions(name)
    var r = retarget_clip_with(clip, model, o)
    return r.anim.copy()


def retarget_clip_with(clip: MbClip, model: NativeModel, opts: RetargetClipOptions) raises -> RetargetClipOutput:
    """A clip on a rig made by `rig_native_model(rest=True)` (joint nodes found by their
    `mixamorig:` names), solved by `flint.anim.retarget_ik`. The source is a SOMA clip
    (MotionBricks BVH, `gemx_clip`; joints mapped with `mia_soma_name`) or a Mixamo-named one
    (BVH exported from Mixamo; names used as they are), whose skeleton reference pose is a T-pose
    facing +Z. Each mapped joint takes the source joint's world rotation relative to its T-pose
    frame (the rig's joint frames are world-aligned in the T-pose), unmapped joints follow their
    parent. The Hips path starts at the rig's rest Hips; heights scale by the hip-height ratio
    (Hips above the lowest foot joint at rest), horizontal motion by the leg-length ratio. Feet
    are solved onto the scaled source paths (pinned while planted) with the soles fitted to the
    floor from the rig's mesh, arms are pushed out of the body, and knees / elbows / neck / head
    are limited. Quaternion keys keep sign continuity. Raises on a rig tagged as bound in its
    input pose (`MIA_SKIN_INPUT_POSE`)."""
    var names = mia_joint_names()
    for k in range(len(model.skins)):
        if model.skins[k].name == MIA_SKIN_INPUT_POSE:
            raise Error("retarget_clip: the rig is bound in its input pose (rig_native_model(rest=False)); "
                        + "retargeting needs the T-pose rig (rest=True)")
    var node = List[Int](length=MIA_JOINTS, fill=-1)
    for n in range(len(model.nodes)):
        var j = mia_joint_index(model.nodes[n].name)
        if j >= 0 and model.nodes[n].name.startswith(MIA_PREFIX):
            node[j] = n
    var mia_rig = True
    for j in range(MIA_JOINTS):
        if node[j] < 0:
            mia_rig = False
    ref sk = clip.skeleton
    var mixamo = sk.joint_index("LeftUpLeg") >= 0 or sk.joint_index(MIA_PREFIX + "LeftUpLeg") >= 0
    var src = List[Int](length=MIA_JOINTS, fill=-1)
    for j in range(MIA_JOINTS):
        if mixamo:
            src[j] = sk.joint_index(names[j])
            if src[j] < 0:
                src[j] = sk.joint_index(MIA_PREFIX + names[j])
        else:
            src[j] = sk.joint_index(mia_soma_name(names[j]))
    if src[0] < 0:
        raise Error("retarget_clip: the clip has no Hips joint")
    if clip.num_frames() == 0:
        raise Error("retarget_clip: the clip has no frames")
    var ref_world = world_pose(sk, sk.reference, MbXform.identity())
    # Each source joint's world orientation in the T-pose. A Mixamo BVH's reference pose is
    # the T-pose itself; a SOMA (MotionBricks) BVH's zero-rotation pose lays every bone along
    # its local X (Spine1 offset along x), so its T-pose frames are SOMA-X's `t_pose_world`
    # orientations.
    var ref_q = List[MbQuat](capacity=sk.num_joints())
    for s in range(sk.num_joints()):
        ref_q.append(ref_world[s].q)
    var spine = sk.joint_index("Spine1")
    var bones_along_x = spine >= 0 and abs(sk.reference[spine].p.x) > abs(sk.reference[spine].p.y)
    if not mixamo and bones_along_x:
        var soma_names = soma78_joint_names()
        var oq = soma78_t_pose_orient()
        for s in range(sk.num_joints()):
            for k in range(len(soma_names)):
                if soma_names[k] == sk.names[s]:
                    ref_q[s] = MbQuat(oq[4 * k], oq[4 * k + 1], oq[4 * k + 2], oq[4 * k + 3]).normalized()
                    break
    var rsrc = mb_clip_to_retarget(clip, ref_q)
    if not mia_rig:
        return _retarget_generic(clip, model, opts, rsrc^, src)
    var skin = -1
    for k in range(len(model.skins)):
        for nd in model.skins[k].joints:
            if nd == node[0] and skin < 0:
                skin = k
    if skin < 0:
        raise Error("retarget_clip: no skin holds " + MIA_PREFIX + "Hips")
    var target = skeleton_from_model(model, skin)
    var tj = List[Int](length=MIA_JOINTS, fill=-1)
    for j in range(MIA_JOINTS):
        for t in range(target.count()):
            if target.node_of_joint[t] == node[j]:
                tj[j] = t
        if tj[j] < 0:
            raise Error("retarget_clip: " + MIA_PREFIX + names[j] + " is not a joint of skin " + String(skin))
    var sm = HumanoidMap()
    var tm = HumanoidMap()
    var roles = _mia_role_joints()
    var in_role = List[Bool](length=MIA_JOINTS, fill=False)
    for r in range(ROLE_COUNT):
        var j = mia_joint_index(roles[r])
        in_role[j] = True
        tm.joint[r] = tj[j]
        sm.joint[r] = src[j]
        tm.method[r] = MAP_TABLE
    tm.style = STYLE_MIXAMORIG
    tm.recount()
    var extra = List[Int](length=target.count(), fill=-1)
    for j in range(MIA_JOINTS):
        if not in_role[j]:
            extra[tj[j]] = src[j]
    var body = RetargetBody()
    if opts.use_body:
        body = retarget_body_from_model(model, target, tm)
    var res = retarget_ik(rsrc, target, sm, tm, extra, body, opts.ik)
    var report = retarget_report(rsrc, res, body)
    var nf = res.clip.frame_count()
    var anim = NativeAnimation()
    anim.name = opts.name
    var times = List[Float32](capacity=nf)
    for fi in range(nf):
        times.append(Float32(fi) / clip.sample_rate)
    var pos_vals = List[Float32](capacity=nf * 3)
    for fi in range(nf):
        var p = res.clip.root[fi]
        pos_vals.append(p.x)
        pos_vals.append(p.y)
        pos_vals.append(p.z)
    var ch = NativeChannel()
    ch.node = node[0]
    ch.path = 0
    ch.times = times.copy()
    ch.values = pos_vals^
    anim.channels.append(ch^)
    for j in range(MIA_JOINTS):
        var c = NativeChannel()
        c.node = node[j]
        c.path = 1
        c.times = times.copy()
        var prev = Quat()
        for fi in range(nf):
            var q = res.clip.rotations[fi][tj[j]]
            # keep each channel on one hemisphere so linear key interpolation never flips
            if q.dot(prev) < 0:
                q = Quat(-q.x, -q.y, -q.z, -q.w)
            prev = q
            c.values.append(q.x)
            c.values.append(q.y)
            c.values.append(q.z)
            c.values.append(q.w)
        anim.channels.append(c^)
    anim.duration = clip.duration()
    var rm = role_map_json(tm, target)
    return RetargetClipOutput(anim^, report, body^, res^, rsrc^, rm)


struct _Frame(Copyable, Movable):
    """A similarity transform (uniform scale): world = t + r.rotate(s * local)."""
    var t: Vec3
    var r: Quat
    var s: Float32

    def __init__(out self):
        self.t = Vec3(0, 0, 0)
        self.r = Quat()
        self.s = 1


def _armature_frame(model: NativeModel, target: RetargetSkeleton) -> _Frame:
    """The rest transform of the nodes above the skeleton's root joint (an FBX-style `Armature`
    node with a rotation / 0.01 scale), composed from the base TRS; scale taken as the mean."""
    var f = _Frame()
    if target.count() == 0:
        return f^
    var parent_node = List[Int](length=len(model.nodes), fill=-1)
    for n in range(len(model.nodes)):
        for c in model.nodes[n].children:
            parent_node[c] = n
    var chain = List[Int]()
    var pn = parent_node[target.node_of_joint[0]] if target.node_of_joint[0] >= 0 else -1
    while pn >= 0:
        chain.append(pn)
        pn = parent_node[pn]
    # compose from the top: world = parent o local
    for k in range(len(chain) - 1, -1, -1):
        ref nd = model.nodes[chain[k]]
        var ls = (nd.base_scale.x + nd.base_scale.y + nd.base_scale.z) / 3.0
        f.t = f.t + f.r.rotate(nd.base_translation * f.s)
        f.r = f.r.multiply(nd.base_rotation).normalized()
        f.s = f.s * ls
    return f^


def _retarget_generic(clip: MbClip, model: NativeModel, opts: RetargetClipOptions, var rsrc: RetargetClip,
                      src: List[Int]) raises -> RetargetClipOutput:
    """`retarget_clip_with` on any humanoid rig (UniRig `bone_N`, Mixamo without the prefix, UE
    mannequin, Rigify `DEF-`, VRM): the skin with the most joints, nodes above its root joint
    folded into the rest pose, roles from `detect_humanoid_roles` (style name tables, then name
    tokens, then topology), rest poses that differ from the source's T-pose (A-pose) handled by
    per-role rest alignment. Joints named like Mixamo ones (fingers, Spine1) outside the roles
    take that source joint's motion. Every joint that moves gets a rotation channel; the root
    joint also gets the translation."""
    var skin = -1
    var best = 0
    for k in range(len(model.skins)):
        if len(model.skins[k].joints) > best:
            best = len(model.skins[k].joints)
            skin = k
    if skin < 0:
        raise Error("retarget_clip: the model has no skin")
    var target = skeleton_from_model(model, skin)
    var fr = _armature_frame(model, target)
    var folded = abs(fr.s - 1) > 1e-5 or abs(abs(fr.r.w) - 1) > 1e-6 or fr.t.length() > 1e-6
    if folded:
        for j in range(target.count()):
            if target.parents[j] < 0:
                target.rest_t[j] = fr.t + fr.r.rotate(target.rest_t[j] * fr.s)
                target.rest_r[j] = fr.r.multiply(target.rest_r[j]).normalized()
            else:
                target.rest_t[j] = target.rest_t[j] * fr.s
    var tm = detect_humanoid_roles(target)
    if not tm.has_legs() or tm.joint[R_HIPS] < 0:
        raise Error("retarget_clip: no humanoid legs found in skin " + String(skin) + " (" + String(tm) + "): "
                    + role_map_json(tm, target))
    var sm = HumanoidMap()
    var roles = _mia_role_joints()
    var in_role = List[Bool](length=MIA_JOINTS, fill=False)
    for r in range(ROLE_COUNT):
        var j = mia_joint_index(roles[r])
        in_role[j] = True
        sm.joint[r] = src[j]
    var is_role = List[Bool](length=target.count(), fill=False)
    for r in range(ROLE_COUNT):
        if tm.joint[r] >= 0:
            is_role[tm.joint[r]] = True
    # Mixamo-named joints outside the roles (no or another prefix): fingers, Spine1
    var names = mia_joint_names()
    var extra = List[Int](length=target.count(), fill=-1)
    for t in range(target.count()):
        if is_role[t]:
            continue
        var tn = table_name(target.names[t])
        for j in range(MIA_JOINTS):
            if not in_role[j] and table_name(names[j]) == tn:
                extra[t] = src[j]
                break
    var cfg = opts.ik.copy()
    cfg.align_bones = True
    var body = RetargetBody()
    if opts.use_body:
        body = retarget_body_from_model(model, target, tm)
    var res = retarget_ik(rsrc, target, sm, tm, extra, body, cfg)
    var report = retarget_report(rsrc, res, body)
    var nf = res.clip.frame_count()
    var anim = NativeAnimation()
    anim.name = opts.name
    var times = List[Float32](capacity=nf)
    for fi in range(nf):
        times.append(Float32(fi) / clip.sample_rate)
    var inv = fr.r.conjugate()
    var pos_vals = List[Float32](capacity=nf * 3)
    for fi in range(nf):
        var p = res.clip.root[fi]
        if folded:
            p = inv.rotate(p - fr.t) * (1.0 / fr.s)
        pos_vals.append(p.x)
        pos_vals.append(p.y)
        pos_vals.append(p.z)
    var ch = NativeChannel()
    ch.node = target.node_of_joint[0]
    ch.path = 0
    ch.times = times.copy()
    ch.values = pos_vals^
    anim.channels.append(ch^)
    for t in range(target.count()):
        var moves = t == 0 or is_role[t] or extra[t] >= 0
        if not moves:
            for fi in range(nf):
                if abs(res.clip.rotations[fi][t].dot(res.clip.skeleton.rest_r[t])) < 0.999999:
                    moves = True
                    break
        if not moves:
            continue
        var c = NativeChannel()
        c.node = target.node_of_joint[t]
        c.path = 1
        c.times = times.copy()
        var prev = Quat()
        for fi in range(nf):
            var q = res.clip.rotations[fi][t]
            if folded and target.parents[t] < 0:
                q = inv.multiply(q).normalized()
            if q.dot(prev) < 0:
                q = Quat(-q.x, -q.y, -q.z, -q.w)
            prev = q
            c.values.append(q.x)
            c.values.append(q.y)
            c.values.append(q.z)
            c.values.append(q.w)
        anim.channels.append(c^)
    anim.duration = clip.duration()
    var rm = role_map_json(tm, target)
    return RetargetClipOutput(anim^, report, body^, res^, rsrc^, rm)
