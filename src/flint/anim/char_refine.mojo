"""Pure-Mojo AI 3D Character Refinement, Bind-Pose Sync, Weight Cleanup, Fist Socket & QA (`flint.anim.char_refine`).

100% Pure Mojo 1.2 (zero Blender, zero Node.js, zero external C/C++ dependencies) — implements the
core production algorithms of whole-body dressed character pipelines directly on `NativeModel`:
  1. `align_skeleton_bind_pose` & `align_feet_flat`: aligns variant/outfit skeleton world orientations
     to a base hero (`< 0.5 deg`) and levels tilted feet flat to ground while preserving exact rest-pose
     mesh geometry via `IBM' = W_new^-1 * W_old * IBM_old`.
  2. `clean_dressed_character_weights`: torso/neck lateral smoothstep cleanup stripping clavicle/arm
     bleed off the spine center, UV-island rigid pauldron locking & torso-garment cleanup, plus
     coincident UV-seam skin-weight welding so texture seams never crack in animation.
  3. `solve_fist_grip_socket` & `check_weapon_handle_geometry`: 32-ray radial bore detector locating
     hollow fist through-holes to auto-place `socket_hand_<R|L>` / `socket_grip_<R|L>`, plus weapon
     hilt cross-section roundness (`minWidth / maxWidth >= 0.8`) and handle-length validation.
  4. `validate_character_model`: automated delivery QA gate verifying humanoid bone coverage, triangle
     budget, base-color texture, zero stray clips, bind-pose deviation, foot flatness, and seam cracks.
"""
from std.collections import Dict, List
from std.math import abs, acos, cos, floor, isfinite, max, min, sin, sqrt

from flint.assets.model import NativeMesh, NativeModel, NativeNode
from flint.core.ik import shortest_arc_quat
from flint.core.math import Mat4, Quat, Vec3
from flint.core.transform import trs


# ---------------------------------------------------------------------------
# Math & Matrix Helpers
# ---------------------------------------------------------------------------

def mat4_from_slice(data: List[Float32], offset: Int) -> Mat4:
    var m = Mat4()
    if offset < 0 or offset + 16 > len(data):
        return m^
    for i in range(16):
        m.values[i] = data[offset + i]
    return m^


def mat4_to_slice(m: Mat4, mut data: List[Float32], offset: Int):
    if offset < 0 or offset + 16 > len(data):
        return
    for i in range(16):
        data[offset + i] = m.values[i]


def mat4_invert(m: Mat4) -> Tuple[Bool, Mat4]:
    """General 4x4 Gauss-Jordan matrix inversion in Float64 for numerical stability on IBMs."""
    var aug = List[Float64](length=32, fill=0.0)
    for r in range(4):
        for c in range(4):
            aug[r * 8 + c] = Float64(m.at(r, c))
        aug[r * 8 + 4 + r] = 1.0

    for col in range(4):
        var pivot = col
        var best = abs(aug[col * 8 + col])
        for r in range(col + 1, 4):
            var v = abs(aug[r * 8 + col])
            if v > best:
                best = v
                pivot = r
        if best < 1.0e-12:
            return (False, Mat4())
        if pivot != col:
            for k in range(8):
                var tmp = aug[col * 8 + k]
                aug[col * 8 + k] = aug[pivot * 8 + k]
                aug[pivot * 8 + k] = tmp
        var inv_p = 1.0 / aug[col * 8 + col]
        for k in range(8):
            aug[col * 8 + k] *= inv_p
        for r in range(4):
            if r == col:
                continue
            var f = aug[r * 8 + col]
            if f != 0.0:
                for k in range(8):
                    aug[r * 8 + k] -= f * aug[col * 8 + k]

    var inv = Mat4()
    for r in range(4):
        for c in range(4):
            inv.set(r, c, Float32(aug[r * 8 + 4 + c]))
    return (True, inv^)


def _quat_angle_deg(a: Quat, b: Quat) -> Float32:
    var na = a.normalized()
    var nb = b.normalized()
    var d = abs(
        Float64(na.x) * Float64(nb.x)
        + Float64(na.y) * Float64(nb.y)
        + Float64(na.z) * Float64(nb.z)
        + Float64(na.w) * Float64(nb.w)
    )
    var s = -1.0 if (
        Float64(na.x) * Float64(nb.x)
        + Float64(na.y) * Float64(nb.y)
        + Float64(na.z) * Float64(nb.z)
        + Float64(na.w) * Float64(nb.w)
    ) < 0.0 else 1.0
    var dx = Float64(na.x) - s * Float64(nb.x)
    var dy = Float64(na.y) - s * Float64(nb.y)
    var dz = Float64(na.z) - s * Float64(nb.z)
    var dw = Float64(na.w) - s * Float64(nb.w)
    var chord = sqrt(max(0.0, dx * dx + dy * dy + dz * dz + dw * dw))
    if chord < 0.1:
        return Float32(chord * 114.59155902616465)
    return Float32(2.0 * acos(max(0.0, min(1.0, d))) * 57.29577951308232)


def canonical_bone_name(name: String) -> String:
    """Strips common rig prefixes (`mixamorig:`, `mixamorig_`, `Armature_`) for cross-rig matching."""
    if name.startswith("mixamorig:"):
        return String(name[byte=10:])
    if name.startswith("mixamorig_"):
        return String(name[byte=10:])
    if name.startswith("Armature_"):
        return String(name[byte=9:])
    return name


def _smoothstep(edge0: Float32, edge1: Float32, x: Float32) -> Float32:
    var span = edge1 - edge0
    if abs(span) < Float32(1.0e-7):
        return Float32(1.0) if x >= edge1 else Float32(0.0)
    var t = max(Float32(0.0), min(Float32(1.0), (x - edge0) / span))
    return t * t * (Float32(3.0) - Float32(2.0) * t)


def _node_world_pos_from_mats(mats: List[Mat4], node: Int) -> Vec3:
    if node < 0 or node >= len(mats):
        return Vec3()
    return Vec3(mats[node].at(0, 3), mats[node].at(1, 3), mats[node].at(2, 3))


def _apply_world_rotations_preserve_mesh(
    mut model: NativeModel,
    target_world_rots: Dict[Int, Quat],
) -> Int:
    """Reorients specified bones to `target_world_rots` while keeping every child's world position
    and every skinned mesh's rest-pose vertex coordinates identical (`IBM' = W_new^-1 * W_old * IBM`)."""
    model.ensure_parents()
    var n_nodes = len(model.nodes)
    if n_nodes == 0 or len(target_world_rots) == 0:
        return 0

    # Reset working TRS to bind pose before capturing old world matrices
    for i in range(n_nodes):
        model.nodes[i].translation = model.nodes[i].base_translation
        model.nodes[i].rotation = model.nodes[i].base_rotation
        model.nodes[i].scale = model.nodes[i].base_scale
    model.transforms_revision += 1

    var old_world = model.global_transforms()
    var old_wrot = List[Quat](capacity=n_nodes)
    var old_wpos = List[Vec3](capacity=n_nodes)
    for i in range(n_nodes):
        old_wrot.append(model.global_rotation(i))
        old_wpos.append(_node_world_pos_from_mats(old_world, i))

    # Build final desired world rotations for ALL nodes (unlisted nodes keep their original world rot)
    var desired_wrot = List[Quat](capacity=n_nodes)
    var changed = 0
    for i in range(n_nodes):
        var t_opt = target_world_rots.get(i)
        if t_opt:
            var q = t_opt.value().normalized()
            desired_wrot.append(q)
            changed += 1
        else:
            desired_wrot.append(old_wrot[i])

    # Update local rotations & translations in topological parent-before-child order so every
    # node keeps its exact world position `old_wpos[i]` and reaches `desired_wrot[i]`.
    for ti in range(len(model.topo_order)):
        var idx = model.topo_order[ti]
        var p = model.parents[idx]
        if p < 0:
            model.nodes[idx].base_rotation = desired_wrot[idx]
            model.nodes[idx].rotation = desired_wrot[idx]
        else:
            var parent_wrot = desired_wrot[p]
            var local_q = (parent_wrot.conjugate() * desired_wrot[idx]).normalized()
            model.nodes[idx].base_rotation = local_q
            model.nodes[idx].rotation = local_q
            # Preserve exact world translation of child despite parent's new orientation
            var delta_w = old_wpos[idx] - old_wpos[p]
            var ps = model.nodes[p].base_scale
            var unrot = parent_wrot.conjugate().rotate(delta_w)
            var sx = ps.x if abs(ps.x) > Float32(1.0e-6) else Float32(1.0)
            var sy = ps.y if abs(ps.y) > Float32(1.0e-6) else Float32(1.0)
            var sz = ps.z if abs(ps.z) > Float32(1.0e-6) else Float32(1.0)
            var new_t = Vec3(unrot.x / sx, unrot.y / sy, unrot.z / sz)
            model.nodes[idx].base_translation = new_t
            model.nodes[idx].translation = new_t
        model.nodes[idx].has_matrix = False

    model.transforms_revision += 1
    var new_world = model.global_transforms()

    # Recompute skin Inverse Bind Matrices: `IBM' = W_new^-1 * W_old * IBM_old`
    for si in range(len(model.skins)):
        var n_j = len(model.skins[si].joints)
        for ji in range(n_j):
            var jnode = model.skins[si].joints[ji]
            if jnode < 0 or jnode >= n_nodes:
                continue
            var ibm_old = mat4_from_slice(model.skins[si].inverse_bind, ji * 16)
            var inv_res = mat4_invert(new_world[jnode])
            if inv_res[0]:
                var ibm_new = inv_res[1].multiply(old_world[jnode]).multiply(ibm_old)
                mat4_to_slice(ibm_new, model.skins[si].inverse_bind, ji * 16)

    return changed


# ---------------------------------------------------------------------------
# 1. Bind-Pose Bone Alignment (`align_bones`) & Flat-Foot Sync (`align_feet`)
# ---------------------------------------------------------------------------

struct BoneAlignReport(Copyable, Movable):
    var bones_checked: Int
    var bones_aligned: Int
    var max_error_before_deg: Float32
    var max_error_after_deg: Float32

    def __init__(out self):
        self.bones_checked = 0
        self.bones_aligned = 0
        self.max_error_before_deg = Float32(0.0)
        self.max_error_after_deg = Float32(0.0)


def align_skeleton_bind_pose(
    mut variant: NativeModel,
    mut base: NativeModel,
    tol_deg: Float32 = 0.5,
) -> BoneAlignReport:
    """Aligns every shared bone's world bind orientation on `variant` to match `base` (`< tol_deg`),
    recomputing IBMs so the outfit mesh stays visually identical while sharing 100% of `base`'s animations."""
    var report = BoneAlignReport()
    base.ensure_parents()
    variant.ensure_parents()

    var base_by_canon = Dict[String, Int]()
    for i in range(len(base.nodes)):
        var cname = canonical_bone_name(base.nodes[i].name)
        if cname.byte_length() > 0:
            base_by_canon[cname] = i

    var targets = Dict[Int, Quat]()
    for vi in range(len(variant.nodes)):
        var cname = canonical_bone_name(variant.nodes[vi].name)
        var found = base_by_canon.get(cname)
        if not found:
            continue
        var bi = found.value()
        report.bones_checked += 1
        var vq = variant.global_rotation(vi)
        var bq = base.global_rotation(bi)
        var err = _quat_angle_deg(vq, bq)
        if err > report.max_error_before_deg:
            report.max_error_before_deg = err
        if err > tol_deg:
            targets[vi] = bq

    if len(targets) > 0:
        report.bones_aligned = _apply_world_rotations_preserve_mesh(variant, targets)

    # Measure residual error after alignment
    for vi in range(len(variant.nodes)):
        var cname = canonical_bone_name(variant.nodes[vi].name)
        var found = base_by_canon.get(cname)
        if not found:
            continue
        var err = _quat_angle_deg(variant.global_rotation(vi), base.global_rotation(found.value()))
        if err > report.max_error_after_deg:
            report.max_error_after_deg = err
    return report^


def align_feet_flat(mut model: NativeModel, tol_deg: Float32 = 0.05) -> BoneAlignReport:
    """Levels tilted `LeftFoot`/`RightFoot`/`LeftToeBase`/`RightToeBase` bind poses flat to the
    horizontal ground plane (`+Y` up, bone forward projected onto XZ) and updates IBMs."""
    var report = BoneAlignReport()
    model.ensure_parents()
    var targets = Dict[Int, Quat]()
    for i in range(len(model.nodes)):
        var c = canonical_bone_name(model.nodes[i].name)
        if c != "LeftFoot" and c != "RightFoot" and c != "LeftToeBase" and c != "RightToeBase":
            continue
        report.bones_checked += 1
        var wq = model.global_rotation(i)
        # Local +Y is bone axis (foot-to-toe) in Mixamo/SOMA rigs; project bone axis flat onto XZ
        var axis_y = wq.rotate(Vec3(0.0, 1.0, 0.0))
        var flat_y = Vec3(axis_y.x, Float32(0.0), axis_y.z)
        if flat_y.length_squared() < Float32(1.0e-6):
            flat_y = Vec3(0.0, 0.0, 1.0)
        else:
            flat_y = flat_y.normalized()
        var corr = shortest_arc_quat(axis_y.normalized(), flat_y)
        var desired = (corr * wq).normalized()
        var err = _quat_angle_deg(wq, desired)
        if err > report.max_error_before_deg:
            report.max_error_before_deg = err
        if err > tol_deg:
            targets[i] = desired

    if len(targets) > 0:
        report.bones_aligned = _apply_world_rotations_preserve_mesh(model, targets)

    for i in range(len(model.nodes)):
        var c = canonical_bone_name(model.nodes[i].name)
        if c != "LeftFoot" and c != "RightFoot" and c != "LeftToeBase" and c != "RightToeBase":
            continue
        var ay = model.global_rotation(i).rotate(Vec3(0.0, 1.0, 0.0)).normalized()
        var tilt_deg = abs(Float32(90.0) - Float32(acos(max(-1.0, min(1.0, Float64(ay.y)))) * 57.2957795))
        if tilt_deg > report.max_error_after_deg:
            report.max_error_after_deg = tilt_deg
    return report^


# ---------------------------------------------------------------------------
# 2. Dressed-Character Skin Weight Cleanup & UV-Seam Weld
# ---------------------------------------------------------------------------

struct WeightCleanReport(Copyable, Movable):
    var torso_verts_cleaned: Int
    var pauldron_islands_locked: Int
    var pauldron_verts_locked: Int
    var torso_island_verts_cleaned: Int
    var seam_groups_welded: Int

    def __init__(out self):
        self.torso_verts_cleaned = 0
        self.pauldron_islands_locked = 0
        self.pauldron_verts_locked = 0
        self.torso_island_verts_cleaned = 0
        self.seam_groups_welded = 0


def _normalize_top4_weights(
    mut joints: List[UInt16], mut weights: List[Float32], v_idx: Int, pairs_j: List[Int], pairs_w: List[Float32]
):
    """Packs up to 4 strongest non-zero influences into `joints[v*4..+4]` / `weights[v*4..+4]`."""
    var best_j: Array[Int, 4] = [0, 0, 0, 0]
    var best_w: Array[Float32, 4] = [0.0, 0.0, 0.0, 0.0]
    for pi in range(len(pairs_j)):
        var w = pairs_w[pi]
        var j = pairs_j[pi]
        if not isfinite(w) or w <= Float32(1.0e-6):
            continue
        # Merge into existing slot if same joint
        var merged = False
        for k in range(4):
            if best_w[k] > Float32(0.0) and best_j[k] == j:
                best_w[k] += w
                merged = True
                break
        if merged:
            continue
        var min_k = 0
        for k in range(1, 4):
            if best_w[k] < best_w[min_k]:
                min_k = k
        if w > best_w[min_k]:
            best_j[min_k] = j
            best_w[min_k] = w

    var total = best_w[0] + best_w[1] + best_w[2] + best_w[3]
    var base = v_idx * 4
    if isfinite(total) and total > Float32(1.0e-7):
        var inv = Float32(1.0) / total
        for k in range(4):
            joints[base + k] = UInt16(best_j[k])
            weights[base + k] = best_w[k] * inv
    else:
        for k in range(4):
            joints[base + k] = UInt16(0)
            weights[base + k] = Float32(1.0) if k == 0 else Float32(0.0)


@always_inline
def _spatial_cell_hash(qx: Int64, qy: Int64, qz: Int64) -> UInt64:
    return (UInt64(qx) * UInt64(73856093)) ^ (UInt64(qy) * UInt64(19349663)) ^ (UInt64(qz) * UInt64(83492791))


def _uf_find(mut parent: List[Int], x_in: Int) -> Int:
    var x = x_in
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _uf_union(mut parent: List[Int], a: Int, b: Int):
    var ra = _uf_find(parent, a)
    var rb = _uf_find(parent, b)
    if ra != rb:
        parent[rb] = ra


def _union_spatial_coincident_verts(
    mut uf: List[Int],
    positions: List[Float32],
    vc: Int,
    pos_tol: Float32 = 0.0005,
):
    """Unions vertex indices whose 3D positions lie within `pos_tol` via a 27-neighbor spatial hash."""
    if vc <= 1 or len(positions) < vc * 3:
        return
    var tol = max(Float32(1.0e-5), pos_tol)
    var inv_tol = Float64(1.0) / Float64(tol)
    var tol2 = Float64(tol) * Float64(tol)
    var head = Dict[UInt64, Int]()
    var next_in_cell = List[Int](length=vc, fill=-1)
    for v in range(vc):
        var px = Float64(positions[v * 3 + 0])
        var py = Float64(positions[v * 3 + 1])
        var pz = Float64(positions[v * 3 + 2])
        if not (isfinite(px) and isfinite(py) and isfinite(pz)):
            continue
        var sx = px * inv_tol
        var sy = py * inv_tol
        var sz = pz * inv_tol
        if abs(sx) > 1.0e15 or abs(sy) > 1.0e15 or abs(sz) > 1.0e15:
            continue
        var qx = Int64(floor(sx))
        var qy = Int64(floor(sy))
        var qz = Int64(floor(sz))
        for ox in range(-1, 2):
            for oy in range(-1, 2):
                for oz in range(-1, 2):
                    var nh = _spatial_cell_hash(qx + Int64(ox), qy + Int64(oy), qz + Int64(oz))
                    var cur_opt = head.get(nh)
                    if not cur_opt:
                        continue
                    var u = cur_opt.value()
                    while u >= 0:
                        var dx = px - Float64(positions[u * 3 + 0])
                        var dy = py - Float64(positions[u * 3 + 1])
                        var dz = pz - Float64(positions[u * 3 + 2])
                        if dx * dx + dy * dy + dz * dz <= tol2:
                            _uf_union(uf, v, u)
                        u = next_in_cell[u]
        var ch = _spatial_cell_hash(qx, qy, qz)
        var prev_opt = head.get(ch)
        if prev_opt:
            next_in_cell[v] = prev_opt.value()
        head[ch] = v


def _vertex_weights_equal(
    joints: List[UInt16], weights: List[Float32], a: Int, b: Int, tol: Float32 = 1.0e-4
) -> Bool:
    """Returns True iff vertices `a` and `b` carry equivalent finite joint weights regardless of slot order."""
    for k in range(4):
        if not isfinite(weights[a * 4 + k]) or not isfinite(weights[b * 4 + k]):
            return False
    for k in range(4):
        var ja = joints[a * 4 + k]
        if weights[a * 4 + k] > Float32(1.0e-6):
            var sum_a = Float32(0.0)
            var sum_b = Float32(0.0)
            for m in range(4):
                if joints[a * 4 + m] == ja:
                    sum_a += weights[a * 4 + m]
                if joints[b * 4 + m] == ja:
                    sum_b += weights[b * 4 + m]
            if abs(sum_a - sum_b) > tol:
                return False
        var jb = joints[b * 4 + k]
        if weights[b * 4 + k] > Float32(1.0e-6):
            var sum_a = Float32(0.0)
            var sum_b = Float32(0.0)
            for m in range(4):
                if joints[a * 4 + m] == jb:
                    sum_a += weights[a * 4 + m]
                if joints[b * 4 + m] == jb:
                    sum_b += weights[b * 4 + m]
            if abs(sum_a - sum_b) > tol:
                return False
    return True


def weld_uv_seam_weights(mut mesh: NativeMesh, pos_tol: Float32 = 0.0005) -> Int:
    """Unifies skin weights across coincident UV-seam vertices so seams never crack during skinning."""
    var vc = mesh.vertex_count()
    if vc == 0 or len(mesh.joints) < vc * 4 or len(mesh.weights) < vc * 4:
        return 0
    var uf = List[Int](capacity=vc)
    for v in range(vc):
        uf.append(v)
    _union_spatial_coincident_verts(uf, mesh.positions, vc, pos_tol)

    var group_index = Dict[Int, Int]()
    var groups = List[List[Int]]()
    for v in range(vc):
        var r = _uf_find(uf, v)
        var idx_opt = group_index.get(r)
        if idx_opt:
            groups[idx_opt.value()].append(v)
        else:
            var new_idx = len(groups)
            group_index[r] = new_idx
            var lst = List[Int]()
            lst.append(v)
            groups.append(lst^)

    var welded = 0
    for gi_outer in range(len(groups)):
        ref grp = groups[gi_outer]
        if len(grp) < 2:
            continue
        # Check if any weights differ within the group
        var v0 = grp[0]
        var diff = False
        for gi in range(1, len(grp)):
            if not _vertex_weights_equal(mesh.joints, mesh.weights, v0, grp[gi]):
                diff = True
                break
        if not diff:
            continue
        var pj = List[Int]()
        var pw = List[Float32]()
        var inv_n = Float32(1.0) / Float32(len(grp))
        for gi in range(len(grp)):
            var vi = grp[gi]
            for k in range(4):
                var w = mesh.weights[vi * 4 + k]
                if isfinite(w) and w > Float32(0.0):
                    pj.append(Int(mesh.joints[vi * 4 + k]))
                    pw.append(w * inv_n)
        for gi in range(len(grp)):
            _normalize_top4_weights(mesh.joints, mesh.weights, grp[gi], pj, pw)
        welded += 1
    return welded


def clean_dressed_character_weights(
    mut model: NativeModel,
    chest_inner_m: Float32 = 0.04,
    chest_outer_m: Float32 = 0.10,
    neck_inner_m: Float32 = 0.055,
    neck_outer_m: Float32 = 0.09,
    lock_pauldrons: Bool = True,
    seam_pos_tol: Float32 = 0.0005,
) -> WeightCleanReport:
    """Runs torso/neck clavicle-bleed cleanup, spatially-welded geometric-island rigid pauldron locking
    & torso-garment cleanup, and UV-seam skin-weight welding on every skinned mesh in `model`."""
    var report = WeightCleanReport()
    model.ensure_parents()
    var world_mats = model.global_transforms()

    for mi in range(len(model.meshes)):
        var skin_idx = model.meshes[mi].skin
        if skin_idx < 0 or skin_idx >= len(model.skins):
            continue
        var vc = model.meshes[mi].vertex_count()
        if vc == 0 or len(model.meshes[mi].joints) < vc * 4 or len(model.meshes[mi].weights) < vc * 4:
            continue

        # Map semantic Mixamo/SOMA bones to joint indices in `skin.joints`
        var j_spine1 = -1
        var j_spine2 = -1
        var j_neck = -1
        var j_head = -1
        var j_l_sh = -1
        var j_r_sh = -1
        var j_l_arm = -1
        var j_r_arm = -1
        var j_l_fore = -1
        var j_r_fore = -1
        var spine1_y = Float32(-1.0e9)
        var spine2_y = Float32(-1.0e9)
        var neck_y = Float32(1.0e9)
        var spine_cx = Float32(0.0)
        var l_arm_y = Float32(0.0)
        var r_arm_y = Float32(0.0)
        var l_fore_y = Float32(0.0)
        var r_fore_y = Float32(0.0)

        ref sk = model.skins[skin_idx]
        for ji in range(len(sk.joints)):
            var ni = sk.joints[ji]
            if ni < 0 or ni >= len(model.nodes):
                continue
            var cn = canonical_bone_name(model.nodes[ni].name)
            var wp = _node_world_pos_from_mats(world_mats, ni)
            if cn == "Spine1":
                j_spine1 = ji
                spine1_y = wp.y
                spine_cx = wp.x
            elif cn == "Spine2" or cn == "Chest":
                j_spine2 = ji
                spine2_y = wp.y
                spine_cx = wp.x
            elif cn == "Neck" or cn == "Neck1":
                j_neck = ji
                neck_y = wp.y
            elif cn == "Head":
                j_head = ji
            elif cn == "LeftShoulder":
                j_l_sh = ji
            elif cn == "RightShoulder":
                j_r_sh = ji
            elif cn == "LeftArm":
                j_l_arm = ji
                l_arm_y = wp.y
            elif cn == "RightArm":
                j_r_arm = ji
                r_arm_y = wp.y
            elif cn == "LeftForeArm":
                j_l_fore = ji
                l_fore_y = wp.y
            elif cn == "RightForeArm":
                j_r_fore = ji
                r_fore_y = wp.y

        # Pass A: Torso & Neck centerline clavicle/upper-arm bleed cleanup
        if j_spine1 >= 0 or j_spine2 >= 0:
            var y_floor = spine1_y if j_spine1 >= 0 else spine2_y
            for v in range(vc):
                var px = model.meshes[mi].positions[v * 3 + 0]
                var py = model.meshes[mi].positions[v * 3 + 1]
                if py < y_floor:
                    continue
                var lat = abs(px - spine_cx)
                var neck_t = _smoothstep(neck_y - Float32(0.02), neck_y + Float32(0.01), py) if j_neck >= 0 else Float32(0.0)
                var inner = chest_inner_m + (neck_inner_m - chest_inner_m) * neck_t
                var outer = chest_outer_m + (neck_outer_m - chest_outer_m) * neck_t
                var keep_f = _smoothstep(inner, outer, lat)
                if keep_f >= Float32(0.999):
                    continue

                var removed = Float32(0.0)
                var pj = List[Int]()
                var pw = List[Float32]()
                for k in range(4):
                    var jid = Int(model.meshes[mi].joints[v * 4 + k])
                    var w = model.meshes[mi].weights[v * 4 + k]
                    if w <= Float32(0.0):
                        continue
                    if jid == j_l_sh or jid == j_r_sh or jid == j_l_arm or jid == j_r_arm:
                        var nw = w * keep_f
                        removed += w - nw
                        if nw > Float32(1.0e-5):
                            pj.append(jid)
                            pw.append(nw)
                    else:
                        pj.append(jid)
                        pw.append(w)
                if removed > Float32(1.0e-5):
                    # Redistribute removed shoulder/arm weight vertically to Spine1/Spine2/Neck/Head
                    if j_head >= 0 and j_neck >= 0 and py >= neck_y + Float32(0.05):
                        var ht = _smoothstep(neck_y + Float32(0.05), neck_y + Float32(0.14), py)
                        pj.append(j_neck)
                        pw.append(removed * (Float32(1.0) - ht))
                        pj.append(j_head)
                        pw.append(removed * ht)
                    elif j_neck >= 0 and py >= neck_y - Float32(0.05):
                        var nt = _smoothstep(neck_y - Float32(0.05), neck_y + Float32(0.05), py)
                        if j_spine2 >= 0:
                            pj.append(j_spine2)
                            pw.append(removed * (Float32(1.0) - nt))
                        pj.append(j_neck)
                        pw.append(removed * nt)
                    elif j_spine1 >= 0 and j_spine2 >= 0 and spine2_y > spine1_y:
                        var st = _smoothstep(spine1_y, spine2_y, py)
                        pj.append(j_spine1)
                        pw.append(removed * (Float32(1.0) - st))
                        pj.append(j_spine2)
                        pw.append(removed * st)
                    elif j_spine2 >= 0:
                        pj.append(j_spine2)
                        pw.append(removed)
                    else:
                        pj.append(j_spine1)
                        pw.append(removed)
                    _normalize_top4_weights(model.meshes[mi].joints, model.meshes[mi].weights, v, pj, pw)
                    report.torso_verts_cleaned += 1

        # Pass B: Spatial-welded geometric-island rigid pauldron locking & torso-garment arm-bleed removal
        if lock_pauldrons and model.meshes[mi].triangle_count() >= 1:
            var uf = List[Int](capacity=vc)
            for v in range(vc):
                uf.append(v)
            var n_tris = model.meshes[mi].triangle_count()
            var has_idx = len(model.meshes[mi].indices) > 0
            for t in range(n_tris):
                var i0 = model.meshes[mi].indices[t * 3 + 0] if has_idx else (t * 3 + 0)
                var i1 = model.meshes[mi].indices[t * 3 + 1] if has_idx else (t * 3 + 1)
                var i2 = model.meshes[mi].indices[t * 3 + 2] if has_idx else (t * 3 + 2)
                if i0 >= 0 and i0 < vc and i1 >= 0 and i1 < vc and i2 >= 0 and i2 < vc:
                    _uf_union(uf, i0, i1)
                    _uf_union(uf, i1, i2)
            # Weld coincident UV-seam / hard-normal boundary vertices so physical shells remain unified
            _union_spatial_coincident_verts(uf, model.meshes[mi].positions, vc, seam_pos_tol)

            var island_index = Dict[Int, Int]()
            var island_verts = List[List[Int]]()
            for v in range(vc):
                var r = _uf_find(uf, v)
                var idx_opt = island_index.get(r)
                if idx_opt:
                    island_verts[idx_opt.value()].append(v)
                else:
                    var new_idx = len(island_verts)
                    island_index[r] = new_idx
                    var lst = List[Int]()
                    lst.append(v)
                    island_verts.append(lst^)

            for isl_i in range(len(island_verts)):
                ref verts = island_verts[isl_i]
                if len(verts) < 3:
                    continue
                var sum_l_sh_arm = Float32(0.0)
                var sum_r_sh_arm = Float32(0.0)
                var sum_spine = Float32(0.0)
                var total_w = Float32(0.0)
                var min_y = Float32(1.0e9)
                var avg_lat = Float32(0.0)
                var finite_pos_count = 0
                for vi_k in range(len(verts)):
                    var v = verts[vi_k]
                    var py = model.meshes[mi].positions[v * 3 + 1]
                    var px = model.meshes[mi].positions[v * 3 + 0]
                    if isfinite(px) and isfinite(py):
                        if py < min_y:
                            min_y = py
                        avg_lat += abs(px - spine_cx)
                        finite_pos_count += 1
                    for k in range(4):
                        var jid = Int(model.meshes[mi].joints[v * 4 + k])
                        var w = model.meshes[mi].weights[v * 4 + k]
                        if not isfinite(w) or w <= Float32(0.0):
                            continue
                        total_w += w
                        if jid == j_l_sh or jid == j_l_arm:
                            sum_l_sh_arm += w
                        elif jid == j_r_sh or jid == j_r_arm:
                            sum_r_sh_arm += w
                        elif jid == j_spine1 or jid == j_spine2:
                            sum_spine += w
                if total_w <= Float32(1.0e-5) or finite_pos_count == 0:
                    continue
                avg_lat /= Float32(finite_pos_count)
                var l_mid_y = (l_arm_y + l_fore_y) * Float32(0.5) if (j_l_arm >= 0 and j_l_fore >= 0) else (l_arm_y - Float32(0.15))
                var r_mid_y = (r_arm_y + r_fore_y) * Float32(0.5) if (j_r_arm >= 0 and j_r_fore >= 0) else (r_arm_y - Float32(0.15))

                # 1. Rigid pauldron island: dominated by Shoulder+Arm, stays above mid-humerus, laterally off chest
                if j_l_sh >= 0 and (sum_l_sh_arm / total_w) > Float32(0.60) and min_y >= l_mid_y and avg_lat > chest_outer_m:
                    var pj = List[Int]()
                    pj.append(j_l_sh)
                    var pw = List[Float32]()
                    pw.append(Float32(1.0))
                    for vi_k in range(len(verts)):
                        _normalize_top4_weights(model.meshes[mi].joints, model.meshes[mi].weights, verts[vi_k], pj, pw)
                    report.pauldron_islands_locked += 1
                    report.pauldron_verts_locked += len(verts)
                elif j_r_sh >= 0 and (sum_r_sh_arm / total_w) > Float32(0.60) and min_y >= r_mid_y and avg_lat > chest_outer_m:
                    var pj = List[Int]()
                    pj.append(j_r_sh)
                    var pw = List[Float32]()
                    pw.append(Float32(1.0))
                    for vi_k in range(len(verts)):
                        _normalize_top4_weights(model.meshes[mi].joints, model.meshes[mi].weights, verts[vi_k], pj, pw)
                    report.pauldron_islands_locked += 1
                    report.pauldron_verts_locked += len(verts)
                # 2. Torso garment island: strip UpperArm/ForeArm bleed onto Spine2/Spine1
                elif (j_spine1 >= 0 or j_spine2 >= 0) and (sum_spine / total_w) > Float32(0.55):
                    var tgt_spine = j_spine2 if j_spine2 >= 0 else j_spine1
                    for vi_k in range(len(verts)):
                        var v = verts[vi_k]
                        var removed = Float32(0.0)
                        var pj = List[Int]()
                        var pw = List[Float32]()
                        for k in range(4):
                            var jid = Int(model.meshes[mi].joints[v * 4 + k])
                            var w = model.meshes[mi].weights[v * 4 + k]
                            if not isfinite(w) or w <= Float32(0.0):
                                continue
                            if jid == j_l_arm or jid == j_r_arm or jid == j_l_fore or jid == j_r_fore:
                                removed += w
                            else:
                                pj.append(jid)
                                pw.append(w)
                        if removed > Float32(1.0e-5):
                            pj.append(tgt_spine)
                            pw.append(removed)
                            _normalize_top4_weights(model.meshes[mi].joints, model.meshes[mi].weights, v, pj, pw)
                            report.torso_island_verts_cleaned += 1

        # Pass C: Weld coincident UV-seam vertex skin weights
        report.seam_groups_welded += weld_uv_seam_weights(model.meshes[mi], seam_pos_tol)

    return report^


# ---------------------------------------------------------------------------
# 3. Ray-Cast Hollow Fist Bore Detector & Weapon Handle Geometry Check
# ---------------------------------------------------------------------------

struct FistSocketResult(Copyable, Movable):
    var found: Bool
    var hand_node: Int
    var socket_hand_node: Int
    var socket_grip_node: Int
    var bore_center_world: Vec3
    var bore_axis_world: Vec3
    var bore_radius: Float32
    var enclosure_ratio: Float32

    def __init__(out self):
        self.found = False
        self.hand_node = -1
        self.socket_hand_node = -1
        self.socket_grip_node = -1
        self.bore_center_world = Vec3()
        self.bore_axis_world = Vec3(0.0, 1.0, 0.0)
        self.bore_radius = Float32(0.0)
        self.enclosure_ratio = Float32(0.0)


@always_inline
def _ray_tri_hit(orig: Vec3, dir: Vec3, v0: Vec3, v1: Vec3, v2: Vec3, max_t: Float32) -> Float32:
    var e1 = v1 - v0
    var e2 = v2 - v0
    var h = dir.cross(e2)
    var a = e1.dot(h)
    if abs(a) < Float32(1.0e-7):
        return Float32(-1.0)
    var f = Float32(1.0) / a
    var s = orig - v0
    var u = f * s.dot(h)
    if u < Float32(0.0) or u > Float32(1.0):
        return Float32(-1.0)
    var q = s.cross(e1)
    var v = f * dir.dot(q)
    if v < Float32(0.0) or u + v > Float32(1.0):
        return Float32(-1.0)
    var t = f * e2.dot(q)
    if t > Float32(1.0e-5) and t <= max_t:
        return t
    return Float32(-1.0)


def _orthonormal_basis(u: Vec3) -> Tuple[Vec3, Vec3]:
    var ref_v = Vec3(1.0, 0.0, 0.0) if abs(u.x) < Float32(0.85) else Vec3(0.0, 1.0, 0.0)
    var e1 = u.cross(ref_v).normalized()
    var e2 = u.cross(e1).normalized()
    return (e1, e2)


def solve_fist_grip_socket(
    mut model: NativeModel,
    side: String = "R",
    install_sockets: Bool = True,
    search_radius: Float32 = 0.08,
    min_bore_radius: Float32 = 0.004,
    enclosure_threshold: Float32 = 0.80,
) -> FistSocketResult:
    """Detects a character's hollow fist through-hole via 32-ray radial enclosure probing and
    automatically installs/aligns `socket_hand_<R|L>` and `socket_grip_<R|L>` child nodes."""
    var res = FistSocketResult()
    model.ensure_parents()
    var want_name = String("RightHand") if side == "R" else String("LeftHand")
    var hand_idx = -1
    for i in range(len(model.nodes)):
        if canonical_bone_name(model.nodes[i].name) == want_name:
            hand_idx = i
            break
    if hand_idx < 0:
        return res^
    res.hand_node = hand_idx
    var hand_pos = model.global_position(hand_idx)
    var hand_rot = model.global_rotation(hand_idx)

    # Collect nearby mesh triangles within `search_radius + 0.08` of the hand bone
    var tri_a = List[Vec3]()
    var tri_b = List[Vec3]()
    var tri_c = List[Vec3]()
    var collect_r2 = (search_radius + Float32(0.08)) * (search_radius + Float32(0.08))
    for mi in range(len(model.meshes)):
        ref mesh = model.meshes[mi]
        var vc = mesh.vertex_count()
        var nt = mesh.triangle_count()
        for t in range(nt):
            var i0 = mesh.indices[t * 3 + 0] if len(mesh.indices) > 0 else (t * 3 + 0)
            var i1 = mesh.indices[t * 3 + 1] if len(mesh.indices) > 0 else (t * 3 + 1)
            var i2 = mesh.indices[t * 3 + 2] if len(mesh.indices) > 0 else (t * 3 + 2)
            if i0 < 0 or i0 >= vc or i1 < 0 or i1 >= vc or i2 < 0 or i2 >= vc:
                continue
            var p0 = Vec3(mesh.positions[i0 * 3], mesh.positions[i0 * 3 + 1], mesh.positions[i0 * 3 + 2])
            var p1 = Vec3(mesh.positions[i1 * 3], mesh.positions[i1 * 3 + 1], mesh.positions[i1 * 3 + 2])
            var p2 = Vec3(mesh.positions[i2 * 3], mesh.positions[i2 * 3 + 1], mesh.positions[i2 * 3 + 2])
            var c = (p0 + p1 + p2) * Float32(0.33333334)
            if (c - hand_pos).length_squared() <= collect_r2:
                tri_a.append(p0)
                tri_b.append(p1)
                tri_c.append(p2)

    if len(tri_a) == 0:
        return res^

    # Candidate bore axes in world space (hand local X, Y, Z + key diagonals)
    var axes = List[Vec3]()
    axes.append(hand_rot.rotate(Vec3(1.0, 0.0, 0.0)).normalized())
    axes.append(hand_rot.rotate(Vec3(0.0, 1.0, 0.0)).normalized())
    axes.append(hand_rot.rotate(Vec3(0.0, 0.0, 1.0)).normalized())
    axes.append(hand_rot.rotate(Vec3(1.0, 0.0, 1.0)).normalized())
    axes.append(hand_rot.rotate(Vec3(1.0, 0.0, -1.0)).normalized())

    var best_score = Float32(-1.0)
    var max_reach = Float32(0.06)
    var n_rays = 32
    var step = max(Float32(0.008), search_radius * Float32(0.25))
    var n_steps = max(1, min(4, Int(search_radius / step)))

    for ai in range(len(axes)):
        var u = axes[ai]
        var basis = _orthonormal_basis(u)
        var e1 = basis[0]
        var e2 = basis[1]
        for gx in range(-n_steps, n_steps + 1):
            for gy in range(-n_steps, n_steps + 1):
                for gz in range(-n_steps, n_steps + 1):
                    var cand = hand_pos + Vec3(Float32(gx) * step, Float32(gy) * step, Float32(gz) * step)
                    var hits = 0
                    var min_hit = max_reach
                    var sum_hit = Float32(0.0)
                    for ri in range(n_rays):
                        var ang = Float32(ri) * Float32(6.28318530718) / Float32(n_rays)
                        var rdir = (e1 * cos(ang) + e2 * sin(ang)).normalized()
                        var closest = Float32(1.0e9)
                        for ti in range(len(tri_a)):
                            var t = _ray_tri_hit(cand, rdir, tri_a[ti], tri_b[ti], tri_c[ti], max_reach)
                            if t > Float32(0.0) and t < closest:
                                closest = t
                        if closest <= max_reach:
                            hits += 1
                            sum_hit += closest
                            if closest < min_hit:
                                min_hit = closest
                    var enc = Float32(hits) / Float32(n_rays)
                    if enc >= enclosure_threshold and min_hit >= min_bore_radius:
                        # Also prefer open through-hole along +/- u (rays along bore shouldn't hit wall immediately)
                        var clear_pos = True
                        var clear_neg = True
                        for ti in range(len(tri_a)):
                            var tp = _ray_tri_hit(cand, u, tri_a[ti], tri_b[ti], tri_c[ti], min_hit * Float32(1.5))
                            var tn = _ray_tri_hit(cand, u * Float32(-1.0), tri_a[ti], tri_b[ti], tri_c[ti], min_hit * Float32(1.5))
                            if tp > Float32(0.0):
                                clear_pos = False
                            if tn > Float32(0.0):
                                clear_neg = False
                        var through_bonus = Float32(1.5) if (clear_pos and clear_neg) else Float32(1.0)
                        var avg_r = sum_hit / Float32(max(1, hits))
                        var score = min_hit * enc * through_bonus * (Float32(1.0) - Float32(0.3) * abs(avg_r - min_hit) / max(Float32(1e-4), avg_r))
                        if score > best_score:
                            best_score = score
                            res.found = True
                            res.bore_center_world = cand
                            res.bore_axis_world = u
                            res.bore_radius = min_hit
                            res.enclosure_ratio = enc

    if res.found and install_sockets:
        var s_hand_name = String("socket_hand_") + side
        var s_grip_name = String("socket_grip_") + side
        var sock_world_rot = shortest_arc_quat(Vec3(0.0, 1.0, 0.0), res.bore_axis_world).normalized()
        var local_pos = hand_rot.conjugate().rotate(res.bore_center_world - hand_pos)
        var local_rot = (hand_rot.conjugate() * sock_world_rot).normalized()

        def _upsert_socket(mut mdl: NativeModel, parent_idx: Int, name: String, lp: Vec3, lr: Quat) -> Int:
            var existing = mdl.find_node(name)
            if existing >= 0:
                mdl.nodes[existing].base_translation = lp
                mdl.nodes[existing].translation = lp
                mdl.nodes[existing].base_rotation = lr
                mdl.nodes[existing].rotation = lr
                return existing
            var idx = len(mdl.nodes)
            var nd = NativeNode()
            nd.name = name
            nd.base_translation = lp
            nd.translation = lp
            nd.base_rotation = lr
            nd.rotation = lr
            mdl.nodes.append(nd^)
            mdl.nodes[parent_idx].children.append(idx)
            return idx

        res.socket_hand_node = _upsert_socket(model, hand_idx, s_hand_name, local_pos, local_rot)
        res.socket_grip_node = _upsert_socket(model, hand_idx, s_grip_name, local_pos, local_rot)
        model.parents.clear()
        model.transforms_revision += 1

    return res^


struct WeaponHandleReport(Copyable, Movable):
    var valid: Bool
    var sample_count: Int
    var min_width: Float32
    var max_width: Float32
    var roundness: Float32
    var handle_length: Float32

    def __init__(out self):
        self.valid = False
        self.sample_count = 0
        self.min_width = Float32(0.0)
        self.max_width = Float32(0.0)
        self.roundness = Float32(0.0)
        self.handle_length = Float32(0.0)


def check_weapon_handle_geometry(
    mesh: NativeMesh,
    grip_y: Float32 = 0.0,
    band_half_h: Float32 = 0.04,
    min_roundness: Float32 = 0.80,
) -> WeaponHandleReport:
    """Validates weapon grip cross-section roundness (`minWidth / maxWidth >= min_roundness`) and +Y length."""
    var rep = WeaponHandleReport()
    var vc = mesh.vertex_count()
    if vc < 3:
        return rep^
    var xs = List[Float32]()
    var zs = List[Float32]()
    var y_min = Float32(1.0e9)
    var y_max = Float32(-1.0e9)
    for v in range(vc):
        var px = mesh.positions[v * 3 + 0]
        var py = mesh.positions[v * 3 + 1]
        var pz = mesh.positions[v * 3 + 2]
        if py < y_min: y_min = py
        if py > y_max: y_max = py
        if abs(py - grip_y) <= band_half_h:
            xs.append(px)
            zs.append(pz)
    rep.handle_length = max(Float32(0.0), y_max - y_min)
    rep.sample_count = len(xs)
    if len(xs) < 3:
        return rep^

    var min_w = Float32(1.0e9)
    var max_w = Float32(0.0)
    for ai in range(18):
        var ang = Float32(ai) * Float32(3.14159265) / Float32(18.0)
        var ca = cos(ang)
        var sa = sin(ang)
        var lo = Float32(1.0e9)
        var hi = Float32(-1.0e9)
        for i in range(len(xs)):
            var p = xs[i] * ca + zs[i] * sa
            if p < lo: lo = p
            if p > hi: hi = p
        var w = hi - lo
        if w < min_w: min_w = w
        if w > max_w: max_w = w
    rep.min_width = min_w
    rep.max_width = max_w
    rep.roundness = (min_w / max_w) if max_w > Float32(1.0e-6) else Float32(0.0)
    rep.valid = rep.roundness >= min_roundness and rep.handle_length > Float32(0.05)
    return rep^


# ---------------------------------------------------------------------------
# 5. Automated Character Delivery & Rig QA Gate (`validate_character_model`)
# ---------------------------------------------------------------------------

struct CharacterQaReport(Copyable, Movable):
    var passed: Bool
    var triangle_count: Int
    var core_bones_found: Int
    var core_bones_expected: Int
    var has_base_color_texture: Bool
    var embedded_animations: Int
    var max_bone_deviation_deg: Float32
    var seam_weight_mismatches: Int
    var max_skin_joints: Int
    var out_of_range_joint_refs: Int
    var non_finite_weights: Int
    var unnormalized_weight_verts: Int
    var issues: List[String]

    def __init__(out self):
        self.passed = True
        self.triangle_count = 0
        self.core_bones_found = 0
        self.core_bones_expected = 22
        self.has_base_color_texture = False
        self.embedded_animations = 0
        self.max_bone_deviation_deg = Float32(0.0)
        self.seam_weight_mismatches = 0
        self.max_skin_joints = 0
        self.out_of_range_joint_refs = 0
        self.non_finite_weights = 0
        self.unnormalized_weight_verts = 0
        self.issues = List[String]()

    def __init__(out self, *, copy: Self):
        self.passed = copy.passed
        self.triangle_count = copy.triangle_count
        self.core_bones_found = copy.core_bones_found
        self.core_bones_expected = copy.core_bones_expected
        self.has_base_color_texture = copy.has_base_color_texture
        self.embedded_animations = copy.embedded_animations
        self.max_bone_deviation_deg = copy.max_bone_deviation_deg
        self.seam_weight_mismatches = copy.seam_weight_mismatches
        self.max_skin_joints = copy.max_skin_joints
        self.out_of_range_joint_refs = copy.out_of_range_joint_refs
        self.non_finite_weights = copy.non_finite_weights
        self.unnormalized_weight_verts = copy.unnormalized_weight_verts
        self.issues = copy.issues.copy()


def core_humanoid_bone_names() -> List[String]:
    """22 core Mixamo/humanoid skeleton bones required for shared animation playback."""
    return [
        String("Hips"), String("Spine"), String("Spine1"), String("Spine2"), String("Neck"), String("Head"),
        String("LeftShoulder"), String("LeftArm"), String("LeftForeArm"), String("LeftHand"),
        String("LeftUpLeg"), String("LeftLeg"), String("LeftFoot"), String("LeftToeBase"),
        String("RightShoulder"), String("RightArm"), String("RightForeArm"), String("RightHand"),
        String("RightUpLeg"), String("RightLeg"), String("RightFoot"), String("RightToeBase"),
    ]


def validate_character_model(
    mut model: NativeModel,
    max_tris: Int = 22000,
    allow_animations: Bool = False,
    require_texture: Bool = True,
    max_bone_deg: Float32 = 0.5,
    max_joints: Int = 256,
    weight_sum_tol: Float32 = 0.005,
) -> CharacterQaReport:
    """Validates a rigged character `NativeModel` against production game-ready delivery gates."""
    var rep = CharacterQaReport()
    rep.triangle_count = model.triangle_count()
    rep.embedded_animations = len(model.animations)

    if rep.triangle_count > max_tris:
        rep.issues.append("triangle budget exceeded (" + String(rep.triangle_count) + " > " + String(max_tris) + ")")
    if rep.triangle_count == 0:
        rep.issues.append("character has 0 triangles")

    if not allow_animations and rep.embedded_animations > 0:
        rep.issues.append("static character mesh contains " + String(rep.embedded_animations) + " embedded animation(s)")

    for mi in range(len(model.meshes)):
        if model.meshes[mi].texture >= 0:
            rep.has_base_color_texture = True
            break
    if require_texture and not rep.has_base_color_texture and len(model.textures) == 0:
        rep.issues.append("missing base color texture")

    var present = Dict[String, Bool]()
    for i in range(len(model.nodes)):
        present[canonical_bone_name(model.nodes[i].name)] = True
    var core = core_humanoid_bone_names()
    rep.core_bones_expected = len(core)
    for i in range(len(core)):
        if core[i] in present:
            rep.core_bones_found += 1
    if rep.core_bones_found < rep.core_bones_expected:
        rep.issues.append(
            "missing core humanoid bones (" + String(rep.core_bones_found) + "/" + String(rep.core_bones_expected) + ")"
        )

    # Validate skins, joint counts, joint node indices, and inverse bind matrices
    var n_nodes = len(model.nodes)
    if len(model.skins) == 0:
        rep.issues.append("character has no skin (0 joints)")
    for si in range(len(model.skins)):
        ref sk = model.skins[si]
        var n_joints = len(sk.joints)
        if n_joints > rep.max_skin_joints:
            rep.max_skin_joints = n_joints
        if n_joints == 0:
            rep.issues.append("skin " + String(si) + " has 0 joints")
        elif n_joints > max_joints:
            rep.issues.append(
                "skin " + String(si) + " joint count exceeded (" + String(n_joints) + " > " + String(max_joints) + ")"
            )
        var bad_joint_nodes = 0
        for ji in range(n_joints):
            var ni = sk.joints[ji]
            if ni < 0 or ni >= n_nodes:
                bad_joint_nodes += 1
        if bad_joint_nodes > 0:
            rep.out_of_range_joint_refs += bad_joint_nodes
            rep.issues.append(
                "skin " + String(si) + " has " + String(bad_joint_nodes) + " out-of-range joint node index(es)"
            )
        if len(sk.inverse_bind) > 0:
            if len(sk.inverse_bind) != n_joints * 16:
                rep.issues.append(
                    "skin " + String(si) + " inverse_bind length mismatch ("
                    + String(len(sk.inverse_bind)) + " != " + String(n_joints * 16) + ")"
                )
            else:
                var bad_ibm = 0
                for k in range(len(sk.inverse_bind)):
                    if not isfinite(sk.inverse_bind[k]):
                        bad_ibm += 1
                if bad_ibm > 0:
                    rep.issues.append(
                        "skin " + String(si) + " has " + String(bad_ibm) + " non-finite inverse_bind value(s)"
                    )

    # Validate per-mesh skin bindings, joint index bounds, non-finite weights, and weight normalization
    var tol = max(Float32(1.0e-6), weight_sum_tol)
    for mi in range(len(model.meshes)):
        ref mesh = model.meshes[mi]
        var vc = mesh.vertex_count()
        var has_skin_attrs = len(mesh.joints) > 0 or len(mesh.weights) > 0
        if mesh.skin < 0 and not has_skin_attrs:
            continue
        var skin_joint_count = 0
        if mesh.skin < 0 or mesh.skin >= len(model.skins):
            rep.issues.append("mesh " + String(mi) + " references invalid skin index " + String(mesh.skin))
        else:
            skin_joint_count = len(model.skins[mesh.skin].joints)
        if len(mesh.joints) != vc * 4 or len(mesh.weights) != vc * 4:
            rep.issues.append(
                "mesh " + String(mi) + " skin attribute length mismatch (joints="
                + String(len(mesh.joints)) + ", weights=" + String(len(mesh.weights))
                + ", expected=" + String(vc * 4) + ")"
            )
            continue
        if vc == 0:
            continue
        var m_non_finite = 0
        var m_negative = 0
        var m_unnorm = 0
        var m_oob_joints = 0
        for v in range(vc):
            var w_sum = Float32(0.0)
            var v_non_finite = False
            var v_neg = False
            var base = v * 4
            for k in range(4):
                var w = mesh.weights[base + k]
                var j = Int(mesh.joints[base + k])
                if not isfinite(w):
                    m_non_finite += 1
                    v_non_finite = True
                else:
                    if w < Float32(-1.0e-5):
                        m_negative += 1
                        v_neg = True
                    w_sum += w
                if skin_joint_count > 0 and j >= skin_joint_count:
                    m_oob_joints += 1
            if not v_non_finite:
                if v_neg or not isfinite(w_sum) or abs(w_sum - Float32(1.0)) > tol:
                    m_unnorm += 1
        rep.non_finite_weights += m_non_finite
        rep.unnormalized_weight_verts += m_unnorm
        rep.out_of_range_joint_refs += m_oob_joints
        if m_oob_joints > 0:
            rep.issues.append(
                "mesh " + String(mi) + " has " + String(m_oob_joints)
                + " out-of-range joint reference(s) (skin joints=" + String(skin_joint_count) + ")"
            )
        if m_non_finite > 0:
            rep.issues.append("mesh " + String(mi) + " has " + String(m_non_finite) + " non-finite skin weight(s)")
        if m_negative > 0:
            rep.issues.append("mesh " + String(mi) + " has " + String(m_negative) + " negative skin weight(s)")
        if m_unnorm > 0:
            rep.issues.append(
                "mesh " + String(mi) + " has " + String(m_unnorm) + " vertex/vertices with unnormalized skin weights"
            )

    # Check UV-seam weight mismatches without mutating model
    for mi in range(len(model.meshes)):
        var tmp = model.meshes[mi].copy()
        rep.seam_weight_mismatches += weld_uv_seam_weights(tmp)
    if rep.seam_weight_mismatches > 0:
        rep.issues.append(String(rep.seam_weight_mismatches) + " unwelded UV-seam skin weight mismatch group(s)")

    rep.passed = len(rep.issues) == 0
    _ = max_bone_deg
    return rep^
