"""Rigging operations shared by the `anim.*` MCP v2 tools and the Studio Rig panel (`flint.studio.rig_ops`).

Everything here works on a loaded `NativeModel` (one skin; the first skin a mesh uses):

  - `rig_skeleton`, `inspect_rig_json`: joints (name, parent, rest world position), vertices per
    joint, joints outside the mesh (ray parity), left / right asymmetry about the root's x plane.
  - `move_joint` / `rotate_joint`: moves or turns a joint in the rest pose (children kept or
    carried, clip keys kept relative to the rest pose), rebuilds every inverse bind matrix so the
    mesh does not move at rest; `reskin_with_skinner` re-weights with UniRig's skin network for the
    joints as they now are.
  - `edit_weights`: smooth / set / add / mirror / prune / normalize on a selection (sphere, box,
    vertex ids, vertices dominated by a joint), welded across seams.
  - `stretch_probe`: worst edge stretch (`skinning.edge_stretch`) over the first clip or two test poses.
  - `retarget_into`: a BVH onto any humanoid rig (`rig_bridge.bridge_retarget_full`: mixamorig,
    UniRig, Mixamo without prefix, UE mannequin, Rigify, VRM), optional in-place root, the rig's
    role map, IK quality numbers and foot slide / floor penetration from the mapped foot joints.
  - `render_rig_frame` / `render_preview`: a small CPU rasteriser (fixed framing over the whole
    clip, textures or vertex colours in linear light with smooth normals, key + fill + rim +
    hemisphere ambient, auto exposure and a soft tone curve on a grey gradient, alpha cut-outs,
    optional weight heatmap and skeleton overlay) writing PNGs.
  - `attach_prop`, `list_sockets_json`: props as mesh nodes under a `SOCKET_<name>` node that is a
    child of the bone; sockets come back as `ManifestSocket`s.
  - `rig_commit`: writes a GLB and records the write on `FlintStudioState`'s undo stack
    (`TX_FILE_EDIT`), so agent and user edits share one undo history and one `rig_revision`.

ML / asset / skinning calls go through `flint.studio.rig_bridge`.
"""
from std.collections import Dict
from std.math import abs, cos, exp, log, max, min, sin, sqrt
from flint.assets.image import write_png
from flint.assets.json_write import json_quote
from flint.anim.retarget import R_L_FOOT, R_L_TOES, R_R_FOOT, R_R_TOES
from flint.assets.model import NativeAnimation, NativeMesh, NativeModel, NativeNode, NativeSkin
from flint.core.math import Mat4, Quat, Vec3
from flint.core.transform import trs
from flint.ml.unirig_skin import UniRigSkin
from flint.platform.os import file_size, make_dirs, parent_directory, read_bytes
from flint.studio.rig_bridge import (
    bridge_encode_glb,
    bridge_load_bvh,
    bridge_load_glb,
    bridge_manifest_socket,
    bridge_refresh_centers,
    bridge_retarget_full,
    bridge_skin,
    bridge_stretch,
    bridge_unirig_reskin,
)
from flint.studio.studio_app import FlintStudioState

comptime RIG_INFLUENCES: Int = 4
comptime SOCKET_PREFIX = "SOCKET_"
comptime PROP_PREFIX = "PROP_"

comptime WEIGHT_OP_SMOOTH: Int = 0
comptime WEIGHT_OP_SET: Int = 1
comptime WEIGHT_OP_ADD: Int = 2
comptime WEIGHT_OP_MIRROR: Int = 3
comptime WEIGHT_OP_PRUNE: Int = 4
comptime WEIGHT_OP_NORMALIZE: Int = 5

comptime SEL_ALL: Int = 0
comptime SEL_SPHERE: Int = 1
comptime SEL_BOX: Int = 2
comptime SEL_IDS: Int = 3
comptime SEL_DOMINANT: Int = 4


# ============================================================================
# 0. Small helpers
# ============================================================================

def fmt_vec3_json(v: Vec3) -> String:
    return "[" + String(Float64(v.x)) + "," + String(Float64(v.y)) + "," + String(Float64(v.z)) + "]"


def mat4_inverse(m: Mat4) -> Mat4:
    """General 4x4 inverse (cofactors, column-major like `Mat4.values`); identity when singular."""
    var a = List[Float64](length=16, fill=0)
    for i in range(16):
        a[i] = Float64(m.values[i])
    var inv = List[Float64](length=16, fill=0)
    inv[0] = a[5] * a[10] * a[15] - a[5] * a[11] * a[14] - a[9] * a[6] * a[15] + a[9] * a[7] * a[14] + a[13] * a[6] * a[11] - a[13] * a[7] * a[10]
    inv[4] = -a[4] * a[10] * a[15] + a[4] * a[11] * a[14] + a[8] * a[6] * a[15] - a[8] * a[7] * a[14] - a[12] * a[6] * a[11] + a[12] * a[7] * a[10]
    inv[8] = a[4] * a[9] * a[15] - a[4] * a[11] * a[13] - a[8] * a[5] * a[15] + a[8] * a[7] * a[13] + a[12] * a[5] * a[11] - a[12] * a[7] * a[9]
    inv[12] = -a[4] * a[9] * a[14] + a[4] * a[10] * a[13] + a[8] * a[5] * a[14] - a[8] * a[6] * a[13] - a[12] * a[5] * a[10] + a[12] * a[6] * a[9]
    inv[1] = -a[1] * a[10] * a[15] + a[1] * a[11] * a[14] + a[9] * a[2] * a[15] - a[9] * a[3] * a[14] - a[13] * a[2] * a[11] + a[13] * a[3] * a[10]
    inv[5] = a[0] * a[10] * a[15] - a[0] * a[11] * a[14] - a[8] * a[2] * a[15] + a[8] * a[3] * a[14] + a[12] * a[2] * a[11] - a[12] * a[3] * a[10]
    inv[9] = -a[0] * a[9] * a[15] + a[0] * a[11] * a[13] + a[8] * a[1] * a[15] - a[8] * a[3] * a[13] - a[12] * a[1] * a[11] + a[12] * a[3] * a[9]
    inv[13] = a[0] * a[9] * a[14] - a[0] * a[10] * a[13] - a[8] * a[1] * a[14] + a[8] * a[2] * a[13] + a[12] * a[1] * a[10] - a[12] * a[2] * a[9]
    inv[2] = a[1] * a[6] * a[15] - a[1] * a[7] * a[14] - a[5] * a[2] * a[15] + a[5] * a[3] * a[14] + a[13] * a[2] * a[7] - a[13] * a[3] * a[6]
    inv[6] = -a[0] * a[6] * a[15] + a[0] * a[7] * a[14] + a[4] * a[2] * a[15] - a[4] * a[3] * a[14] - a[12] * a[2] * a[7] + a[12] * a[3] * a[6]
    inv[10] = a[0] * a[5] * a[15] - a[0] * a[7] * a[13] - a[4] * a[1] * a[15] + a[4] * a[3] * a[13] + a[12] * a[1] * a[7] - a[12] * a[3] * a[5]
    inv[14] = -a[0] * a[5] * a[14] + a[0] * a[6] * a[13] + a[4] * a[1] * a[14] - a[4] * a[2] * a[13] - a[12] * a[1] * a[6] + a[12] * a[2] * a[5]
    inv[3] = -a[1] * a[6] * a[11] + a[1] * a[7] * a[10] + a[5] * a[2] * a[11] - a[5] * a[3] * a[10] - a[9] * a[2] * a[7] + a[9] * a[3] * a[6]
    inv[7] = a[0] * a[6] * a[11] - a[0] * a[7] * a[10] - a[4] * a[2] * a[11] + a[4] * a[3] * a[10] + a[8] * a[2] * a[7] - a[8] * a[3] * a[6]
    inv[11] = -a[0] * a[5] * a[11] + a[0] * a[7] * a[9] + a[4] * a[1] * a[11] - a[4] * a[3] * a[9] - a[8] * a[1] * a[7] + a[8] * a[3] * a[5]
    inv[15] = a[0] * a[5] * a[10] - a[0] * a[6] * a[9] - a[4] * a[1] * a[10] + a[4] * a[2] * a[9] + a[8] * a[1] * a[6] - a[8] * a[2] * a[5]
    var det = a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12]
    var out = Mat4()
    if abs(det) < 1e-30:
        return out^
    for i in range(16):
        out.values[i] = Float32(inv[i] / det)
    return out^


def mat4_from_floats(src: List[Float32], offset: Int) -> Mat4:
    var m = Mat4()
    if offset + 16 <= len(src):
        for i in range(16):
            m.values[i] = src[offset + i]
    return m^


def mat4_origin(m: Mat4) -> Vec3:
    return Vec3(m.values[12], m.values[13], m.values[14])


def reset_to_rest(mut model: NativeModel):
    """Every node back to its file (base) transform."""
    for i in range(len(model.nodes)):
        model.nodes[i].translation = model.nodes[i].base_translation
        model.nodes[i].rotation = model.nodes[i].base_rotation
        model.nodes[i].scale = model.nodes[i].base_scale
    model.transforms_revision += 1


def mirror_side_name(name: String) -> String:
    """The other side's joint name ("mixamorig:LeftArm" -> "mixamorig:RightArm", "arm_L" -> "arm_R",
    "hand.l" -> "hand.r", "L_foot" -> "R_foot"); empty when the name has no side token."""
    var pairs = [
        ("Left", "Right"), ("Right", "Left"), ("left", "right"), ("right", "left"),
        ("LEFT", "RIGHT"), ("RIGHT", "LEFT"),
    ]
    for p in pairs:
        if name.find(p[0]).or_else(-1) >= 0:
            return name.replace(p[0], p[1])
    var suffixes = [("_L", "_R"), ("_R", "_L"), (".L", ".R"), (".R", ".L"), ("_l", "_r"), ("_r", "_l"), (".l", ".r"), (".r", ".l")]
    for s in suffixes:
        if name.endswith(s[0]):
            return String(name[byte = 0 : name.byte_length() - 2]) + s[1]
        var mid = name.find(s[0] + "_").or_else(-1)
        if mid >= 0:
            return name.replace(s[0] + "_", s[1] + "_")
    var prefixes = [("L_", "R_"), ("R_", "L_"), ("l_", "r_"), ("r_", "l_")]
    for s in prefixes:
        if name.startswith(s[0]):
            return s[1] + String(name[byte = 2 : name.byte_length()])
    return String("")


def _short_name(name: String) -> String:
    var c = name.find(":").or_else(-1)
    if c >= 0:
        return String(name[byte = c + 1 : name.byte_length()])
    return name


# ============================================================================
# 1. Skeleton & skinned vertex sets
# ============================================================================

struct RigSkeleton(Copyable, Movable):
    """The skin's joints: model node, parent joint (-1 root), name and rest world position."""
    var skin: Int
    var nodes: List[Int]
    var parents: List[Int]
    var names: List[String]
    var world: List[Vec3]
    var node_to_joint: List[Int]

    def __init__(out self):
        self.skin = -1
        self.nodes = List[Int]()
        self.parents = List[Int]()
        self.names = List[String]()
        self.world = List[Vec3]()
        self.node_to_joint = List[Int]()

    def count(self) -> Int:
        return len(self.nodes)

    def find(self, name: String) -> Int:
        """Exact name, then the name without a namespace ("mixamorig:"), then case-insensitive."""
        for j in range(len(self.names)):
            if self.names[j] == name:
                return j
        var short = _short_name(name)
        for j in range(len(self.names)):
            if _short_name(self.names[j]) == short:
                return j
        var low = short.lower()
        for j in range(len(self.names)):
            if _short_name(self.names[j]).lower() == low:
                return j
        return -1

    def mirror_map(self) -> List[Int]:
        """Joint -> its other-side joint (itself when it has none)."""
        var out = List[Int](capacity=len(self.names))
        for j in range(len(self.names)):
            var other = mirror_side_name(self.names[j])
            var k = -1
            if other.byte_length() > 0:
                for i in range(len(self.names)):
                    if self.names[i] == other:
                        k = i
                        break
            out.append(k if k >= 0 else j)
        return out^


def rig_skin_index(model: NativeModel) -> Int:
    for m in range(len(model.meshes)):
        var s = model.meshes[m].skin
        if s >= 0 and s < len(model.skins):
            return s
    return 0 if len(model.skins) > 0 else -1


def rig_skeleton(mut model: NativeModel) -> RigSkeleton:
    """The rest-pose skeleton of the model's (first used) skin; empty when it has none."""
    var sk = RigSkeleton()
    sk.skin = rig_skin_index(model)
    sk.node_to_joint = List[Int](length=len(model.nodes), fill=-1)
    if sk.skin < 0:
        return sk^
    reset_to_rest(model)
    model.parents = List[Int]()
    model.ensure_parents()
    var g = model.global_transforms()
    ref joints = model.skins[sk.skin].joints
    for j in range(len(joints)):
        var n = joints[j]
        sk.nodes.append(n)
        if n >= 0 and n < len(model.nodes):
            sk.node_to_joint[n] = j
            sk.names.append(model.nodes[n].name if model.nodes[n].name.byte_length() > 0 else "joint_" + String(j))
            sk.world.append(mat4_origin(g[n]))
        else:
            sk.names.append("joint_" + String(j))
            sk.world.append(Vec3())
    for j in range(len(joints)):
        var n = joints[j]
        var p = -1
        if n >= 0 and n < len(model.nodes):
            var cur = model.parents[n]
            var iteration_guard = 0
            while cur >= 0 and iteration_guard < 512:
                if sk.node_to_joint[cur] >= 0:
                    p = sk.node_to_joint[cur]
                    break
                cur = model.parents[cur]
                iteration_guard += 1
        sk.parents.append(p)
    return sk^


def mesh_node_of(model: NativeModel, mesh: Int) -> Int:
    for n in range(len(model.nodes)):
        if model.nodes[n].mesh == mesh:
            return n
        for mi in model.nodes[n].mesh_indices:
            if mi == mesh:
                return n
    return -1


def is_skinned_mesh(model: NativeModel, mesh: Int, skin: Int) -> Bool:
    ref m = model.meshes[mesh]
    return skin >= 0 and m.skin == skin and m.vertex_count() > 0 and len(m.weights) == m.vertex_count() * RIG_INFLUENCES and len(m.joints) == m.vertex_count() * RIG_INFLUENCES


def posed_vertices(mut model: NativeModel, mesh: Int) -> List[Float32]:
    """Every vertex of `mesh` in the model's current pose, 3 floats each (skinned meshes skinned,
    others moved by their node's world transform)."""
    var n = model.meshes[mesh].vertex_count()
    var out = List[Float32](length=n * 3, fill=0)
    var s = model.meshes[mesh].skin
    if s >= 0 and s < len(model.skins) and len(model.meshes[mesh].weights) == n * RIG_INFLUENCES:
        var sk = bridge_skin(model, mesh)
        for v in range(n):
            out[3 * v] = sk[8 * v]
            out[3 * v + 1] = sk[8 * v + 1]
            out[3 * v + 2] = sk[8 * v + 2]
        return out^
    var node = mesh_node_of(model, mesh)
    var xf = Mat4()
    if node >= 0:
        var g = model.global_transforms()
        xf = g[node].copy()
    ref p = model.meshes[mesh].positions
    for v in range(n):
        var w = xf.transform_point(Vec3(p[3 * v], p[3 * v + 1], p[3 * v + 2]))
        out[3 * v] = w.x
        out[3 * v + 1] = w.y
        out[3 * v + 2] = w.z
    return out^


def posed_vertices_normals(mut model: NativeModel, mesh: Int, mut pos: List[Float32], mut nrm: List[Float32]):
    """`posed_vertices` plus a unit normal per vertex (3 floats each; empty when the mesh has no
    normals): skinned for skinned meshes, else turned by the node's world transform."""
    var n = model.meshes[mesh].vertex_count()
    var s = model.meshes[mesh].skin
    pos = List[Float32](length=n * 3, fill=0)
    nrm = List[Float32]()
    var has_n = len(model.meshes[mesh].normals) >= n * 3
    if s >= 0 and s < len(model.skins) and len(model.meshes[mesh].weights) == n * RIG_INFLUENCES:
        var sk = bridge_skin(model, mesh)
        if has_n:
            nrm = List[Float32](length=n * 3, fill=0)
        for v in range(n):
            pos[3 * v] = sk[8 * v]
            pos[3 * v + 1] = sk[8 * v + 1]
            pos[3 * v + 2] = sk[8 * v + 2]
            if has_n:
                var q = Vec3(sk[8 * v + 4], sk[8 * v + 5], sk[8 * v + 6]).normalized()
                nrm[3 * v] = q.x
                nrm[3 * v + 1] = q.y
                nrm[3 * v + 2] = q.z
        return
    pos = posed_vertices(model, mesh)
    if has_n:
        var node = mesh_node_of(model, mesh)
        var xf = Mat4()
        if node >= 0:
            var g = model.global_transforms()
            xf = g[node].copy()
        nrm = List[Float32](length=n * 3, fill=0)
        ref src = model.meshes[mesh].normals
        for v in range(n):
            var d = Vec3(
                xf.values[0] * src[3 * v] + xf.values[4] * src[3 * v + 1] + xf.values[8] * src[3 * v + 2],
                xf.values[1] * src[3 * v] + xf.values[5] * src[3 * v + 1] + xf.values[9] * src[3 * v + 2],
                xf.values[2] * src[3 * v] + xf.values[6] * src[3 * v + 1] + xf.values[10] * src[3 * v + 2],
            ).normalized()
            nrm[3 * v] = d.x
            nrm[3 * v + 1] = d.y
            nrm[3 * v + 2] = d.z


struct RigMeshSet(Movable):
    """All meshes bound to the skin, concatenated: rest world positions and triangles in global
    vertex numbers (`offsets[k]` is mesh `meshes[k]`'s first vertex)."""
    var meshes: List[Int]
    var offsets: List[Int]
    var rest: List[Float32]
    var faces: List[Int]

    def __init__(out self):
        self.meshes = List[Int]()
        self.offsets = List[Int]()
        self.rest = List[Float32]()
        self.faces = List[Int]()

    def count(self) -> Int:
        return len(self.rest) // 3

    def pos(self, v: Int) -> Vec3:
        return Vec3(self.rest[3 * v], self.rest[3 * v + 1], self.rest[3 * v + 2])

    def locate(self, v: Int) -> Tuple[Int, Int]:
        """(mesh, local vertex) of a global vertex."""
        var k = len(self.offsets) - 1
        while k > 0 and self.offsets[k] > v:
            k -= 1
        return (self.meshes[k], v - self.offsets[k])


def gather_skinned(mut model: NativeModel, skin: Int) -> RigMeshSet:
    var set = RigMeshSet()
    reset_to_rest(model)
    for m in range(len(model.meshes)):
        if not is_skinned_mesh(model, m, skin):
            continue
        var base = set.count()
        set.meshes.append(m)
        set.offsets.append(base)
        var p = posed_vertices(model, m)
        for x in p:
            set.rest.append(x)
        for i in model.meshes[m].indices:
            set.faces.append(base + i)
    return set^


def _dominant(model: NativeModel, mesh: Int, v: Int) -> Tuple[Int, Float32]:
    var best = -1
    var bw = Float32(0)
    ref m = model.meshes[mesh]
    for s in range(RIG_INFLUENCES):
        var w = m.weights[v * RIG_INFLUENCES + s]
        if w > bw:
            bw = w
            best = Int(m.joints[v * RIG_INFLUENCES + s])
    return (best, bw)


def _weight_of(model: NativeModel, mesh: Int, v: Int, joint: Int) -> Float32:
    ref m = model.meshes[mesh]
    var t = Float32(0)
    for s in range(RIG_INFLUENCES):
        if Int(m.joints[v * RIG_INFLUENCES + s]) == joint:
            t += m.weights[v * RIG_INFLUENCES + s]
    return t


# ============================================================================
# 2. Inspection
# ============================================================================

def _ray_tri(o: Vec3, d: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Bool:
    var e1 = b - a
    var e2 = c - a
    var p = d.cross(e2)
    var det = e1.dot(p)
    if abs(det) < Float32(1e-12):
        return False
    var inv = Float32(1.0) / det
    var t = o - a
    var u = t.dot(p) * inv
    if u < 0 or u > 1:
        return False
    var q = t.cross(e1)
    var v = d.dot(q) * inv
    if v < 0 or u + v > 1:
        return False
    return e2.dot(q) * inv > Float32(1e-7)


def point_inside_mesh(set: RigMeshSet, p: Vec3) -> Bool:
    """Ray parity along three skewed directions, majority vote (copes with small holes)."""
    var dirs = [Vec3(1.0, 0.0123, 0.0071), Vec3(0.0093, 1.0, 0.0151), Vec3(0.0117, 0.0057, 1.0)]
    var votes = 0
    for d in dirs:
        var hits = 0
        for f in range(0, len(set.faces) - 2, 3):
            if _ray_tri(p, d, set.pos(set.faces[f]), set.pos(set.faces[f + 1]), set.pos(set.faces[f + 2])):
                hits += 1
        if hits % 2 == 1:
            votes += 1
    return votes >= 2


def inspect_rig_json(mut model: NativeModel) -> String:
    """JSON report: joints, vertices per joint, unweighted vertices, joints outside the mesh,
    left / right asymmetry (mirror plane x = root joint x)."""
    var sk = rig_skeleton(model)
    if sk.count() == 0:
        return String('{"ok":false,"error":"the model has no skin"}')
    var set = gather_skinned(model, sk.skin)
    var dom = List[Int](length=sk.count(), fill=0)
    var unweighted = 0
    for k in range(len(set.meshes)):
        var m = set.meshes[k]
        for v in range(model.meshes[m].vertex_count()):
            var t = Float32(0)
            for s in range(RIG_INFLUENCES):
                t += model.meshes[m].weights[v * RIG_INFLUENCES + s]
            if t < Float32(1e-4):
                unweighted += 1
                continue
            var d = _dominant(model, m, v)
            if d[0] >= 0 and d[0] < sk.count():
                dom[d[0]] += 1
    var joints = String("[")
    var outside = String("[")
    var n_out = 0
    for j in range(sk.count()):
        if j > 0:
            joints += ","
        var inside = point_inside_mesh(set, sk.world[j]) if len(set.faces) > 0 else True
        if not inside:
            if n_out > 0:
                outside += ","
            outside += json_quote(sk.names[j])
            n_out += 1
        joints += (
            '{"index":' + String(j) + ',"name":' + json_quote(sk.names[j])
            + ',"parent":' + String(sk.parents[j])
            + ',"parent_name":' + (json_quote(sk.names[sk.parents[j]]) if sk.parents[j] >= 0 else String("null"))
            + ',"pos":' + fmt_vec3_json(sk.world[j]) + ',"verts":' + String(dom[j])
            + ',"inside":' + ("true" if inside else "false") + "}"
        )
    joints += "]"
    outside += "]"
    var root = 0
    for j in range(sk.count()):
        if sk.parents[j] < 0:
            root = j
            break
    var cx = sk.world[root].x
    var mirror = sk.mirror_map()
    var pairs = String("[")
    var n_pairs = 0
    var worst = Float32(0)
    var total = Float32(0)
    for j in range(sk.count()):
        var o = mirror[j]
        if o == j or o < j:
            continue
        var pl = sk.world[j]
        var pr = sk.world[o]
        var mirrored = Vec3(Float32(2.0) * cx - pr.x, pr.y, pr.z)
        var err = (pl - mirrored).length()
        worst = max(worst, err)
        total += err
        if n_pairs > 0:
            pairs += ","
        pairs += '{"a":' + json_quote(sk.names[j]) + ',"b":' + json_quote(sk.names[o]) + ',"error":' + String(Float64(err)) + "}"
        n_pairs += 1
    pairs += "]"
    var mean = total / Float32(max(1, n_pairs))
    return (
        '{"ok":true,"joint_count":' + String(sk.count()) + ',"vertex_count":' + String(set.count())
        + ',"meshes":' + String(len(set.meshes)) + ',"unweighted_verts":' + String(unweighted)
        + ',"joints":' + joints + ',"joints_outside_mesh":' + outside
        + ',"asymmetry":{"plane_x":' + String(Float64(cx)) + ',"pairs":' + pairs
        + ',"max":' + String(Float64(worst)) + ',"mean":' + String(Float64(mean)) + "}}"
    )


def count_unweighted(model: NativeModel, skin: Int) -> Int:
    var n = 0
    for m in range(len(model.meshes)):
        if not is_skinned_mesh(model, m, skin):
            continue
        for v in range(model.meshes[m].vertex_count()):
            var t = Float32(0)
            for s in range(RIG_INFLUENCES):
                t += model.meshes[m].weights[v * RIG_INFLUENCES + s]
            if t < Float32(1e-4):
                n += 1
    return n


# ============================================================================
# 3. Stretch probe
# ============================================================================

struct StretchReport(Copyable, ImplicitlyCopyable, Movable):
    var worst: Float32
    var stretched: Int
    var squashed: Int
    var edges: Int
    var poses: Int

    def __init__(out self):
        self.worst = 0
        self.stretched = 0
        self.squashed = 0
        self.edges = 0
        self.poses = 0

    def json(self) -> String:
        return (
            '{"worst":' + String(Float64(self.worst)) + ',"stretched_edges":' + String(self.stretched)
            + ',"squashed_edges":' + String(self.squashed) + ',"edges":' + String(self.edges)
            + ',"poses":' + String(self.poses) + "}"
        )


def _measure_pose(mut model: NativeModel, skin: Int, mut rep: StretchReport):
    for m in range(len(model.meshes)):
        if not is_skinned_mesh(model, m, skin):
            continue
        var sk = bridge_skin(model, m)
        var s = bridge_stretch(model, m, sk)
        rep.worst = max(rep.worst, s.worst)
        rep.stretched += s.stretched
        rep.squashed += s.squashed
        rep.edges = max(rep.edges, s.edges)
    rep.poses += 1


def stretch_probe(mut model: NativeModel, max_samples: Int = 6) -> StretchReport:
    """Worst edge stretch over the first clip (up to `max_samples` times) or, without clips,
    two test poses (every joint bent 35 degrees about its local X, then Z)."""
    var rep = StretchReport()
    var skin = rig_skin_index(model)
    if skin < 0:
        return rep
    if len(model.animations) > 0 and model.animations[0].duration > 0:
        var d = model.animations[0].duration
        var n = max(2, max_samples)
        for i in range(n):
            model.sample_clip(0, d * Float32(i) / Float32(n - 1))
            _measure_pose(model, skin, rep)
    else:
        var axes = [Vec3(1, 0, 0), Vec3(0, 0, 1)]
        for ax in axes:
            reset_to_rest(model)
            var q = Quat.from_axis_angle(ax, Float32(0.61))
            for j in model.skins[skin].joints:
                if j >= 0 and j < len(model.nodes):
                    model.nodes[j].rotation = model.nodes[j].base_rotation.multiply(q).normalized()
            model.transforms_revision += 1
            _measure_pose(model, skin, rep)
    reset_to_rest(model)
    return rep


# ============================================================================
# 4. Joint editing
# ============================================================================

def _ensure_ibm(mut model: NativeModel, skin: Int):
    var n = len(model.skins[skin].joints)
    if len(model.skins[skin].inverse_bind) < n * 16:
        var g = model.global_transforms()
        model.skins[skin].inverse_bind = List[Float32](capacity=n * 16)
        for j in range(n):
            var node = model.skins[skin].joints[j]
            var inv = mat4_inverse(g[node]) if node >= 0 and node < len(g) else Mat4()
            for c in range(16):
                model.skins[skin].inverse_bind.append(inv.values[c])


def _shift_translation_channels(mut model: NativeModel, node: Int, delta: Vec3):
    for a in range(len(model.animations)):
        for c in range(len(model.animations[a].channels)):
            if model.animations[a].channels[c].node == node and model.animations[a].channels[c].path == 0:
                var vals = len(model.animations[a].channels[c].values) // 3
                for k in range(vals):
                    model.animations[a].channels[c].values[3 * k] += delta.x
                    model.animations[a].channels[c].values[3 * k + 1] += delta.y
                    model.animations[a].channels[c].values[3 * k + 2] += delta.z


def move_joint(mut model: NativeModel, joint_name: String, target: Vec3, keep_children: Bool) raises -> Vec3:
    """Moves a skin joint to `target` (rest world position). `keep_children` leaves the child
    nodes where they are (their local offsets absorb the move); otherwise they move with it.
    Inverse binds are rebuilt so that, at rest, every vertex stays where it was
    (`ibm' = inverse(G') * G * ibm`). Translation keys of the moved nodes shift with them.
    Returns the joint's old position."""
    var sk = rig_skeleton(model)
    if sk.count() == 0:
        raise Error("move_joint: the model has no skin")
    var j = sk.find(joint_name)
    if j < 0:
        raise Error("move_joint: no joint named " + joint_name)
    var skin = sk.skin
    _ensure_ibm(model, skin)
    var g_old = model.global_transforms()
    var bind = List[Mat4]()
    for k in range(sk.count()):
        var node = sk.nodes[k]
        var ib = mat4_from_floats(model.skins[skin].inverse_bind, k * 16)
        bind.append(g_old[node].multiply(ib) if node >= 0 and node < len(g_old) else ib^)
    var node = sk.nodes[j]
    var old_pos = mat4_origin(g_old[node])
    var parent = model.parents[node]
    var parent_g = g_old[parent].copy() if parent >= 0 else Mat4()
    var new_local = mat4_inverse(parent_g).transform_point(target)
    if model.nodes[node].has_matrix:
        model.nodes[node].matrix.values[12] = new_local.x
        model.nodes[node].matrix.values[13] = new_local.y
        model.nodes[node].matrix.values[14] = new_local.z
    var dl = new_local - model.nodes[node].base_translation
    model.nodes[node].base_translation = new_local
    model.nodes[node].translation = new_local
    _shift_translation_channels(model, node, dl)
    model.transforms_revision += 1
    if keep_children:
        var g_mid = model.global_transforms()
        var inv_n = mat4_inverse(g_mid[node])
        var kids = model.nodes[node].children.copy()
        for c in kids:
            if c < 0 or c >= len(model.nodes):
                continue
            var keep = inv_n.transform_point(mat4_origin(g_old[c]))
            var dc = keep - model.nodes[c].base_translation
            model.nodes[c].base_translation = keep
            model.nodes[c].translation = keep
            if model.nodes[c].has_matrix:
                model.nodes[c].matrix.values[12] = keep.x
                model.nodes[c].matrix.values[13] = keep.y
                model.nodes[c].matrix.values[14] = keep.z
            _shift_translation_channels(model, c, dc)
        model.transforms_revision += 1
    var g_new = model.global_transforms()
    for k in range(sk.count()):
        var nk = sk.nodes[k]
        if nk < 0 or nk >= len(g_new):
            continue
        var ib2 = mat4_inverse(g_new[nk]).multiply(bind[k])
        for c in range(16):
            model.skins[skin].inverse_bind[k * 16 + c] = ib2.values[c]
    return old_pos


def mat4_rotation(m: Mat4) -> Quat:
    """The rotation of a column-major affine matrix (columns normalised, so scale is dropped)."""
    var c0 = Vec3(m.values[0], m.values[1], m.values[2])
    var c1 = Vec3(m.values[4], m.values[5], m.values[6])
    c0 = c0.normalized() if c0.length() > Float32(1e-8) else Vec3(1, 0, 0)
    c1 = c1.normalized() if c1.length() > Float32(1e-8) else Vec3(0, 1, 0)
    var c2 = c0.cross(c1).normalized()
    c1 = c2.cross(c0).normalized()
    var tr = c0.x + c1.y + c2.z
    var q: Quat
    if tr > 0:
        var s = sqrt(tr + 1) * 2
        q = Quat((c1.z - c2.y) / s, (c2.x - c0.z) / s, (c0.y - c1.x) / s, Float32(0.25) * s)
    elif c0.x > c1.y and c0.x > c2.z:
        var s = sqrt(1 + c0.x - c1.y - c2.z) * 2
        q = Quat(Float32(0.25) * s, (c1.x + c0.y) / s, (c2.x + c0.z) / s, (c1.z - c2.y) / s)
    elif c1.y > c2.z:
        var s = sqrt(1 + c1.y - c0.x - c2.z) * 2
        q = Quat((c1.x + c0.y) / s, Float32(0.25) * s, (c2.y + c1.z) / s, (c2.x - c0.z) / s)
    else:
        var s = sqrt(1 + c2.z - c0.x - c1.y) * 2
        q = Quat((c2.x + c0.z) / s, (c2.y + c1.z) / s, Float32(0.25) * s, (c0.y - c1.x) / s)
    return q.normalized()


def joint_world_rotation(mut model: NativeModel, joint_name: String) raises -> Quat:
    """A skin joint's rest-pose world rotation."""
    var sk = rig_skeleton(model)
    var j = sk.find(joint_name)
    if j < 0:
        raise Error("no joint named " + joint_name)
    var g = model.global_transforms()
    return mat4_rotation(g[sk.nodes[j]])


def _rotate_channels(mut model: NativeModel, node: Int, path: Int, q: Quat, post: Bool):
    """Rotation keys (`path` 1) of `node`: key * q (`post`) or q * key; translation keys (`path` 0):
    q applied to each vector. Linear in the values, so cubic-spline tangents are handled too."""
    for a in range(len(model.animations)):
        for c in range(len(model.animations[a].channels)):
            if model.animations[a].channels[c].node != node or model.animations[a].channels[c].path != path:
                continue
            ref vals = model.animations[a].channels[c].values
            if path == 1:
                for k in range(len(vals) // 4):
                    var key = Quat(vals[4 * k], vals[4 * k + 1], vals[4 * k + 2], vals[4 * k + 3])
                    var r = key.multiply(q) if post else q.multiply(key)
                    vals[4 * k] = r.x
                    vals[4 * k + 1] = r.y
                    vals[4 * k + 2] = r.z
                    vals[4 * k + 3] = r.w
            elif path == 0:
                for k in range(len(vals) // 3):
                    var v = q.rotate(Vec3(vals[3 * k], vals[3 * k + 1], vals[3 * k + 2]))
                    vals[3 * k] = v.x
                    vals[3 * k + 1] = v.y
                    vals[3 * k + 2] = v.z


def rotate_joint(mut model: NativeModel, joint_name: String, delta_world: Quat, keep_children: Bool) raises -> Quat:
    """Turns a skin joint in the rest pose by `delta_world` (a world-space rotation about the
    joint). The joint's local rotation becomes `R * L` with `L = Rg^-1 * delta * Rg` (`Rg` its rest
    world rotation). `keep_children` leaves the child nodes where they are (their local transforms
    absorb `L^-1`: only the joint's frame turns, e.g. a bone-roll fix); otherwise the chain swings
    with it. Rotation keys of the joint become `key * L` (and the kept children's keys `L^-1 * key`),
    so clips keep their motion relative to the rest pose. Inverse binds are rebuilt like
    `move_joint` (`ibm' = inverse(G') * G * ibm`), so at rest the mesh does not move.
    Returns the joint's new local rest rotation."""
    var sk = rig_skeleton(model)
    if sk.count() == 0:
        raise Error("rotate_joint: the model has no skin")
    var j = sk.find(joint_name)
    if j < 0:
        raise Error("rotate_joint: no joint named " + joint_name)
    var skin = sk.skin
    _ensure_ibm(model, skin)
    var g_old = model.global_transforms()
    var bind = List[Mat4]()
    for k in range(sk.count()):
        var nk = sk.nodes[k]
        var ib = mat4_from_floats(model.skins[skin].inverse_bind, k * 16)
        bind.append(g_old[nk].multiply(ib) if nk >= 0 and nk < len(g_old) else ib^)
    var node = sk.nodes[j]
    var rg = mat4_rotation(g_old[node])
    var d = delta_world.normalized()
    var l = rg.inverse().multiply(d).multiply(rg).normalized()
    var l_inv = l.inverse()
    var new_rot = model.nodes[node].base_rotation.multiply(l).normalized()
    if model.nodes[node].has_matrix:
        model.nodes[node].matrix = model.nodes[node].matrix.multiply(l.to_mat4())
    model.nodes[node].base_rotation = new_rot
    model.nodes[node].rotation = new_rot
    _rotate_channels(model, node, 1, l, True)
    if keep_children:
        var kids = model.nodes[node].children.copy()
        for c in kids:
            if c < 0 or c >= len(model.nodes):
                continue
            var t = l_inv.rotate(model.nodes[c].base_translation)
            var r = l_inv.multiply(model.nodes[c].base_rotation).normalized()
            model.nodes[c].base_translation = t
            model.nodes[c].translation = t
            model.nodes[c].base_rotation = r
            model.nodes[c].rotation = r
            if model.nodes[c].has_matrix:
                model.nodes[c].matrix = l_inv.to_mat4().multiply(model.nodes[c].matrix)
            _rotate_channels(model, c, 0, l_inv, False)
            _rotate_channels(model, c, 1, l_inv, False)
    model.transforms_revision += 1
    var g_new = model.global_transforms()
    for k in range(sk.count()):
        var nk = sk.nodes[k]
        if nk < 0 or nk >= len(g_new):
            continue
        var ib2 = mat4_inverse(g_new[nk]).multiply(bind[k])
        for c in range(16):
            model.skins[skin].inverse_bind[k * 16 + c] = ib2.values[c]
    return new_rot


def set_dense_weights(mut model: NativeModel, set: RigMeshSet, dense: List[Float32], joints: Int):
    """Dense [V, J] weights (V = the set's vertices) -> the four largest per vertex, renormalised."""
    for k in range(len(set.meshes)):
        var m = set.meshes[k]
        var base = set.offsets[k]
        for v in range(model.meshes[m].vertex_count()):
            var best = List[Int](length=RIG_INFLUENCES, fill=-1)
            var row = (base + v) * joints
            for jj in range(joints):
                var w = dense[row + jj]
                if w <= 0:
                    continue
                var slot = RIG_INFLUENCES
                while slot > 0 and (best[slot - 1] < 0 or dense[row + best[slot - 1]] < w):
                    slot -= 1
                if slot < RIG_INFLUENCES:
                    var q = RIG_INFLUENCES - 1
                    while q > slot:
                        best[q] = best[q - 1]
                        q -= 1
                    best[slot] = jj
            var tot = Float32(0)
            for s in range(RIG_INFLUENCES):
                if best[s] >= 0:
                    tot += dense[row + best[s]]
            for s in range(RIG_INFLUENCES):
                var e = v * RIG_INFLUENCES + s
                if best[s] >= 0 and tot > 0:
                    model.meshes[m].joints[e] = UInt16(best[s])
                    model.meshes[m].weights[e] = dense[row + best[s]] / tot
                else:
                    model.meshes[m].joints[e] = 0
                    model.meshes[m].weights[e] = Float32(1.0) if (s == 0 and tot <= 0) else Float32(0.0)
        bridge_refresh_centers(model.meshes[m])


def reskin_with_skinner(mut model: NativeModel, mut skinner: UniRigSkin, seed: UInt64 = 0) raises -> Int:
    """Re-weights every skinned mesh with UniRig's skin network for the skeleton as it is now.
    Returns the number of vertices weighted."""
    var sk = rig_skeleton(model)
    if sk.count() == 0:
        raise Error("reskin: the model has no skin")
    var set = gather_skinned(model, sk.skin)
    if set.count() == 0:
        raise Error("reskin: no skinned vertices")
    var dense = bridge_unirig_reskin(skinner, set.rest, set.faces, sk.world, sk.parents, seed)
    if len(dense) != set.count() * sk.count():
        raise Error("reskin: the skinner returned " + String(len(dense)) + " weights for " + String(set.count()) + " x " + String(sk.count()))
    set_dense_weights(model, set, dense, sk.count())
    return set.count()


# ============================================================================
# 5. Weight editing
# ============================================================================

struct WeightEdit(Copyable, Movable):
    var op: Int
    var joint: String
    var selection: Int
    var center: Vec3
    var radius: Float32
    var box_min: Vec3
    var box_max: Vec3
    var ids: List[Int]
    var dominant_joint: String
    var strength: Float32
    var iterations: Int
    var falloff: Bool
    var from_left: Bool

    def __init__(out self):
        self.op = WEIGHT_OP_NORMALIZE
        self.joint = String()
        self.selection = SEL_ALL
        self.center = Vec3()
        self.radius = Float32(0.1)
        self.box_min = Vec3()
        self.box_max = Vec3()
        self.ids = List[Int]()
        self.dominant_joint = String()
        self.strength = Float32(0.5)
        self.iterations = 1
        self.falloff = True
        self.from_left = True


def weight_op_from_name(name: String) -> Int:
    if name == "smooth":
        return WEIGHT_OP_SMOOTH
    if name == "set":
        return WEIGHT_OP_SET
    if name == "add":
        return WEIGHT_OP_ADD
    if name == "mirror":
        return WEIGHT_OP_MIRROR
    if name == "prune":
        return WEIGHT_OP_PRUNE
    if name == "normalize":
        return WEIGHT_OP_NORMALIZE
    return -1


struct WeightEditReport(Copyable, Movable):
    var changed: Int
    var selected: Int
    var before: StretchReport
    var after: StretchReport

    def __init__(out self):
        self.changed = 0
        self.selected = 0
        self.before = StretchReport()
        self.after = StretchReport()


struct _Sparse(Copyable, Movable):
    """A small sparse weight vector (joint, weight)."""
    var j: List[Int]
    var w: List[Float32]

    def __init__(out self):
        self.j = List[Int]()
        self.w = List[Float32]()

    def add(mut self, joint: Int, weight: Float32):
        for i in range(len(self.j)):
            if self.j[i] == joint:
                self.w[i] += weight
                return
        self.j.append(joint)
        self.w.append(weight)

    def get(self, joint: Int) -> Float32:
        for i in range(len(self.j)):
            if self.j[i] == joint:
                return self.w[i]
        return 0


def _read_sparse(model: NativeModel, mesh: Int, v: Int) -> _Sparse:
    var s = _Sparse()
    for k in range(RIG_INFLUENCES):
        var w = model.meshes[mesh].weights[v * RIG_INFLUENCES + k]
        if w > 0:
            s.add(Int(model.meshes[mesh].joints[v * RIG_INFLUENCES + k]), w)
    return s^


def _write_sparse(mut model: NativeModel, mesh: Int, v: Int, s: _Sparse, fallback_joint: Int) -> Bool:
    """Keeps the four largest, renormalises, writes; returns whether anything changed."""
    var order = List[Int]()
    for i in range(len(s.j)):
        if s.w[i] > Float32(1e-6):
            order.append(i)
    # selection sort descending (tiny lists)
    for a in range(len(order)):
        var best = a
        for b in range(a + 1, len(order)):
            if s.w[order[b]] > s.w[order[best]]:
                best = b
        if best != a:
            var t = order[a]
            order[a] = order[best]
            order[best] = t
    var keep = min(RIG_INFLUENCES, len(order))
    var tot = Float32(0)
    for i in range(keep):
        tot += s.w[order[i]]
    var nj = List[UInt16](length=RIG_INFLUENCES, fill=0)
    var nw = List[Float32](length=RIG_INFLUENCES, fill=0)
    if keep == 0 or tot <= 0:
        nj[0] = UInt16(max(0, fallback_joint))
        nw[0] = 1
    else:
        for i in range(keep):
            nj[i] = UInt16(s.j[order[i]])
            nw[i] = s.w[order[i]] / tot
    var changed = False
    for k in range(RIG_INFLUENCES):
        var e = v * RIG_INFLUENCES + k
        if abs(model.meshes[mesh].weights[e] - nw[k]) > Float32(1e-6) or (nw[k] > 0 and model.meshes[mesh].joints[e] != nj[k]):
            changed = True
        model.meshes[mesh].joints[e] = nj[k]
        model.meshes[mesh].weights[e] = nw[k]
    return changed


struct _Weld(Movable):
    """Coincident vertices share one id (weights are kept equal across UV seams); CSR neighbours."""
    var canon: List[Int]
    var nbr_start: List[Int]
    var nbr: List[Int]

    def __init__(out self):
        self.canon = List[Int]()
        self.nbr_start = List[Int]()
        self.nbr = List[Int]()


def _quant_key(p: Vec3) -> Int:
    var x = Int(p.x * Float32(1.0e5))
    var y = Int(p.y * Float32(1.0e5))
    var z = Int(p.z * Float32(1.0e5))
    return (x * 73856093) ^ (y * 19349663) ^ (z * 83492791)


def _build_weld(set: RigMeshSet) -> _Weld:
    var w = _Weld()
    var n = set.count()
    w.canon = List[Int](length=n, fill=0)
    var seen = Dict[Int, Int]()
    for v in range(n):
        var key = _quant_key(set.pos(v))
        var got = seen.get(key)
        if got:
            var c = got.value()
            if (set.pos(c) - set.pos(v)).length() < Float32(1e-5):
                w.canon[v] = c
                continue
        w.canon[v] = v
        seen[key] = v
    var deg = List[Int](length=n + 1, fill=0)
    for f in range(0, len(set.faces) - 2, 3):
        for e in range(3):
            var a = w.canon[set.faces[f + e]]
            deg[a] += 2
    w.nbr_start = List[Int](length=n + 1, fill=0)
    for v in range(n):
        w.nbr_start[v + 1] = w.nbr_start[v] + deg[v]
    w.nbr = List[Int](length=w.nbr_start[n], fill=-1)
    var fill = List[Int](length=n, fill=0)
    for f in range(0, len(set.faces) - 2, 3):
        for e in range(3):
            var a = w.canon[set.faces[f + e]]
            var b = w.canon[set.faces[f + (e + 1) % 3]]
            var c = w.canon[set.faces[f + (e + 2) % 3]]
            w.nbr[w.nbr_start[a] + fill[a]] = b
            fill[a] += 1
            w.nbr[w.nbr_start[a] + fill[a]] = c
            fill[a] += 1
    return w^


def _selection_factor(edit: WeightEdit, sk: RigSkeleton, set: RigMeshSet, model: NativeModel, gv: Int, dom_joint: Int) -> Float32:
    if edit.selection == SEL_ALL:
        return 1
    if edit.selection == SEL_SPHERE:
        var d = (set.pos(gv) - edit.center).length()
        if d >= edit.radius:
            return 0
        if not edit.falloff:
            return 1
        var t = d / max(Float32(1e-6), edit.radius)
        var u = Float32(1.0) - t * t
        return u * u
    if edit.selection == SEL_BOX:
        var p = set.pos(gv)
        if p.x >= edit.box_min.x and p.x <= edit.box_max.x and p.y >= edit.box_min.y and p.y <= edit.box_max.y and p.z >= edit.box_min.z and p.z <= edit.box_max.z:
            return 1
        return 0
    if edit.selection == SEL_DOMINANT:
        var loc = set.locate(gv)
        var d = _dominant(model, loc[0], loc[1])
        return 1 if d[0] == dom_joint and dom_joint >= 0 else 0
    return 0


def edit_weights(mut model: NativeModel, edit: WeightEdit, measure: Bool = True) raises -> WeightEditReport:
    """Applies one weight edit to every skinned mesh; see `WeightEdit` for the selection.
    smooth: blend each selected vertex towards its neighbours' average (`strength`, `iterations`);
    set: lerp the joint's weight to `strength` by the selection factor; add: add `strength`
    (negative subtracts) times the factor; mirror: copy weights from the left (+X) side to the
    right (or `from_left=False` the other way) with left / right joints swapped; prune: drop
    influences under `strength`; normalize: rows sum to one (unweighted vertices go to the
    nearest joint). Coincident vertices end up with identical weights."""
    var rep = WeightEditReport()
    var sk = rig_skeleton(model)
    if sk.count() == 0:
        raise Error("edit_weights: the model has no skin")
    var joint = -1
    if edit.joint.byte_length() > 0:
        joint = sk.find(edit.joint)
        if joint < 0:
            raise Error("edit_weights: no joint named " + edit.joint)
    if (edit.op == WEIGHT_OP_SET or edit.op == WEIGHT_OP_ADD) and joint < 0:
        raise Error("edit_weights: set / add need a joint")
    var dom_joint = -1
    if edit.selection == SEL_DOMINANT:
        dom_joint = sk.find(edit.dominant_joint if edit.dominant_joint.byte_length() > 0 else edit.joint)
        if dom_joint < 0:
            raise Error("edit_weights: no joint named " + edit.dominant_joint)
    if measure:
        rep.before = stretch_probe(model)
    var set = gather_skinned(model, sk.skin)
    var n = set.count()
    if n == 0:
        raise Error("edit_weights: no skinned vertices")
    var factor = List[Float32](length=n, fill=0)
    if edit.selection == SEL_IDS:
        for i in edit.ids:
            if i >= 0 and i < n:
                factor[i] = 1
    else:
        for v in range(n):
            factor[v] = _selection_factor(edit, sk, set, model, v, dom_joint)
    for v in range(n):
        if factor[v] > 0:
            rep.selected += 1
    var weld = _build_weld(set)
    var changed = List[Bool](length=n, fill=False)
    var root = 0
    for j in range(sk.count()):
        if sk.parents[j] < 0:
            root = j
            break

    if edit.op == WEIGHT_OP_SMOOTH:
        var s = max(Float32(0), min(Float32(1), edit.strength))
        for _ in range(max(1, min(64, edit.iterations))):
            var cur = List[_Sparse](capacity=n)
            for v in range(n):
                var loc = set.locate(v)
                cur.append(_read_sparse(model, loc[0], loc[1]))
            for v in range(n):
                var f = factor[v] * s
                if f <= 0 or weld.canon[v] != v:
                    continue
                var avg = _Sparse()
                var cnt = 0
                for k in range(weld.nbr_start[v], weld.nbr_start[v + 1]):
                    var u = weld.nbr[k]
                    if u < 0:
                        continue
                    for q in range(len(cur[u].j)):
                        avg.add(cur[u].j[q], cur[u].w[q])
                    cnt += 1
                if cnt == 0:
                    continue
                var out = _Sparse()
                for q in range(len(cur[v].j)):
                    out.add(cur[v].j[q], cur[v].w[q] * (Float32(1.0) - f))
                for q in range(len(avg.j)):
                    out.add(avg.j[q], avg.w[q] * f / Float32(cnt))
                var loc = set.locate(v)
                if _write_sparse(model, loc[0], loc[1], out, root):
                    changed[v] = True
    elif edit.op == WEIGHT_OP_SET or edit.op == WEIGHT_OP_ADD:
        for v in range(n):
            var f = factor[v]
            if f <= 0 or weld.canon[v] != v:
                continue
            var loc = set.locate(v)
            var cur = _read_sparse(model, loc[0], loc[1])
            var wj = cur.get(joint)
            var target: Float32
            if edit.op == WEIGHT_OP_SET:
                target = wj + (max(Float32(0), min(Float32(1), edit.strength)) - wj) * f
            else:
                target = max(Float32(0), min(Float32(1), wj + edit.strength * f))
            var others = Float32(0)
            for q in range(len(cur.j)):
                if cur.j[q] != joint:
                    others += cur.w[q]
            var out = _Sparse()
            if others > Float32(1e-6):
                var scale = (Float32(1.0) - target) / others
                for q in range(len(cur.j)):
                    if cur.j[q] != joint:
                        out.add(cur.j[q], cur.w[q] * scale)
            elif target < Float32(1.0):
                var p = sk.parents[joint]
                out.add(p if p >= 0 else root, Float32(1.0) - target)
            if target > 0:
                out.add(joint, target)
            if _write_sparse(model, loc[0], loc[1], out, root):
                changed[v] = True
    elif edit.op == WEIGHT_OP_MIRROR:
        var mirror = sk.mirror_map()
        var root_x = sk.world[root].x
        var eps = Float32(1e-4)
        # grid over source-side vertices
        var cell = Float32(0.02)
        var grid = Dict[Int, List[Int]]()
        for v in range(n):
            var p = set.pos(v)
            var src_side = (p.x - root_x > eps) if edit.from_left else (p.x - root_x < -eps)
            if not src_side:
                continue
            var key = _cell_key(p, cell)
            var got = grid.get(key)
            if got:
                var l = got.value().copy()
                l.append(v)
                grid[key] = l^
            else:
                grid[key] = [v]
        var snapshot = List[_Sparse](capacity=n)
        for v in range(n):
            var loc = set.locate(v)
            snapshot.append(_read_sparse(model, loc[0], loc[1]))
        for v in range(n):
            if factor[v] <= 0:
                continue
            var p = set.pos(v)
            var dst_side = (p.x - root_x < -eps) if edit.from_left else (p.x - root_x > eps)
            if not dst_side:
                continue
            var m = Vec3(Float32(2.0) * root_x - p.x, p.y, p.z)
            var best = -1
            var bd = Float32(1e30)
            var cx = Int((m.x / cell) // 1) if m.x >= 0 else Int(m.x / cell) - 1
            var cy = Int((m.y / cell) // 1) if m.y >= 0 else Int(m.y / cell) - 1
            var cz = Int((m.z / cell) // 1) if m.z >= 0 else Int(m.z / cell) - 1
            for dx in range(-1, 2):
                for dy in range(-1, 2):
                    for dz in range(-1, 2):
                        var got = grid.get(_ikey(cx + dx, cy + dy, cz + dz))
                        if got:
                            for u in got.value():
                                var d = (set.pos(u) - m).length()
                                if d < bd:
                                    bd = d
                                    best = u
            if best < 0:
                continue
            var out = _Sparse()
            ref src = snapshot[best]
            for q in range(len(src.j)):
                var jj = src.j[q]
                out.add(mirror[jj] if jj >= 0 and jj < len(mirror) else jj, src.w[q])
            var loc = set.locate(v)
            if _write_sparse(model, loc[0], loc[1], out, root):
                changed[v] = True
    elif edit.op == WEIGHT_OP_PRUNE:
        var limit = max(Float32(0), edit.strength)
        for v in range(n):
            if factor[v] <= 0 or weld.canon[v] != v:
                continue
            var loc = set.locate(v)
            var cur = _read_sparse(model, loc[0], loc[1])
            var out = _Sparse()
            var bestj = -1
            var bestw = Float32(-1)
            for q in range(len(cur.j)):
                if cur.w[q] > bestw:
                    bestw = cur.w[q]
                    bestj = cur.j[q]
                if cur.w[q] >= limit:
                    out.add(cur.j[q], cur.w[q])
            if len(out.j) == 0 and bestj >= 0:
                out.add(bestj, 1)
            if _write_sparse(model, loc[0], loc[1], out, root):
                changed[v] = True
    elif edit.op == WEIGHT_OP_NORMALIZE:
        for v in range(n):
            if factor[v] <= 0 or weld.canon[v] != v:
                continue
            var loc = set.locate(v)
            var cur = _read_sparse(model, loc[0], loc[1])
            var near = root
            var tot = Float32(0)
            for q in range(len(cur.j)):
                tot += cur.w[q]
            if tot <= Float32(1e-6):
                var bd = Float32(1e30)
                for j in range(sk.count()):
                    var d = (sk.world[j] - set.pos(v)).length()
                    if d < bd:
                        bd = d
                        near = j
            if _write_sparse(model, loc[0], loc[1], cur, near):
                changed[v] = True
    else:
        raise Error("edit_weights: unknown op")

    # coincident vertices copy their canonical vertex
    for v in range(n):
        var c = weld.canon[v]
        if c == v:
            continue
        var lc = set.locate(c)
        var lv = set.locate(v)
        var s = _read_sparse(model, lc[0], lc[1])
        if _write_sparse(model, lv[0], lv[1], s, root):
            changed[v] = True
    for v in range(n):
        if changed[v]:
            rep.changed += 1
    for m in set.meshes:
        bridge_refresh_centers(model.meshes[m])
    if measure:
        rep.after = stretch_probe(model)
    return rep^


def _ikey(x: Int, y: Int, z: Int) -> Int:
    return (x * 73856093) ^ (y * 19349663) ^ (z * 83492791)


def _cell_key(p: Vec3, cell: Float32) -> Int:
    var x = Int(p.x / cell) if p.x >= 0 else Int(p.x / cell) - 1
    var y = Int(p.y / cell) if p.y >= 0 else Int(p.y / cell) - 1
    var z = Int(p.z / cell) if p.z >= 0 else Int(p.z / cell) - 1
    return _ikey(x, y, z)


# ============================================================================
# 6. Retargeting
# ============================================================================

struct RetargetReport(Copyable, Movable):
    var animation: Int
    var frames: Int
    var duration: Float32
    var foot_slide_cm: Float32
    var contact_frames: Int
    var penetration_cm: Float32
    var feet_found: Bool
    var left_foot: Int          # nodes measured by `foot_metrics` (toes, else foot; -1 = find by name)
    var right_foot: Int
    var role_map: String        # `flint.anim.retarget.role_map_json` of the rig ("" when not retargeted)
    var ik_skate: Float32       # `retarget_ik.RetargetReport` quality numbers (m/s, m, degrees)
    var ik_planted_slide: Float32
    var ik_planted_slide_source: Float32
    var ik_penetration_max: Float32
    var ik_jerk_ratio: Float32
    var ik_knee_jump: Float32
    var ik_direction_error: Float32
    var lock_phases: Int

    def __init__(out self):
        self.animation = -1
        self.frames = 0
        self.duration = 0
        self.foot_slide_cm = 0
        self.contact_frames = 0
        self.penetration_cm = 0
        self.feet_found = False
        self.left_foot = -1
        self.right_foot = -1
        self.role_map = ""
        self.ik_skate = 0
        self.ik_planted_slide = 0
        self.ik_planted_slide_source = 0
        self.ik_penetration_max = 0
        self.ik_jerk_ratio = 0
        self.ik_knee_jump = 0
        self.ik_direction_error = 0
        self.lock_phases = 0

    def quality_json(self) -> String:
        return (
            '{"skate":' + String(Float64(self.ik_skate)) + ',"planted_slide":' + String(Float64(self.ik_planted_slide))
            + ',"planted_slide_source":' + String(Float64(self.ik_planted_slide_source))
            + ',"penetration_max":' + String(Float64(self.ik_penetration_max)) + ',"jerk_ratio":' + String(Float64(self.ik_jerk_ratio))
            + ',"knee_jump_max":' + String(Float64(self.ik_knee_jump)) + ',"direction_error_mean":'
            + String(Float64(self.ik_direction_error)) + ',"lock_phases":' + String(self.lock_phases) + "}"
        )


def _find_node_suffix(model: NativeModel, names: List[String]) -> Int:
    for want in names:
        for n in range(len(model.nodes)):
            if _short_name(model.nodes[n].name) == want:
                return n
    return -1


def foot_metrics(mut model: NativeModel, anim: Int, mut rep: RetargetReport):
    """Foot slide (horizontal travel of a foot joint while it is within 1 cm of its lowest height,
    summed over both feet; a wider band counts swing frames of feet that plant at the true floor) and floor penetration (deepest a foot joint goes below its rest height),
    sampled at every key time of the clip."""
    var left = rep.left_foot
    var right = rep.right_foot
    if left < 0 or right < 0:
        left = _find_node_suffix(model, ["LeftToeBase", "LeftToe", "LeftFoot", "foot.L", "foot_l", "LeftAnkle"])
        right = _find_node_suffix(model, ["RightToeBase", "RightToe", "RightFoot", "foot.R", "foot_r", "RightAnkle"])
    if left < 0 or right < 0:
        return
    rep.feet_found = True
    reset_to_rest(model)
    var g0 = model.global_transforms()
    var rest_y = [mat4_origin(g0[left]).y, mat4_origin(g0[right]).y]
    var feet = [left, right]
    var nf = max(2, rep.frames)
    var pos = List[List[Vec3]]()
    pos.append(List[Vec3]())
    pos.append(List[Vec3]())
    for fi in range(nf):
        var t = rep.duration * Float32(fi) / Float32(nf - 1)
        model.sample_clip(anim, t)
        var g = model.global_transforms()
        for k in range(2):
            pos[k].append(mat4_origin(g[feet[k]]))
    var slide = Float32(0)
    var contacts = 0
    var pen = Float32(0)
    for k in range(2):
        var low = Float32(1e30)
        for p in pos[k]:
            low = min(low, p.y)
            pen = max(pen, rest_y[k] - p.y)
        for fi in range(1, nf):
            var a = pos[k][fi - 1]
            var b = pos[k][fi]
            if a.y < low + Float32(0.01) and b.y < low + Float32(0.01):
                var dx = b.x - a.x
                var dz = b.z - a.z
                slide += sqrt(dx * dx + dz * dz)
                contacts += 1
    rep.foot_slide_cm = slide * Float32(100.0)
    rep.contact_frames = contacts
    rep.penetration_cm = max(Float32(0), pen) * Float32(100.0)
    reset_to_rest(model)


def retarget_into(mut model: NativeModel, bvh_path: String, name: String, in_place: Bool) raises -> RetargetReport:
    """Retargets a BVH (SOMA / MotionBricks / GEM-X or Mixamo-named) onto a humanoid rig - a
    `mixamorig:` rig or any other (UniRig `bone_N`, Mixamo without prefix, UE mannequin, Rigify
    `DEF-`, VRM; roles from names, then topology) - and stores it as animation `name` (replacing
    one of the same name). `in_place` pins the root's horizontal path to its first frame. The
    report carries the rig's role map and the IK quality numbers."""
    var clip = bridge_load_bvh(bvh_path)
    var out = bridge_retarget_full(clip, model, name)
    var anim = out.anim.copy()
    var rep = RetargetReport()
    rep.role_map = out.role_map
    rep.ik_skate = out.report.skate
    rep.ik_planted_slide = out.report.planted_slide
    rep.ik_planted_slide_source = out.report.planted_slide_source
    rep.ik_penetration_max = out.report.penetration_max
    rep.ik_jerk_ratio = out.report.jerk_ratio
    rep.ik_knee_jump = out.report.knee_jump_max
    rep.ik_direction_error = out.report.direction_error_mean
    rep.lock_phases = out.result.lock_phases
    ref tm = out.result.target_map
    ref tsk = out.result.clip.skeleton
    for side in range(2):
        var j = tm.joint[R_L_TOES if side == 0 else R_R_TOES]
        if j < 0:
            j = tm.joint[R_L_FOOT if side == 0 else R_R_FOOT]
        var nd = tsk.node_of_joint[j] if j >= 0 else -1
        if side == 0:
            rep.left_foot = nd
        else:
            rep.right_foot = nd
    if in_place:
        for c in range(len(anim.channels)):
            if anim.channels[c].path != 0:
                continue
            var nv = len(anim.channels[c].values) // 3
            if nv == 0:
                continue
            var x0 = anim.channels[c].values[0]
            var z0 = anim.channels[c].values[2]
            for k in range(nv):
                anim.channels[c].values[3 * k] = x0
                anim.channels[c].values[3 * k + 2] = z0
    rep.duration = anim.duration
    rep.frames = len(anim.channels[0].times) if len(anim.channels) > 0 else 0
    var slot = -1
    for a in range(len(model.animations)):
        if model.animations[a].name == name:
            slot = a
    if slot >= 0:
        model.animations[slot] = anim^
    else:
        model.animations.append(anim^)
        slot = len(model.animations) - 1
    rep.animation = slot
    foot_metrics(model, slot, rep)
    return rep^


def find_animation(model: NativeModel, name: String) -> Int:
    if name.byte_length() == 0:
        return 0 if len(model.animations) > 0 else -1
    for a in range(len(model.animations)):
        if model.animations[a].name == name:
            return a
    return -1


# ============================================================================
# 7. CPU preview rendering
# ============================================================================

struct PreviewCamera(Copyable, Movable):
    """Orthographic orbit framing a fixed box (so a whole clip shares one camera)."""
    var center: Vec3
    var radius: Float32
    var yaw: Float32
    var pitch: Float32

    def __init__(out self, center: Vec3 = Vec3(), radius: Float32 = 1, yaw_deg: Float32 = 0, pitch_deg: Float32 = 8):
        self.center = center
        self.radius = max(Float32(1e-4), radius)
        self.yaw = yaw_deg * Float32(0.017453292519943295)
        self.pitch = pitch_deg * Float32(0.017453292519943295)

    def view(self, p: Vec3) -> Vec3:
        var x = p.x - self.center.x
        var y = p.y - self.center.y
        var z = p.z - self.center.z
        var cy = cos(self.yaw)
        var sy = sin(self.yaw)
        var x1 = x * cy + z * sy
        var z1 = -x * sy + z * cy
        var cp = cos(self.pitch)
        var sp = sin(self.pitch)
        return Vec3(x1, y * cp - z1 * sp, y * sp + z1 * cp)


@always_inline
def _channel(p: UInt32, c: Int) -> Float32:
    return Float32(Int((p >> UInt32(16 - 8 * c)) & 255))


def _heat(w: Float32) -> Tuple[Float32, Float32, Float32]:
    """Weight 0..1 -> blue, cyan, green, yellow, red."""
    var t = max(Float32(0), min(Float32(1), w))
    var r = max(Float32(0), min(Float32(1), Float32(4.0) * t - Float32(2.0)))
    var g = max(Float32(0), min(Float32(1), Float32(2.0) - abs(Float32(4.0) * t - Float32(2.0))))
    var b = max(Float32(0), min(Float32(1), Float32(2.0) - Float32(4.0) * t))
    if t < Float32(0.002):
        return (Float32(40), Float32(48), Float32(110))
    return (r * 255, g * 255, b * 255)


def _blit_line(mut img: List[UInt32], size: Int, x0: Float32, y0: Float32, x1: Float32, y1: Float32, col: UInt32, thick: Int):
    var steps = Int(max(abs(x1 - x0), abs(y1 - y0))) + 1
    for i in range(steps + 1):
        var t = Float32(i) / Float32(max(1, steps))
        var x = Int(x0 + (x1 - x0) * t)
        var y = Int(y0 + (y1 - y0) * t)
        for dy in range(-thick // 2, thick // 2 + 1):
            for dx in range(-thick // 2, thick // 2 + 1):
                var px = x + dx
                var py = y + dy
                if px >= 0 and py >= 0 and px < size and py < size:
                    img[py * size + px] = col


def _blit_dot(mut img: List[UInt32], size: Int, cx: Float32, cy: Float32, r: Int, col: UInt32):
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy > r * r:
                continue
            var px = Int(cx) + dx
            var py = Int(cy) + dy
            if px >= 0 and py >= 0 and px < size and py < size:
                img[py * size + px] = col


def preview_camera_for(mut model: NativeModel, anim: Int, times: List[Float32], yaw_deg: Float32, pitch_deg: Float32) -> PreviewCamera:
    """Frames the rest-pose bounds swept along the root joint's path over `times`."""
    reset_to_rest(model)
    var lo = Vec3(Float32(1e30), Float32(1e30), Float32(1e30))
    var hi = Vec3(Float32(-1e30), Float32(-1e30), Float32(-1e30))
    for m in range(len(model.meshes)):
        var p = posed_vertices(model, m)
        for i in range(len(p) // 3):
            lo = Vec3(min(lo.x, p[3 * i]), min(lo.y, p[3 * i + 1]), min(lo.z, p[3 * i + 2]))
            hi = Vec3(max(hi.x, p[3 * i]), max(hi.y, p[3 * i + 1]), max(hi.z, p[3 * i + 2]))
    if lo.x > hi.x:
        return PreviewCamera()
    var sk = rig_skeleton(model)
    var root_node = -1
    for j in range(sk.count()):
        if sk.parents[j] < 0:
            root_node = sk.nodes[j]
            break
    if anim >= 0 and root_node >= 0:
        reset_to_rest(model)
        var g0 = model.global_transforms()
        var r0 = mat4_origin(g0[root_node])
        var dlo = Vec3()
        var dhi = Vec3()
        for t in times:
            model.sample_clip(anim, t)
            var g = model.global_transforms()
            var d = mat4_origin(g[root_node]) - r0
            dlo = Vec3(min(dlo.x, d.x), min(dlo.y, d.y), min(dlo.z, d.z))
            dhi = Vec3(max(dhi.x, d.x), max(dhi.y, d.y), max(dhi.z, d.z))
        lo = lo + dlo
        hi = hi + dhi
        reset_to_rest(model)
    var c = (lo + hi) * Float32(0.5)
    return PreviewCamera(c, (hi - lo).length() * Float32(0.5) * Float32(1.08), yaw_deg, pitch_deg)


@always_inline
def _srgb_to_lin(c: Float32) -> Float32:
    """0..255 sRGB -> linear 0..1 (2.2 power approximation)."""
    var x = max(Float32(0), c) / 255
    return x * x * (Float32(0.8) + Float32(0.2) * x) if x < 1 else Float32(1)


@always_inline
def _lin_to_srgb8(x: Float32) -> Int:
    var c = max(Float32(0), min(Float32(1), x))
    return Int(min(Float32(255), (c ** Float32(1.0 / 2.2)) * Float32(255) + Float32(0.5)))


# Preview lights in view space (x right, y up, z toward the camera): a warm key from upper left,
# a cool fill from the right, a rim from behind and a sky / ground hemisphere ambient.
comptime PREVIEW_KEY_GAIN: Float32 = 2.2
comptime PREVIEW_FILL_GAIN: Float32 = 0.75
comptime PREVIEW_RIM_GAIN: Float32 = 0.35
comptime PREVIEW_SKY: Float32 = 0.55
comptime PREVIEW_GROUND: Float32 = 0.25
comptime PREVIEW_EXPOSURE_TARGET: Float32 = 0.18   # linear mid-grey the lit mesh is exposed to
comptime PREVIEW_EXPOSURE_MAX: Float32 = 4.0


def preview_background(size: Int) -> List[UInt32]:
    """The preview backdrop: a neutral grey vertical gradient (light top, darker floor), light
    enough that dark textures stand out against it."""
    var img = List[UInt32](length=size * size, fill=UInt32(0xFF000000))
    for y in range(size):
        var t = Float32(y) / Float32(max(1, size - 1))
        var c = Int(Float32(150) - Float32(58) * t)
        var b = min(255, c + 8)
        var px = UInt32(0xFF000000) | (UInt32(c) << 16) | (UInt32(c + 2) << 8) | UInt32(b)
        for x in range(size):
            img[y * size + x] = px
    return img^


def render_rig_frame(
    mut model: NativeModel,
    cam: PreviewCamera,
    size: Int,
    show_skeleton: Bool = True,
    heat_joint: Int = -1,
) -> List[UInt32]:
    """One ARGB frame of the model in its current pose (call `sample_clip` / `reset_to_rest` first):
    smooth-shaded triangles (textures, vertex colours or base colour in linear light; key + fill +
    rim + hemisphere ambient, auto-exposed to a mid-grey and tone-mapped) on a grey gradient, or a
    weight heatmap of skin joint `heat_joint`, with the skeleton (bones + joints) drawn on top."""
    var img = preview_background(size)
    var depth = List[Float32](length=size * size, fill=Float32(-1e30))
    var hdr = List[Float32](length=size * size * 3, fill=0)
    var lum_sum = Float64(0)
    var lum_n = 0
    var scale = Float32(size) * Float32(0.5) / cam.radius
    var half = Float32(size) * Float32(0.5)
    var key = Vec3(-0.45, 0.62, 0.64).normalized()
    var fill = Vec3(0.70, 0.15, 0.70).normalized()
    var skin = rig_skin_index(model)
    var heat_any = heat_joint >= 0
    for m in range(len(model.meshes)):
        var n = model.meshes[m].vertex_count()
        if n == 0:
            continue
        var ppos = List[Float32]()
        var pnrm = List[Float32]()
        posed_vertices_normals(model, m, ppos, pnrm)
        var heat = heat_joint >= 0 and is_skinned_mesh(model, m, skin)
        var heat_w = List[Float32]()
        if heat:
            heat_w = List[Float32](length=n, fill=0)
            for v in range(n):
                heat_w[v] = _weight_of(model, m, v, heat_joint)
        ref mesh = model.meshes[m]
        var has_color = len(mesh.colors) >= 4 * n
        var tex = mesh.texture
        var textured = tex >= 0 and tex < len(model.textures) and len(mesh.texcoords) >= 2 * n and model.textures[tex].width > 0
        var smooth = len(pnrm) == 3 * n
        var alpha_tested = mesh.alpha_mode != 0
        var sx = List[Float32](capacity=n)
        var sy = List[Float32](capacity=n)
        var sz = List[Float32](capacity=n)
        var vv = List[Vec3](capacity=n)
        var vn = List[Vec3](capacity=n if smooth else 0)
        var origin = cam.view(Vec3())
        for v in range(n):
            var q = cam.view(Vec3(ppos[3 * v], ppos[3 * v + 1], ppos[3 * v + 2]))
            vv.append(q)
            sx.append(half + q.x * scale)
            sy.append(half - q.y * scale)
            sz.append(q.z)
            if smooth:
                vn.append(cam.view(Vec3(pnrm[3 * v], pnrm[3 * v + 1], pnrm[3 * v + 2])) - origin)
        var base_r = _srgb_to_lin(_channel(mesh.base_color, 0))
        var base_g = _srgb_to_lin(_channel(mesh.base_color, 1))
        var base_b = _srgb_to_lin(_channel(mesh.base_color, 2))
        for f in range(0, len(mesh.indices) - 2, 3):
            var a = mesh.indices[f]
            var b = mesh.indices[f + 1]
            var c = mesh.indices[f + 2]
            var fnrm = (vv[b] - vv[a]).cross(vv[c] - vv[a])
            var fl = fnrm.length()
            if fl <= 0:
                continue
            fnrm = fnrm * (Float32(1.0) / fl)
            # albedo (linear) per corner
            var r: Float32 = 0
            var g: Float32 = 0
            var bl: Float32 = 0
            if heat:
                var hc = _heat((heat_w[a] + heat_w[b] + heat_w[c]) / 3)
                r = _srgb_to_lin(hc[0])
                g = _srgb_to_lin(hc[1])
                bl = _srgb_to_lin(hc[2])
            elif has_color and not textured:
                for k in [a, b, c]:
                    r += _srgb_to_lin(Float32(Int(mesh.colors[4 * k])))
                    g += _srgb_to_lin(Float32(Int(mesh.colors[4 * k + 1])))
                    bl += _srgb_to_lin(Float32(Int(mesh.colors[4 * k + 2])))
                r /= 3
                g /= 3
                bl /= 3
            else:
                r = base_r
                g = base_g
                bl = base_b
            var x0 = max(0, Int(min(sx[a], min(sx[b], sx[c]))))
            var x1 = min(size - 1, Int(max(sx[a], max(sx[b], sx[c]))) + 1)
            var y0 = max(0, Int(min(sy[a], min(sy[b], sy[c]))))
            var y1 = min(size - 1, Int(max(sy[a], max(sy[b], sy[c]))) + 1)
            var den = (sy[b] - sy[c]) * (sx[a] - sx[c]) + (sx[c] - sx[b]) * (sy[a] - sy[c])
            if den == 0:
                continue
            for py in range(y0, y1 + 1):
                for px in range(x0, x1 + 1):
                    var fx = Float32(px) + 0.5
                    var fy = Float32(py) + 0.5
                    var w0 = ((sy[b] - sy[c]) * (fx - sx[c]) + (sx[c] - sx[b]) * (fy - sy[c])) / den
                    var w1 = ((sy[c] - sy[a]) * (fx - sx[c]) + (sx[a] - sx[c]) * (fy - sy[c])) / den
                    var w2 = 1 - w0 - w1
                    if w0 < -1e-4 or w1 < -1e-4 or w2 < -1e-4:
                        continue
                    var z = w0 * sz[a] + w1 * sz[b] + w2 * sz[c]
                    var k = py * size + px
                    if z <= depth[k]:
                        continue
                    var nrm = fnrm
                    if smooth:
                        var sn = vn[a] * w0 + vn[b] * w1 + vn[c] * w2
                        if sn.length() > Float32(1e-6):
                            nrm = sn.normalized()
                    if nrm.z < 0:      # double-sided: light the side facing the camera
                        nrm = nrm * Float32(-1)
                    var cr = r
                    var cg = g
                    var cb = bl
                    if textured and not heat:
                        var u = w0 * mesh.texcoords[2 * a] + w1 * mesh.texcoords[2 * b] + w2 * mesh.texcoords[2 * c]
                        var tv = w0 * mesh.texcoords[2 * a + 1] + w1 * mesh.texcoords[2 * b + 1] + w2 * mesh.texcoords[2 * c + 1]
                        ref t = model.textures[tex]
                        var u_wrap = u - Float32(Int(u)) if u >= 0 else u - Float32(Int(u)) + 1
                        var v_wrap = tv - Float32(Int(tv)) if tv >= 0 else tv - Float32(Int(tv)) + 1
                        var tx = min(t.width - 1, max(0, Int(u_wrap * Float32(t.width))))
                        var ty = min(t.height - 1, max(0, Int(v_wrap * Float32(t.height))))
                        var texel = t.pixels[ty * t.width + tx]
                        if alpha_tested and (texel >> 24) < UInt32(128):
                            continue    # cut-out texel (hair cards, straps): leave what is behind
                        cr = _srgb_to_lin(_channel(texel, 0)) * r
                        cg = _srgb_to_lin(_channel(texel, 1)) * g
                        cb = _srgb_to_lin(_channel(texel, 2)) * bl
                    depth[k] = z
                    var lit: Float32
                    if heat:
                        lit = Float32(0.55) + Float32(0.45) * max(Float32(0), nrm.dot(key))
                    else:
                        var hemi = PREVIEW_GROUND + (PREVIEW_SKY - PREVIEW_GROUND) * (Float32(0.5) + Float32(0.5) * nrm.y)
                        var rim = Float32(1) - max(Float32(0), nrm.z)
                        lit = hemi + PREVIEW_KEY_GAIN * max(Float32(0), nrm.dot(key)) + PREVIEW_FILL_GAIN * max(Float32(0), nrm.dot(fill))
                        lit += PREVIEW_RIM_GAIN * rim * rim * rim
                    hdr[3 * k] = cr * lit
                    hdr[3 * k + 1] = cg * lit
                    hdr[3 * k + 2] = cb * lit
    # auto exposure over the covered pixels (log average), then a soft shoulder tone curve
    for k in range(size * size):
        if depth[k] > Float32(-1e29):
            var l = Float32(0.2126) * hdr[3 * k] + Float32(0.7152) * hdr[3 * k + 1] + Float32(0.0722) * hdr[3 * k + 2]
            lum_sum += log(Float64(max(Float32(1e-4), l)))
            lum_n += 1
    var gain = Float32(1)
    if lum_n > 0 and not heat_any:
        var avg = Float32(exp(lum_sum / Float64(lum_n)))
        gain = max(Float32(0.6), min(PREVIEW_EXPOSURE_MAX, PREVIEW_EXPOSURE_TARGET / max(Float32(1e-4), avg)))
    for k in range(size * size):
        if depth[k] <= Float32(-1e29):
            continue
        var pix = UInt32(0xFF000000)
        for ch in range(3):
            var x = hdr[3 * k + ch] * gain
            var tm = x * (Float32(1) + x / Float32(9)) / (Float32(1) + x)   # Reinhard, white point 3
            pix |= UInt32(_lin_to_srgb8(tm)) << UInt32(16 - 8 * ch)
        img[k] = pix
    if show_skeleton:
        var sk_nodes = List[Int]()
        if skin >= 0:
            sk_nodes = model.skins[skin].joints.copy()
        model.parents = List[Int]()
        model.ensure_parents()
        var g = model.global_transforms()
        var is_joint = List[Bool](length=len(model.nodes), fill=False)
        for nnode in sk_nodes:
            if nnode >= 0 and nnode < len(is_joint):
                is_joint[nnode] = True
        for nnode in sk_nodes:
            if nnode < 0 or nnode >= len(model.nodes):
                continue
            var q = cam.view(mat4_origin(g[nnode]))
            var p = model.parents[nnode]
            if p >= 0 and is_joint[p]:
                var qp = cam.view(mat4_origin(g[p]))
                _blit_line(img, size, half + qp.x * scale, half - qp.y * scale, half + q.x * scale, half - q.y * scale, UInt32(0xFFFFC24A), 1)
        for nnode in sk_nodes:
            if nnode < 0 or nnode >= len(model.nodes):
                continue
            var q = cam.view(mat4_origin(g[nnode]))
            var col = UInt32(0xFFFF5A36) if nnode == (model.skins[skin].joints[heat_joint] if heat_joint >= 0 and heat_joint < len(sk_nodes) else -1) else UInt32(0xFFF2F5FA)
            _blit_dot(img, size, half + q.x * scale, half - q.y * scale, max(1, size // 256), col)
    return img^


def render_preview(
    mut model: NativeModel,
    anim: Int,
    times: List[Float32],
    size: Int,
    yaw_deg: Float32,
    out_dir: String,
    prefix: String = "frame",
    show_skeleton: Bool = True,
    heat_joint: Int = -1,
    pitch_deg: Float32 = 8,
) raises -> List[String]:
    """PNG per time (`<out_dir>/<prefix>_NNN.png`) plus a contact sheet (`<prefix>_sheet.png`,
    up to 8 per row), all with one camera. `anim < 0` renders the rest pose once."""
    if size < 32 or size > 2048:
        raise Error("preview size must be 32..2048")
    _ = make_dirs(out_dir)
    var cam = preview_camera_for(model, anim, times, yaw_deg, pitch_deg)
    var paths = List[String]()
    var frames = List[List[UInt32]]()
    var count = len(times) if anim >= 0 else 1
    for i in range(count):
        if anim >= 0:
            model.sample_clip(anim, times[i])
        else:
            reset_to_rest(model)
        var img = render_rig_frame(model, cam, size, show_skeleton, heat_joint)
        var idx = String(i)
        while idx.byte_length() < 3:
            var updated_idx = "0" + idx
            idx = updated_idx^
        var path = out_dir + "/" + prefix + "_" + idx + ".png"
        if not write_png(path, img, size, size, False):
            raise Error("cannot write " + path)
        paths.append(path)
        frames.append(img^)
    reset_to_rest(model)
    if count > 1:
        var cols = min(8, count)
        var rows = (count + cols - 1) // cols
        var tile = max(32, min(size, 1024 // cols))
        var sw = cols * tile
        var sh = rows * tile
        var sheet = List[UInt32](length=sw * sh, fill=UInt32(0xFF3A3D44))
        for i in range(count):
            var ox = (i % cols) * tile
            var oy = (i // cols) * tile
            for y in range(tile):
                for x in range(tile):
                    sheet[(oy + y) * sw + ox + x] = frames[i][(y * size // tile) * size + x * size // tile]
        var sp = out_dir + "/" + prefix + "_sheet.png"
        if write_png(sp, sheet, sw, sh, False):
            paths.append(sp)
    return paths^


# ============================================================================
# 8. Props & sockets
# ============================================================================

def _socket_matrix(node: NativeNode) -> List[Float32]:
    var m = node.local_transform()
    var out = List[Float32](capacity=16)
    for i in range(16):
        out.append(m.values[i])
    return out^


def attach_prop(
    mut model: NativeModel,
    mut prop: NativeModel,
    bone_name: String,
    socket_name: String,
    pos: Vec3,
    rot: Quat,
    scale: Vec3,
) raises -> Int:
    """Adds the prop's meshes (baked by their own node transforms, unskinned) as children of a
    `SOCKET_<socket_name>` node placed at (pos, rot, scale) in the bone's frame; the socket is
    created (or its offset updated) under the bone. Returns the socket node."""
    var bone = model.find_node(bone_name)
    if bone < 0:
        var sk = rig_skeleton(model)
        var j = sk.find(bone_name)
        if j >= 0:
            bone = sk.nodes[j]
    if bone < 0:
        raise Error("attach_prop: no bone named " + bone_name)
    if len(prop.meshes) == 0:
        raise Error("attach_prop: the prop has no meshes")
    var sname = String(SOCKET_PREFIX) + (socket_name if socket_name.byte_length() > 0 else String("prop"))
    var socket = -1
    for c in model.nodes[bone].children:
        if c >= 0 and c < len(model.nodes) and model.nodes[c].name == sname:
            socket = c
    if socket < 0:
        var sn = NativeNode()
        sn.name = sname
        model.nodes.append(sn^)
        socket = len(model.nodes) - 1
        model.nodes[bone].children.append(socket)
    model.nodes[socket].translation = pos
    model.nodes[socket].rotation = rot.normalized()
    model.nodes[socket].scale = scale
    model.nodes[socket].base_translation = pos
    model.nodes[socket].base_rotation = rot.normalized()
    model.nodes[socket].base_scale = scale
    model.nodes[socket].has_matrix = False
    var tex_base = len(model.textures)
    for t in prop.textures:
        model.textures.append(t.copy())
    var inst_mesh = List[Int]()
    var inst_xf = List[Mat4]()
    if len(prop.nodes) == 0:
        for mi in range(len(prop.meshes)):
            inst_mesh.append(mi)
            inst_xf.append(Mat4())
    else:
        reset_to_rest(prop)
        var g = prop.global_transforms()
        for n in range(len(prop.nodes)):
            var ms = prop.nodes[n].mesh_indices.copy()
            if len(ms) == 0 and prop.nodes[n].mesh >= 0:
                ms.append(prop.nodes[n].mesh)
            for mi in ms:
                if mi >= 0 and mi < len(prop.meshes):
                    inst_mesh.append(mi)
                    inst_xf.append(g[n].copy())
    var pname = socket_name if socket_name.byte_length() > 0 else String("prop")
    for k in range(len(inst_mesh)):
        var mesh = prop.meshes[inst_mesh[k]].copy()
        mesh.skin = -1
        mesh.joints = List[UInt16]()
        mesh.weights = List[Float32]()
        mesh.centers = List[Float32]()
        mesh.bounds_verts = 0
        if mesh.texture >= 0:
            mesh.texture += tex_base
        if mesh.normal_orm_texture >= 0:
            mesh.normal_orm_texture += tex_base
        if mesh.orm_texture >= 0:
            mesh.orm_texture += tex_base
        model.meshes.append(mesh^)
        var node = NativeNode()
        node.name = String(PROP_PREFIX) + pname + "_" + String(k)
        node.mesh = len(model.meshes) - 1
        node.mesh_indices.append(node.mesh)
        node.matrix = inst_xf[k].copy()
        node.has_matrix = True
        model.nodes.append(node^)
        model.nodes[socket].children.append(len(model.nodes) - 1)
    model.parents = List[Int]()
    model.topo_order = List[Int]()
    model.transforms_revision += 1
    return socket


def list_sockets_json(mut model: NativeModel) -> String:
    """`SOCKET_*` nodes: name, bone, local matrix (a `ManifestSocket`), rest world position and the
    prop nodes under them."""
    model.parents = List[Int]()
    model.ensure_parents()
    reset_to_rest(model)
    var g = model.global_transforms()
    var out = String("[")
    var count = 0
    for n in range(len(model.nodes)):
        if not model.nodes[n].name.startswith(SOCKET_PREFIX):
            continue
        var p = model.parents[n]
        var bone = model.nodes[p].name if p >= 0 else String("")
        var name = String(model.nodes[n].name[byte = String(SOCKET_PREFIX).byte_length() : model.nodes[n].name.byte_length()])
        var ms = bridge_manifest_socket(name, bone, _socket_matrix(model.nodes[n]))
        var mat = String("[")
        for i in range(16):
            if i > 0:
                mat += ","
            mat += String(Float64(ms.matrix[i]))
        mat += "]"
        var props = String("[")
        var pc = 0
        for c in model.nodes[n].children:
            if c >= 0 and c < len(model.nodes):
                if pc > 0:
                    props += ","
                props += json_quote(model.nodes[c].name)
                pc += 1
        props += "]"
        if count > 0:
            out += ","
        out += (
            '{"name":' + json_quote(ms.name) + ',"bone":' + json_quote(ms.bone) + ',"node":' + String(n)
            + ',"matrix":' + mat + ',"world_pos":' + fmt_vec3_json(mat4_origin(g[n])) + ',"props":' + props + "}"
        )
        count += 1
    out += "]"
    return '{"ok":true,"count":' + String(count) + ',"sockets":' + out + "}"


# ============================================================================
# 9. Load / commit with shared undo
# ============================================================================

def rig_load(path: String) raises -> NativeModel:
    if file_size(path) <= 0:
        raise Error("cannot read " + path)
    var m = bridge_load_glb(path)
    if len(m.meshes) == 0 and len(m.nodes) == 0:
        raise Error("not a GLB with meshes: " + path)
    return m^


def rig_commit(mut studio: FlintStudioState, path: String, mut model: NativeModel, label: String) raises -> Int:
    """Writes `model` to `path` and records the write on the Studio undo stack (`TX_FILE_EDIT`:
    the previous bytes, or "absent", and the new ones). Returns the new `rig_revision`."""
    reset_to_rest(model)
    var data = bridge_encode_glb(model)
    if len(data) == 0:
        raise Error("GLB encode failed")
    var existed = file_size(path) >= 0
    var before = read_bytes(path) if existed else List[UInt8]()
    var dir = parent_directory(path)
    if dir.byte_length() > 0 and dir != ".":
        _ = make_dirs(dir)
    if not studio.record_file_edit(path, before^, data^, existed, label):
        raise Error("cannot write " + path)
    return studio.rig_revision
