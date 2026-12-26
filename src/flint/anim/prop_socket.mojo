"""Prop sockets for rigged characters (`flint.anim.prop_socket`).

A prop (bow, sword, quiver, hat, ...) that is a separate mesh is not skinned: it hangs off one
bone as a child node, and the same placement is returned as a `ManifestSocket` (16 floats,
column major, in the bone's frame) for the runtime (`bone_socket_attachment` makes a
`BoneSocketAttachment`).

The bone is picked semantically first (`prop_bone_category`): held weapons and tools (bow,
sword, staff, ...) -> a hand, shield -> a hand (the off hand by default), quiver / backpack /
cape -> upper spine (Spine2), sheath / pouch / belt -> hips, hat / helmet / hood -> head. Within
the category the side is chosen by proximity (a bow already in the left hand stays there); with
nothing near, the dominant hand. Unknown kinds, and rigs whose bone names say nothing (UniRig's
`bone_12`), fall back to the bone nearest the prop. Names are matched loosely (Mixamo
`mixamorig:LeftHand`, `hand_l`, `Hand.L`, `l_hand`, ...).
"""

from std.math import sqrt
from flint.core.math import Vec3
from flint.core.transform import Quat, Mat4, trs, affine_inverse
from flint.assets.model import NativeModel, NativeMesh, NativeNode, NativeTexture, bake_mesh_instance
from flint.assets.manifest import ManifestSocket
from flint.anim.flanim_ecs import BoneSocketAttachment
from flint.anim.pose import decompose_trs

comptime PROP_HAND: Int = 0
comptime PROP_OFF_HAND: Int = 1
comptime PROP_BACK: Int = 2
comptime PROP_HIPS: Int = 3
comptime PROP_HEAD: Int = 4
comptime PROP_UNKNOWN: Int = -1


def prop_bone_category(kind: String) -> Int:
    """PROP_* for a prop kind (lower-case words such as "bow", "longsword", "leather quiver")."""
    var k = kind.lower()
    var hand: List[String] = ["bow", "sword", "staff", "spear", "axe", "mace", "wand", "dagger", "knife", "katana",
                              "hammer", "torch", "gun", "rifle", "pistol", "crossbow", "blade", "club", "lance",
                              "rod", "scythe", "whip", "lantern", "book", "cup", "weapon", "tool"]
    var off: List[String] = ["shield", "buckler"]
    var back: List[String] = ["quiver", "backpack", "pack", "cape", "cloak", "wing", "satchel", "bedroll", "tank"]
    var hips: List[String] = ["sheath", "scabbard", "pouch", "belt", "holster", "purse", "flask"]
    var head: List[String] = ["hat", "helmet", "helm", "crown", "hood", "mask", "glasses", "goggles", "tiara", "headband",
                              "circlet", "cap"]
    # specific words first: "sword sheath" is a sheath, "shield" is not a weapon in hand
    for w in hips:
        if w in k:
            return PROP_HIPS
    for w in back:
        if w in k:
            return PROP_BACK
    for w in off:
        if w in k:
            return PROP_OFF_HAND
    for w in head:
        if w in k:
            return PROP_HEAD
    for w in hand:
        if w in k:
            return PROP_HAND
    return PROP_UNKNOWN


def _norm(name: String) -> String:
    """Lower case, Mixamo prefix dropped, separators removed: "mixamorig:Left_Hand" -> "lefthand"."""
    var n = name.lower()
    var colon = n.find(":").or_else(-1)
    if colon >= 0:
        var tail = String(n[byte=colon + 1:])
        n = tail^
    var out = String()
    for i in range(n.byte_length()):
        var c = String(n[byte=i])
        if c != "_" and c != "." and c != " " and c != "-":
            out += c
    return out^


def bone_side(name: String) -> Int:
    """-1 left, 1 right, 0 unknown, from the usual naming conventions."""
    var n = name.lower()
    var colon = n.find(":").or_else(-1)
    if colon >= 0:
        var tail = String(n[byte=colon + 1:])
        n = tail^
    if n.startswith("left") or n.startswith("l_") or n.startswith("l.") or n.endswith("_l") or n.endswith(".l") or n.endswith("left"):
        return -1
    if n.startswith("right") or n.startswith("r_") or n.startswith("r.") or n.endswith("_r") or n.endswith(".r") or n.endswith("right"):
        return 1
    return 0


def _is_finger(n: String) -> Bool:
    for w in ["thumb", "index", "middle", "ring", "pinky", "finger"]:
        if w in n:
            return True
    return False


def category_bones(model: NativeModel, joints: List[Int], category: Int) -> List[Int]:
    """Joint nodes (from `joints`) whose names fit a PROP_* category, best name first."""
    var out = List[Int]()
    if category == PROP_HAND or category == PROP_OFF_HAND:
        for j in joints:
            var n = _norm(model.nodes[j].name)
            if ("hand" in n or "wrist" in n) and not _is_finger(n) and bone_side(model.nodes[j].name) != 0:
                out.append(j)
    elif category == PROP_BACK:
        for pref in ["spine2", "chest", "upperchest", "spine1", "spine"]:
            for j in joints:
                if _norm(model.nodes[j].name) == pref:
                    out.append(j)
            if len(out) > 0:
                return out^
    elif category == PROP_HIPS:
        for pref in ["hips", "pelvis", "root"]:
            for j in joints:
                if _norm(model.nodes[j].name) == pref:
                    out.append(j)
            if len(out) > 0:
                return out^
    elif category == PROP_HEAD:
        for j in joints:
            var n = _norm(model.nodes[j].name)
            if n == "head":
                out.append(j)
    return out^


def bind_global(mut model: NativeModel, node: Int) -> Mat4:
    """A node's model-space transform in the bind (base) pose."""
    model.ensure_parents()
    var m = Mat4()
    var cur = node
    var iteration_guard = 0
    while cur >= 0 and iteration_guard < 1024:
        ref nd = model.nodes[cur]
        var local = nd.matrix.copy() if nd.has_matrix else trs(nd.base_translation, nd.base_rotation, nd.base_scale)
        m = local.multiply(m)
        cur = model.parents[cur]
        iteration_guard += 1
    return m^


def skin_joint_nodes(model: NativeModel) -> List[Int]:
    """The joint nodes of the model's first skin (empty without one)."""
    if len(model.skins) == 0:
        return List[Int]()
    return model.skins[0].joints.copy()


def choose_prop_bone(mut model: NativeModel, kind: String, center: Vec3, dominant_right: Bool = True,
                     near_fraction: Float32 = 0.25) -> Int:
    """The joint node a prop of `kind` centred at `center` (bind space) should follow: the
    category's bones, the nearest one if it is within `near_fraction` x the skeleton height
    (else the dominant / off hand for hand props), and the nearest joint when the category
    matches nothing."""
    var joints = skin_joint_nodes(model)
    if len(joints) == 0:
        return -1
    var pos = List[Vec3]()
    var lo: Float32 = 3e38
    var hi: Float32 = -3e38
    for j in joints:
        var g = bind_global(model, j)
        var p = Vec3(g.at(0, 3), g.at(1, 3), g.at(2, 3))
        pos.append(p)
        lo = min(lo, p.y)
        hi = max(hi, p.y)
    var height = max(hi - lo, Float32(1e-6))
    var cat = prop_bone_category(kind)
    var cand = category_bones(model, joints, cat)
    if len(cand) > 0:
        var best = -1
        var bd: Float32 = 3e38
        for c in cand:
            for k in range(len(joints)):
                if joints[k] == c:
                    var d = (pos[k] - center).length()
                    if d < bd:
                        bd = d
                        best = c
        if (cat == PROP_HAND or cat == PROP_OFF_HAND) and bd > near_fraction * height:
            # nothing near: the dominant hand (weapons) or the other one (shields)
            var want = 1 if dominant_right else -1
            if cat == PROP_OFF_HAND:
                want = -want
            for c in cand:
                if bone_side(model.nodes[c].name) == want:
                    return c
        return best
    var best = joints[0]
    var bd: Float32 = 3e38
    for k in range(len(joints)):
        var d = (pos[k] - center).length()
        if d < bd:
            bd = d
            best = joints[k]
    return best


def mesh_center(prop: NativeModel) -> Vec3:
    """Bounding-box centre of every mesh vertex (meshes taken as they are)."""
    var lo = Vec3(3e38, 3e38, 3e38)
    var hi = Vec3(-3e38, -3e38, -3e38)
    for ref m in prop.meshes:
        for i in range(m.vertex_count()):
            var p = Vec3(m.positions[i * 3], m.positions[i * 3 + 1], m.positions[i * 3 + 2])
            lo = Vec3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
            hi = Vec3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
    if lo.x > hi.x:
        return Vec3()
    return (lo + hi) * Float32(0.5)


def attach_prop(mut model: NativeModel, var meshes: List[NativeMesh], bone: Int, name: String) raises -> ManifestSocket:
    """Adds `meshes` (bind / model space, unskinned) as one node `name` under joint node `bone`
    and returns the socket: the prop's pivot (its bounding-box centre) in the bone's bind frame.
    The mesh vertices are stored relative to the pivot, so the node's local matrix is the
    socket matrix."""
    if bone < 0 or bone >= len(model.nodes):
        raise Error("attach_prop: no bone node " + String(bone))
    var tmp = NativeModel()
    for ref m in meshes:
        tmp.meshes.append(m.copy())
    var pivot = mesh_center(tmp)
    var g = bind_global(model, bone)
    var local = affine_inverse(g).multiply(trs(pivot, Quat(), Vec3(1, 1, 1)))
    var node = NativeNode()
    node.name = name
    for k in range(len(meshes)):
        var m = meshes[k].copy()
        for i in range(m.vertex_count()):
            m.positions[i * 3] -= pivot.x
            m.positions[i * 3 + 1] -= pivot.y
            m.positions[i * 3 + 2] -= pivot.z
        m.skin = -1
        m.joints = List[UInt16]()
        m.weights = List[Float32]()
        m.centers = List[Float32]()
        m.bounds_verts = 0
        node.mesh_indices.append(len(model.meshes))
        model.meshes.append(m^)
    if len(node.mesh_indices) == 1:
        node.mesh = node.mesh_indices[0]
    var dec = decompose_trs(local)
    node.translation = dec[0]
    node.rotation = dec[1]
    node.scale = dec[2]
    node.base_translation = dec[0]
    node.base_rotation = dec[1]
    node.base_scale = dec[2]
    var at = len(model.nodes)
    model.nodes.append(node^)
    model.nodes[bone].children.append(at)
    model.parents = List[Int]()
    model.topo_order = List[Int]()
    model.cached_revision = -1
    model.bounds_valid = False
    var mtx = List[Float32](length=16, fill=0)
    for i in range(16):
        mtx[i] = local.values[i]
    return ManifestSocket(name, model.nodes[bone].name, mtx^)


def bone_socket_attachment(model: NativeModel, socket: ManifestSocket, entity_id: Int = -1) -> BoneSocketAttachment:
    """A runtime `BoneSocketAttachment` for a socket (bone found by name; -1 when missing)."""
    var local = Mat4()
    if len(socket.matrix) == 16:
        for i in range(16):
            local.values[i] = socket.matrix[i]
    var dec = decompose_trs(local)
    return BoneSocketAttachment(socket.name, model.find_node(socket.bone), entity_id, dec[0], dec[1], dec[2])


def baked_meshes(mut prop: NativeModel) -> List[NativeMesh]:
    """Every mesh instance of a prop scene in its model space (node transforms applied)."""
    var out = List[NativeMesh]()
    if len(prop.nodes) == 0:
        for ref m in prop.meshes:
            out.append(m.copy())
        return out^
    var world = prop.global_transforms()
    for n in range(len(prop.nodes)):
        var ms = prop.nodes[n].mesh_indices.copy()
        if len(ms) == 0 and prop.nodes[n].mesh >= 0:
            ms.append(prop.nodes[n].mesh)
        for mi in ms:
            if mi >= 0 and mi < len(prop.meshes):
                out.append(bake_mesh_instance(prop.meshes[mi], world[n]))
    return out^


def append_textures(mut model: NativeModel, textures: List[NativeTexture], mut meshes: List[NativeMesh]):
    """Appends a prop's textures to the model and points the prop meshes' texture indices at
    them."""
    var base = len(model.textures)
    for ref t in textures:
        model.textures.append(t.copy())
    for ref m in meshes:
        if m.texture >= 0:
            m.texture += base
        if m.normal_orm_texture >= 0:
            m.normal_orm_texture += base
        if m.orm_texture >= 0:
            m.orm_texture += base
