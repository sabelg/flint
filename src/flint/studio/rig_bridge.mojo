"""Thin adapters from the Studio rigging tools to the ML / anim / asset APIs (`flint.studio.rig_bridge`).

`flint.studio.rig_ops`, the `anim.*` MCP tools (`flint.devtools.mcp_anim`) and the Rig panel call
Make-It-Animatable, UniRig, the SOMA / BVH retargeter, the GLB reader / writer, the skinning
kernels and the socket types only through the functions here. When those APIs change (new
arguments, renamed functions, a socket API on the model), only this file needs updating.
"""
from flint.anim.flanim_ecs import BoneSocketAttachment
from flint.anim.skinning import SKIN_LBS, SkinStretch, compute_cor, edge_stretch, skin_mesh
from flint.assets.glb_native import load_native_glb
from flint.assets.glb_writer import encode_native_glb
from flint.assets.manifest import ManifestSocket
from flint.assets.model import NativeAnimation, NativeMesh, NativeModel
from flint.core.math import Quat, Vec3
from flint.ml.make_it_animatable import MakeItAnimatable
from flint.ml.make_it_animatable import retarget_clip as _mia_retarget_clip
from flint.ml.make_it_animatable import RetargetClipOptions, RetargetClipOutput, retarget_clip_with
from flint.ml.make_it_animatable import rig_native_model as _mia_rig_native_model
from flint.ml.motionbricks import MbClip, load_bvh
from flint.ml.unirig import UrGenConfig
from flint.ml.unirig_rig import UniRig
from flint.ml.unirig_rig import rig_native_model as _unirig_rig_native_model
from flint.ml.unirig_skin import UniRigSkin


# ------------------------------------------------------------------ GLB in / out

def bridge_load_glb(path: String) -> NativeModel:
    """`flint.assets.glb_native.load_native_glb` (an empty model when the file cannot be read)."""
    return load_native_glb(path)


def bridge_encode_glb(mut model: NativeModel) -> List[UInt8]:
    """`flint.assets.glb_writer.encode_native_glb` (nodes, skins, animations, textures)."""
    return encode_native_glb(model)


# ------------------------------------------------------------------ auto-rigging

def bridge_mia_load(model_dir: String, gpu: Bool = True) raises -> MakeItAnimatable:
    """Opens the five Make-It-Animatable v1 graphs in `model_dir`."""
    return MakeItAnimatable.load(model_dir, gpu)


def bridge_mia_rig(mut mia: MakeItAnimatable, mut src: NativeModel, rest_pose: Bool, seed: UInt64) raises -> NativeModel:
    """`make_it_animatable.rig_native_model`: 52 `mixamorig:` joints, one skin, four influences.
    `rest_pose` bakes the mesh into the predicted T-pose (what `retarget_clip` expects)."""
    return _mia_rig_native_model(mia, src, rest=rest_pose, seed=seed)


def bridge_unirig_load(model_dir: String, gpu: Bool = True) raises -> UniRig:
    """Opens the UniRig skeleton + skin graphs in `model_dir`."""
    return UniRig.load(model_dir, gpu)


def bridge_unirig_rig(mut rig: UniRig, mut src: NativeModel, seed: UInt64) raises -> NativeModel:
    """`unirig_rig.rig_native_model` with UniRig's default sampling config and `seed`."""
    var cfg = UrGenConfig()
    cfg.seed = seed
    return _unirig_rig_native_model(rig, src, cfg)


def bridge_unirig_skinner_load(model_dir: String, gpu: Bool = True) raises -> UniRigSkin:
    """Only UniRig's skin-weight networks (for re-skinning a skeleton that already exists)."""
    return UniRigSkin.load(model_dir, gpu)


def bridge_unirig_reskin(
    mut skinner: UniRigSkin,
    verts_yup: List[Float32],
    faces: List[Int],
    joints_yup: List[Vec3],
    parents: List[Int],
    seed: UInt64,
) raises -> List[Float32]:
    """Dense [V, J] skin weights for given joints. Inputs are glTF Y-up; UniRig works Z-up
    (Blender's importer: (x, -z, y)), the same conversion `unirig_rig.bake_native_model` makes."""
    var v = List[Float32](capacity=len(verts_yup))
    for i in range(len(verts_yup) // 3):
        v.append(verts_yup[3 * i])
        v.append(-verts_yup[3 * i + 2])
        v.append(verts_yup[3 * i + 1])
    var j = List[Float32](capacity=3 * len(joints_yup))
    for p in joints_yup:
        j.append(p.x)
        j.append(-p.z)
        j.append(p.y)
    return skinner.skin(v, faces, j, parents, seed)


# ------------------------------------------------------------------ clips

def bridge_load_bvh(path: String) raises -> MbClip:
    """`motionbricks.load_bvh` (cm to m, root folded so Hips is joint 0)."""
    return load_bvh(path)


def bridge_retarget(clip: MbClip, model: NativeModel, name: String) raises -> NativeAnimation:
    """`make_it_animatable.retarget_clip`: a SOMA / Mixamo clip onto a `mixamorig:` rig."""
    return _mia_retarget_clip(clip, model, name)


def bridge_retarget_full(clip: MbClip, model: NativeModel, name: String) raises -> RetargetClipOutput:
    """`make_it_animatable.retarget_clip_with` with default options: a SOMA / Mixamo clip onto a
    `mixamorig:` rig or any other humanoid (UniRig, Mixamo without prefix, UE mannequin, Rigify,
    VRM), with the IK report and the rig's role map."""
    return retarget_clip_with(clip, model, RetargetClipOptions(name))


# ------------------------------------------------------------------ skinning

def bridge_skin(mut model: NativeModel, mesh: Int) -> List[Float32]:
    """`skinning.skin_mesh` with linear blend skinning: 8 floats per vertex (pos, 0, normal, 0)."""
    return skin_mesh(model, mesh, SKIN_LBS)


def bridge_stretch(model: NativeModel, mesh: Int, skinned: List[Float32]) -> SkinStretch:
    """`skinning.edge_stretch`: edges against their bind lengths."""
    return edge_stretch(model, mesh, skinned)


def bridge_refresh_centers(mut mesh: NativeMesh):
    """Recomputes the centers of rotation after the weights changed (what the GLB loader does)."""
    if len(mesh.weights) == mesh.vertex_count() * 4 and len(mesh.weights) > 0:
        mesh.centers = compute_cor(mesh.positions, mesh.indices, mesh.joints, mesh.weights)
    else:
        mesh.centers = List[Float32]()


# ------------------------------------------------------------------ sockets

def bridge_manifest_socket(name: String, bone: String, var matrix: List[Float32]) -> ManifestSocket:
    """A `ManifestSocket` (column-major matrix in the bone's frame)."""
    return ManifestSocket(name, bone, matrix^)


def bridge_socket_attachment(name: String, bone_node: Int, pos: Vec3, rot: Quat, scale: Vec3) -> BoneSocketAttachment:
    """A runtime `BoneSocketAttachment` for a socket node (bone node index + local offset)."""
    return BoneSocketAttachment(name=name, bone_node=bone_node, local_pos=pos, local_rot=rot, local_scale=scale)
