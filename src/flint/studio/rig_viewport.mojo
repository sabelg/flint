"""The Rig panel's skinned mesh in the Studio viewport (`flint.studio.rig_viewport`).

`rig_viewport_submit` draws `studio.rig.model` with the AAA renderer's GPU skinning path: the model
is uploaded once with `upload_native_model(upload_skinned=True)` (textures, materials, one
`AaaSkinnedMeshEntry` per skinned mesh) and every frame the joint palette of the panel's current
pose (`G_joint * inverse_bind`, as dual quaternions) goes to `update_skinned_mesh_bones`, so the
mesh follows clip playback, scrubbing and rest-pose joint edits (moves / rotations only change the
nodes and inverse binds, so they need no re-upload). Weight edits (brush dabs, smooth / mirror /
normalize, agent `anim.edit_weights`, undo) rewrite the per-vertex joints / weights in place
(`update_skinned_mesh_weights`). Only a different mesh set (another GLB, an attached prop, a new
auto-rig) uploads again; the old static meshes are freed (skinned ones stay in the renderer's
skinning arena, which has no free).

Meshes without a skin (props under sockets) are drawn at their node's global transform; two
camera-relative point lights (key + fill) light the rig's visible side. The panel's skeleton
overlay, weight heatmap and gizmos are UI-layer draws on top of this.
"""
from flint.assets.model import NativeModel
from flint.core.math import Mat4, Vec3
from flint.render.aaa_clustered_lights import AaaClusterLight
from flint.render.aaa_renderer import AaaUploadedModel, FlintAaaVulkanRenderer
from flint.render.aaa_skinning_rt import DualQuat
from flint.studio.studio_app import FlintStudioState


struct RigGpuView(Movable):
    """GPU residency of the Rig panel's model (one per renderer)."""
    var uploaded: AaaUploadedModel
    var key: String              # what was uploaded: path + mesh / vertex / texture counts
    var weights_serial: Int      # `RigPanelState.weights_serial` last written to the GPU
    var skinned_of_mesh: List[Int]   # mesh index -> index into `uploaded.skinned_entries` (-1: static)
    var prev_bones: List[List[DualQuat]]
    var ready: Bool
    var uploads: Int
    var weight_writes: Int
    var drawn: Int               # meshes submitted in the last frame

    def __init__(out self):
        self.uploaded = AaaUploadedModel()
        self.key = String()
        self.weights_serial = -1
        self.skinned_of_mesh = List[Int]()
        self.prev_bones = List[List[DualQuat]]()
        self.ready = False
        self.uploads = 0
        self.weight_writes = 0
        self.drawn = 0


def rig_model_key(path: String, model: NativeModel) -> String:
    """Changes only when the set of meshes (or their vertex counts / textures) changes."""
    var k = path + "|" + String(len(model.meshes)) + "|" + String(len(model.textures))
    for m in range(len(model.meshes)):
        k += ":" + String(model.meshes[m].vertex_count()) + "/" + String(len(model.meshes[m].indices))
        k += "/" + String(model.meshes[m].skin)
    return k


def _uploads_skinned(model: NativeModel, m: Int) -> Bool:
    """The test `upload_native_model(upload_skinned=True)` uses to make a mesh a skinned entry."""
    var n = model.meshes[m].vertex_count()
    return n > 0 and len(model.meshes[m].joints) >= n * 4 and len(model.meshes[m].weights) >= n * 4


def rig_joint_palette(mut model: NativeModel, skin: Int) -> List[DualQuat]:
    """Skinning matrices `G_joint * inverse_bind` of the model's current pose as dual quaternions."""
    var out = List[DualQuat]()
    if skin < 0 or skin >= len(model.skins):
        return out^
    var globals = model.global_transforms()
    ref sk = model.skins[skin]
    for j in range(len(sk.joints)):
        var node = sk.joints[j]
        var m = globals[node].copy() if node >= 0 and node < len(globals) else Mat4()
        if len(sk.inverse_bind) >= (j + 1) * 16:
            var ib = Mat4()
            for k in range(16):
                ib.values[k] = sk.inverse_bind[j * 16 + k]
            m = m.multiply(ib)
        out.append(DualQuat.from_mat4(m))
    return out^


def _node_of_mesh(model: NativeModel, mesh: Int) -> Int:
    for n in range(len(model.nodes)):
        if model.nodes[n].mesh == mesh:
            return n
        for mi in model.nodes[n].mesh_indices:
            if mi == mesh:
                return n
    return -1


def _upload(mut ren: FlintAaaVulkanRenderer, mut studio: FlintStudioState, mut view: RigGpuView, key: String):
    if view.ready:
        for m in range(len(view.skinned_of_mesh)):
            if view.skinned_of_mesh[m] < 0 and m < len(view.uploaded.mesh_entries):
                _ = ren.free_mesh(view.uploaded.mesh_entries[m].mesh_id)
    var up = ren.upload_native_model(studio.rig.model, build_lods=False, max_tex_dim=1024, upload_skinned=True)
    view.uploaded.mesh_entries = up.mesh_entries.copy()
    view.uploaded.skinned_entries = up.skinned_entries.copy()
    view.uploaded.material_ids = up.material_ids.copy()
    view.uploaded.albedo_bindless_slots = up.albedo_bindless_slots.copy()
    view.uploaded.normal_bindless_slots = up.normal_bindless_slots.copy()
    view.uploaded.orm_bindless_slots = up.orm_bindless_slots.copy()
    view.skinned_of_mesh = List[Int]()
    var s = 0
    for m in range(len(studio.rig.model.meshes)):
        if _uploads_skinned(studio.rig.model, m):
            view.skinned_of_mesh.append(s)
            s += 1
        else:
            view.skinned_of_mesh.append(-1)
    view.prev_bones = List[List[DualQuat]]()
    for _ in range(len(view.uploaded.skinned_entries)):
        view.prev_bones.append(List[DualQuat]())
    view.key = key
    view.weights_serial = studio.rig.weights_serial
    view.ready = len(view.uploaded.mesh_entries) == len(studio.rig.model.meshes)
    view.uploads += 1


def _add_rig_lights(mut ren: FlintAaaVulkanRenderer, studio: FlintStudioState):
    """Camera-relative key (upper left, warm) and fill (right, cool) point lights around the
    rig, so its front reads whatever the scene's sun does (the default sun backlights a character
    seen from the front)."""
    var n = len(studio.rig.joint_pos)
    if n == 0:
        return
    var c = Vec3()
    for p in studio.rig.joint_pos:
        c = c + p
    c = c * (Float32(1.0) / Float32(n))
    var to_cam = studio.cam_pos - c
    var dist = max(Float32(0.5), to_cam.length())
    var back = to_cam * (Float32(1.0) / dist)
    var right = studio.cam_right
    var up = studio.cam_up
    var reach = dist * Float32(1.8) + Float32(2.0)
    var k = (dist * dist * Float32(6.0) + Float32(4.0)) * max(Float32(0.0), studio.rig.light_gain)
    if k <= Float32(0.0):
        return
    ren.add_cluster_light(AaaClusterLight.point(c + back * dist * Float32(0.8) - right * dist * Float32(0.6) + up * dist * Float32(0.7), Vec3(Float32(1.0), Float32(0.92), Float32(0.82)) * k, reach))
    ren.add_cluster_light(AaaClusterLight.point(c + back * dist * Float32(0.9) + right * dist * Float32(0.8), Vec3(Float32(0.55), Float32(0.65), Float32(0.85)) * (k * Float32(0.45)), reach))


def rig_viewport_submit(mut ren: FlintAaaVulkanRenderer, mut studio: FlintStudioState, mut view: RigGpuView) -> Int:
    """Uploads / updates and draws the Rig panel's model; returns the meshes submitted. Call between
    `begin_frame` and `render_frame` (bone updates are recorded into that frame). Sets
    `studio.rig.gpu_mesh` so the overlay knows the shaded mesh is visible."""
    view.drawn = 0
    studio.rig.gpu_mesh = False
    if not ren.active or not studio.rig.loaded or not studio.rig.show_mesh or len(studio.rig.model.meshes) == 0:
        return 0
    var key = rig_model_key(studio.rig.path, studio.rig.model)
    if key != view.key or not view.ready:
        _upload(ren, studio, view, key)
        if not view.ready:
            return 0
    elif studio.rig.weights_serial != view.weights_serial:
        for m in range(len(view.skinned_of_mesh)):
            var si = view.skinned_of_mesh[m]
            if si >= 0:
                view.weight_writes += ren.update_skinned_mesh_weights(view.uploaded.skinned_entries[si], studio.rig.model.meshes[m])
        view.weights_serial = studio.rig.weights_serial
    _add_rig_lights(ren, studio)
    var globals = studio.rig.model.global_transforms()
    var palettes = List[List[DualQuat]]()
    for _ in range(len(studio.rig.model.skins)):
        palettes.append(List[DualQuat]())
    var ident = Mat4()
    for m in range(len(studio.rig.model.meshes)):
        var mid = view.uploaded.mesh_entries[m].mesh_id
        var si = view.skinned_of_mesh[m]
        if si >= 0:
            var skin = studio.rig.model.meshes[m].skin
            if skin < 0 or skin >= len(studio.rig.model.skins):
                skin = 0 if len(studio.rig.model.skins) > 0 else -1
            if skin < 0:
                continue
            if len(palettes[skin]) == 0:
                palettes[skin] = rig_joint_palette(studio.rig.model, skin)
            var prev = view.prev_bones[si].copy() if len(view.prev_bones[si]) == len(palettes[skin]) else palettes[skin].copy()
            _ = ren.update_skinned_mesh_bones(view.uploaded.skinned_entries[si], palettes[skin], prev, defer_to_frame=True)
            view.prev_bones[si] = palettes[skin].copy()
            ren.draw_instance(mid, ident, ident, -1, Float32(1.0), False)
        else:
            var node = _node_of_mesh(studio.rig.model, m)
            var w = globals[node].copy() if node >= 0 and node < len(globals) else Mat4()
            var sx = Vec3(w.values[0], w.values[1], w.values[2]).length()
            var sy = Vec3(w.values[4], w.values[5], w.values[6]).length()
            var sz = Vec3(w.values[8], w.values[9], w.values[10]).length()
            ren.draw_instance(mid, w, w, -1, max(sx, max(sy, sz)), False)
        view.drawn += 1
    studio.rig.gpu_mesh = view.drawn > 0
    return view.drawn
