"""Bind a proposed glTF skeleton and reopen both weight variants for posed review."""
from std.math import isfinite, sqrt
from std.sys import argv
from flint.anim.geodesic_rig import RigBoneSegment, bind_mesh_geodesic_voxel
from flint.anim.pose import invert_affine_mat4
from flint.anim.skinning import SKIN_LBS, skin_mesh
from flint.assets.glb_native import load_native_glb
from flint.assets.model import NativeModel
from flint.core.math import Mat4, Vec3
from flint.core.serial import BlobWriter
from flint.platform.os import write_file_durable
from flint.render.model_review import render_model_material_preview


def bind(mut model: NativeModel, output: String) raises:
    model.ensure_parents()
    var writer = BlobWriter()
    for mesh in model.meshes:
        if mesh.skin < 0 or mesh.skin >= len(model.skins):
            raise Error("expected every primitive to have a proposed skin")
        ref skin = model.skins[mesh.skin]
        var n = len(skin.joints)
        if n == 0 or len(skin.inverse_bind) != 16 * n:
            raise Error("expected explicit inverse bind matrices")
        var heads = List[Vec3]()
        var slots = List[Int](length=len(model.nodes), fill=-1)
        for j in range(n):
            var node = skin.joints[j]
            if node < 0 or node >= len(slots) or slots[node] != -1:
                raise Error("invalid skin joint")
            slots[node] = j
            var ibm = Mat4()
            for k in range(16):
                ibm.values[k] = skin.inverse_bind[j * 16 + k]
            heads.append(invert_affine_mat4(ibm).transform_point(Vec3()))
        var bones = List[RigBoneSegment]()
        for j in range(n):
            var node = skin.joints[j]
            var parent = model.parents[node]
            while parent >= 0 and slots[parent] < 0:
                parent = model.parents[parent]
            var p = -1 if parent < 0 else slots[parent]
            var tail = heads[j]
            # For branching joints use the closest child. A leaf extends the incoming segment.
            var distance = Float32(1e30)
            for child in model.nodes[node].children:
                if slots[child] >= 0:
                    var d = (heads[slots[child]] - heads[j]).length_squared()
                    if d < distance:
                        distance = d
                        tail = heads[slots[child]]
            if distance == Float32(1e30) and p >= 0:
                tail = heads[j] + (heads[j] - heads[p]) * Float32(0.25)
            bones.append(RigBoneSegment(model.nodes[node].name, p, heads[j], tail))
        var result = bind_mesh_geodesic_voxel(mesh, bones)
        writer.u32(UInt32(mesh.vertex_count()))
        for i in range(len(result.mesh.joints)):
            writer.u32(UInt32(result.mesh.joints[i]))
            writer.f32(result.mesh.weights[i])
    if not write_file_durable(output, writer.data):
        raise Error("could not save bound weights")


def point(coords: List[Float32], index: Int) -> Vec3:
    return Vec3(coords[index * 3], coords[index * 3 + 1], coords[index * 3 + 2])


def main() raises:
    var args = argv()
    var model = load_native_glb(String(args[2]))
    if not model.meshes or not model.skins:
        raise Error("Flint could not reopen a skinned GLB")
    if String(args[1]) == "bind":
        bind(model, String(args[3]))
        return
    if String(args[1]) != "poses" or not model.animations:
        raise Error("expected a posed animation")
    var rest = List[List[Float32]]()
    for frame in range(8):
        var samples = 0
        var doubled = 0
        var sum_strain = Float64(0)
        var maximum = Float64(1)
        model.sample_clip(len(model.animations) - 1, Float32(frame))
        var posed = NativeModel()
        posed.textures = model.textures.copy()
        for i in range(len(model.meshes)):
            var vertices = skin_mesh(model, i, SKIN_LBS)
            var mesh = model.meshes[i].copy()
            for v in range(mesh.vertex_count()):
                for axis in range(3):
                    mesh.positions[v * 3 + axis] = vertices[v * 8 + axis]
                    mesh.normals[v * 3 + axis] = vertices[v * 8 + 4 + axis]
            if frame == 0:
                rest.append(mesh.positions.copy())
            for t in range(0, len(mesh.indices) - 2, 3):
                for e in range(3):
                    var a = mesh.indices[t + e]
                    var b = mesh.indices[t + (e + 1) % 3]
                    var rest_sq = (point(rest[i], a) - point(rest[i], b)).length_squared()
                    if rest_sq <= Float32(1e-14):
                        continue
                    var pose_sq = (point(mesh.positions, a) - point(mesh.positions, b)).length_squared()
                    var ratio = sqrt(Float64(pose_sq) / Float64(rest_sq))
                    if not isfinite(ratio):
                        raise Error("nonfinite deformed triangle")
                    maximum = max(maximum, ratio)
                    sum_strain += abs(ratio - 1)
                    doubled += Int(ratio > 2)
                    samples += 1
            posed.meshes.append(mesh^)
        print(String(frame), samples, doubled, maximum, sum_strain / Float64(max(1, samples)))
        var png = render_model_material_preview(posed)
        if not write_file_durable(String(args[3]) + "/" + String(frame) + ".png", png):
            raise Error("could not save pose review")
