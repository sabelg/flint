"""Offline Blender adapter. Only the trial's generated fixtures and candidates enter this process."""

import hashlib
import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

BASIS = Matrix.Rotation(math.pi / 2, 3, "X")
INVERSE = BASIS.transposed()


def plain(vec):
    return [round(float(v), 6) for v in vec]


def load_fixture(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path))


def inspect():
    objects = {}
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        base, sep, idx = obj.name.rpartition("_")
        key = (
            base
            if sep
            and idx.isdigit()
            and any(
                o.name != obj.name
                and o.name.startswith(base + "_")
                and o.name[len(base) + 1 :].isdigit()
                for o in bpy.data.objects
            )
            else obj.name
        )
        if key in objects:
            objects[key]["count"] += 1
            continue
        objects[key] = dict(
            mesh=obj.data.name,
            parent=obj.parent.name if obj.parent else None,
            location=plain(INVERSE @ obj.location),
            count=1,
        )
    meshes = {
        m.name: [s.name.split(".")[0] for s in m.materials]
        for m in bpy.data.meshes
        if m.users
    }
    materials = {
        m.name.split(".")[0]: round(
            m.node_tree.nodes.get("Principled BSDF").inputs["Roughness"].default_value,
            5,
        )
        for m in bpy.data.materials
        if m.use_nodes and m.node_tree.nodes.get("Principled BSDF")
    }
    return dict(objects=objects, meshes=meshes, roughness=materials)


def replace_geometry(mesh, operation, value):
    # Keep linked placements and material slots by replacing faces in the existing mesh.
    bm = bmesh.new()
    try:
        if operation == "mesh_resolution":
            n = int(value)
            if not 4 <= n <= 128 or n != value:
                raise ValueError("sphere resolution must be an integer in 4..128")
            radius = max(v.co.length for v in mesh.vertices)
            bmesh.ops.create_uvsphere(bm, u_segments=n, v_segments=n, radius=radius)
        else:
            words = value.split()
            if words[0] == "box" and len(words) == 4:
                if mesh.name == "bezel":
                    raise ValueError(
                        "bezel failed open through-bore check on solid candidate"
                    )
                sizes = [float(w) for w in words[1:]]
                bmesh.ops.create_cube(bm, size=1)
                for v in bm.verts:
                    v.co = Vector(
                        (v.co.x * sizes[0], v.co.y * sizes[2], v.co.z * sizes[1])
                    )
            elif words[0] == "torus" and len(words) == 3:
                major, minor = map(float, words[1:])
                if not 0 < minor < major < 10:
                    raise ValueError("torus requires 0 < minor < major < 10")
                rings = []
                for i in range(64):
                    a = math.tau * i / 64
                    ring = []
                    for j in range(12):
                        b = math.tau * j / 12
                        r = major + minor * math.cos(b)
                        ring.append(
                            bm.verts.new(
                                (r * math.cos(a), r * math.sin(a), minor * math.sin(b))
                            )
                        )
                    rings.append(ring)
                for i in range(64):
                    for j in range(12):
                        bm.faces.new(
                            (
                                rings[i][j],
                                rings[(i + 1) % 64][j],
                                rings[(i + 1) % 64][(j + 1) % 12],
                                rings[i][(j + 1) % 12],
                            )
                        )
            else:
                raise ValueError("expected box or torus")
        bm.to_mesh(mesh)
    finally:
        bm.free()


def apply(edit):
    op, key, v = (edit[k] for k in ("operator", "target", "value"))
    if op == "object_rotation":
        obj = bpy.data.objects[key]
        rot = Euler([math.radians(x) for x in v]).to_matrix()
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = (BASIS @ rot @ INVERSE).to_quaternion()
    elif op == "object_location":
        bpy.data.objects[key].location = BASIS @ Vector(v)
    elif op == "radial_count":
        members = sorted(
            (
                o
                for o in bpy.data.objects
                if o.name.startswith(key + "_") and o.name[len(key) + 1 :].isdigit()
            ),
            key=lambda o: int(o.name[len(key) + 1 :]),
        )
        if not members or not isinstance(v, int) or not 1 <= v <= 128:
            raise ValueError("invalid pattern or count")
        origin = members[0].location.copy()
        orientation = members[0].matrix_basis.to_quaternion()
        direction = (
            1 if len(members) < 2 or origin.cross(members[1].location).z >= 0 else -1
        )
        for i in range(v):
            if i == len(members):
                obj = members[0].copy()
                obj.name = f"{key}_{i}"
                bpy.context.collection.objects.link(obj)
                members.append(obj)
            rot = Matrix.Rotation(direction * math.tau * i / v, 3, "Z")
            members[i].location = rot @ origin
            members[i].rotation_mode = "QUATERNION"
            members[i].rotation_quaternion = rot.to_quaternion() @ orientation
        for obj in members[v:]:
            bpy.data.objects.remove(obj, do_unlink=True)
    elif op == "material_roughness":
        mats = [m for m in bpy.data.materials if m.name.split(".")[0] == key]
        if not mats or not 0 <= v <= 1:
            raise ValueError("invalid finish or roughness")
        for mat in mats:
            mat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = v
            mat.roughness = v
    elif op == "mesh_material":
        slots = bpy.data.meshes[key].materials
        slots[0].use_fake_user = True
        slots[0] = bpy.data.materials[v]
    elif op in ("mesh_resolution", "mesh_shape"):
        replace_geometry(bpy.data.meshes[key], op, v)
    elif op == "mesh_pivot":
        delta = BASIS @ Vector(v)
        mesh = bpy.data.meshes[key]
        bpy.context.view_layer.update()
        for obj in bpy.data.objects:
            if obj.type == "MESH" and obj.data == mesh:
                obj.location += obj.matrix_basis.to_3x3() @ delta
        mesh.transform(Matrix.Translation(-delta))
    elif op in ("mesh_uv_scale", "mesh_uv_offset"):
        layer = bpy.data.meshes[key].uv_layers.active
        if layer is None:
            raise ValueError("mesh has no UV chart")
        for loop in layer.data:
            u, w = loop.uv
            loop.uv = (
                (u * v[0], 1 - (1 - w) * v[1])
                if op == "mesh_uv_scale"
                else (u + v[0], w - v[1])
            )
    else:
        raise ValueError("unknown operator")
    bpy.context.view_layer.update()


def fingerprints():
    result = {}
    for obj in bpy.data.objects:
        if obj.type == "MESH":
            result["obj/" + obj.name] = [
                obj.data.name,
                obj.parent.name if obj.parent else None,
                plain(x for col in obj.matrix_basis for x in col),
            ]
    for mesh in bpy.data.meshes:
        if mesh.users:
            h = hashlib.sha256()
            for coll, attr, width, fmt in [
                (mesh.vertices, "co", 3, "f"),
                (mesh.loops, "vertex_index", 1, "i"),
            ]:
                import array

                buf = array.array(fmt, [0]) * (len(coll) * width)
                coll.foreach_get(attr, buf)
                h.update(buf.tobytes())
            result["shape/" + mesh.name] = h.hexdigest()
            result["mat/" + mesh.name] = [s.name for s in mesh.materials]
            if mesh.uv_layers.active:
                import array

                uvs = array.array("f", [0]) * (2 * len(mesh.loops))
                mesh.uv_layers.active.data.foreach_get("uv", uvs)
                result["uv/" + mesh.name] = hashlib.sha256(uvs.tobytes()).hexdigest()
    for mat in bpy.data.materials:
        if mat.use_nodes and mat.node_tree.nodes.get("Principled BSDF"):
            bsdf = mat.node_tree.nodes["Principled BSDF"]
            result["finish/" + mat.name] = [
                plain(bsdf.inputs["Base Color"].default_value),
                bsdf.inputs["Metallic"].default_value,
                bsdf.inputs["Roughness"].default_value,
            ]
    for im in bpy.data.images:
        if im.packed_file:
            result["pixels/" + im.name] = hashlib.sha256(
                im.packed_file.data
            ).hexdigest()
    return result


def main():
    args = sys.argv[sys.argv.index("--") + 1 :]
    mode = args[0]
    if mode == "inventory":
        for name in args[1:]:
            path = Path(name)
            load_fixture(path)
            path.with_suffix(".inventory.json").write_text(
                json.dumps(inspect(), separators=(",", ":"))
            )
        return
    job = json.loads(Path(args[1]).read_text())
    folder = Path(args[1]).resolve().parent
    load_fixture(job["fixture"])
    before = fingerprints()
    try:
        if job.get("resume"):
            bpy.ops.wm.open_mainfile(
                filepath=job["resume"], load_ui=False, use_scripts=False
            )
        for change in job["edits"]:
            apply(change)
        if job.get("stage"):
            load_fixture(job["fixture"])
            for change in job["reviewer"]:
                apply(change)
            bpy.ops.wm.save_as_mainfile(filepath=str(folder / "reviewer.blend"))
            (folder / "blender-result.json").write_text(
                json.dumps(dict(previewed=True))
            )
            return
        after = fingerprints()
        bpy.ops.wm.save_as_mainfile(filepath=str(folder / "candidate.blend"))
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.wm.open_mainfile(
            filepath=str(folder / "candidate.blend"), load_ui=False, use_scripts=False
        )
        if after != fingerprints():
            raise ValueError("reopened candidate differs")
        bpy.ops.export_scene.gltf(
            filepath=str(folder / "candidate.glb"), export_format="GLB"
        )
        result = dict(
            reopened=True,
            changes={
                k: [before.get(k), after.get(k)]
                for k in sorted(before.keys() | after.keys())
                if before.get(k) != after.get(k)
            },
            state=inspect(),
        )
    except (
        KeyError,
        ValueError,
        TypeError,
        RuntimeError,
        IndexError,
        AttributeError,
    ) as exc:
        result = dict(error=str(exc))
    (folder / "blender-result.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
