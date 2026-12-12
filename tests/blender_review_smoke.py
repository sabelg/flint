"""Run with Blender --background --factory-startup --python-exit-code 1 -P this_file -- review.json."""

import json
from pathlib import Path
import sys
import tempfile

import bpy
import numpy as np
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import flint_blender_review as addon


def main(path):
    addon.register()
    ctx = bpy.context
    scene = ctx.scene
    obj = ctx.active_object
    obj.name = "Body"
    obj.data.materials.clear()
    body = bpy.data.materials.new("body original")
    eyes = bpy.data.materials.new("eyes original")
    obj.data.materials.append(body)
    obj.data.materials.append(eyes)
    obj.data.polygons[0].material_index = 1
    duplicate = obj.copy()
    scene.collection.objects.link(duplicate)
    assert bpy.ops.flint_review.open(filepath=str(path)) == {"FINISHED"}
    run = addon.read_run(path)[1]
    scene.flint_review.candidate = "0"
    assert bpy.ops.flint_review.slot(action="PREVIEW") == {"FINISHED"}
    first = obj.material_slots[0].material.name
    scene.flint_review.candidate = "1"
    assert bpy.ops.flint_review.slot(action="PREVIEW") == {"FINISHED"}
    assert first not in bpy.data.materials
    assert (
        duplicate.material_slots[0].material == body
        and obj.material_slots[1].material == eyes
    )
    shader = next(
        n
        for n in obj.material_slots[0].material.node_tree.nodes
        if n.type == "BSDF_PRINCIPLED"
    )
    assert shader.inputs["Base Color"].links[0].from_node.image.packed_file
    assert shader.inputs["Roughness"].links[0].from_socket.name == "Green"
    assert shader.inputs["Metallic"].links[0].from_socket.name == "Blue"
    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp)
        blend = temp / "review.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend))
        bpy.ops.wm.open_mainfile(filepath=str(blend))
        scene = ctx.scene
        obj = ctx.active_object
        assert addon.read_run(scene.flint_review.manifest)[1]["views"] == run["views"]
        assert bpy.ops.flint_review.slot(action="RESTORE") == {"FINISHED"}
        assert (
            obj.material_slots[0].link == "DATA"
            and obj.material_slots[0].material.name == "body original"
        )
        assert obj.material_slots[1].material.name == "eyes original"
        assert bpy.ops.flint_review.slot(action="PREVIEW") == {"FINISHED"}
        assert bpy.ops.flint_review.slot(action="KEEP") == {"FINISHED"}
        assert not len(obj.flint_previews)
        assert obj.material_slots[0].link == "OBJECT"
        cam = scene.camera
        cam.location = (0, 0, 5)
        cam.rotation_euler = (0, 0, 0)
        cam.data.shift_x = 0.071
        cam.data.shift_y = -0.04
        scene.render.resolution_x = 100
        scene.render.resolution_y = 80
        scene.render.resolution_percentage = 80
        scene.render.pixel_aspect_x = 1.25
        ctx.view_layer.update()
        scene.flint_review.output = str(temp / "capture")
        assert bpy.ops.flint_review.capture() == {"FINISHED"}
        v = json.loads((temp / "capture/capture.json").read_text())["views"][0]
        assert v["width"] == 80 and v["height"] == 64
        k = np.array(v["intrinsics"])
        e = np.array(v["world_to_camera_cv"])
        for vertex in obj.data.vertices:
            p = obj.matrix_world @ vertex.co
            actual = k @ (e[:3, :3] @ np.array(p) + e[:3, 3])
            uv = world_to_camera_view(scene, cam, p)
            np.testing.assert_allclose(
                actual[:2] / actual[2],
                [uv.x * 80 - 0.5, (1 - uv.y) * 64 - 0.5],
                atol=0.001,
            )
        depth = np.load(temp / "capture" / v["depth"])
        np.testing.assert_allclose(depth[depth > 0], 4, atol=0.001)
        rgba = bpy.data.images.load(str(temp / "capture" / v["rgb"]))
        pixels = np.array(rgba.pixels[:]).reshape(64, 80, 4)[::-1, :, :]
        a = pixels[:, :, 3] > 0.5
        b = depth > 0
        assert (a & b).sum() / (a | b).sum() > 0.95
        print(
            "PASS material isolation, packed PBR, saved review, restore, keep, camera intrinsics, optical depth and alpha"
        )
    addon.unregister()


if __name__ == "__main__":
    main(Path(sys.argv[sys.argv.index("--") + 1]).resolve())
