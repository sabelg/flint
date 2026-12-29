"""Export a saved Aster Watch master to a staging directory without saving changes."""

import sys
from array import array
from collections import defaultdict
from pathlib import Path

import bpy

if not bpy.app.background or not bpy.data.filepath or "--" not in sys.argv:
    raise RuntimeError(
        "Open the saved .blend in background mode and pass -- OUTPUT_DIRECTORY"
    )
destination = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
destination.mkdir(parents=True, exist_ok=True)
scene = bpy.context.scene
scene.frame_set(1)
pivots = {"Orrery", "Ember", "Crown"}
batches = defaultdict(list)
painted = set()
for ob in scene.objects:
    if ob.type != "MESH":
        continue
    group = next((c.name for c in ob.users_collection if c.name in pivots), "Watch")
    batches[group].append(ob)
    if group in pivots:
        ob.animation_data_clear()
        ob.location = (0, 0, 0)
    # Flint supplies emission tint from the vertex paint. Encode the linear Blender
    # colours once for the web vertex shader and keep the material factor independent.
    if ob.data not in painted:
        layer = ob.data.color_attributes.get("Color")
        if layer:
            buffer = array("f", [0.0]) * (4 * len(layer.data))
            layer.data.foreach_get("color", buffer)
            for i, value in enumerate(buffer):
                if i % 4 != 3:
                    buffer[i] = max(0.0, value) ** 0.47
            layer.data.foreach_set("color", buffer)
        painted.add(ob.data)
    for mat in ob.data.materials:
        if mat and mat.node_tree:
            node = mat.node_tree.nodes.get("Principled BSDF")
            if node:
                for link in list(node.inputs["Emission Color"].links):
                    mat.node_tree.links.remove(link)

for group in pivots:
    if len(batches[group]) != 1 or len(batches[group][0].data.materials) != 1:
        raise RuntimeError(
            f"Keep {group} as one mesh with one material for the animation handle"
        )
if not batches["Watch"]:
    raise RuntimeError("No static scenery found")
for name, objects in batches.items():
    bpy.ops.object.select_all(action="DESELECT")
    for ob in objects:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    bpy.ops.export_scene.gltf(
        filepath=str(destination / (name + ".glb")),
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_animations=False,
        export_cameras=False,
        export_lights=False,
        export_apply=True,
        export_vertex_color="ACTIVE",
    )
