"""Check the open Blender scene before exporting assets to Flint.

blender asset.blend --background --python-exit-code 1 --python tools/blender_preflight.py
Set the object custom property flint_hinge_axis to X or Z to identify the local edge
that contains a hinge. Objects named "door" are checked along their wider ground axis.
"""
import os
import re

import bpy


def image_files(material, seen=None):
    seen = set() if seen is None else seen
    if material is None or material.node_tree is None:
        return
    yield from group_images(material.node_tree,seen)


def group_images(tree, seen):
    if tree.as_pointer() in seen:
        return
    seen.add(tree.as_pointer())
    for node in tree.nodes:
        if node.type == "TEX_IMAGE":
            yield node
        elif node.type == "GROUP" and node.node_tree:
            yield from group_images(node.node_tree, seen)


def preflight(scene):
    findings = []
    units = scene.unit_settings
    if units.system != "NONE" and abs(units.scale_length-1) > .0001:
        findings.append(("CHECK",scene.name,f"Scene scale is {units.scale_length} m per Blender unit. Verify exported dimensions."))
    for obj in sorted(scene.objects,key=lambda item:item.name):
        if obj.type != "MESH":
            continue
        if min(obj.dimensions) < 0.00001:
            findings.append(("CHECK",obj.name,"A dimension is zero. Check the collision shape before export."))
        axis = obj.get("flint_hinge_axis")
        if axis or re.search(r"\bdoor\b",obj.name.replace("_"," "),re.I):
            bounds = [[v[k] for v in obj.bound_box] for k in range(3)]
            k = {"X":0,"Y":1,"Z":2}.get(str(axis).upper())
            if k is None:
                k = max((0,1),key=lambda i:(max(bounds[i])-min(bounds[i]))*abs(obj.scale[i]))
            low, high = min(bounds[k]), max(bounds[k])
            if high-low>.001 and min(abs(low),abs(high))/(high-low)>.13:
                findings.append(("CHECK",obj.name,"Origin is away from either hinge edge along local "+"XYZ"[k]+". Set the origin at the hinge pin."))
        for material in obj.data.materials:
            for node in image_files(material):
                image=node.image
                if image is None:
                    findings.append(("ERROR",obj.name,f"{material.name} / {node.name} has no image."))
                    continue
                path=bpy.path.abspath(image.filepath,library=image.library)
                if image.source=="FILE" and not image.packed_file and not os.path.isfile(path):
                    findings.append(("ERROR",obj.name,f"{material.name} cannot find image {image.filepath}."))
                if max(image.size)>4096:
                    findings.append(("CHECK",obj.name,f"{image.name} is {image.size[0]} × {image.size[1]}. Check the phone texture budget."))
    for action in bpy.data.actions:
        if re.match(r"^(Action|ArmatureAction)(\.\d+)?$",action.name):
            findings.append(("CHECK",action.name,"Give this animation a recognizable exported clip name."))
    return findings


if __name__ == "__main__":
    issues=preflight(bpy.context.scene)
    for severity,asset,issue in issues:
        print(f"{severity}  {asset} — {issue}")
    print(f"Flint Blender preflight found {len(issues)} item(s) to review.")
    if any(level=="ERROR" for level,_,_ in issues):
        raise RuntimeError("Missing texture input. See the named materials above.")
