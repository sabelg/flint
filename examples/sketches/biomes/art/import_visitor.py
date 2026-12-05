"""Bake Ranger Jane's upstream Idle pose as a single Flint co-op player draw.

From the Flint root:
    blender -b --factory-startup -P examples/sketches/biomes/art/import_visitor.py -- build/biomes/snapshot.tgz

Uses the Biomes data-snapshot-2026-05-16 release. Asset path matches the
npcs/ranger_jane entry of asset_versions.json at revision
669da235acbc5ec19720b047889c4aaa1c013ce2. See LICENSE-Biomes.txt.
"""
from pathlib import Path
from math import pi
import hashlib
import sys
import tarfile
import tempfile

import bpy
from mathutils import Matrix, Vector

SOURCE = "buckets/biomes-static/asset_data/npcs/ranger_jane.f73490ebc9f495fd4b93180b6e3be420.glb"
SHA256 = "1a931b079c57deac3f1df4ee59da9e19276572257bf6b2f4185e032febf33e7c"


def read_model(snapshot):
    with tarfile.open(snapshot, "r|gz") as archive:
        for member in archive:
            if member.name.removeprefix("./") == SOURCE:
                raw = archive.extractfile(member).read()
                if hashlib.sha256(raw).hexdigest() != SHA256:
                    raise ValueError("Unexpected Ranger Jane source")
                return raw
    raise ValueError("Ranger Jane is missing from the snapshot")


def bake(source, output):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(source))
    rig = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    rig.animation_data.action = bpy.data.actions["Idle"]
    for track in rig.animation_data.nla_tracks:
        track.mute = True
    bpy.context.scene.frame_set(0)
    actor = next(o for o in bpy.context.scene.objects if o.type == "MESH" and o.find_armature())
    graph = bpy.context.evaluated_depsgraph_get()
    posed = actor.evaluated_get(graph)
    mesh = bpy.data.meshes.new_from_object(posed, preserve_all_data_layers=True, depsgraph=graph)
    mesh.transform(posed.matrix_world)
    mins = Vector(min(v.co[i] for v in mesh.vertices) for i in range(3))
    maxs = Vector(max(v.co[i] for v in mesh.vertices) for i in range(3))
    scale = 1.7 / (maxs.z-mins.z)
    offset = Vector(((mins.x+maxs.x)*.5, (mins.y+maxs.y)*.5, mins.z))
    # The source looks down glTF -Z. Flint player yaw zero looks along +Z.
    mesh.transform(Matrix.Rotation(pi, 4, "Z") @ Matrix.Scale(scale, 4) @ Matrix.Translation(-offset))
    for face in mesh.polygons:
        face.use_smooth = False
    visitor = bpy.data.objects.new("Ranger Jane", mesh)
    bpy.context.collection.objects.link(visitor)
    bpy.ops.object.select_all(action="DESELECT")
    visitor.select_set(True)
    bpy.context.view_layer.objects.active = visitor
    bpy.ops.export_scene.gltf(
        filepath=str(output), use_selection=True, export_format="GLB",
        export_skins=False, export_animations=False, export_morph=False,
        export_copyright="Copyright (c) 2023 Global Illumination, Inc. (MIT)",
    )


if __name__ == "__main__":
    snapshot = Path(sys.argv[sys.argv.index("--")+1])
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "ranger-jane.glb"
        source.write_bytes(read_model(snapshot))
        bake(source, Path(__file__).with_name("visitor.glb").resolve())
