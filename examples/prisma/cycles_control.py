"""Blender-only reference adapter for the optional `prisma cycles` control.

Adapted from Prisma's benchmarks/espresso/photo/cycles.py. Run by Blender
in a fresh factory scene. No part of the Flint renderer imports bpy.
"""
import json
import math
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import bpy
from mathutils import Vector


folder = Path(sys.argv[sys.argv.index("--") + 1])
job = json.loads((folder / "job.json").read_text())
cfg = job["photo"]
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
if "FINISHED" not in bpy.ops.import_scene.gltf(filepath=str(folder / "scene.glb")):
    raise RuntimeError("Blender could not import the Flint model")
eye, target, fov = job["eye"], job["target"], job["fov"]
if bpy.data.actions:
    scene.frame_set(int(min(a.frame_range[0] for a in bpy.data.actions)))


def xyz(v):
    x, y, z = v
    return Vector((x, -z, y)) * 0.001


def panel(spec):
    p = xyz(spec["pos"])
    n = (xyz(spec["target"]) - p).normalized()
    up = (0, -1, 0) if abs(n.z) > 0.999999 else (0, 0, 1)
    x = n.cross(Vector(up)).normalized() * (0.0005 * spec["size"][0])
    y = x.normalized().cross(n) * (0.0005 * spec["size"][1])
    mesh = bpy.data.meshes.new("Rectangle")
    mesh.from_pydata([p - x - y, p - x + y, p + x + y, p + x - y], [], [(0, 1, 2, 3)])
    mesh.update()
    assert mesh.polygons[0].normal.dot(n) > 0.999
    obj = bpy.data.objects.new("Softbox", mesh)
    scene.collection.objects.link(obj)
    mat = bpy.data.materials.new("Emitter")
    obj.data.materials.append(mat)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    light = nodes.new("ShaderNodeEmission")
    light.inputs[0].default_value = (*spec["radiance"], 1)
    mix = nodes.new("ShaderNodeMixShader")
    links.new(nodes.new("ShaderNodeNewGeometry").outputs["Backfacing"], mix.inputs[0])
    links.new(light.outputs[0], mix.inputs[1])
    links.new(nodes.new("ShaderNodeBsdfTransparent").outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])


for spec in cfg["lights"]:
    panel(spec)
bpy.ops.mesh.primitive_circle_add(
    vertices=256, radius=0.001 * cfg["floor_radius"], fill_type="NGON"
)
mat = bpy.data.materials.new("Paper")
mat.use_nodes = True
bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
bsdf.inputs["Base Color"].default_value = (*cfg["floor"], 1)
bsdf.inputs["Roughness"].default_value = cfg["floor_rough"]
bpy.context.object.data.materials.append(mat)
scene.world = bpy.data.worlds.new("Neutral")
scene.world.use_nodes = True
bg = next(n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND")
bg.inputs[0].default_value = (0.16, 0.16, 0.16, 1)
bpy.ops.object.camera_add(location=xyz(eye))
cam = bpy.context.object
scene.camera = cam
cam.rotation_euler = (xyz(target) - cam.location).to_track_quat("-Z", "Y").to_euler()
cam.data.angle = math.radians(fov)
cam.data.clip_start = 0.001
r = scene.render
r.engine = "CYCLES"
r.threads_mode = "FIXED"
r.threads = job["workers"]
print("CYCLES_CPU_THREADS", r.threads, flush=True)
r.resolution_x = r.resolution_y = job["width"]
r.resolution_percentage = 100
r.image_settings.file_format = "OPEN_EXR"
r.image_settings.color_depth = "32"
r.image_settings.color_mode = "RGB"
r.image_settings.exr_codec = "NONE"
r.use_persistent_data = True
cycle = scene.cycles
cycle.device = "CPU"
cycle.samples = job["spp"]
cycle.use_adaptive_sampling = False
cycle.use_denoising = False
cycle.max_bounces = cycle.diffuse_bounces = cycle.glossy_bounces = (
    cycle.transmission_bounces
) = cfg["bounces"]
cycle.sample_clamp_direct = cycle.sample_clamp_indirect = 10
cycle.pixel_filter_type = "BOX"
cycle.blur_glossy = 0

times = []
for i in range(job["runs"] + 1):
    dest = folder / f"cycles{i}.exr"
    if dest.exists():
        raise FileExistsError(dest)
    r.filepath = str(dest)
    start = perf_counter()
    status = bpy.ops.render.render(write_still=True)
    elapsed = (perf_counter() - start) * 1000
    if "FINISHED" not in status or not dest.is_file():
        raise RuntimeError("No Cycles control image")
    if i:
        times.append(elapsed)
with (folder / "cycles.json").open("x") as output:
    json.dump(dict(blender=bpy.app.version_string, threads=r.threads, ms=times,
                   median_ms=median(times)), output)
