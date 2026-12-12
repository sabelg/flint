"""Capture evaluated mesh surfaces in Blender world coordinates, with pixel-centre calibration."""

import json
import struct
import tempfile
import zlib
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def write_mask(path, mask):
    height, width = mask.shape

    def chunk(tag, data):
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data))
        )

    rows = b"".join(b"\0" + row.tobytes() for row in mask)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">2I5B", width, height, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def calibration(camera, scene, width, height):
    if camera.data.type != "PERSP":
        raise ValueError("Select a perspective camera")
    frame = camera.data.view_frame(scene=scene)
    x, y = np.array([(v.x / -v.z, v.y / -v.z) for v in frame]).T
    fx, fy = width / np.ptp(x), height / np.ptp(y)
    k = np.array([[fx, 0, -x.min() * fx - 0.5], [0, fy, y.max() * fy - 0.5], [0, 0, 1]])
    # Cameras ignore object scale. CV coordinates point right, down and forward.
    world = np.array(camera.matrix_world.normalized())
    extrinsic = np.diag([1.0, -1.0, -1.0, 1.0]) @ np.linalg.inv(world)
    return k, extrinsic


def geometry_depth(tree, k, extrinsic, camera, width, height):
    world = np.linalg.inv(extrinsic)
    rotation = world[:3, :3]
    origin = Vector(world[:3, 3])
    near, far = camera.data.clip_start, camera.data.clip_end
    depth = np.zeros((height, width), dtype=np.float32)
    for y in range(height):
        sy = (y - k[1, 2]) / k[1, 1]
        for x in range(width):
            sx = (x - k[0, 2]) / k[0, 0]
            ray = Vector(rotation[:, 0] * sx + rotation[:, 1] * sy + rotation[:, 2])
            length = ray.length
            ray.normalize()
            _, _, index, distance = tree.ray_cast(
                origin + ray * (near * length), ray, (far - near) * length
            )
            if index is not None:
                depth[y, x] = near + distance / length
    return depth


def capture(context, meshes, cameras, destination):
    """Publish a complete capture directory. Leave source objects and render settings intact."""
    destination = Path(destination)
    if destination.exists() or not meshes or not cameras:
        raise ValueError(
            "Choose a fresh output directory, at least one mesh and a camera"
        )
    if any(o.type != "MESH" for o in meshes) or any(
        o.type != "CAMERA" or o.data.type != "PERSP" for o in cameras
    ):
        raise ValueError("Capture expects meshes and perspective cameras")
    source = context.scene
    graph = context.evaluated_depsgraph_get()
    scene = bpy.data.scenes.new("Flint isolated capture")
    created, mesh_data, camera_data, light_data = [], [], [], []
    try:
        # Freeze evaluated geometry and transforms at the current frame, without
        # bringing animation, collection instances or other scene surfaces into the capture.
        vertices, triangles = [], []
        for obj in meshes:
            evaluated = obj.evaluated_get(graph)
            data = bpy.data.meshes.new_from_object(
                evaluated, preserve_all_data_layers=True, depsgraph=graph
            )
            mesh_data.append(data)
            copy = bpy.data.objects.new(obj.name + " capture", data)
            created.append(copy)
            scene.collection.objects.link(copy)
            copy.matrix_world = evaluated.matrix_world.copy()
            for slot, original in zip(copy.material_slots, evaluated.material_slots):
                slot.material = original.material
            offset = len(vertices)
            vertices.extend(copy.matrix_world @ v.co for v in data.vertices)
            data.calc_loop_triangles()
            triangles.extend(
                tuple(offset + i for i in t.vertices) for t in data.loop_triangles
            )
        if not triangles:
            raise ValueError("The selected meshes have no evaluated triangles")
        tree = BVHTree.FromPolygons(vertices, triangles, all_triangles=True)
        for obj in source.objects:
            if (
                obj.type == "LIGHT"
                and not obj.hide_render
                and obj.visible_get(view_layer=context.view_layer)
            ):
                evaluated = obj.evaluated_get(graph)
                data = evaluated.data.copy()
                light_data.append(data)
                light = bpy.data.objects.new(obj.name + " capture", data)
                created.append(light)
                scene.collection.objects.link(light)
                light.matrix_world = evaluated.matrix_world.copy()
        scene.world = source.world
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 8
        scene.cycles.use_denoising = False
        scene.render.film_transparent = True
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGBA"
        for attr in (
            "resolution_x",
            "resolution_y",
            "resolution_percentage",
            "pixel_aspect_x",
            "pixel_aspect_y",
        ):
            setattr(scene.render, attr, getattr(source.render, attr))
        scene.view_settings.view_transform = source.view_settings.view_transform
        scene.view_settings.look = source.view_settings.look
        scene.view_settings.exposure = source.view_settings.exposure
        scene.view_settings.gamma = source.view_settings.gamma
        width, height = [
            max(1, int(a * scene.render.resolution_percentage / 100))
            for a in (scene.render.resolution_x, scene.render.resolution_y)
        ]
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
            stage = Path(temp) / "capture"
            stage.mkdir()
            manifest = dict(
                format="flint.capture.v1",
                frame=source.frame_current,
                meshes=[o.name for o in meshes],
                depth_units="Blender units, optical-axis Z; zero is background",
                views=[],
            )
            for i, original in enumerate(cameras):
                evaluated = original.evaluated_get(graph)
                data = evaluated.data.copy()
                data.dof.use_dof = False
                camera_data.append(data)
                cam = bpy.data.objects.new(original.name + " capture", data)
                created.append(cam)
                scene.collection.objects.link(cam)
                cam.matrix_world = evaluated.matrix_world.copy()
                scene.camera = cam
                k, extrinsic = calibration(cam, scene, width, height)
                prefix = f"view-{i:03d}"
                rgb, mask, depthfile = [
                    prefix + suffix
                    for suffix in ("-rgb.png", "-mask.png", "-depth.npy")
                ]
                scene.render.filepath = str((stage / rgb).resolve())
                bpy.ops.render.render(write_still=True, scene=scene.name)
                depth = geometry_depth(tree, k, extrinsic, cam, width, height)
                np.save(stage / depthfile, depth, allow_pickle=False)
                write_mask(stage / mask, (depth > 0).astype("uint8") * 255)
                manifest["views"].append(
                    dict(
                        camera=original.name,
                        rgb=rgb,
                        mask=mask,
                        depth=depthfile,
                        intrinsics=k.tolist(),
                        world_to_camera_cv=extrinsic.tolist(),
                        width=width,
                        height=height,
                        crop_xywh=[0, 0, width, height],
                        clip=[data.clip_start, data.clip_end],
                    )
                )
            (stage / "capture.json").write_text(json.dumps(manifest, indent=2))
            stage.rename(destination)
    finally:
        bpy.data.scenes.remove(scene)
        for obj in created:
            bpy.data.objects.remove(obj, do_unlink=True)
        for collection, items in (
            (bpy.data.meshes, mesh_data),
            (bpy.data.cameras, camera_data),
            (bpy.data.lights, light_data),
        ):
            for item in items:
                collection.remove(item)
