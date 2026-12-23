"""Render a bounded still or short camera move with the installed Flint Stage3D binary."""

import json
import math
import os
import subprocess
from pathlib import Path

from PIL import Image


def render(spec, inputs):
    if len(inputs) != 1 or inputs[0]["media"] != "model/gltf-binary":
        raise ValueError("Select one GLB result")
    # Native glTF loaders dispatch by extension. The input itself remains read-only.
    Path("scene.glb").symlink_to(inputs[0]["path"])
    width, height = {
        "preview": (960, 540),
        "high": (1920, 1080),
        "production": (3840, 2160),
    }[spec["resolution"]]
    frames = spec["frames"]
    keys = []
    for i, camera in enumerate(
        [spec["camera"]] + ([spec["end_camera"]] if frames > 1 else [])
    ):
        eye, at = camera["eye"], camera["target"]
        if (
            camera["up"] != [0, 1, 0]
            or not all(math.isfinite(x) and abs(x) <= 1e7 for x in eye + at)
            or math.dist(eye, at) < 1e-5
            or math.hypot(eye[0] - at[0], eye[2] - at[2]) < 1e-7
        ):
            raise ValueError("Camera requires finite, distinct coordinates and Y up")
        keys.append(
            {
                "t": i * (frames - 1) / 24,
                "v": eye + at,
                "fov": camera["vertical_fov_deg"],
                "interp": 1,
            }
        )
    seq = {
        "format": "flseq",
        "version": 2,
        "name": "Studio",
        "fps": 24,
        "duration_sec": frames / 24,
        "tracks": [
            {"id": 1, "kind": 0, "name": "Camera", "muted": False, "keyframes": keys}
        ],
    }
    Path("camera.flseq").write_text(json.dumps(seq))
    job = {
        "scene": "/work/scene.glb",
        "sequence": "/work/camera.flseq",
        "width": width,
        "height": height,
        "mood": spec["mood"],
        "environment": "/engine/render.hdr",
        "fps": 24,
        "indices": list(range(frames)),
        "bindings": [],
        "placements": [],
        "exposure": spec["exposure"],
        "sun": spec["sun"],
    }
    folder = Path("output")
    args = ["/engine/render", "render.json"]
    if frames == 1:
        job["frames"] = "/work/output"
    else:
        args.append("/work/output/tour.mp4")
    Path("render.json").write_text(json.dumps(job))
    subprocess.run(args, check=True)
    if frames == 1:
        path = folder / "0.png"
        with Image.open(path) as im:
            if (
                im.size != (width, height)
                or max(hi - lo for lo, hi in im.convert("RGB").getextrema()) < 2
            ):
                raise ValueError("Empty or incorrectly sized native raster")
        os.replace(path, folder / "production.png")
    else:
        with (folder / "tour.mp4").open("rb") as f:
            if f.read(8)[4:] != b"ftyp":
                raise ValueError("Missing native MP4")
    return {
        "renderer": "Flint Stage3D",
        "resolution": [width, height],
        "frames": frames,
        "fps": 24,
        "camera": spec["camera"],
        "environment": spec["environment"],
        "source_job": spec["source_job"],
    }
