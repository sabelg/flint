"""Compare learned and geodesic weights using the same skeleton and eight keyed poses."""

import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

from acvd.scene import Scene
from PIL import Image, ImageDraw

from . import interpreter
from .native import run

POSES = (
    "Rest",
    "Shoulder +",
    "Shoulder -",
    "Knee +",
    "Knee -",
    "Hip +",
    "Hip -",
    "Combined",
)


def add_clip(scene, names):
    doc = scene.doc
    joints = {j for skin in doc["skins"] for j in skin["joints"]}
    ids = []
    for name in names:
        matches = [i for i in joints if doc["nodes"][i].get("name") == name]
        if len(matches) != 1 or "matrix" in doc["nodes"][matches[0]]:
            raise ValueError(f"expected one TRS joint named {name!r}")
        ids.append(matches[0])
    if len(set(ids)) != 3:
        raise ValueError("choose three distinct joints")
    times = scene.append(
        [(float(i),) for i in range(8)], 5126, "SCALAR", {"min": [0], "max": [7]}
    )
    clip = {"name": "Flint bend review", "samplers": [], "channels": []}
    for i, node in enumerate(ids):
        x, y, z, w = doc["nodes"][node].get("rotation", (0, 0, 0, 1))
        keys = []
        for frame in range(8):
            angle = (
                1 if frame in (1 + i * 2, 7) else -1 if frame == 2 + i * 2 else 0
            ) * (40, 65, 35)[i]
            c, s = math.cos(math.radians(angle) / 2), math.sin(math.radians(angle) / 2)
            # Shoulder swings around local Z. Knee and hip flex around local X.
            keys.append(
                (x * c + y * s, y * c - x * s, z * c + w * s, w * c - z * s)
                if i == 0
                else (x * c + w * s, y * c + z * s, z * c - y * s, w * c - x * s)
            )
        out = scene.append(keys, 5126, "VEC4")
        clip["samplers"].append(
            {"input": times, "output": out, "interpolation": "LINEAR"}
        )
        clip["channels"].append(
            {"sampler": i, "target": {"node": node, "path": "rotation"}}
        )
    doc.setdefault("animations", []).append(clip)


def apply_weights(scene, data):
    offset = 0
    total = 0
    for mesh in scene.doc["meshes"]:
        for prim in mesh["primitives"]:
            attrs = prim["attributes"]
            (count,) = struct.unpack_from("<I", data, offset)
            offset += 4
            if count != scene.entry("accessors", attrs["POSITION"])["count"]:
                raise ValueError("vertex correspondence lost while binding")
            weights, joints = [], []
            for _ in range(count):
                row = struct.unpack_from("<IfIfIfIf", data, offset)
                offset += 32
                js, ws = row[::2], row[1::2]
                if (
                    not all(math.isfinite(k) and k >= 0 for k in ws)
                    or abs(sum(ws) - 1) > 0.001
                ):
                    raise ValueError("invalid geodesic weights")
                joints.append(js)
                weights.append(ws)
            total += count
            for k in list(attrs):
                if k.startswith(("JOINTS_", "WEIGHTS_")):
                    del attrs[k]
            attrs["JOINTS_0"] = scene.append(joints, 5123, "VEC4", vertex=True)
            attrs["WEIGHTS_0"] = scene.append(weights, 5126, "VEC4", vertex=True)
    if offset != len(data):
        raise ValueError("primitive correspondence lost while binding")
    return {"vertices": total}


def predict(repo, python, source, work):
    """Use UniRig's Python entry points and isolate both preprocessing passes."""
    skeleton, skin, result = (
        work / f for f in ("skeleton.fbx", "skin.fbx", "proposal.glb")
    )
    tasks = [
        (source, skeleton, "quick_inference_skeleton_articulationxl_ar_256"),
        (skeleton, skin, "quick_inference_unirig_skin"),
    ]
    for input_path, output_path, task in tasks:
        cache = work / (output_path.stem + "-npz")
        subprocess.run(
            [
                python,
                "-m",
                "src.data.extract",
                "--config=configs/data/quick_inference.yaml",
                "--num_runs=1",
                "--id=0",
                "--force_override=true",
                "--faces_target_count=50000",
                "--require_suffix=obj,fbx,FBX,dae,glb,gltf,vrm",
                "--time=flint",
                f"--input={input_path}",
                f"--output_dir={cache}",
            ],
            cwd=repo,
            check=True,
        )
        command = [
            python,
            "run.py",
            f"--task=configs/task/{task}.yaml",
            "--seed=12345",
            f"--input={input_path}",
            f"--output={output_path}",
            f"--npz_dir={cache}",
        ]
        if output_path == skin:
            command.append("--data_name=raw_data.npz")
        subprocess.run(command, cwd=repo, check=True)
        if not output_path.is_file():
            raise ValueError(f"UniRig did not produce {output_path.name}")
    subprocess.run(
        [
            python,
            "-m",
            "src.inference.merge",
            "--num_runs=1",
            "--id=0",
            "--require_suffix=obj,fbx,FBX,dae,glb,gltf,vrm",
            f"--source={skin}",
            f"--target={source}",
            f"--output={result}",
        ],
        cwd=repo,
        check=True,
    )
    return result


def parse_strain(output):
    rows = []
    for line in output.splitlines():
        frame, count, doubled, maximum, mean = line.split()
        if int(frame) != len(rows):
            raise ValueError("missing native pose measurement")
        rows.append(
            {
                "pose": POSES[int(frame)],
                "triangle_edge_samples": int(count),
                "stretched_past_2x": int(doubled),
                "maximum_stretch": float(maximum),
                "mean_absolute_strain": float(mean),
            }
        )
    if len(rows) != len(POSES):
        raise ValueError("incomplete native pose measurements")
    return rows


def main(argv):
    p = argparse.ArgumentParser(prog="flint charpipe auto-rig", description=__doc__)
    p.add_argument(
        "input",
        type=Path,
        help="Static model for inference, or an already skinned proposal",
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument(
        "--unirig",
        type=Path,
        help="Checkout with configured upstream inference environment",
    )
    g.add_argument("--unirig-bin", type=Path, help="Flint UniRig inference executable")
    p.add_argument(
        "--weights", type=Path, help="Converted ONNX graph directory for --unirig-bin"
    )
    p.add_argument(
        "--cpu", action="store_true", help="Run the converted UniRig graphs on CPU"
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--joints", nargs=3, metavar=("SHOULDER", "KNEE", "HIP"))
    mode.add_argument(
        "--propose-only",
        action="store_true",
        help="Save the skinned GLB and list joint names before choosing bends",
    )
    p.add_argument(
        "--python",
        type=interpreter,
        default="python",
        help="Interpreter for the upstream UniRig environment",
    )
    p.add_argument("--out", type=Path, required=True, help="New comparison directory")
    a = p.parse_args(argv)
    if bool(a.weights) != bool(a.unirig_bin):
        p.error("--unirig-bin and --weights must be supplied together")
    if a.cpu and not a.unirig_bin:
        p.error("--cpu applies to --unirig-bin")
    if a.out.exists():
        p.error("choose a new output directory")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as tmp:
        work = Path(tmp).resolve()
        dest = work / "comparison"
        dest.mkdir()
        proposal = a.input.resolve(strict=True)
        if a.unirig_bin:
            result = work / "proposal.glb"
            command = [a.unirig_bin.resolve(), a.weights.resolve(), proposal, result]
            if a.cpu:
                command.append("--cpu")
            subprocess.run(command, check=True)
            proposal = result
        elif a.unirig:
            proposal = predict(a.unirig.resolve(), a.python, proposal, work)
        scene = Scene.read(proposal)
        if not scene.doc.get("skins"):
            raise ValueError("the proposal must contain a skin")
        if a.propose_only:
            shutil.copyfile(proposal, dest / "proposal.glb")
            report = {
                "joint_names": [
                    [scene.doc["nodes"][j].get("name", "") for j in skin["joints"]]
                    for skin in scene.doc["skins"]
                ]
            }
            (dest / "report.json").write_text(json.dumps(report, indent=2))
            os.rename(dest, a.out)
            print(json.dumps(report))
            return 0
        add_clip(scene, a.joints)
        learned = dest / "proposal.glb"
        learned.write_bytes(scene.encode())
        run("rig", "bind", learned, work / "weights")
        report = apply_weights(scene, (work / "weights").read_bytes())
        native = dest / "geodesic.glb"
        native.write_bytes(scene.encode())
        sheet = Image.new("RGB", (4 * 256, 4 * 206), "#202c38")
        draw = ImageDraw.Draw(sheet)
        report["deformation"] = {}
        for row, asset in enumerate((learned, native)):
            frames = work / asset.stem
            frames.mkdir()
            stats = run("rig", "poses", asset, frames, capture=True)
            report["deformation"][asset.stem] = parse_strain(stats.stdout)
            for frame, name in enumerate(POSES):
                x, y = frame % 4 * 256, (row * 2 + frame // 4) * 206
                with Image.open(frames / f"{frame}.png") as img:
                    sheet.paste(
                        img.resize((256, 180), Image.Resampling.LANCZOS), (x, y)
                    )
                draw.text((x + 8, y + 184), f"{asset.stem} | {name}", fill="white")
        sheet.save(dest / "poses.png")
        report.update(
            joints=a.joints,
            poses=list(POSES),
            source=str(a.input),
            comparison="same skeleton",
        )
        (dest / "report.json").write_text(json.dumps(report, indent=2))
        os.rename(dest, a.out)
    print(json.dumps(report))
    return 0
