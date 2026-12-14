"""One project-scoped Brush Vulkan study, run only in the GPU sandbox."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
from calibrated_study import prepare, rectify
from gaussian import export
from models import opening_view
from PIL import Image
from skimage.metrics import structural_similarity


def train(spec, inputs):
    recipes = {
        "preview": (384, 500, 10000),
        "standard": (640, 1500, 32000),
        "ultra": (640, 4500, 40000),
    }
    resolution, steps, limit = recipes[spec["quality"]]
    limit = min(limit, max(1, int(os.getenv("FLINT_GPU_MAX_SPLATS", "40000"))))
    report = json.loads(Path(spec["derived"]["capture.json"]).read_text())
    if len(inputs) > 64:
        raise ValueError("This GPU worker supports up to 64 photos per study")
    paths = {i["id"]: Path(i["path"]) for i in inputs}

    def read(key):
        return paths[key].read_bytes()

    root = Path("calibration")
    manifest = rectify(
        report,
        Path(spec["derived"]["cameras.zip"]).read_bytes(),
        read,
        root,
        resolution,
    )
    study = Path("study")
    prepare(manifest, study, resolution)
    split = json.loads((study / "split.json").read_text())
    if split["seed_points"] >= limit:
        raise ValueError("Training seed exceeds the configured GPU budget")
    out = Path("output")
    checkpoint = Path("checkpoints").resolve()
    Path("cubecl.toml").write_text(
        '[autotune]\nlevel="minimal"\ncache="target"\n[compilation]\ncache="target"\n'
    )
    command = [
        "/engine/brush",
        str((study / "data").resolve()),
        "--total-steps",
        str(steps),
        "--max-resolution",
        str(resolution),
        "--sh-degree",
        "0",
        "--seed",
        "42",
        "--max-splats",
        str(limit),
        "--refine-every",
        "150" if spec["quality"] == "standard" else "100",
        "--export-every",
        "500",
        "--eval-every",
        "500",
        "--eval-save-to-disk",
        "--export-path",
        str(checkpoint),
        "--export-name",
        "model_{iter}.ply",
    ]
    print("Training Gaussian splats", flush=True)
    with Path("brush.log").open("wb") as log:
        status = subprocess.run(
            command, stdout=log, stderr=subprocess.STDOUT, check=False
        )
    completed = sorted(
        checkpoint.glob("model_*.ply"), key=lambda p: int(p.stem.split("_")[-1])
    )
    if not completed:
        with Path("brush.log").open("rb") as log:
            log.seek(max(0, log.seek(0, 2) - 768))
            tail = log.read().decode(errors="replace").splitlines()
        raise ValueError(
            f"Brush exited with {status.returncode}. "
            + (tail[-1][:150] if tail else "No diagnostic")
        )
    ply = completed[-1]
    completed_steps = int(ply.stem.split("_")[-1])
    export(ply, out / "model.splat")
    shutil.copyfile(ply, out / "checkpoint.ply")
    shutil.copyfile(study / "split.json", out / "split.json")
    val = json.loads((study / "data/transforms_val.json").read_text())["frames"]
    scores = []
    for frame in val:
        name = frame["file_path"]
        actual = (
            np.asarray(
                Image.open(checkpoint / f"eval_{completed_steps}" / name).convert(
                    "RGB"
                ),
                np.float32,
            )
            / 255
        )
        expected = (
            np.asarray(Image.open(study / "data" / name).convert("RGB"), np.float32)
            / 255
        )
        scores.append(
            [
                float(-10 * np.log10(max(1e-12, np.mean((actual - expected) ** 2)))),
                float(
                    structural_similarity(
                        actual, expected, channel_axis=2, data_range=1
                    )
                ),
            ]
        )
    data = np.fromfile(out / "model.splat", dtype="u1").reshape(-1, 32)
    pos = data[:, :12].copy().view("<f4").reshape(-1, 3)
    return {
        "opening_view": opening_view(
            json.loads((study / "data/transforms_train.json").read_text())["frames"][0],
            pos,
        ),
        "representation": "trained degree-zero Gaussian splats",
        "steps": completed_steps,
        "requested_steps": steps,
        "trainer_exit": status.returncode,
        "resolution": resolution,
        "count": len(data),
        "bounds": [pos.min(0).tolist(), pos.max(0).tolist()],
        "validation_psnr_db": float(np.mean(scores, axis=0)[0]),
        "validation_ssim": float(np.mean(scores, axis=0)[1]),
        "validation_domain": "full rectified RGB, skimage SSIM",
        "validation_views": len(val),
        "final_views_reserved": sum(r["split"] == "final" for r in split["sources"]),
        "training_views": sum(r["split"] == "train" for r in split["sources"]),
        "pose_source": "SfM bundle adjustment on all registered views",
        "gpu_splat_cap": limit,
    }
