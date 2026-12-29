"""Score every reserved view against its masked photograph, never against training views."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import structural_similarity


def compare(render, ref):
    image = cv2.imread(str(render))
    rgba = cv2.imread(str(ref), cv2.IMREAD_UNCHANGED)
    if image is None or rgba is None or rgba.shape != (*image.shape[:2], 4):
        raise ValueError(f"Missing or mismatched pair {render.name}")
    mask = rgba[:, :, 3] > 127
    pred = image.max(2) > 10
    target = rgba[:, :, :3].copy()
    target[~mask] = 0
    mse = np.mean((image[mask].astype(np.float32) - target[mask]) ** 2)
    _, score = structural_similarity(
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
        cv2.cvtColor(target, cv2.COLOR_BGR2GRAY),
        full=True,
        data_range=255,
    )
    return {
        "name": ref.name,
        "foreground_PSNR_dB": float(-10 * np.log10(max(mse, 1.0e-9) / 255**2)),
        "foreground_SSIM": float(score[mask].mean()),
        "mask_IoU": float((pred & mask).sum() / (pred | mask).sum()),
    }


def run(root, dest):
    data = json.loads((root / "split.json").read_text())
    if set(data["train"]) & set(data["held_out"]):
        raise ValueError("Split overlap")
    refs = [root / "data" / k for k in data["held_out"]]
    if not refs:
        raise ValueError("No independent frames")
    for folder in sorted(dest.iterdir()):
        if not folder.is_dir():
            continue
        with ThreadPoolExecutor(4) as pool:
            rows = list(
                pool.map(
                    lambda ref, folder=folder: compare(folder / ref.name, ref), refs
                )
            )
        means = {
            k: float(np.mean([row[k] for row in rows])) for k in rows[0] if k != "name"
        }
        print(folder.name, means, flush=True)
        (folder / "metrics.json").write_text(
            json.dumps({"mean": means, "frames": rows}, indent=2)
        )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
