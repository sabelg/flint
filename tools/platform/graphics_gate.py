"""Check an immutable visual-review baseline against a separate candidate directory."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

# Physical GB10 at 860x560. Software-client evidence is recorded separately.
BUDGETS = {
    "plateau-twilight-v1": (18, 6, 0.985),
    "showroom": (18, 7, 0.985),
    "flint-stage-v1": (18, 7, 0.985),
    "daylight": (18, 7, 0.985),
    "outside": (18, 7, 0.985),
    "photo": (18, 6, 0.985),
    "product": (22, 4, 0.99),
}
CONTRACT = (
    "visual_assets",
    "resource_version",
    "opening_camera",
    "renderer_profile",
    "browser",
    "resolution",
    "pixel_ratio",
)


def check(reference, candidate):
    def load(folder):
        return json.loads((folder / "results.json").read_text())

    base, run = load(reference), load(candidate)
    failures = []
    if (
        reference.resolve() == candidate.resolve()
        or not base
        or base.keys() != run.keys()
    ):
        raise ValueError(
            "Two separate runs with the same reference scenes are required"
        )
    scores = {}
    for scene, old in base.items():
        new = run[scene]
        if "error" in new or "error" in old:
            failures.append(f"{scene}: failed to render")
            continue
        if any(old.get(k) != new.get(k) or k not in old for k in CONTRACT):
            failures.append(f"{scene}: camera, renderer or resource contract changed")
        fps, seconds, minimum = BUDGETS[new["renderer_profile"]]
        if (
            new["load_s"] > seconds
            or new["orbit_raf_fps_median"]
            < max(fps, old["orbit_raf_fps_median"] * 0.70)
            or new["orbit_raf_ms_p95"] > max(72, old["orbit_raf_ms_p95"] * 1.75)
        ):
            failures.append(f"{scene}: frame or opening budget exceeded")
        if new["orbit_image_mean_difference"] < 1:
            failures.append(f"{scene}: orbit did not change the image")
        scores[scene] = {}
        for view in ("home", "orbit-3", "zoom", "reset"):
            imgs = []
            for folder in (reference, candidate):
                with Image.open(folder / scene / (view + "-canvas.png")) as img:
                    imgs.append(np.array(img.convert("RGB")))
            a, b = imgs
            if a.shape != b.shape or b.std(axis=(0, 1)).mean() < 3:
                failures.append(f"{scene}/{view}: invalid raster")
                continue
            score = structural_similarity(a, b, channel_axis=2, data_range=255)
            scores[scene][view] = round(float(score), 6)
            if score < minimum:
                failures.append(f"{scene}/{view}: SSIM {score:.4f} below {minimum}")
    return {"passed": not failures, "frames": scores, "failures": failures}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    result = check(args.reference, args.candidate)
    print(json.dumps(result, indent=2))
    raise SystemExit(int(not result["passed"]))
