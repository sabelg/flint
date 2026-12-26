"""Score a reopened picture-world GLB against the held-out Middlebury Motorcycle view.

Run with the picture-world skill's scripts on PYTHONPATH. Input files come from
scikit-image v0.25.2. Only motorcycle_left.png enters either inference run.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import cv2
from review import open_export, render

FOCAL_PX = 994.978
BASELINE_M = 0.193001
PRINCIPAL_DX_PX = 31.086


def score(folder, candidate, left, right, disparity):
    output = folder / candidate
    export = open_export(output / "visible-world.glb")
    size = (left.shape[1], left.shape[0])
    ref = render(export, size)
    moved = render(export, size, right_m=BASELINE_M, cx_shift_px=PRINCIPAL_DX_PX)
    valid_src = ref[:, :, 3] > 0
    valid_right = moved[:, :, 3] > 0
    geo = np.load(output / "geometry.npz")
    z = geo["depth_m"]
    valid = geo["valid"] & np.isfinite(disparity) & (disparity + PRINCIPAL_DX_PX > 0)
    if candidate == "anchored":
        valid[size[1] // 2, size[0] // 2] = False
    ground_z = BASELINE_M * FOCAL_PX / (disparity[valid] + PRINCIPAL_DX_PX)
    model_focal = size[0] * float(geo["K_normalized"][0, 0])
    delta = np.abs(
        model_focal * BASELINE_M / z[valid] - PRINCIPAL_DX_PX - disparity[valid]
    )
    flat = np.abs(np.median(disparity[valid]) - disparity[valid])

    def mae(a, b, mask):
        return float(
            np.abs(a[mask, :3].astype(float) - b[mask, :3].astype(float)).mean()
        )

    return dict(
        left_coverage=float(valid_src.mean()),
        left_rgb_mae=mae(ref, left, valid_src),
        right_coverage=float(valid_right.mean()),
        right_rgb_mae=mae(moved, right, valid_right),
        unchanged_photo_right_mae_same_mask=mae(left, right, valid_right),
        evaluated_depth_pixels=int(valid.sum()),
        median_relative_depth_error=float(np.median(abs(z[valid] / ground_z - 1))),
        median_disparity_error_px=float(np.median(delta)),
        p90_disparity_error_px=float(np.percentile(delta, 90)),
        best_constant_median_disparity_error_px=float(np.median(flat)),
        estimated_horizontal_fov_deg=math.degrees(
            2 * math.atan(size[0] / (2 * model_focal))
        ),
    )


def measure_two_views(left, right, disparity, folder):
    # Both real photographs enter this separate baseline. Only disparity truth is held out.
    gray = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in (left, right)]

    def match(a, b, minimum):
        matcher = cv2.StereoSGBM_create(
            minDisparity=minimum,
            numDisparities=128,
            blockSize=5,
            P1=8 * 25,
            P2=32 * 25,
            uniquenessRatio=10,
            speckleWindowSize=75,
            speckleRange=2,
            disp12MaxDiff=1,
        )
        return matcher.compute(a, b).astype(np.float32) / 16

    lr, rl = match(*gray, 0), match(gray[1], gray[0], -128)
    y, x = np.indices(lr.shape)
    xr = np.rint(x - lr).astype(int)
    in_frame = (xr >= 0) & (xr < lr.shape[1])
    reverse = rl[y, np.clip(xr, 0, lr.shape[1] - 1)]
    support = in_frame & (lr > 0) & (reverse >= -128) & (np.abs(lr + reverse) <= 1)
    valid = support & np.isfinite(disparity) & (disparity + PRINCIPAL_DX_PX > 0)
    raw = folder / "anchored" / "geometry.npz"
    geom = np.load(raw)
    valid &= geom["valid"]
    valid[lr.shape[0] // 2, lr.shape[1] // 2] = False
    epe = np.abs(lr[valid] - disparity[valid])
    single_epe = np.abs(
        FOCAL_PX * BASELINE_M / geom["depth_m"][valid]
        - PRINCIPAL_DX_PX
        - disparity[valid]
    )
    depth = FOCAL_PX * BASELINE_M / (lr[valid] + PRINCIPAL_DX_PX)
    truth = FOCAL_PX * BASELINE_M / (disparity[valid] + PRINCIPAL_DX_PX)
    return dict(
        method="OpenCV StereoSGBM, two rectified real views, bidirectional consistency within 1 px",
        valid_fraction_full_image=float(support.mean()),
        evaluated_common_pixels=int(valid.sum()),
        median_disparity_error_px=float(np.median(epe)),
        p90_disparity_error_px=float(np.percentile(epe, 90)),
        anchored_monocular_median_disparity_error_same_pixels=float(
            np.median(single_epe)
        ),
        median_relative_depth_error=float(np.median(abs(depth / truth - 1))),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    left = np.array(Image.open(args.folder / "motorcycle_left.png").convert("RGB"))
    right = np.array(Image.open(args.folder / "motorcycle_right.png").convert("RGB"))
    disparity = np.load(args.folder / "motorcycle_disp.npz")["arr_0"]
    assert disparity.shape == left.shape[:2] == right.shape[:2]
    results = {
        name: score(args.folder, name, left, right, disparity)
        for name in ("single", "known-focal", "anchored")
    }
    print(
        json.dumps(
            dict(
                scene="Middlebury 2014 Motorcycle / scikit-image v0.25.2",
                width=left.shape[1],
                height=left.shape[0],
                baseline_m=BASELINE_M,
                focal_px=FOCAL_PX,
                principal_dx_px=PRINCIPAL_DX_PX,
                candidates=results,
                measured_stereo=measure_two_views(left, right, disparity, args.folder),
            ),
            indent=2,
        )
    )
