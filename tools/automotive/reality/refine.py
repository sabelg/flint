"""Refine training cameras against prior rendered landmarks, retaining original validation poses."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares


def align(pred, target, mask, intrinsics, depth):
    """Return the camera correction from robust metric 3D to tracked 2D correspondences."""
    k = np.asarray(intrinsics, float)
    a = cv2.goodFeaturesToTrack(
        pred, 600, 0.003, 8, mask=cv2.erode(mask, np.ones((17, 17), np.uint8))
    )
    if a is None or len(a) < 24:
        return None
    b, f, _ = cv2.calcOpticalFlowPyrLK(
        pred, target, a, None, winSize=(21, 21), maxLevel=2
    )
    cycle, g, _ = cv2.calcOpticalFlowPyrLK(
        target, pred, b, None, winSize=(21, 21), maxLevel=2
    )
    valid = (
        (f * g).ravel().astype(bool)
        & (np.linalg.norm((a - cycle)[:, 0], axis=1) < 0.85)
        & (np.linalg.norm((a - b)[:, 0], axis=1) < 14)
    )
    a, b = a[valid, 0], b[valid, 0]
    if len(a) < 20:
        return None
    z = (
        cv2.resize(depth, pred.shape[::-1], interpolation=cv2.INTER_NEAREST)[
            tuple(np.rint(a).astype(int).T[::-1])
        ]
        * 0.001
    )
    keep = z > 0.15
    if keep.sum() < 20:
        return None
    xyz = (np.c_[a[keep], np.ones(keep.sum())] @ np.linalg.inv(k).T) * z[keep, None]

    def residual(v):
        proj = (xyz @ cv2.Rodrigues(v[:3])[0].T + v[3:]) @ k.T
        return np.r_[
            (proj[:, :2] / proj[:, 2:] - b[keep]).ravel(), v[:3] * 180, v[3:] * 75
        ]

    before = residual(np.zeros(6))
    result = least_squares(
        residual, np.zeros(6), loss="soft_l1", f_scale=1.0, max_nfev=24
    )
    v = result.x
    if np.linalg.norm(v[:3]) > 0.023 or np.linalg.norm(v[3:]) > 0.048:
        return None
    after = residual(v)
    if np.median(abs(after)) >= np.median(abs(before)):
        return None
    matrix = np.eye(4)
    matrix[:3, :3] = cv2.Rodrigues(v[:3])[0]
    matrix[:3, 3] = v[3:]
    return matrix, {
        "points": int(keep.sum()),
        "before": float(np.median(abs(before))),
        "after": float(np.median(abs(after))),
    }


def run(base, frames, renders, dest):
    rows = json.loads((frames / "cameras.json").read_text())
    depths = {
        row["source"]: base / row["depth"]["path"]
        for row in json.loads((base / "metadata/manifest-v2.json").read_text())[
            "frames"
        ]
    }
    dest.mkdir()
    for key in ["images", "masks"]:
        (dest / key).symlink_to((frames / key).resolve(), target_is_directory=True)
    stats = {}
    for row in rows:
        if row["role"] != "training":
            continue
        src = Path(row["image"])
        result = align(
            cv2.imread(str(renders / src.name), 0),
            cv2.imread(str(frames / src), 0),
            cv2.imread(str(frames / row["mask"]), 0),
            row["K"],
            cv2.imread(str(depths[row["source"]]), -1),
        )
        if result is not None:
            tf, stats[src.name] = result
            row["c2w"] = (np.array(row["c2w"]) @ np.linalg.inv(tf)).tolist()
    (dest / "cameras.json").write_text(json.dumps(rows))
    (dest / "corrections.json").write_text(json.dumps(stats, indent=2))
    print(
        len(stats),
        "corrected",
        np.mean([[r["before"], r["after"]] for r in stats.values()], axis=0),
    )


if __name__ == "__main__":
    cv2.setNumThreads(2)
    run(*map(Path, sys.argv[1:]))
