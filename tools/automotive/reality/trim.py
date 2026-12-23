"""Constrain packed Gaussians to measured training silhouettes in world space."""

import json
import sys
from pathlib import Path

import numpy as np
from reality.fusion import foreground
from surface import View


def trim(frames, config, src, output):
    rows = json.loads((frames / "cameras.json").read_text())
    packed = np.fromfile(src.with_suffix(".splat"), "<f4").reshape(-1, 8)
    sh = np.fromfile(src.with_suffix(".shbin"), "<u2").reshape(-1, 16)
    if len(packed) != len(sh):
        raise ValueError("Mismatched coefficients")
    xyz = packed[:, :3]
    visible = np.zeros(len(xyz), np.int32)
    excluded = visible.copy()
    for row in rows:
        if row["role"] != "training":
            continue
        distance, valid = View(frames, row).sample(xyz)
        visible += valid
        excluded += valid & (distance < -4)
    lo, hi = config["bounds"]
    keep = ((xyz > lo) & (xyz < hi)).all(1) & foreground(xyz, config.get("selection"))
    keep &= (visible >= 5) & (excluded <= visible * 0.055)
    if not keep.any():
        raise ValueError("No supported samples")
    print(int(keep.sum()), len(keep))
    for suffix, arr in [(".splat", packed), (".shbin", sh)]:
        with output.with_suffix(suffix).open("xb") as file:
            arr[keep].tofile(file)


if __name__ == "__main__":
    frames, cfg, src, out = map(Path, sys.argv[1:])
    trim(frames, json.loads(cfg.read_text()), src, out)
