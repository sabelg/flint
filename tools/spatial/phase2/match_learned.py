"""Learned matching (ALIKED + LightGlue) between every pair of photographs, written in the
text formats COLMAP imports (feature_importer, matches_importer --match_type raw).

COLMAP then verifies every pair geometrically, so a learned match never enters the model unchecked.

Usage: match_learned.py <image root> <image list> <out dir> [--size 3072] [--keypoints 8192]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from lightglue import ALIKED, LightGlue
from lightglue.utils import load_image, rbd

p = argparse.ArgumentParser()
p.add_argument("root")
p.add_argument("list")
p.add_argument("out")
p.add_argument("--size", type=int, default=3072)
p.add_argument("--keypoints", type=int, default=8192)
p.add_argument("--min", type=int, default=25)
a = p.parse_args()

root, out = Path(a.root), Path(a.out)
names = [n for n in Path(a.list).read_text().split() if n]
dev = "cuda"
extractor = ALIKED(max_num_keypoints=a.keypoints, resize=a.size).eval().to(dev)
matcher = LightGlue(features="aliked", filter_threshold=0.2).eval().to(dev)
feats = {}
t0 = time.time()
with torch.inference_mode():
    for n in names:
        f = extractor.extract(load_image(root / n).to(dev))
        feats[n] = {k: v for k, v in f.items()}
        kp = f["keypoints"][0].cpu().numpy()
        target = out / "features" / (n + ".txt")
        target.parent.mkdir(parents=True, exist_ok=True)
        zeros = " ".join(["0"] * 128)
        with open(target, "w") as fh:
            fh.write(f"{len(kp)} 128\n")
            for x, y in kp:
                fh.write(f"{x:.2f} {y:.2f} 1 0 {zeros}\n")
    print(f"extracted {len(names)} images in {time.time() - t0:.0f} s", flush=True)
    report, t0 = [], time.time()
    with open(out / "matches.txt", "w") as fh:
        for i, n1 in enumerate(names):
            for n2 in names[i + 1:]:
                m = rbd(matcher({"image0": feats[n1], "image1": feats[n2]}))["matches"].cpu().numpy()
                report.append([n1, n2, int(len(m))])
                if len(m) < a.min:
                    continue
                fh.write(f"{n1} {n2}\n")
                fh.write("\n".join(f"{u} {v}" for u, v in m))
                fh.write("\n\n")
            print(f"{i + 1}/{len(names)} {time.time() - t0:.0f} s", flush=True)
(out / "raw-pairs.json").write_text(json.dumps(report))
