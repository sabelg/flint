"""Compare matched static WebGPU captures. Motion timings are browser intervals."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import structural_similarity


def read(root, key, size):
    path = root / key
    meta = json.loads(path.with_suffix(".json").read_text())
    assert meta["canvas"] == list(size) and not meta["errors"], key
    pixels = cv2.imread(str(path.with_suffix(".png")), cv2.IMREAD_GRAYSCALE)
    assert pixels.shape == size[::-1] and pixels.std() > 5, key
    motion = cv2.imread(str(root / (key + "-moving.png")), cv2.IMREAD_GRAYSCALE)
    assert motion.shape == pixels.shape and motion.std() > 5, key
    delta = cv2.absdiff(motion, pixels).mean()
    assert delta > 1, (key, delta)
    return pixels, meta, delta


def compare(a, b):
    rows = {}
    failed = []
    for scene in ["villa", "aspen"]:
        for height in [1080, 2160]:
            k = f"{scene}-{height}"
            size = height * 16 // 9, height
            ref, ma, _ = read(a, k, size)
            output, mb, delta = read(b, k, size)
            for field in ("sha256", "shots", "adapter", "chrome"):
                assert ma[field] == mb[field], (k, field)
            score = float(structural_similarity(ref, output, data_range=255))
            if score < 0.98:
                failed.append(k)
            rows[k] = {
                "staticSSIM": round(score, 6),
                "referenceAndReplayLaplacianVariance": [
                    round(float(cv2.Laplacian(i, cv2.CV_32F).var()), 2)
                    for i in (ref, output)
                ],
                "motionMeanChange": round(float(delta), 2),
                "replayFrameMsP50P95": np.percentile(mb["intervals"], [50, 95])
                .round(2)
                .tolist(),
                "replayJSHeapMiB": round(mb["heap"] / 1048576, 1),
            }
    print(json.dumps(rows, indent=2))
    if failed:
        raise SystemExit(f"Inspect static differences in {failed}")


if __name__ == "__main__":
    compare(*map(Path, sys.argv[1:]))
