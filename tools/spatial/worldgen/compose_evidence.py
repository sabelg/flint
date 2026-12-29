"""Side-by-side comparison sheets from the screenshots evidence.mjs takes.

    python compose_evidence.py <views folder> <views.json spec> <originals folder> <out folder>

For a view that names a photograph, the sheet shows the photograph beside the twin rendered from that
photograph's stored camera pose; the twin image is cropped to the photograph's field of view. Every view
also gets a sheet of the generated twin beside the Reality Scan from the same camera. Originals are only read.
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

TWIN_FOV = 62.0  # vertical degrees of the page's camera; each photograph view gives its own calibrated "vfov_deg"


def label(image, text):
    out = image.copy()
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(out, (12, 12), (26 + w, 30 + h), (34, 48, 42), -1)
    cv2.putText(out, text, (19, 20 + h), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (236, 246, 248), 2, cv2.LINE_AA)
    return out


def pair(left, right, texts, width=1100):
    tiles = [label(cv2.resize(im, (width, int(width * im.shape[0] / im.shape[1])), interpolation=cv2.INTER_AREA), t) for im, t in zip((left, right), texts)]
    height = min(t.shape[0] for t in tiles)
    return np.hstack([tiles[0][:height], np.full((height, 8, 3), 255, np.uint8), tiles[1][:height]])


def main():
    views, spec, originals, out = (Path(a) for a in sys.argv[1:5])
    out.mkdir(parents=True, exist_ok=True)
    for v in json.loads(spec.read_text()):
        twin = cv2.imread(str(views / f"{v['name']}-twin.png"))
        scan = cv2.imread(str(views / f"{v['name']}-scan.png"))
        if twin is None:
            continue
        if scan is not None:
            cv2.imwrite(str(out / f"{v['name']}--twin-vs-reality-scan.jpg"), pair(twin, scan, ("Phase III generated twin", "Phase II reality scan, same camera")), [cv2.IMWRITE_JPEG_QUALITY, 88])
        if v.get("photo"):
            photo = cv2.imread(str(originals / v["photo"]))
            k = math.tan(math.radians(v["vfov_deg"] / 2)) / math.tan(math.radians(TWIN_FOV / 2))
            h, w = twin.shape[:2]
            ch, cw = int(h * k), int(h * k * photo.shape[1] / photo.shape[0])
            crop = twin[(h - ch) // 2:(h + ch) // 2, (w - cw) // 2:(w + cw) // 2]
            cv2.imwrite(str(out / f"{v['name']}--photograph-vs-twin.jpg"), pair(photo, crop, (f"Photograph {v['photo']}", "Generated twin from the photograph's camera pose")), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"sheets in {out}")


if __name__ == "__main__":
    main()
