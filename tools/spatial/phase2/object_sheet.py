"""Contact sheet of every observation of one object: calibrated crop, mask outline, photograph,
range, viewing direction. Usage: object_sheet.py <object dir> [...]"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np


def sheet(folder, cell=360, cols=6):
    meta = json.loads((folder / "views.json").read_text())
    views = sorted(meta["views"], key=lambda v: v["range_m"])
    rows = max(1, -(-len(views) // cols))
    canvas = np.full((rows * (cell + 34) + 40, cols * cell, 3), 22, np.uint8)
    cv2.putText(canvas, f"{meta['object']['code']}  {len(views)} photographs  azimuth coverage {meta['azimuth_coverage_deg']} deg", (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (235, 235, 235), 2, cv2.LINE_AA)
    for i, v in enumerate(views):
        im = cv2.imread(str(folder / "images" / v["image"]))
        mask = cv2.imread(str(folder / "masks" / (v["image"] + ".png")), 0)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(im, contours, -1, (0, 220, 255), max(1, im.shape[1] // 300))
        s = cell / max(im.shape[:2])
        im = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
        y, x = 40 + (i // cols) * (cell + 34), (i % cols) * cell
        canvas[y:y + im.shape[0], x:x + im.shape[1]] = im
        cv2.putText(canvas, f"{v['photo'][-4:]} {v['range_m']:.0f} m az {v['azimuth_deg']:.0f} el {v['elevation_deg']:.0f} {v['pixels_per_m']:.0f} px/m", (x + 4, y + cell + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.imwrite(str(folder / "contact-sheet.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])


for f in sys.argv[1:]:
    sheet(Path(f))
