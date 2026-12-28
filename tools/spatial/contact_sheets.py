"""Build labelled contact sheets from the inventory thumbnails.

Usage: contact_sheets.py <inventory folder> [--columns 6] [--rows 5]
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inventory")
    parser.add_argument("--columns", type=int, default=6)
    parser.add_argument("--rows", type=int, default=5)
    opts = parser.parse_args()
    root = Path(opts.inventory)
    rows = json.loads((root / "manifest.json").read_text())["photographs"]
    out = root / "contact"
    out.mkdir(exist_ok=True)
    w, h, per = 320, 240, opts.columns * opts.rows
    for start in range(0, len(rows), per):
        sheet = np.full((opts.rows * (h + 22), opts.columns * w, 3), 24, np.uint8)
        for i, row in enumerate(rows[start : start + per]):
            im = cv2.imread(str(root / "thumb" / (Path(row["file"]).stem + ".jpg")))
            scale = min(w / im.shape[1], h / im.shape[0])
            im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            y, x = (i // opts.columns) * (h + 22), (i % opts.columns) * w
            oy, ox = (h - im.shape[0]) // 2, (w - im.shape[1]) // 2
            sheet[y + oy : y + oy + im.shape[0], x + ox : x + ox + im.shape[1]] = im
            label = f"{Path(row['file']).stem[4:]} {row['timestamp'][11:]} {row.get('gps_alt_m') or 0:.0f}m"
            cv2.putText(sheet, label, (x + 4, y + h + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.imwrite(str(out / f"sheet-{start // per + 1:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(len(list(out.glob("sheet-*.jpg"))), "sheets in", out)


if __name__ == "__main__":
    main()
