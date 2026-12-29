"""Join SIFT features of an existing COLMAP database with learned features and matches, as one
import set. Indices of the SIFT keypoints are shifted behind the learned ones, so both kinds of
match survive and COLMAP verifies every pair again.

Usage: combine_features.py <sift db> <learned dir> <out dir>
"""

import sqlite3
import sys
from pathlib import Path

import numpy as np

db, learned, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
names = dict(con.execute("select image_id, name from images"))
zeros = " ".join(["0"] * 128)
offset = {}
for image_id, name in names.items():
    src = learned / "features" / (name + ".txt")
    if not src.exists():
        continue
    lines = src.read_text().splitlines()
    count = int(lines[0].split()[0])
    rows, cols, blob = con.execute("select rows, cols, data from keypoints where image_id=?", (image_id,)).fetchone()
    kp = np.frombuffer(blob, np.float32).reshape(rows, cols)
    offset[image_id] = count
    target = out / "features" / (name + ".txt")
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w") as fh:
        fh.write(f"{count + rows} 128\n")
        fh.write("\n".join(lines[1:1 + count]) + "\n")
        for x, y in kp[:, :2]:
            fh.write(f"{x:.2f} {y:.2f} 1 0 {zeros}\n")
pairs = {}
block = None
for line in (learned / "matches.txt").read_text().splitlines():
    if not line.strip():
        block = None
    elif block is None:
        block = pairs.setdefault(tuple(line.split()), [])
    else:
        block.append(line)
added = 0
for pair_id, rows, blob in con.execute("select pair_id, rows, data from matches where rows > 0"):
    a, b = divmod(pair_id, 2147483647)
    if a not in offset or b not in offset:
        continue
    m = np.frombuffer(blob, np.uint32).reshape(rows, 2)
    if (names[b], names[a]) in pairs:
        pairs[(names[b], names[a])].extend(f"{v + offset[b]} {u + offset[a]}" for u, v in m)
    else:
        pairs.setdefault((names[a], names[b]), []).extend(f"{u + offset[a]} {v + offset[b]}" for u, v in m)
    added += rows
with open(out / "matches.txt", "w") as fh:
    for (a, b), block in pairs.items():
        if block:
            fh.write(f"{a} {b}\n" + "\n".join(block) + "\n\n")
print(f"{len(offset)} images, {len(pairs)} pairs, {added} SIFT matches added")
