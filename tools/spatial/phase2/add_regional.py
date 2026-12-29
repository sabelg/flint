"""Append regional tie points to an existing feature/match import set.
Usage: add_regional.py <base import dir> <regional.json> <out dir> [--cap 1500]"""

import json
import random
import sys
from pathlib import Path

base, regional, out = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3])
cap = int(sys.argv[5]) if len(sys.argv) > 5 else 1500
names = {Path(n).stem: n for n in (base / "images.txt").read_text().split()}
random.seed(7)
used = {s: {} for s in names}
blocks = []
for s1, s2, pairs in regional["matches"]:
    if len(pairs) > cap:
        pairs = random.sample(pairs, cap)
    rows = []
    for u, v in pairs:
        rows.append((used[s1].setdefault(u, len(used[s1])), used[s2].setdefault(v, len(used[s2]))))
    blocks.append((s1, s2, rows))
zeros = " ".join(["0"] * 128)
count = {}
for stem, name in names.items():
    lines = (base / "features" / (name + ".txt")).read_text().splitlines()
    n = int(lines[0].split()[0])
    count[stem] = n
    extra = sorted(used[stem].items(), key=lambda kv: kv[1])
    target = out / "features" / (name + ".txt")
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w") as fh:
        fh.write(f"{n + len(extra)} 128\n" + "\n".join(lines[1:1 + n]) + "\n")
        for k, _ in extra:
            x, y = regional["keypoints"][stem][k]
            fh.write(f"{x:.2f} {y:.2f} 1 0 {zeros}\n")
existing = {}
block = None
for line in (base / "matches.txt").read_text().splitlines():
    if not line.strip():
        block = None
    elif block is None:
        block = existing.setdefault(tuple(line.split()), [])
    else:
        block.append(line)
for s1, s2, rows in blocks:
    a, b = names[s1], names[s2]
    if (b, a) in existing:
        existing[(b, a)].extend(f"{v + count[s2]} {u + count[s1]}" for u, v in rows)
    else:
        existing.setdefault((a, b), []).extend(f"{u + count[s1]} {v + count[s2]}" for u, v in rows)
with open(out / "matches.txt", "w") as fh:
    for (a, b), rows in existing.items():
        if rows:
            fh.write(f"{a} {b}\n" + "\n".join(rows) + "\n\n")
(out / "images.txt").write_text((base / "images.txt").read_text())
print(len(blocks), "regional pairs,", sum(len(r) for _, _, r in blocks), "tie points added;", len(existing), "pairs in total")
