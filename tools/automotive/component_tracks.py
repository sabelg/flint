"""Review one static capture and one COLMAP text model at a time."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


def review_tracks(model, masks=None, *, min_views=3, max_error=2.0, min_angle=5.0):
    """Require consensus across independent cameras before assigning a component.

    Masks are integer label PNGs in COLMAP pixel coordinates. 0 is background
    and 255 is unknown. No mask means unknown, never implicit foreground.
    """
    if min_views < 2 or not 0 < min_angle < 180 or not 0 < max_error < float("inf"):
        raise ValueError("Invalid quality thresholds")

    def lines(name):
        with (model / name).open(encoding="utf-8") as f:
            for row in f:
                if not row.startswith("#"):
                    yield row.strip()

    sizes = {
        int(c[0]): tuple(map(int, c[2:4]))
        for row in lines("cameras.txt")
        if (c := row.split())
    }
    centers = {}
    hits = defaultdict(dict)
    hashes = {}
    rows = iter(lines("images.txt"))
    for header in rows:
        if not header:
            continue
        row = header.split(maxsplit=9)
        key = int(row[0])
        if key in centers:
            raise ValueError("Duplicate camera observation")
        q = np.asarray(row[1:5], float)
        centers[key] = (
            -Rotation.from_quat(q[[1, 2, 3, 0]])
            .inv()
            .apply(np.asarray(row[5:8], float))
        )
        w, h = sizes[int(row[8])]
        mask = None
        if masks:
            file = masks / f"{key}.png"
            if file.exists():
                with Image.open(file) as im:
                    if im.size != (w, h) or im.mode not in {"P", "L"}:
                        raise ValueError(
                            "Labels must match registered image geometry and use single-byte indices"
                        )
                    mask = np.array(im)
                hashes[key] = hashlib.sha256(file.read_bytes()).hexdigest()
        coords = next(rows, None)
        if coords is None:
            raise ValueError("Missing camera observations")
        values = coords.split()
        if len(values) % 3:
            raise ValueError("Truncated observation")
        for j in range(0, len(values), 3):
            point = int(values[j + 2])
            if point < 0:
                continue
            x, y = np.floor(np.asarray(values[j : j + 2], float)).astype(int)
            if not (0 <= x < w and 0 <= y < h):
                continue
            label = 255 if mask is None else int(mask[y, x])
            hits[point][key] = (j // 3, label)
    flags = Counter()
    components = defaultdict(list)
    seen = set()
    for line in lines("points3D.txt"):
        if not line:
            continue
        fields = line.split()
        if len(fields) < 8 or len(fields) % 2:
            raise ValueError("Truncated track")
        idx = int(fields[0])
        if idx in seen:
            raise ValueError("Duplicate landmark")
        seen.add(idx)
        xyz = np.asarray(fields[1:4], float)
        error = float(fields[7])
        if not np.isfinite(xyz).all() or not 0 <= error <= max_error:
            flags["invalid_or_high_error"] += 1
            continue
        labels = {}
        for a, b in zip(fields[8::2], fields[9::2], strict=True):
            camera = int(a)
            match = hits.get(idx, {}).get(camera)
            if match and match[0] == int(b):
                labels[camera] = match[1]
        if len(labels) < min_views:
            flags["insufficient_views"] += 1
            continue

        def angle(ids, xyz=xyz):
            rays = np.stack([centers[i] - xyz for i in ids])
            lengths = np.linalg.norm(rays, axis=1)
            if (lengths < 1e-9).any() or not np.isfinite(lengths).all():
                return 0.0
            rays /= lengths[:, None]
            return float(
                np.degrees(
                    np.arccos(
                        np.clip(min(a @ b for a, b in combinations(rays, 2)), -1, 1)
                    )
                )
            )

        if angle(labels) < min_angle:
            flags["narrow_baseline"] += 1
            continue
        known = [i for i, v in labels.items() if v != 255]
        classes = {labels[i] for i in known}
        if len(classes) > 1 or 0 in classes:
            flags["conflict_or_background"] += 1
        elif len(known) < min_views or angle(known) < min_angle:
            flags["needs_labels_or_more_views"] += 1
        else:
            flags["candidate"] += 1
            components[labels[known[0]]].append(
                {"point": idx, "views": known, "errorPixels": error}
            )
    return {
        "approval": "Unreviewed",
        "coordinateSystem": "Source reconstruction",
        "landmarks": len(seen),
        "registered": len(centers),
        "decisions": dict(flags),
        "components": dict(components),
        "maskHashes": hashes,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("--masks", type=Path)
    args = cli.parse_args()
    print(json.dumps(review_tracks(args.model, args.masks), indent=2))
