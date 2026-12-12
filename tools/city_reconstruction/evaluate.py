"""Compare matched built envelopes on a shared metric grid in the same district frame."""

import json
import math
from PIL import Image, ImageDraw


def evaluate(candidate, reference, cell):
    if not 0.05 <= cell <= 10:
        raise ValueError("grid spacing must be between .05 and 10 metres")

    def read(p):
        return json.loads(p.read_text())

    a, b = read(candidate), read(reference)
    if (a["origin"], a["coordinates"]) != (b["origin"], b["coordinates"]):
        raise ValueError("districts must share their coordinate origin")

    def buildings(doc):
        return {s["id"]: s for s in doc["buildings"]}

    proposed, truth = buildings(a), buildings(b)
    results = []
    for uid in sorted(proposed.keys() & truth.keys()):

        def layers(root, item):
            return [
                (p["rings"], p["pivot"][1] + p["size"][1])
                for p in read(root / item["folder"] / "assembly.json")["parts"]
                if "rings" in p
            ]

        sets = [
            layers(candidate.parent, proposed[uid]),
            layers(reference.parent, truth[uid]),
        ]
        pts = [p for rows in sets for rings, _ in rows for ring in rings for p in ring]
        x, z = map(min, zip(*pts))
        w = math.ceil((max(p[0] for p in pts) - x) / cell) + 1
        h = math.ceil((max(p[1] for p in pts) - z) / cell) + 1
        if w * h > 8_000_000:
            raise ValueError("choose a coarser comparison grid")
        maps = []
        for rows in sets:
            roof = Image.new("F", (w, h))
            for rings, height in sorted(rows, key=lambda v: v[1]):
                mask = Image.new("1", (w, h))
                d = ImageDraw.Draw(mask)
                for i, r in enumerate(rings):
                    d.polygon(
                        [((u - x) / cell, (v - z) / cell) for u, v in r], fill=i == 0
                    )
                roof.paste(float(height), (0, 0, w, h), mask)
            maps.append(roof)
        foot_u = foot_i = 0
        vol_u = vol_i = 0.0
        for u, v in zip(maps[0].getdata(), maps[1].getdata()):
            foot_i += min(u, v) > 0
            foot_u += max(u, v) > 0
            vol_u += max(u, v)
            vol_i += min(u, v)
        results.append(
            {"id": uid, "footprint_iou": foot_i / foot_u, "volume_iou": vol_i / vol_u}
        )
    if not results:
        raise ValueError("no matching building IDs")
    return {
        "grid_m": cell,
        "matched": len(results),
        "missing": sorted(truth.keys() - proposed.keys()),
        "extra": sorted(proposed.keys() - truth.keys()),
        "sites": results,
        **{
            k: sum(r[k] for r in results) / len(results)
            for k in ("footprint_iou", "volume_iou")
        },
    }
