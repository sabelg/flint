"""Find individual plants and vegetation in the orthophoto and estimate planting rows.

Green vegetation is separated from dry ground by colour, split into connected
canopies, measured against the terrain model, and classified by size. Small
compact canopies that sit on a regular planting lattice are reported as
probable lemon trees; nothing is confirmed here, and nothing is added to make
the lattice complete. Gaps in the lattice are listed separately as possible
missing positions.

Usage: detect.py <rasters folder> <out json> [--spacing 5.0]
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage


def vegetation_mask(bgr):
    b, g, r = (bgr[..., i].astype(np.float32) for i in range(3))
    total = r + g + b + 1e-3
    exg = (2 * g - r - b) / total
    raw = (exg > 0.045) & (g > r + 2) & (total > 50)
    # Young plants are sparse leaves: join fragments up to about 30 cm apart, then drop specks.
    mask = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    return mask > 0, exg


def lattice(points, spacing):
    """Row direction, and row/column membership, from the observed plant positions."""
    if len(points) < 8:
        return None
    d = points[:, None, :] - points[None, :, :]
    dist = np.hypot(d[..., 0], d[..., 1])
    near = (dist > 0.6 * spacing) & (dist < 1.4 * spacing)
    ang = np.degrees(np.arctan2(d[..., 1][near], d[..., 0][near])) % 90
    hist, _ = np.histogram(ang, bins=90, range=(0, 90))
    hist = ndimage.uniform_filter1d(hist.astype(float), 5, mode="wrap")
    theta = np.radians(np.argmax(hist) + 0.5)
    observed = float(np.median(dist[near])) if near.any() else spacing
    axes = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    uv = points @ axes.T

    def lines(values):
        """Assign each plant to the nearest line of a regular set; -1 when it sits between lines."""
        phase = np.angle(np.exp(2j * np.pi * values / observed).mean()) / (2 * np.pi) * observed
        k = np.round((values - phase) / observed).astype(int)
        off = np.abs(values - phase - k * observed)
        label = np.where(off < 0.28 * observed, k - k.min(), -1)
        size = np.array([(label == l).sum() if l >= 0 else 0 for l in label])
        return label, size

    row, row_size = lines(uv[:, 1])
    col, col_size = lines(uv[:, 0])
    return dict(theta=float(theta), axes=axes, uv=uv, row=row, row_size=row_size, col=col, col_size=col_size, spacing=observed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("rasters")
    parser.add_argument("out")
    parser.add_argument("--spacing", type=float, default=5.0, help="weak prior for plant spacing in metres")
    opts = parser.parse_args()
    root = Path(opts.rasters)
    meta = json.loads((root / "rasters.json").read_text())
    ortho = cv2.imread(str(root / "ortho.png"))
    height = np.load(root / "height.npy")
    source = np.load(root / "ortho_source.npy")
    oc, cell = meta["ortho_cell"], meta["cell"]
    mask, exg = vegetation_mask(ortho)
    mask &= source > 0
    labels, n = ndimage.label(mask)
    slices = ndimage.find_objects(labels)
    hscale = oc / cell
    items = []
    for i, sl in enumerate(slices, 1):
        part = labels[sl] == i
        area = part.sum() * oc * oc
        if area < 0.025:
            continue
        ys, xs = np.nonzero(part)
        cy, cx = ys.mean() + sl[0].start, xs.mean() + sl[1].start
        ext_y, ext_x = (sl[0].stop - sl[0].start) * oc, (sl[1].stop - sl[1].start) * oc
        hr0, hr1 = int(sl[0].start * hscale), max(int(sl[0].stop * hscale), int(sl[0].start * hscale) + 1)
        hc0, hc1 = int(sl[1].start * hscale), max(int(sl[1].stop * hscale), int(sl[1].start * hscale) + 1)
        hpatch = height[hr0:hr1, hc0:hc1]
        hpatch = hpatch[np.isfinite(hpatch)]
        top = float(np.percentile(hpatch, 95)) if hpatch.size else None
        fill = area / max(ext_x * ext_y, 1e-6)
        touches = sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == labels.shape[0] or sl[1].stop == labels.shape[1]
        items.append(dict(
            label=i, e=meta["west"] + (cx + 0.5) * oc, n=meta["north"] - (cy + 0.5) * oc,
            area_m2=float(area), extent_m=[float(ext_x), float(ext_y)], diameter_m=float(2 * np.sqrt(area / np.pi)),
            height_m=top, fill=float(fill), greenness=float(exg[sl][part].mean()), touches_edge=bool(touches),
            bbox=[int(sl[1].start), int(sl[0].start), int(sl[1].stop), int(sl[0].stop)],
        ))

    for it in items:
        big = max(it["extent_m"])
        h = it["height_m"] or 0
        if it["area_m2"] <= 3.0 and big <= 2.6:
            it["kind"] = "plant"
        elif it["area_m2"] >= 6 and h >= 2.0:
            it["kind"] = "tree"
        elif h >= 0.8 or (it["area_m2"] <= 12 and it["fill"] > 0.45):
            it["kind"] = "shrub"
        else:
            it["kind"] = "ground_vegetation"

    plants = [it for it in items if it["kind"] == "plant" and it["area_m2"] >= 0.05]
    grid, missing, rows_out = None, [], []
    if len(plants) >= 8:
        pts = np.array([[p["e"], p["n"]] for p in plants])
        grid = lattice(pts, opts.spacing)
    if grid:
        # Rows are built locally: plants chained along one lattice axis. A global phase is not
        # assumed, because blocks planted at different times need not share one.
        sp = grid["spacing"]
        d = pts[:, None, :] - pts[None, :, :]
        dist = np.hypot(d[..., 0], d[..., 1])
        small = np.array([p["diameter_m"] <= 1.7 and (p["height_m"] or 0) < 2.0 for p in plants])
        du, dv = d @ grid["axes"][0], d @ grid["axes"][1]
        one = (dist > 0.72 * sp) & (dist < 1.3 * sp) & small[None, :] & small[:, None]
        along_u = one & (np.abs(dv) < 0.25 * sp)
        along_v = one & (np.abs(du) < 0.25 * sp)
        support = (along_u | along_v).sum(1)
        keep = small & (support >= 2)
        swap = along_v[keep][:, keep].sum() > along_u[keep][:, keep].sum()
        direction, normal = (grid["axes"][1], grid["axes"][0]) if swap else (grid["axes"][0], grid["axes"][1])
        along, across = pts @ direction, pts @ normal
        da, dc = np.abs(along[:, None] - along[None, :]), np.abs(across[:, None] - across[None, :])
        link = (da > 0.72 * sp) & (da < 2.4 * sp) & (dc < 0.22 * sp) & keep[None, :] & keep[:, None]
        parent = list(range(len(pts)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i, j in zip(*np.nonzero(link)):
            parent[find(i)] = find(j)
        line = np.array([find(i) if keep[i] else -1 for i in range(len(pts))])
        cross_size = support
        for m in np.where(keep)[0]:
            plants[m]["support"] = int(support[m])
        key = -1 if abs(normal[1]) >= abs(normal[0]) and normal[1] > 0 else (1 if abs(normal[1]) < abs(normal[0]) and normal[0] > 0 else (-1 if abs(normal[1]) < abs(normal[0]) else 1))
        good = [l for l in np.unique(line) if l >= 0 and (line == l).sum() >= 3]
        good.sort(key=lambda l: key * float(across[line == l].mean()))
        for number, l in enumerate(good, 1):
            members = np.where(line == l)[0]
            members = members[np.argsort(along[members])]
            gaps = np.diff(along[members])
            for k, m in enumerate(members, 1):
                p = plants[m]
                p["row"], p["row_index"] = number, k
                p["lattice"] = float(min(1.0, 0.45 + 0.1 * min(4, cross_size[m]) + 0.03 * min(5, len(members))))
            a, b = pts[members[0]], pts[members[-1]]
            rows_out.append(dict(row=number, a=a.tolist(), b=b.tolist(), plants=int(len(members)),
                                 median_spacing_m=float(np.median(gaps)) if len(gaps) else None))
            for g, m0 in zip(gaps, members[:-1]):
                k = int(round(g / grid["spacing"]))
                if 2 <= k <= 3 and abs(g / k - grid["spacing"]) < 0.25 * grid["spacing"]:
                    for j in range(1, k):
                        pos = pts[m0] + direction * np.sign(along[members[-1]] - along[members[0]]) * (g * j / k)
                        col = int((pos[0] - meta["west"]) / oc)
                        rw = int((meta["north"] - pos[1]) / oc)
                        if 0 <= rw < source.shape[0] and 0 <= col < source.shape[1] and source[rw, col] > 0:
                            missing.append(dict(row=number, e=float(pos[0]), n=float(pos[1]),
                                                note="gap in an observed row; may be an access corridor or a lost plant"))
    for p in items:
        p.setdefault("row", None)
        p.setdefault("row_index", None)
        p.setdefault("lattice", 0.0)

    out = dict(
        method="excess-green segmentation of the orthophoto, connected canopies, lattice estimated from observed positions",
        ortho_cell=oc,
        counts={k: sum(1 for it in items if it["kind"] == k) for k in ("plant", "shrub", "tree", "ground_vegetation")},
        plants_on_rows=sum(1 for p in plants if p["row"]),
        lattice=None if not grid else dict(row_direction_deg_from_east=float(np.degrees(np.arctan2(direction[1], direction[0])) % 180),
                                           observed_spacing_m=grid["spacing"], prior_spacing_m=opts.spacing),
        rows=rows_out, missing=missing, items=items,
    )
    Path(opts.out).write_text(json.dumps(out))
    np.save(Path(opts.out).with_suffix(".labels.npy"), labels.astype(np.int32))
    # Review image: detections drawn over the orthophoto.
    scale = min(1.0, 5000 / max(ortho.shape[:2]))
    view = cv2.resize(ortho, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    colours = {"plant": (60, 255, 120), "shrub": (0, 200, 255), "tree": (255, 160, 0), "ground_vegetation": (180, 180, 60)}
    for it in items:
        x, y = int((it["e"] - meta["west"]) / oc * scale), int((meta["north"] - it["n"]) / oc * scale)
        r = max(4, int(it["diameter_m"] / 2 / oc * scale) + 3)
        cv2.circle(view, (x, y), r, colours[it["kind"]] if it["kind"] != "plant" or it["row"] else (255, 255, 255), 2)
        if it["row"]:
            cv2.putText(view, f"{it['row']}.{it['row_index']}", (x + r, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    for m in missing:
        x, y = int((m["e"] - meta["west"]) / oc * scale), int((meta["north"] - m["n"]) / oc * scale)
        cv2.drawMarker(view, (x, y), (60, 60, 255), cv2.MARKER_TILTED_CROSS, 12, 2)
    cv2.imwrite(str(Path(opts.out).with_suffix(".review.jpg")), view, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(json.dumps({k: out[k] for k in ("counts", "plants_on_rows", "lattice")}, indent=1), len(rows_out), "rows", len(missing), "gaps")


if __name__ == "__main__":
    main()
