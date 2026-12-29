"""Give each standing object the orthophoto pixels that show it lying on the ground.

The orthophoto is made by projecting photographs onto the surface model. A tall thin object
(a pole, a tank wall, a sapling) is not in that surface at full height, so the photograph
paints its side onto the ground beside it: relief displacement. Those pixels are the object's
appearance, baked into the terrain. This step finds them and assigns them to the object, so
that the terrain shows inferred ground there and hiding the object leaves nothing of it behind.

For every orthophoto cell near an object, the sight line from the cell's ground point to the
photograph that coloured it is tested against the object's volume, taken as a stack of thin
discs fitted to its own points (or to its masked height and width for a plant).

The owner map from build_scene.py is kept as owner-footprint.png. Shadows are not objects and
stay in the terrain.

Usage: relief_owner.py <phase2 folder>
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from build_scene import read_bin_model  # noqa: E402
from model import Scene  # noqa: E402

SLICE = 0.2


def discs_from_points(xyz, margin=0.06):
    """Stack of discs (z0, z1, centre x, centre y, radius) around points given relative to the object's foot."""
    out = []
    top = float(xyz[:, 2].max())
    for z0 in np.arange(0.1, top, SLICE):
        s = xyz[(xyz[:, 2] >= z0) & (xyz[:, 2] < z0 + SLICE)]
        if len(s) < 5:
            continue
        c = np.median(s[:, :2], axis=0)
        r = float(np.percentile(np.hypot(*(s[:, :2] - c).T), 97)) + margin
        out.append((z0, z0 + SLICE, float(c[0]), float(c[1]), r))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase2")
    opts = ap.parse_args()
    p2 = Path(opts.phase2)
    out, rasters = p2 / "scene", p2 / "root/rasters"
    assets = out / "assets"
    rm = json.loads((rasters / "rasters.json").read_text())
    source = np.load(rasters / "ortho_source.npy")
    names = rm["ortho_photographs"]
    cams = read_bin_model(p2 / "root/global-colmap/sparse-enu")
    centres = {i: (-cams[Path(n).name]["R"].T @ cams[Path(n).name]["t"]) for i, n in enumerate(names) if n and Path(n).name in cams}
    dtm = np.load(rasters / "dtm.npy")
    west, north, cell, oc = rm["west"], rm["north"], rm["cell"], rm["ortho_cell"]
    if not (assets / "owner-footprint.png").exists():
        shutil.copyfile(assets / "owner.png", assets / "owner-footprint.png")
    png = cv2.imread(str(assets / "owner-footprint.png"))
    owner = png[..., 2].astype(np.uint16) | (png[..., 1].astype(np.uint16) << 8)
    k = source.shape[0] // owner.shape[0]
    step = oc * k
    scene = Scene(out / "scene.db")
    manifest = json.loads((assets / "phase2.json").read_text())["objects"]
    added, report = np.zeros_like(owner), []
    for uuid, obj in manifest.items():
        e = scene.entity(uuid, corrected=False)
        index = (e["attrs"] or {}).get("index")
        if not index or not e["position"]:
            continue
        discs = []
        for c in ([] if obj.get("keep_global") else obj.get("clouds", [])):  # sparse stereo points of a plant do not bound its volume
            raw = np.fromfile(assets / c["file"], dtype=[("p", "<f4", 3), ("c", "u1", 3), ("pad", "u1")])
            discs += discs_from_points(raw["p"].astype(np.float64))
        ev = (e["attrs"] or {}).get("lemon_evidence") or {}
        if not discs and obj.get("cutouts"):
            h = ev.get("height_from_masks_m") or max(c["height_m"] for c in obj["cutouts"])
            w = ev.get("width_from_masks_m") or max(c["width_m"] for c in obj["cutouts"])
            discs = [(z0, z0 + SLICE, 0.0, 0.0, min(0.6, w / 2) + 0.05) for z0 in np.arange(0.1, min(h, 3.0), SLICE)]
        if not discs:
            continue
        top = max(d[1] for d in discs)
        reach = min(12.0, top * 1.2 + 1.5)
        e0, n0, z0 = e["position"]
        c0, c1 = int((e0 - reach - west) / step), int((e0 + reach - west) / step) + 1
        r0, r1 = int((north - n0 - reach) / step), int((north - n0 + reach) / step) + 1
        c0, r0, c1, r1 = max(c0, 0), max(r0, 0), min(c1, owner.shape[1]), min(r1, owner.shape[0])
        if c1 <= c0 or r1 <= r0:
            continue
        cc, rr = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1))
        ge, gn = west + (cc + 0.5) * step, north - (rr + 0.5) * step
        di, dj = np.clip(((north - gn) / cell).astype(int), 0, dtm.shape[0] - 1), np.clip(((ge - west) / cell).astype(int), 0, dtm.shape[1] - 1)
        gz = dtm[di, dj]
        src = source[rr * k + k // 2, cc * k + k // 2]
        hit = np.zeros(cc.shape, bool)
        for s in np.unique(src):
            if s == 0 or int(s) not in centres:
                continue
            C = centres[int(s)]
            m = (src == s) & np.isfinite(gz)
            if not m.any():
                continue
            dz = C[2] - gz
            for a, b, dx, dy, rad in discs:
                t = (z0 + (a + b) / 2 - gz) / dz  # where the sight line passes the disc's height
                px, py = ge + t * (C[0] - ge), gn + t * (C[1] - gn)
                hit |= m & (t > 0) & (np.hypot(px - (e0 + dx), py - (n0 + dy)) <= rad)
        free = hit & (owner[r0:r1, c0:c1] == 0)
        added[r0:r1, c0:c1][free] = index
        report.append(dict(code=e["code"], discs=len(discs), top_m=round(top, 2), displaced_cells=int(free.sum()), displaced_area_m2=round(float(free.sum()) * step * step, 2)))
    owner2 = np.where(owner > 0, owner, added)
    png2 = np.zeros((*owner2.shape, 3), np.uint8)
    png2[..., 2], png2[..., 1] = owner2 & 255, owner2 >> 8
    cv2.imwrite(str(assets / "owner.png"), png2)
    tex = cv2.imread(str(assets / "ortho.jpg"))
    half = cv2.resize(tex, (owner2.shape[1], owner2.shape[0]), interpolation=cv2.INTER_AREA)
    hole = cv2.dilate((owner2 > 0).astype(np.uint8), np.ones((5, 5), np.uint8))
    cv2.imwrite(str(assets / "ortho_ground.jpg"), cv2.inpaint(half, hole, 4, cv2.INPAINT_TELEA), [cv2.IMWRITE_JPEG_QUALITY, 85])
    total = dict(objects=len(report), objects_with_displaced_pixels=sum(1 for r in report if r["displaced_cells"]), displaced_area_m2=round(sum(r["displaced_area_m2"] for r in report), 1),
                 largest=sorted(report, key=lambda r: -r["displaced_area_m2"])[:8])
    (out / "relief-owner.json").write_text(json.dumps(dict(total=total, objects=report), indent=1))
    print(json.dumps(total, indent=1))


if __name__ == "__main__":
    main()
