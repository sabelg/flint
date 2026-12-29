"""Assemble a Flint Spatial scene: entity database plus viewer assets.

Takes the rasters, the plant detections, operator annotations, the dense cloud
and the registered cameras, and writes
  scene.db                 entities, observations, representations, photographs
  assets/                  terrain grid, textures, owner map, point clouds, overlays
  products/                contours, drainage, per-entity point clouds, inventory, quality report

Existing entities are matched by position and keep their UUID and code; new
detections get new codes. Nothing is renumbered.

Usage: build_scene.py <capture root> [--scene <folder>]
"""

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from skimage.measure import find_contours

sys.path.insert(0, str(Path(__file__).parent))
from bridge_models import read as read_text_model  # noqa: E402
from model import Scene  # noqa: E402
from rasters import read_ply  # noqa: E402

SESSION = "mark-ii-2026-12-27"
LAT_M, LON_M = 110574.0, 111320.0


def read_bin_model(folder):
    """COLMAP binary model with OPENCV or PINHOLE cameras: name -> K, dist, R, t, size."""
    folder, cams, out = Path(folder), {}, {}
    with open(folder / "cameras.bin", "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            cid, model, w, h = struct.unpack("<iiQQ", f.read(24))
            n = {1: 4, 4: 8}[model]
            cams[cid] = (w, h, struct.unpack(f"<{n}d", f.read(8 * n)))
    with open(folder / "images.bin", "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            f.read(4)
            w, x, y, z = struct.unpack("<4d", f.read(32))
            t = np.array(struct.unpack("<3d", f.read(24)))
            cid = struct.unpack("<i", f.read(4))[0]
            name = b""
            while (c := f.read(1)) != b"\0":
                name += c
            f.read(24 * struct.unpack("<Q", f.read(8))[0])
            R = np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
                          [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
                          [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y]])
            width, height, p = cams[cid]
            out[Path(name.decode()).name] = dict(K=np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1]]),
                                                 dist=np.array(p[4:8] if len(p) == 8 else [0, 0, 0, 0.0]), R=R, t=t, width=width, height=height)
    return out


def project(cam, X):
    """Pixel in the original photograph for a world point, or None when it is not in view."""
    pc = cam["R"] @ X + cam["t"]
    if pc[2] <= 0.5:
        return None
    uv, _ = cv2.projectPoints(X.reshape(1, 1, 3).astype(np.float64), cv2.Rodrigues(cam["R"])[0], cam["t"], cam["K"], cam["dist"])
    u, v = uv.ravel()
    if not (0 <= u < cam["width"] and 0 <= v < cam["height"]):
        return None
    # Reject points the distortion model folds back into the frame from far outside it.
    xn, yn = pc[0] / pc[2], pc[1] / pc[2]
    if abs(xn) > 1.3 * cam["width"] / (2 * cam["K"][0, 0]) or abs(yn) > 1.3 * cam["height"] / (2 * cam["K"][1, 1]):
        return None
    return float(u), float(v), float(np.linalg.norm(pc)), float(cam["K"][0, 0] / pc[2])


def block_reduce(a, k, fn):
    h, w = (a.shape[0] // k) * k, (a.shape[1] // k) * k
    return fn(a[:h, :w].reshape(h // k, k, w // k, k), axis=(1, 3))


def write_ply(path, xyz, rgb):
    with open(path, "wb") as f:
        f.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n".encode())
        rec = np.zeros(len(xyz), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
        rec["p"], rec["c"] = xyz, rgb
        rec.tofile(f)


def pack_points(path, xyz, rgb, owner):
    rec = np.zeros(len(xyz), dtype=[("p", "<f4", 3), ("c", "u1", 3), ("pad", "u1"), ("o", "<u2"), ("pad2", "<u2")])
    rec["p"], rec["c"], rec["o"] = xyz, rgb, owner
    rec.tofile(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("--scene", default=None)
    opts = parser.parse_args()
    root = Path(opts.root)
    out = Path(opts.scene or root / "scene")
    assets, products = out / "assets", out / "products"
    (products / "entities").mkdir(parents=True, exist_ok=True)
    assets.mkdir(parents=True, exist_ok=True)

    rm = json.loads((root / "rasters/rasters.json").read_text())
    det = json.loads((root / "rasters/detections.json").read_text())
    labels = np.load(root / "rasters/detections.labels.npy")
    ann = json.loads((root / "annotations.json").read_text())["items"] if (root / "annotations.json").exists() else []
    manifest = json.loads((root / "inventory/manifest.json").read_text())
    dtm, dsm = np.load(root / "rasters/dtm.npy"), np.load(root / "rasters/dsm.npy")
    height, prov = np.load(root / "rasters/height.npy"), np.load(root / "rasters/provenance.npy")
    ortho = cv2.imread(str(root / "rasters/ortho.png"))
    west, north, cell, oc = rm["west"], rm["north"], rm["cell"], rm["ortho_cell"]
    H, W = dtm.shape
    located = [r for r in manifest["photographs"] if r.get("lat") is not None]
    lat0 = sum(r["lat"] for r in located) / len(located)
    lon0 = sum(r["lon"] for r in located) / len(located)
    geo = lambda e, n: [lat0 + n / LAT_M, lon0 + e / (LON_M * math.cos(math.radians(lat0)))]

    def ground(e, n):
        c, r = int((e - west) / cell), int((north - n) / cell)
        if 0 <= r < H and 0 <= c < W and np.isfinite(dtm[r, c]):
            return float(dtm[r, c])
        return None

    scene = Scene(out / "scene.db")
    existing = scene.entities(corrected=False)
    by_code = {e["code"]: e for e in existing}

    def upsert(category, position, radius=0.8, **fields):
        family = {"lemon_tree", "plant", "shrub", "tree", "ground_vegetation"} if category in ("lemon_tree", "plant", "shrub", "tree", "ground_vegetation") else {category}
        # The nearest earlier entity within reach keeps its identity. A tree never takes over a small plant's identity, nor the reverse.
        big = {"tree", "shrub", "ground_vegetation"}
        best = None
        for e in existing:
            if e["category"] in family and e.get("_used") is None and e["category"] not in ("group", "terrain") and \
                    (category not in ("road", "drainage", "irrigation", "object", "vehicle") or e["name"] == fields.get("name")):
                dist = math.hypot(e["position"][0] - position[0], e["position"][1] - position[1])
                if dist < radius and (e["category"] in big) == (category in big) and (best is None or dist < best[0]):
                    best = (dist, e)
        if best is not None:
            e = best[1]
            e["_used"] = True
            fields.pop("row", None)
            fields.pop("name", None)
            scene.update_entity(e["uuid"], position=position, **{k: v for k, v in fields.items() if k != "parent"}, parent=fields.get("parent"))
            return e["uuid"]
        return scene.add_entity(category, position, **fields)

    def group(code, name, parent=None):
        if code in by_code:
            return by_code[code]["uuid"]
        ident = scene.add_entity("group", [0, 0, 0], code=code, name=name, parent=parent, maturity="spatially_registered")
        by_code[code] = {"uuid": ident}
        return ident

    capture_date = "2026-12-27"
    farm = group("FARM-SECTOR-01", "Farm Sector 01")
    centre = [west + W * cell / 2, north - H * cell / 2]
    if "TERRAIN-001" in by_code:
        terrain = by_code["TERRAIN-001"]["uuid"]
    else:
        terrain = scene.add_entity("terrain", [centre[0], centre[1], float(np.nanmedian(dtm))], code="TERRAIN-001", name="Terrain", parent=farm,
                                   maturity="preliminary_geometry", capture_date=capture_date)

    # Photographs and poses -----------------------------------------------------------------
    scene.add_session(SESSION, "MARK II (Autel EVO II V3, camera XL706), no RTK", capture_date, manifest["source"], str(root / "inventory/manifest.json"))
    main_cams = read_bin_model(root / "global-colmap/sparse-enu")
    low_cams = {}
    low_dir = root / "colmap-05/gps-poses-2"
    if low_dir.exists():
        images, _, cams = read_text_model(low_dir)
        for im in images.values():
            name = Path(im["name"]).name
            if name in main_cams:
                continue
            p = cams[im["camera"]][1]
            low_cams[name] = dict(K=np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1]]), dist=p[4:8], R=im["R"], t=im["t"], width=5472, height=3076)
    groups = {}
    for r in manifest["photographs"]:
        n = int(r["file"][4:8])
        label = ("ground, before take-off (people present; not used)" if n <= 35 else "take-off climb (separate component, not in the field model)" if n <= 43
                 else "distant scenery (unrelated to the sector)" if n <= 49 else "nadir, about 57 to 90 m above ground" if n <= 69
                 else "low oblique" if n <= 109 else "nadir, about 165 to 240 m above ground")
        cam, comp = (main_cams.get(r["file"]), "main") if r["file"] in main_cams else (low_cams.get(r["file"]), "low-oblique (GPS-aligned, approximate)")
        pose = None
        if cam is not None:
            c = -cam["R"].T @ cam["t"]
            d = cam["R"].T @ np.array([0, 0, 1.0])
            pose = dict(component=comp, centre=[float(v) for v in c], direction=[float(v) for v in d])
        meta = {k: r.get(k) for k in ("timestamp", "lat", "lon", "gps_alt_m", "above_ground_m", "gimbal_pitch_autel", "gimbal_yaw", "exposure_s", "iso", "f_number", "sharpness_vs_median")}
        meta["group"] = label
        groups[label] = groups.get(label, 0) + 1
        scene.add_photo(SESSION, r["file"], r["sha256"], r["width"], r["height"], meta, pose)

    # Entities ----------------------------------------------------------------------------------
    plantation = group("GROUP-PLANTATION", "Lemon Plantation", farm)
    vegetation = group("GROUP-VEGETATION", "Other Vegetation", farm)
    g_trees = group("GROUP-TREES", "Trees", vegetation)
    g_shrubs = group("GROUP-SHRUBS", "Shrubs", vegetation)
    g_plants = group("GROUP-PLANTS", "Unclassified small plants", vegetation)
    g_gveg = group("GROUP-GROUNDVEG", "Ground vegetation", vegetation)
    records = []  # (uuid, label id or None, annotation or None, detection)
    for row in det["rows"]:
        group(f"GROUP-ROW-{row['row']:02d}", f"Row {row['row']:02d} (provisional)", plantation)
    for it in det["items"]:
        z = ground(it["e"], it["n"])
        if z is None:
            continue
        common = dict(geo=geo(it["e"], it["n"]), capture_date=capture_date,
                      bounds=[it["e"] - it["extent_m"][0] / 2, it["n"] - it["extent_m"][1] / 2, z, it["e"] + it["extent_m"][0] / 2, it["n"] + it["extent_m"][1] / 2, z + (it["height_m"] or 0)])
        attrs = dict(canopy_diameter_m=round(it["diameter_m"], 2), area_m2=round(it["area_m2"], 3), greenness=round(it["greenness"], 3),
                     evidence="Green canopy segmented in the orthophoto", touches_edge=it["touches_edge"])
        if it["kind"] == "plant" and it["row"]:
            attrs.update(row_index=it["row_index"], lattice_support=it.get("support"),
                         evidence="Green canopy on the planting lattice (probable lemon tree; species not verified from imagery)")
            ident = upsert("lemon_tree", [it["e"], it["n"], z], row=it["row"], parent=by_code[f"GROUP-ROW-{it['row']:02d}"]["uuid"],
                           detection_confidence=round(min(0.85, it["lattice"]), 2), attrs={**attrs, "row": it["row"]}, **common)
        elif it["kind"] == "plant":
            if it["area_m2"] < 0.06:
                continue
            attrs["evidence"] = "Small green plant off the detected lattice: a lemon tree in an irregular position, a weed, or other vegetation"
            ident = upsert("plant", [it["e"], it["n"], z], parent=g_plants, detection_confidence=0.4, attrs=attrs, **common)
        else:
            parent = {"tree": g_trees, "shrub": g_shrubs, "ground_vegetation": g_gveg}[it["kind"]]
            ident = upsert(it["kind"], [it["e"], it["n"], z], radius=2.5, parent=parent, detection_confidence=0.7 if it["kind"] == "tree" else 0.5, attrs=attrs, **common)
        records.append((ident, it["label"], None, it))
    parents = {"irrigation": ("GROUP-IRRIGATION", "Irrigation"), "road": ("GROUP-ACCESS", "Access Infrastructure"), "path": ("GROUP-ACCESS", "Access Infrastructure"),
               "drainage": ("GROUP-DRAINAGE", "Drainage and Erosion"), "vehicle": ("GROUP-VEHICLES", "Vehicles"), "object": ("GROUP-OBJECTS", "Other Objects"),
               "building": ("GROUP-BUILDINGS", "Buildings"), "fence": ("GROUP-BOUNDARIES", "Boundaries"), "fence_post": ("GROUP-BOUNDARIES", "Boundaries"), "rock": ("GROUP-ROCKS", "Rocks")}
    for a in ann:
        pts = np.array([a["centre"]] if a["shape"] == "circle" else a["points"], float)
        c = pts.mean(0) if a["shape"] == "circle" else pts[len(pts) // 2]
        z = ground(c[0], c[1])
        if z is None:
            continue
        attrs = dict(evidence=a["evidence"], annotation=True)
        if a["shape"] == "line":
            attrs["length_m"] = round(float(np.hypot(*np.diff(pts, axis=0).T).sum()), 1)
            attrs["width_m"] = a["width"]
            attrs["polyline"] = pts.round(2).tolist()
        else:
            attrs["canopy_diameter_m"] = None
            attrs["area_m2"] = round(math.pi * a["radius"] ** 2, 1)
            attrs["radius_m"] = a["radius"]
        code, title = parents.get(a["category"], ("GROUP-OBJECTS", "Other Objects"))
        ident = upsert(a["category"], [float(c[0]), float(c[1]), z], radius=1.5, name=a["name"], parent=group(code, title, farm),
                       detection_confidence=a["confidence"], attrs=attrs, geo=geo(c[0], c[1]), capture_date=capture_date)
        records.append((ident, None, a, None))
    scene.db.commit()

    # Owner index per entity (stable across rebuilds: stored in attrs) ---------------------------
    used = {e["attrs"].get("index") for e in scene.entities(corrected=False) if e["attrs"] and e["attrs"].get("index")}
    nxt = iter(i for i in range(1, 16000) if i not in used)
    index_of = {}
    for ident, *_ in records:
        e = scene.entity(ident, corrected=False)
        index_of[ident] = e["attrs"].get("index") or next(nxt)

    # Owner map at twice the orthophoto cell.
    k = 2
    OH, OW = ortho.shape[0] // k, ortho.shape[1] // k
    owner = np.zeros((OH, OW), np.uint16)
    lut = np.zeros(labels.max() + 1, np.uint16)
    for ident, label, a, it in records:
        if label is not None:
            lut[label] = index_of[ident]
    owner = np.maximum(owner, block_reduce(lut[labels], k, np.max).astype(np.uint16)[:OH, :OW])
    owner = np.where(owner > 0, owner, ndimage.grey_dilation(owner, size=(3, 3)))
    to_px = lambda p: [int((p[0] - west) / (oc * k)), int((north - p[1]) / (oc * k))]
    for ident, label, a, it in records:
        if a is None:
            continue
        mask = np.zeros((OH, OW), np.uint8)
        if a["shape"] == "circle":
            cv2.circle(mask, tuple(to_px(a["centre"])), int(a["radius"] / (oc * k)), 1, -1)
        else:
            cv2.polylines(mask, [np.array([to_px(p) for p in a["points"]], np.int32)], False, 1, max(1, int(a["width"] / (oc * k))))
        target = (mask > 0) & ((owner == 0) | bool(a.get("solid")))
        owner[target] = index_of[ident]

    # Point ownership -----------------------------------------------------------------------------
    xyz, rgb = read_ply(root / "global-colmap/dense/fused.ply")
    keep = (xyz[:, 0] >= west) & (xyz[:, 0] < west + W * cell) & (xyz[:, 1] <= north) & (xyz[:, 1] > north - H * cell)
    xyz, rgb = xyz[keep], rgb[keep]
    pc, pr = ((xyz[:, 0] - west) / cell).astype(int).clip(0, W - 1), ((north - xyz[:, 1]) / cell).astype(int).clip(0, H - 1)
    above = xyz[:, 2] - dtm[pr, pc]
    oc_, or_ = ((xyz[:, 0] - west) / (oc * k)).astype(int).clip(0, OW - 1), ((north - xyz[:, 1]) / (oc * k)).astype(int).clip(0, OH - 1)
    own = owner[or_, oc_]
    c = rgb.astype(np.float32)
    exg = (2 * c[:, 1] - c[:, 0] - c[:, 2]) / (c.sum(1) + 1e-3)
    solid_idx = {index_of[i] for i, l, a, it in records if a is not None and a.get("solid")}
    line_idx = {index_of[i] for i, l, a, it in records if a is not None and not a.get("solid")}
    is_solid = np.isin(own, list(solid_idx))
    is_line = np.isin(own, list(line_idx))
    owned = (own > 0) & np.isfinite(above) & ~is_line & (((above > 0.05) & is_solid) | (~is_solid & ((above > 0.06) | (exg > 0.04))))
    own = np.where(owned, own, 0).astype(np.uint16)
    order = np.argsort(own[owned], kind="stable")
    oxyz, orgb, oown = xyz[owned][order], rgb[owned][order], own[owned][order]
    pack_points(assets / "points.bin", oxyz, orgb, oown)
    rest = np.where(~owned)[0]
    if len(rest) > 2_500_000:
        rest = rest[np.random.default_rng(3).choice(len(rest), 2_500_000, replace=False)]
    pack_points(assets / "surface.bin", xyz[rest], rgb[rest], np.zeros(len(rest), np.uint16))

    # Observations, per-entity clouds, maturity ---------------------------------------------------
    starts = np.searchsorted(oown, np.arange(oown.max() + 2 if len(oown) else 1))
    summary = []
    for ident, label, a, it in records:
        idx = index_of[ident]
        e = scene.entity(ident, corrected=False)
        s0, s1 = (int(starts[idx]), int(starts[idx + 1])) if idx + 1 < len(starts) else (0, 0)
        pts, cols = oxyz[s0:s1], orgb[s0:s1]
        attrs = dict(e["attrs"] or {})
        attrs.update(index=idx, points=int(len(pts)))
        z0 = e["position"][2]
        h_raster = it["height_m"] if it else None
        if len(pts) >= 25:
            attrs["height_m"] = round(float(np.percentile(pts[:, 2], 97) - z0), 2)
            attrs["height_basis"] = "97th percentile of the object's own dense points above the terrain model"
        elif h_raster is not None and it and it["kind"] != "plant":
            attrs["height_m"] = round(float(h_raster), 2)
            attrs["height_basis"] = "surface model minus terrain model"
        else:
            attrs["height_m"] = None
        top = np.array([e["position"][0], e["position"][1], z0 + (attrs.get("height_m") or 0.3) / 2])
        radius_m = max(0.3, (attrs.get("canopy_diameter_m") or 2 * attrs.get("radius_m", 0.5) or 1.0) / 2)
        seen = []
        for name, cam in list(main_cams.items()) + list(low_cams.items()):
            hit = project(cam, top)
            if hit is None:
                continue
            u, v, dist, fpx = hit
            approx = name in low_cams
            if approx and dist > 45:
                continue
            rpx = radius_m * fpx * np.linalg.norm(cam["R"] @ top + cam["t"]) / dist  # ~ focal * size / depth
            rpx = radius_m * cam["K"][0, 0] / max(dist, 1)
            edge = min(u, v, cam["width"] - u, cam["height"] - v) / cam["height"]
            score = float(rpx * min(1.0, edge / 0.12) * (0.5 if approx else 1.0))
            seen.append((score, name, u, v, rpx, dist, approx))
        seen.sort(reverse=True)
        scene.db.execute("delete from observation where entity=? and source!='manual'", (ident,))
        for score, name, u, v, rpx, dist, approx in seen[:14]:
            scene.observe(ident, f"{SESSION}/{name}", u, v, radius=float(rpx), distance=dist, score=score,
                          mask=f"rasters/detections.labels.npy#{label}" if label is not None else None,
                          source="approximate: photograph from the GPS-aligned low-oblique component" if approx else "projection")
        n_main = sum(1 for s in seen if not s[6])
        if len(pts) >= 25:
            path = products / "entities" / f"{e['code']}.ply"
            write_ply(path, pts, cols)
            scene.add_representation(ident, "points", path.relative_to(out), {"count": int(len(pts)), "source": "owned subset of the global dense cloud"})
        if label is not None:
            scene.add_representation(ident, "footprint", "rasters/detections.labels.npy", {"label": int(label), "ortho_bbox": it["bbox"], "ortho_cell": oc})
        maturity = "preliminary_geometry" if len(pts) >= 25 else "instance_segmented" if label is not None else "spatially_registered"
        needs = len(pts) < 150 or bool(it and it["touches_edge"]) or n_main < 3 or (a is not None)
        recon = round(min(0.8, 0.15 + 0.1 * min(4, n_main / 3) + 0.25 * min(1.0, len(pts) / 400)), 2)
        if it and it["kind"] == "plant":
            near = [math.hypot(o[3]["e"] - it["e"], o[3]["n"] - it["n"]) for o in records if o[3] and o[3] is not it and o[3]["kind"] == "plant" and o[3]["row"] and it["row"]]
            attrs["neighbour_m"] = round(min(near), 2) if near else None
        scene.update_entity(ident, attrs=attrs, maturity=maturity, needs_capture=int(needs), reconstruction_confidence=recon,
                            measurement_validity="relative only: non-RTK, no ground control, not independently validated")
        summary.append(dict(code=e["code"], uuid=ident, category=e["category"], name=e["name"], east_m=round(e["position"][0], 2), north_m=round(e["position"][1], 2),
                            lat=e["geo"][0] if e["geo"] else None, lon=e["geo"][1] if e["geo"] else None, row=attrs.get("row"), row_index=attrs.get("row_index"),
                            canopy_diameter_m=attrs.get("canopy_diameter_m"), height_m=attrs.get("height_m"), points=int(len(pts)),
                            photographs=len(seen[:14]), maturity=maturity, needs_capture=bool(needs), detection_confidence=e["detection_confidence"]))
    scene.db.commit()

    # Terrain assets ------------------------------------------------------------------------------
    kt = max(1, int(round(0.25 / cell)))
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore")
        tz = block_reduce(dtm, kt, np.nanmean).astype(np.float32)
    tp = np.where(block_reduce((prov == 1).astype(np.float32), kt, np.mean) >= 0.5, 1,
                  np.where(block_reduce((prov == 3).astype(np.float32), kt, np.mean) >= 0.5, 3,
                           np.where(block_reduce((prov > 0).astype(np.float32), kt, np.mean) > 0, 2, 0))).astype(np.uint8)
    tp[np.isnan(tz)] = 0
    tz.tofile(assets / "dtm.f32")
    tp.tofile(assets / "provenance.u8")
    side = max(ortho.shape[:2])
    tex = cv2.resize(ortho, None, fx=min(1, 8192 / side), fy=min(1, 8192 / side), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(assets / "ortho.jpg"), tex, [cv2.IMWRITE_JPEG_QUALITY, 90])
    small_owner = cv2.resize(owner, (tex.shape[1] // 2, tex.shape[0] // 2), interpolation=cv2.INTER_NEAREST)
    half = cv2.resize(tex, (small_owner.shape[1], small_owner.shape[0]), interpolation=cv2.INTER_AREA)
    hole = cv2.dilate((small_owner > 0).astype(np.uint8), np.ones((5, 5), np.uint8))
    filled = cv2.inpaint(half, hole, 4, cv2.INPAINT_TELEA)
    cv2.imwrite(str(assets / "ortho_ground.jpg"), filled, [cv2.IMWRITE_JPEG_QUALITY, 85])
    owner_png = np.zeros((*owner.shape, 3), np.uint8)
    owner_png[..., 2], owner_png[..., 1] = owner & 255, owner >> 8  # BGR on disk: R = low byte, G = high byte
    cv2.imwrite(str(assets / "owner.png"), owner_png)

    valid = np.isfinite(tz)
    tzs = np.where(valid, tz, np.nan)
    smooth = ndimage.gaussian_filter(np.nan_to_num(tzs, nan=float(np.nanmean(tzs))), 2)
    gy, gx = np.gradient(smooth, 0.25 * 1.0)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    relief = float(np.nanmax(tzs) - np.nanmin(tzs))
    interval = 0.5 if relief > 4 else 0.25
    features = []
    for n in range(math.ceil(np.nanmin(tzs) / interval), math.floor(np.nanmax(tzs) / interval) + 1):
        level = n * interval
        for line in find_contours(np.where(valid, smooth, np.nan), level, mask=valid):
            if len(line) < 12:
                continue
            e = west + (line[:, 1] + 0.5) * cell * kt
            nn = north - (line[:, 0] + 0.5) * cell * kt
            features.append({"type": "Feature", "properties": {"elevation_m": level, "source": "terrain model (non-RTK; relative)", "index": bool(n % 5 == 0)},
                             "geometry": {"type": "LineString", "coordinates": [[geo(a, b)[1], geo(a, b)[0]] for a, b in zip(e, nn)]}})
    (products / "contours.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}))

    # Preliminary drainage: D8 flow accumulation on a 1 m grid.
    k1 = max(1, int(round(1.0 / (cell * kt))))
    coarse = block_reduce(np.where(valid, smooth, np.nan), k1, np.nanmean)
    ok = np.isfinite(coarse)
    filled_c = np.where(ok, coarse, np.nanmax(coarse) + 50)
    hh, ww = coarse.shape
    acc = np.ones((hh, ww))
    target = np.full((hh, ww, 2), -1)
    nb = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    for r in range(hh):
        for cc in range(ww):
            best, bd = None, 0
            for dr, dc in nb:
                rr, c2 = r + dr, cc + dc
                if 0 <= rr < hh and 0 <= c2 < ww:
                    drop = (filled_c[r, cc] - filled_c[rr, c2]) / math.hypot(dr, dc)
                    if drop > bd:
                        best, bd = (rr, c2), drop
            if best:
                target[r, cc] = best
    for flat in np.argsort(-filled_c, axis=None):
        r, cc = divmod(int(flat), ww)
        if ok[r, cc] and target[r, cc, 0] >= 0:
            acc[target[r, cc, 0], target[r, cc, 1]] += acc[r, cc]
    flow = [{"type": "Feature", "properties": {"upstream_cells_1m2": float(acc[r, cc])},
             "geometry": {"type": "LineString", "coordinates": [[geo(west + (cc + .5) * cell * kt * k1, north - (r + .5) * cell * kt * k1)[1], geo(west + (cc + .5) * cell * kt * k1, north - (r + .5) * cell * kt * k1)[0]],
                                                                 [geo(west + (target[r, cc, 1] + .5) * cell * kt * k1, north - (target[r, cc, 0] + .5) * cell * kt * k1)[1], geo(west + (target[r, cc, 1] + .5) * cell * kt * k1, north - (target[r, cc, 0] + .5) * cell * kt * k1)[0]]]}}
            for r in range(hh) for cc in range(ww) if ok[r, cc] and acc[r, cc] >= 150 and target[r, cc, 0] >= 0]
    (products / "drainage.geojson").write_text(json.dumps({"type": "FeatureCollection", "note": "Preliminary D8 flow accumulation on a 1 m smoothing of the terrain model. Not a hydrological study.", "features": flow}))

    terrain_meta = dict(west=west, north=north, cell=cell * kt, cols=int(tz.shape[1]), rows=int(tz.shape[0]), z0=float(np.nanmin(tzs)), zmin=float(np.nanmin(tzs)),
                        zmax=float(np.nanmax(tzs)), ortho="ortho.jpg", ground="ortho_ground.jpg", owner="owner.png", contour_interval=interval)
    (assets / "terrain.json").write_text(json.dumps(terrain_meta))
    counts = {int(i): int(starts[i + 1] - starts[i]) for i in np.unique(oown)} if len(oown) else {}
    (assets / "points.json").write_text(json.dumps(dict(file="points.bin", count=int(len(oxyz)), stride=20, owners=counts,
                                                        surface=dict(file="surface.bin", count=int(len(rest))))))
    (assets / "overlays.json").write_text(json.dumps(dict(rows=det["rows"], missing=det["missing"])))

    # Project facts shown in the studio -----------------------------------------------------------
    cats = {}
    for s in summary:
        cats[s["category"]] = cats.get(s["category"], 0) + 1
    mature = {}
    for s in summary:
        mature[s["maturity"]] = mature.get(s["maturity"], 0) + 1
    a = rm["area_m2"]
    registered = len(main_cams)
    quality = {
        "Photographs received": len(manifest["photographs"]),
        "Decoded without error": manifest["decoded"],
        "Used for the field model": 72,
        "Registered, main model": f"{registered} (tie-point connected)",
        "Registered, low-oblique group": f"{len(low_cams)} (own model; joined by GPS only)",
        "Not registered": f"{72 - registered - len(low_cams)} (7 take-off photographs, MAX_0075)",
        "Reprojection error, main": "0.99 px mean",
        "Dense points": f"{len(xyz):,} in the mapped area",
        "Mapped area": f"{a['mapped']:.0f} m²",
        "Ground directly observed": f"{100 * a['observed_ground'] / a['mapped']:.0f} %",
        "Ground interpolated / inferred": f"{100 * a['interpolated_ground'] / a['mapped']:.0f} % / {100 * a['inferred_ground'] / a['mapped']:.0f} %",
        "Relief in the mapped area": f"{relief:.1f} m",
        "Median slope": f"{float(np.nanmedian(slope[valid])):.1f}°",
        "Contour interval": f"{interval} m",
        "Scale and position source": "drone GPS only (fit 1.5 m mean); no RTK, no ground control",
        "Probable lemon trees": cats.get("lemon_tree", 0),
        "Provisional rows": len(det["rows"]),
        "Observed plant spacing": f"{det['lattice']['observed_spacing_m']:.2f} m" if det.get("lattice") else None,
        "Possible missing positions": len(det["missing"]),
        "Other entities": sum(v for k2, v in cats.items() if k2 != "lemon_tree"),
        "Manually reviewed": 0,
    }
    limits = {
        "measurement": "Relative measurement from a non-RTK drone reconstruction scaled by drone GPS; expect errors of a few percent in length and decimetres in height. Not survey-grade.",
        "terrain": "Ground under plants and objects was not observed. When an object is hidden or removed, the ground drawn in its place is interpolated and hatched.",
        "species": "No tree is confirmed as a lemon tree: species cannot be verified at this image resolution. Lattice position is the evidence.",
        "low": "The 24 low-oblique photographs form their own model. They are placed by GPS (about 1 to 3 m) and are offered as approximate source views only.",
    }
    scene.set("name", "Farm Sector 01")
    scene.set("frame", dict(type="local east/north/up, metres", origin_lat=lat0, origin_lon=lon0, vertical="GPS altitude as written by the drone (ellipsoidal per its metadata); unverified",
                            transform="lat = origin_lat + north/110574; lon = origin_lon + east/(111320*cos(origin_lat))", focus=[-35.0, 15.0]))
    scene.set("quality", quality)
    scene.set("limits", limits)
    scene.set("captures", [dict(session=SESSION, date=capture_date, photographs=len(manifest["photographs"]), groups=groups)])
    scene.set("plantation", dict(rows=det["rows"], missing=det["missing"], lattice=det.get("lattice")))
    scene.set("terrain", terrain_meta)
    scene.close()

    (products / "inventory.json").write_text(json.dumps(summary, indent=1))
    with (products / "inventory.csv").open("w") as f:
        keys = list(summary[0])
        f.write(",".join(keys) + "\n")
        for s in summary:
            f.write(",".join("" if s[k2] is None else f'"{s[k2]}"' if isinstance(s[k2], str) else str(s[k2]) for k2 in keys) + "\n")
    report = dict(quality=quality, limits=limits, categories=cats, maturity=mature, needs_capture=sum(1 for s in summary if s["needs_capture"]),
                  object_points=int(len(oxyz)), surface_points=int(len(rest)), contours=len(features), flow_segments=len(flow))
    (products / "quality.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
