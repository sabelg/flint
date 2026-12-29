"""Semantic scene compiler: entity database + terrain rasters + class profiles -> a generated world.

For every entity in the sector the compiler picks a class profile (profiles/*.json), resolves each
attribute from the best available source and records where it came from (measured, observed,
user_confirmed, estimated, inferred or generated), then emits what the Flint world sketch needs:
terrain heights, ground cover, object generator parameters and parametric models built with
`flint model`. Nothing is taken from the photographs as a texture.

    python compile_world.py <site.json> <output world folder>

The site file names the entity database, the rasters and the sector, and holds what people have
confirmed about the site. The database is extended in place with the tables `attribute` and
`generation`; entities, observations and earlier representations are not changed.
"""
import argparse
import colorsys
import json
import math
import re
import struct
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from model import Scene  # noqa: E402

PROVENANCE = ("measured", "observed", "user_confirmed", "estimated", "inferred", "generated")
SAFE = {"min": min, "max": max, "abs": abs, "sin": math.sin, "cos": math.cos, "radians": math.radians, "degrees": math.degrees, "sqrt": math.sqrt, "round": round, "int": int}
COMPILER = "worldgen 1"


def evaluate(expr, values):
    return eval(expr, {"__builtins__": {}}, {**SAFE, **values})  # expressions come from the repository's own profiles


def lookup(path, sources):
    node = sources.get(path.split(".")[0])
    for key in path.split(".")[1:]:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def load_profiles(folder):
    return [json.loads(p.read_text()) for p in sorted(Path(folder).glob("*.json"))]


def matches(profile, entity):
    rule = profile["match"]
    if entity["category"] not in rule.get("category", [entity["category"]]):
        return False
    if "name" in rule and not re.search(rule["name"], entity["name"] or ""):
        return False
    for key, limit in rule.get("max", {}).items():
        value = (entity["attrs"] or {}).get(key)
        if value is not None and value > limit:
            return False
    return True


def resolve(profile, entity, site_entity, confirmations):
    """Each attribute as (value, provenance, basis). Sources are tried in order; people's confirmations win."""
    sources = {"attrs": entity["attrs"] or {}, "site": site_entity}
    out = {}
    for name, spec in profile["attributes"].items():
        found = None
        for path, provenance, basis in spec.get("sources", []):
            value = lookup(path, sources)
            if isinstance(value, dict) and "value" in value:  # site evidence carries its own basis
                value, basis, provenance = value["value"], value.get("basis", basis), value.get("provenance", provenance)
            if value is not None:
                found = [value, provenance, basis]
                break
        if found is None and "default" in spec:
            value, provenance, basis = spec["default"]
            if isinstance(value, str) and name.endswith("_m") and re.search(r"[a-z_]+", value):
                value = evaluate(value, {k: v[0] for k, v in out.items()})
            found = [value, provenance, basis]
        if found is None:
            continue
        if isinstance(found[0], (int, float)) and not isinstance(found[0], bool):
            clipped = min(spec.get("max", math.inf), max(spec.get("min", -math.inf), found[0]))
            if clipped != found[0]:
                found = [clipped, "inferred", f"{found[2]}; the value {found[0]:.2f} was outside the class range and was limited"]
            found[0] = round(float(clipped), 3)
        for c in confirmations:
            if c["attribute"] == name and (c.get("code") == entity["code"] or c.get("category") == entity["category"]):
                found = [c["value"], "user_confirmed", f"{c['by']}, {c['date']}"]
        assert found[1] in PROVENANCE, found
        out[name] = found
    return out


def glb_meshes(path):
    """Triangles of a GLB as (positions, normals, colours, indices, metallic) per material.

    glTF is right-handed and the Flint stage is left-handed (x east, y up, z north), so z is mirrored here and the
    triangle winding with it: a model then stands in the world as its recipe describes it.
    """
    data = Path(path).read_bytes()
    length = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20:20 + length])
    blob = data[20 + length + 8:]

    def accessor(i):
        a = doc["accessors"][i]
        view = doc["bufferViews"][a["bufferView"]]
        dtype = {5123: "<u2", 5125: "<u4", 5126: "<f4", 5121: "u1"}[a["componentType"]]
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = view.get("byteStride", 0)
        if stride and stride != np.dtype(dtype).itemsize * width:
            raw = np.frombuffer(blob, np.uint8, count=stride * a["count"], offset=start).reshape(a["count"], stride)
            return np.frombuffer(raw[:, : np.dtype(dtype).itemsize * width].tobytes(), dtype).reshape(a["count"], width)
        return np.frombuffer(blob, dtype, count=a["count"] * width, offset=start).reshape(a["count"], width)

    def local(node):
        if "matrix" in node:
            return np.array(node["matrix"], float).reshape(4, 4).T
        m = np.eye(4)
        if "scale" in node:
            m = np.diag([*node["scale"], 1.0])
        if "rotation" in node:
            x, y, z, w = node["rotation"]
            r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            rot = np.eye(4)
            rot[:3, :3] = r
            m = rot @ m
        if "translation" in node:
            t = np.eye(4)
            t[:3, 3] = node["translation"]
            m = t @ m
        return m

    groups = {}

    def walk(index, parent):
        node = doc["nodes"][index]
        world = parent @ local(node)
        if "mesh" in node:
            for prim in doc["meshes"][node["mesh"]]["primitives"]:
                pos = accessor(prim["attributes"]["POSITION"]).astype(float)
                nor = accessor(prim["attributes"]["NORMAL"]).astype(float)
                idx = accessor(prim["indices"]).reshape(-1).astype(np.int64)
                mat = doc["materials"][prim["material"]]["pbrMetallicRoughness"] if "material" in prim else {}
                rgb = np.array(mat.get("baseColorFactor", [0.8, 0.8, 0.8, 1])[:3])
                srgb = np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * np.power(np.maximum(rgb, 1e-9), 1 / 2.4) - 0.055)
                metal = mat.get("metallicFactor", 0.0) > 0.5
                p = (world[:3, :3] @ pos.T).T + world[:3, 3]
                n = (np.linalg.inv(world[:3, :3]).T @ nor.T).T
                n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
                g = groups.setdefault(metal, {"p": [], "n": [], "c": [], "i": [], "count": 0})
                g["p"].append(p)
                g["n"].append(n)
                g["c"].append(np.tile(np.round(srgb * 255), (len(p), 1)))
                g["i"].append(idx + g["count"])
                g["count"] += len(p)
        for child in node.get("children", []):
            walk(child, world)

    for root in doc["scenes"][doc.get("scene", 0)]["nodes"]:
        walk(root, np.eye(4))
    mirror = np.array([1.0, 1.0, -1.0])
    return {metal: (np.vstack(g["p"]) * mirror, np.vstack(g["n"]) * mirror, np.vstack(g["c"]), np.concatenate(g["i"]).reshape(-1, 3)[:, ::-1].reshape(-1)) for metal, g in groups.items()}


def write_mesh(path, positions, normals, colours, indices):
    """The sketch's compact mesh: counts, then per vertex position (mm, int16), normal (int8 + 128) and RGB, then uint32 indices."""
    assert np.abs(positions).max() < 32.7, "object larger than the compact mesh range"
    out = bytearray(struct.pack("<II", len(positions), len(indices)))
    p = np.round(positions * 1000).astype("<i2")
    n = np.clip(np.round(normals * 127) + 128, 0, 255).astype(np.uint8)
    c = np.clip(colours, 0, 255).astype(np.uint8)
    for i in range(len(p)):
        out += p[i].tobytes() + n[i].tobytes() + bytes([0]) + c[i].tobytes()
    out += indices.astype("<u4").tobytes()
    Path(path).write_bytes(bytes(out))


def build_model(recipe, values, out_stem, flint_root):
    def fill(m):
        value = evaluate(m.group(1), values)
        return str(value) if isinstance(value, int) and not isinstance(value, bool) else f"{float(value):.4f}"

    text = re.sub(r"\{([^{}]+)\}", fill, (HERE / "models" / recipe).read_text())
    source = Path(f"{out_stem}.flmodel")
    source.write_text(text)
    run = subprocess.run(["bash", str(Path(flint_root) / "tools/flint.sh"), "model", str(source), "--out", f"{out_stem}.glb"], capture_output=True, text=True)
    if run.returncode or not Path(f"{out_stem}.glb").exists():
        raise SystemExit(f"flint model failed for {source}:\n{run.stdout[-600:]}\n{run.stderr[-900:]}")
    return glb_meshes(f"{out_stem}.glb")


def cover_maps(ortho_path, rasters, sector, step):
    """Share of green vegetation, dry grass and bare soil per ground cell, estimated from colour statistics of the orthophoto.

    Only these low-frequency class shares leave this function; no photographic pixel is used for display.
    """
    ortho = cv2.imread(str(ortho_path))[:, :, ::-1].astype(np.float32)
    oc = rasters["ortho_cell"]
    x0, x1, y0, y1 = sector
    c0, c1 = int((x0 - rasters["west"]) / oc), int((x1 - rasters["west"]) / oc)
    r0, r1 = int((rasters["north"] - y1) / oc), int((rasters["north"] - y0) / oc)
    crop = ortho[r0:r1, c0:c1]
    r, g, b = crop[..., 0], crop[..., 1], crop[..., 2]
    total = r + g + b + 1
    green = ((2 * g - r - b) / total > 0.05).astype(np.float32)
    bright = total / 3
    soil = ((green < 0.5) & (bright < np.percentile(bright, 30)) & (r > g * 1.2)).astype(np.float32)
    nx, nz = int(round((x1 - x0) / step)) + 1, int(round((y1 - y0) / step)) + 1
    k = max(3, int(1.0 / oc) | 1)
    maps = [cv2.resize(cv2.blur(m, (k, k)), (nx, nz), interpolation=cv2.INTER_AREA) for m in (green, soil)]
    tone = cv2.resize(cv2.blur(bright / max(1.0, float(np.median(bright))), (k * 3, k * 3)), (nx, nz), interpolation=cv2.INTER_AREA)
    return maps[0][::-1].copy(), maps[1][::-1].copy(), np.clip(tone, 0.75, 1.2)[::-1].copy()  # rows run south to north, as z does


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("site", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--flint", type=Path, default=HERE.parents[2])
    ap.add_argument("--profiles", type=Path, default=HERE / "profiles")
    ap.add_argument("--assets", type=Path, default=HERE.parents[2] / "examples/sketches/spatial_twin/assets")
    args = ap.parse_args()
    site = json.loads(args.site.read_text())
    out = args.out
    (out / "models").mkdir(parents=True, exist_ok=True)
    scene = Scene(site["database"])
    scene.db.executescript(
        "create table if not exists attribute(entity text, name text, value text, unit text, provenance text, basis text, updated real, primary key(entity, name));"
        "create table if not exists generation(entity text primary key, profile text, generator text, params text, seed int, compiler text, updated real);"
    )
    rasters = json.loads((Path(site["rasters"]) / "rasters.json").read_text())
    dtm = np.load(Path(site["rasters"]) / "dtm.npy")
    sx0, sx1, sy0, sy1 = site["sector"]
    cx, cz = (sx0 + sx1) / 2, (sy0 + sy1) / 2
    step = site.get("terrain_step_m", 0.5)
    # The ground continues past the sector as context, as far as the elevation model reaches.
    margin = site.get("context_margin_m", 0)
    east_edge, south_edge = rasters["west"] + dtm.shape[1] * rasters["cell"], rasters["north"] - dtm.shape[0] * rasters["cell"]
    x0, x1 = max(sx0 - margin, rasters["west"] + 1), min(sx1 + margin, east_edge - 1)
    y0, y1 = max(sy0 - margin, south_edge + 1), min(sy1 + margin, rasters["north"] - 1)
    x0, y0 = x1 - round((x1 - x0) / step) * step, y1 - round((y1 - y0) / step) * step

    # Terrain: the measured elevation model, gap-filled and lightly smoothed, on the sketch's grid (x east, z north).
    cell = rasters["cell"]
    rows = slice(int((rasters["north"] - y1) / cell), int((rasters["north"] - y0) / cell) + 1)
    cols = slice(int((x0 - rasters["west"]) / cell), int((x1 - rasters["west"]) / cell) + 1)
    patch = dtm[rows, cols].astype(np.float32)
    hole = (~np.isfinite(patch)).astype(np.uint8)
    # The elevation model keeps a bump under each large crown; those cells are treated as unmeasured too.
    for t in scene.entities(corrected=True):
        if t["category"] in ("tree", "shrub") and t["position"] and (t["attrs"] or {}).get("canopy_diameter_m"):
            c, r = int((t["position"][0] - x0) / cell), int((y1 - t["position"][1]) / cell)
            cv2.circle(hole, (c, r), int(0.6 * t["attrs"]["canopy_diameter_m"] / cell) + 3, 1, -1)
    hole = hole.astype(bool)
    # Narrow bumps that stand well above the ground around them are reconstruction leftovers (crowns and objects
    # at the edge of the capture), not relief: they are treated as unmeasured as well.
    spike = site.get("terrain_spike_m", 1.0)
    rough = np.where(np.isfinite(patch), patch, np.nanmedian(patch)).astype(np.float32)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(6 / cell) | 1,) * 2)
    bumps = cv2.dilate(((rough - cv2.morphologyEx(rough, cv2.MORPH_OPEN, kernel)) > spike).astype(np.uint8), np.ones((int(1.5 / cell) | 1,) * 2, np.uint8))
    hole |= bumps.astype(bool)
    measured_share = 1 - float(hole.mean())
    if hole.any():
        # Unmeasured ground is filled from its surroundings and smoothed, so it carries no invented relief.
        _, labels = cv2.distanceTransformWithLabels(hole.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        nearest = np.zeros(labels.max() + 1, np.float32)
        nearest[labels[~hole]] = patch[~hole]
        patch = np.where(hole, nearest[labels], patch)
        for sigma in (4.0, 2.0, 1.0):
            patch = np.where(hole, cv2.GaussianBlur(patch, (0, 0), sigma / cell), patch)
    patch = cv2.GaussianBlur(patch, (0, 0), 0.6 / cell)
    nx, nz = int(round((x1 - x0) / step)) + 1, int(round((y1 - y0) / step)) + 1
    heights = cv2.resize(patch, (nx, nz), interpolation=cv2.INTER_AREA)[::-1].copy()  # first row is the southern edge
    base = float(heights.min())
    (out / "heights.bin").write_bytes(np.round((heights - base) * 100).astype("<u2").tobytes())

    green, soil, tone = cover_maps(Path(site["rasters"]) / "ortho.png", rasters, (x0, x1, y0, y1), step)
    palette = site["ground"]
    def texture_mean(name):  # mean colour of a tiled texture, so a tint can bring it to the colour seen on site
        return cv2.imread(str(args.assets / name))[:, :, ::-1].reshape(-1, 3).mean(0).astype(np.float32)

    tex_mean = texture_mean("ground_dry.jpg")
    rng = np.random.default_rng(7)
    noise = cv2.GaussianBlur(rng.normal(0, 1, (nz, nx)).astype(np.float32), (0, 0), 3) * 2.2
    target = (np.array(palette["dry_rgb"])[None, None] * (1 - green - soil)[..., None] + np.array(palette["green_rgb"])[None, None] * green[..., None] + np.array(palette["soil_rgb"])[None, None] * soil[..., None])
    tint = np.clip(target * (tone * (1 + 0.07 * noise))[..., None] / tex_mean * 255, 0, 255).astype(np.uint8)
    (out / "tint.bin").write_bytes(tint.tobytes())

    profiles = load_profiles(args.profiles)
    current = {e["uuid"] for e in json.loads((Path(site["inventory"])).read_text())} if site.get("inventory") else None
    objects, patches, report, footprints, basins = [], list(), {"generated": [], "not_generated": []}, [], []
    now = time.time()
    for e in scene.entities(corrected=True):
        if not e["position"] or e["category"] in ("group", "terrain") or (current is not None and e["uuid"] not in current):
            continue
        ex, ey = e["position"][:2]
        inside = sx0 + 0.5 <= ex <= sx1 - 0.5 and sy0 + 0.5 <= ey <= sy1 - 0.5
        if not inside and not (e["category"] in site.get("context_categories", []) and x0 + 2 <= ex <= x1 - 2 and y0 + 2 <= ey <= y1 - 2):
            continue
        if e["code"] in site.get("exclude", {}):
            report["not_generated"].append({"code": e["code"], "name": e["name"], "reason": site["exclude"][e["code"]]})
            continue
        profile = next((p for p in profiles if matches(p, e)), None)
        if profile is None:
            report["not_generated"].append({"code": e["code"], "name": e["name"], "reason": f"no generation profile for category '{e['category']}' with these attributes"})
            continue
        site_entity = site.get("evidence", {}).get(e["code"], {})
        attrs = resolve(profile, e, site_entity, site.get("confirmations", []))
        attrs["position"] = [[round(ex, 2), round(ey, 2)], "measured", "photogrammetry with drone-GPS scale; relative, not independently validated"]
        attrs["category"] = [e["category"], "observed", "detected in the photographs"]
        seed = int(e["uuid"].replace("-", "")[:6], 16) % 9973 + 1
        values = {k: v[0] for k, v in attrs.items()}
        values["seed"] = seed
        for name, expr in profile.get("derive", {}).items():
            values[name] = evaluate(expr, values) if isinstance(expr, str) else expr
        wx, wz = ex - cx, ey - cz
        record = {"id": e["uuid"], "code": e["code"], "name": e["name"] or e["code"], "class": profile["id"], "label": profile["label"], "gen": profile["generator"], "x": round(wx, 3), "z": round(wz, 3), "seed": seed}
        if not inside:
            record["context"] = 1
        bearing = values.get("orientation_deg")
        record["yaw"] = round(bearing - 90, 1) if isinstance(bearing, (int, float)) else round(seed * 137.5 % 360, 1)
        for key, expr in profile.get("emit", {}).items():
            record[key] = evaluate(expr, values) if isinstance(expr, str) else expr
        if profile["generator"] == "solid":
            meshes = build_model(profile["model"], values, out / "models" / e["code"], args.flint)
            record["meshes"] = []
            for metal, (p, n, c, i) in sorted(meshes.items()):
                name = f"models/{e['code']}{'.metal' if metal else ''}.mesh"
                write_mesh(out / name, p, n, c, i)
                record["meshes"].append({"file": name, "metallic": 1.0 if metal else 0.0, "roughness": 0.38 if metal else record.get("roughness", 0.5)})
            record["triangles"] = int(sum(len(m[3]) for m in meshes.values()) // 3)
        if profile["generator"] == "line":
            record["path"] = [round(v, 2) for px, py in values["route"] for v in (px - cx, py - cz)]
        basin = profile.get("patch")
        if basin and evaluate(basin["when"], values):
            record["basin"], record["basin_shade"] = round(float(evaluate(basin["r"], values)), 2), basin["shade"]
            basins.append((wx, wz, record["basin"]))
        footprints.append((wx, wz, profile.get("clearance_m", 0.4) + 0.5 * float(values.get("crown_diameter_m", values.get("diameter_m", 0)) or 0) * (profile["generator"] != "canopy")))
        objects.append(record)
        # Database: per-attribute provenance, the generation record and a new representation of the same entity.
        for name, (value, provenance, basis) in attrs.items():
            unit = profile["attributes"].get(name, {}).get("unit", "")
            scene.db.execute("insert or replace into attribute values(?,?,?,?,?,?,?)", (e["uuid"], name, json.dumps(value), unit, provenance, basis, now))
        params = {k: v for k, v in record.items() if k not in ("id", "code", "name", "label")}
        scene.db.execute("insert or replace into generation values(?,?,?,?,?,?,?)", (e["uuid"], profile["id"], profile["generator"], json.dumps(params), seed, COMPILER, now))
        if not any(r["kind"] == "generated" for r in scene.representations(e["uuid"])):
            version = scene.new_version(e["uuid"], "Phase III generated twin")
            scene.add_representation(e["uuid"], "generated", f"world:{profile['id']}", meta={"profile": profile["id"], "generator": profile["generator"], "knowledge": profile.get("knowledge", [])}, version=version)
        report["generated"].append({"code": e["code"], "class": profile["id"], "provenance": {k: v[1] for k, v in attrs.items()}})
    scene.db.commit()

    # Design library: spare objects of chosen classes that a design can put in place of, or beside, an existing one.
    library = []
    for item in site.get("design_library", []):
        profile = next(p for p in profiles if p["id"] == item["profile"])
        values = {name: (item.get("values", {}).get(name, spec["default"][0] if "default" in spec else None)) for name, spec in profile["attributes"].items()}
        values.update(item.get("values", {}))
        for name, expr in profile.get("derive", {}).items():
            values[name] = evaluate(expr, values) if isinstance(expr, str) else expr
        for n in range(item.get("count", 2)):
            ident = f"library:{profile['id']}:{n}"
            record = {"id": ident, "code": ident, "name": item.get("name", profile["label"]), "class": profile["id"], "label": profile["label"], "gen": profile["generator"], "x": 0, "z": 0, "yaw": 0, "seed": 101 + n * 17 + len(library), "spare": 1}
            values["seed"] = record["seed"]
            for key, expr in profile.get("emit", {}).items():
                record[key] = evaluate(expr, values) if isinstance(expr, str) else expr
            if profile["generator"] == "solid":
                stem = out / "models" / f"library-{profile['id']}"
                meshes = build_model(profile["model"], values, stem, args.flint)
                record["meshes"] = []
                for metal, (p, nrm, c, i) in sorted(meshes.items()):
                    name = f"models/library-{profile['id']}{'.metal' if metal else ''}.mesh"
                    write_mesh(out / name, p, nrm, c, i)
                    record["meshes"].append({"file": name, "metallic": 1.0 if metal else 0.0, "roughness": 0.38 if metal else record.get("roughness", 0.5)})
            objects.append(record)
            library.append({"id": ident, "class": profile["id"], "name": record["name"]})

    for p in site.get("patches", []):
        patches.append({"x": p["east"] - cx, "z": p["north"] - cz, "r": p["radius"], "shade": p.get("shade", 1.0), "lift": 0.01})

    # Ground cover from the cover classes: tufts and stones as instances, kept clear of objects and bare soil.
    def clear(x, z):
        return all((x - fx) ** 2 + (z - fz) ** 2 > fr * fr for fx, fz, fr in footprints) and all((x - bx) ** 2 + (z - bz) ** 2 > (br * 0.75) ** 2 for bx, bz, br in basins + [(p["x"], p["z"], p["r"]) for p in patches])

    def colour(rgb, gain=1.0):
        return [round((c / 255) ** 2.2 * gain, 4) for c in rgb]

    layers, total = [], 0
    spec = site.get("scatter", {})
    gx0, gz0 = x0 - cx, y0 - cz  # world coordinates of the grid's first sample
    thin = spec.get("context_density", 0.4)
    for index, layer in enumerate(spec.get("layers", [])):
        count = int(layer["per_m2"] * (x1 - x0) * (y1 - y0))
        pts = rng.uniform([gx0 + 0.4, gz0 + 0.4], [gx0 + (x1 - x0) - 0.4, gz0 + (y1 - y0) - 0.4], (count * 3, 2))
        rows_out = bytearray()
        kept = 0
        for x, z in pts:
            i, j = int((x - gx0) / step), int((z - gz0) / step)
            if not (sx0 <= x + cx <= sx1 and sy0 <= cz + z <= sy1) and rng.random() > thin:
                continue
            weight = {"green": green[j, i] * 4, "dry": 1 - green[j, i] - soil[j, i] * 0.7, "soil": 0.25 + soil[j, i], "any": 1.0}[layer["where"]]
            if rng.random() > weight or not clear(x, z):
                continue
            scale = rng.uniform(*layer["size_m"])
            rows_out += struct.pack("<hhHHH", int(x * 100), int(z * 100), int(scale * 1000), int(scale * rng.uniform(*layer.get("aspect", [0.8, 1.2])) * 1000), int(rng.uniform(0, 6.28) * 10000))
            kept += 1
            if kept >= count:
                break
        name = f"scatter-{index}.bin"
        (out / name).write_bytes(bytes(rows_out))
        layers.append({"kind": layer["kind"], "cell": layer.get("cell", 0), "file": name, "color": colour(layer["rgb"], layer.get("gain", 1.0)), "count": kept, "name": layer["name"]})
        total += kept

    sky = dict(site["sky"])
    measured = args.assets / "sky.json"
    if measured.exists():  # the sun stands where the prepared sky panorama has it
        found = json.loads(measured.read_text())
        sky.update({"sun_azimuth": found["sun_azimuth_stage_deg"], "sun_elevation": found["sun_elevation_deg"]})
    start = site.get("start", {"east": cx, "north": cz, "look_east": cx + 5, "look_north": cz})
    world = {
        "id": site["id"], "title": site["title"], "compiler": COMPILER, "database": str(site["database"]), "compare": site.get("compare_url", ""),
        "grid": {"nx": nx, "nz": nz, "step": step, "x0": x0 - cx, "z0": y0 - cz},
        "sector": {"x0": sx0 - cx, "x1": sx1 - cx, "z0": sy0 - cz, "z1": sy1 - cz},
        "frame": {"origin_east": cx, "origin_north": cz, "base_elevation": base, "axes": "x east, y up, z north; metres"},
        "ground_tile": palette.get("tile_per_m", 0.4),
        "sky": sky,
        "soil_tint": [round(float(v), 3) for v in (np.array(palette["soil_rgb"], np.float32) / texture_mean("soil.jpg")) ** 2.2],
        "library": library,
        "start": {"x": start["east"] - cx, "z": start["north"] - cz, "look_x": start["look_east"] - cx, "look_z": start["look_north"] - cz},
        "objects": objects, "patches": patches, "scatter": layers,
    }
    (out / "world.json").write_text(json.dumps(world, indent=1))
    real = [o for o in objects if "spare" not in o]
    report.update({"sector_m": [sx1 - sx0, sy1 - sy0], "terrain_extent_m": [x1 - x0, y1 - y0], "objects": len(real), "context_objects": sum(1 for o in real if "context" in o), "design_library": len(library), "by_class": {c: sum(1 for o in real if o["class"] == c) for c in sorted({o["class"] for o in real})}, "ground_instances": total, "cover_share": {"green": round(float(green.mean()), 3), "bare_soil": round(float(soil.mean()), 3)}, "terrain": {"grid": [nx, nz], "step_m": step, "relief_m": round(float(np.ptp(heights)), 2), "cells_inferred": round(1 - measured_share, 3)}})
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("objects", "by_class", "ground_instances", "cover_share", "terrain")}), f"not generated: {len(report['not_generated'])}")


if __name__ == "__main__":
    main()
