"""Decide what each Phase II entity is drawn with, and record the evidence.

Run after build_scene.py on the Phase II root. This
  * pairs the multi-view plant instances (instance_views.py) with scene entities,
  * re-evaluates which small plants are probable young lemon trees,
  * marks earlier entities that the Phase II reconstruction did not find again,
  * writes the specification that build_phase2.py turns into per-object assets,
  * replaces the project facts with those of the Phase II reconstruction.

Lemon evidence, each recorded per entity (species is never verified from these photographs):
  lattice     on the planting lattice found in the orthophoto (soft prior, about 5 m)
  multi-view  detected and masked in three or more photographs whose sight lines meet
  basin       darker soil around the foot than farther out (a planting basin)
  size        0.4 to 2.2 m tall
A plant is "probable lemon tree" on the lattice, or off it with multi-view + basin + size.

Usage: scene_spec.py <phase2 folder> [--benchmark <json>] [--facts <json>]
"""

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))
from model import Scene  # noqa: E402
from prepare_scene import consistent  # noqa: E402


class Basin:
    def __init__(self, rasters):
        m = json.loads((rasters / "rasters.json").read_text())
        self.ortho, self.cell, self.west, self.north = cv2.imread(str(rasters / "ortho.png")), m["ortho_cell"], m["west"], m["north"]

    def score(self, e, n):
        """Relative darkness of bare soil within 0.65 m against soil 1.0 to 1.7 m away; None if not measurable."""
        oc, r = self.cell, int(1.7 / self.cell)
        c0, r0 = int((e - self.west) / oc), int((self.north - n) / oc)
        if r0 - r < 0 or c0 - r < 0 or r0 + r >= self.ortho.shape[0] or c0 + r >= self.ortho.shape[1]:
            return None
        p = self.ortho[r0 - r:r0 + r + 1, c0 - r:c0 + r + 1].astype(np.float32)
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        d = np.hypot(xx, yy) * oc
        lum = p.mean(2)
        soil = ((2 * p[..., 1] - p[..., 0] - p[..., 2]) / (p.sum(2) + 1e-3) < 0.04) & (lum > 8)
        a, b = soil & (d < 0.65), soil & (d > 1.0) & (d < 1.7)
        if a.sum() < 60 or b.sum() < 300:
            return None
        return float((np.median(lum[b]) - np.percentile(lum[a], 35)) / np.median(lum[b]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase2")
    ap.add_argument("--benchmark")
    ap.add_argument("--facts")
    opts = ap.parse_args()
    p2 = Path(opts.phase2)
    out = p2 / "scene"
    scene = Scene(out / "scene.db")
    current = {s["uuid"] for s in json.loads((out / "products/inventory.json").read_text())}
    entities = scene.entities(corrected=False)
    by_code = {e["code"]: e for e in entities}
    basin = Basin(p2 / "root/rasters")
    inst = json.loads((p2 / "instances-refined.json").read_text()) if (p2 / "instances-refined.json").exists() else []
    by_inst = {i["code"]: i for i in inst}

    # Earlier entities that Phase II did not find again stay in the database, clearly marked.
    stale = 0
    for e in entities:
        if e["category"] in ("group", "terrain") or e["uuid"] in current:
            continue
        attrs = dict(e["attrs"] or {})
        attrs["phase2"] = {"status": "not found again in the Phase II reconstruction; kept from Phase I for review"}
        attrs["points"] = 0
        scene.update_entity(e["uuid"], attrs=attrs, maturity="detected_candidate", needs_capture=1, reconstruction_confidence=0.1)
        stale += 1

    # Pair instances with plant entities: nearest first, one to one.
    plants = [e for e in entities if e["uuid"] in current and e["category"] in ("lemon_tree", "plant")]
    pairs = []
    for i in inst:
        for e in plants:
            named = (e["attrs"] or {}).get("annotation") and e["name"].startswith("Plant seen")
            d = math.hypot(e["position"][0] - i["position"][0], e["position"][1] - i["position"][1])
            if d < (1.1 if consistent(i) else 0.8):
                pairs.append((d - (0.5 if named else 0) - 0.05 * i["rays"], i["code"], e["uuid"]))
    match, used = {}, set()
    for _, code, uuid in sorted(pairs):
        if code in used or uuid in match:
            continue
        match[uuid] = code
        used.add(code)

    def group(code, name, parent):
        if code in by_code:
            return by_code[code]["uuid"]
        ident = scene.add_entity("group", [0, 0, 0], code=code, name=name, parent=parent, maturity="spatially_registered")
        by_code[code] = {"uuid": ident}
        return ident

    plantation = by_code["GROUP-PLANTATION"]["uuid"]
    g_off = group("GROUP-LEMON-OFFROW", "Probable lemon trees off the provisional rows", plantation)
    g_plants = by_code["GROUP-PLANTS"]["uuid"]
    farm = by_code["FARM-SECTOR-01"]["uuid"]
    spec, tally = [], dict(lemon_lattice=0, lemon_lattice_multi_view=0, lemon_off_lattice=0, plant_unclassified=0, plant_multi_view=0, with_instance=0)
    for e in plants:
        i = by_inst.get(match.get(e["uuid"]))
        attrs = dict(e["attrs"] or {})
        b = basin.score(e["position"][0], e["position"][1])
        on_lattice = attrs.get("row") is not None and not attrs.get("off_lattice")
        confirmed = bool(i and consistent(i))
        sized = bool(i and i["height_m"] and 0.4 <= i["height_m"] <= 2.2)
        evidence = dict(lattice=bool(on_lattice), multi_view=confirmed, basin=None if b is None else round(b, 3), basin_present=bool(b is not None and b >= 0.10),
                        size_ok=sized if i else None, views_with_mask=i["views"] if i else 0, sight_lines=i["rays"] if i else 0,
                        sight_line_rms_m=round(i["ray_rms_m"], 3) if i and i["ray_rms_m"] is not None else None,
                        height_from_masks_m=i["height_m"] if i else None, width_from_masks_m=i["width_m"] if i else None)
        off_lemon = (not on_lattice) and confirmed and sized and evidence["basin_present"]
        fields = {}
        if on_lattice:
            tally["lemon_lattice"] += 1
            tally["lemon_lattice_multi_view"] += int(confirmed)
            if e["category"] != "lemon_tree":
                fields["category"] = "lemon_tree"
                attrs["reclassified"] = "unclassified in the earlier reconstruction; on the planting lattice in this one"
            fields["detection_confidence"] = round(min(0.9, (e["detection_confidence"] or 0.5) + (0.1 if confirmed else 0) + (0.05 if evidence["basin_present"] else 0)), 2)
            attrs["evidence"] = "On the planting lattice" + ("; detected in several photographs whose sight lines meet" if confirmed else "") + \
                                ("; darker planting basin at the foot" if evidence["basin_present"] else "") + ". Probable lemon tree; species not verified from imagery."
        elif off_lemon:
            tally["lemon_off_lattice"] += 1
            attrs["off_lattice"] = True
            attrs["evidence"] = (f"Off the detected lattice, but seen in {i['views']} photographs with sight lines meeting within {i['ray_rms_m']:.2f} m, about {i['height_m']:.1f} m tall, "
                                 "with a darker planting basin at the foot. Probable lemon tree; species not verified from imagery.")
            fields.update(category="lemon_tree", parent=g_off, detection_confidence=0.6)
        else:
            tally["plant_unclassified"] += 1
            tally["plant_multi_view"] += int(confirmed)
            if e["category"] == "lemon_tree":
                fields.update(category="plant")
                attrs.pop("off_lattice", None)
                attrs["reclassified"] = "probable lemon tree in the earlier reconstruction; this one finds it off the lattice and without multi-view, basin and size evidence together"
            fields["parent"] = g_plants
            attrs["evidence"] = "Small green plant in the orthophoto, off the detected lattice. Not classified: a lemon tree in an irregular position, a weed, or other vegetation."
            if i:
                attrs["evidence"] = (f"Small plant seen in {i['views']} photograph{'s' if i['views'] != 1 else ''}" + (f", sight lines meeting within {i['ray_rms_m']:.2f} m" if confirmed else ", not confirmed from separate directions") +
                                     ". Not classified: a lemon tree in an irregular position, a weed, or other vegetation.")
            fields["detection_confidence"] = round(0.55 if confirmed else 0.4 if i else 0.3, 2)
        attrs["lemon_evidence"] = evidence
        scene.update_entity(e["uuid"], attrs=attrs, **fields)
        if i:
            tally["with_instance"] += 1
            z = e["position"][2]
            position = [i["position"][0], i["position"][1], z] if confirmed else None
            status = ("position and size from intersecting sight lines; drawn with its own pixels from the photographs and its share of the global dense cloud"
                      if confirmed else "masked in photographs from one direction; drawn with those pixels and its share of the global dense cloud")
            spec.append(dict(code=e["code"], dir=i["dir"], cutouts=True, max_cutouts=6, foot_anchor=not confirmed, status=status, **({"position": position} if position else {}),
                             attrs=dict(instance=i["code"], views=i["views"], sight_lines=i["rays"], sight_line_rms_m=evidence["sight_line_rms_m"], height_from_masks_m=i["height_m"]),
                             notes=["No independent 3D surface was reconstructed for this plant: at 18 to 70 m range it is a few hundred pixels. The cut-outs are flat and show only the directions that were photographed.",
                                    "The mask often misses the thin trunk, so the cut-out can float above the ground by the trunk height."]))
    scene.db.commit()

    # Trees: the height is the top of the tree's own points, not a percentile that the ground under the canopy drags down.
    from rasters import read_ply
    for e in entities:
        if e["uuid"] in current and e["category"] in ("tree", "shrub"):
            f = out / "products/entities" / f"{e['code']}.ply"
            if f.exists():
                xyz, _ = read_ply(f)
                if len(xyz) >= 50:
                    attrs = dict(scene.entity(e["uuid"], corrected=False)["attrs"] or {})
                    attrs["height_m"] = round(float(np.percentile(xyz[:, 2], 99.5) - e["position"][2]), 2)
                    attrs["height_basis"] = "top (99.5th percentile) of the tree's own dense points above the terrain model at its centre"
                    scene.update_entity(e["uuid"], attrs=attrs)
    scene.db.commit()

    # Named objects with their own reconstructions.
    if opts.benchmark:
        have = {s["code"]: s for s in spec}
        for item in json.loads(Path(opts.benchmark).read_text()):
            target = by_code.get(item["code"])
            if item.get("name") and not target:
                target = next((e for e in entities if e["name"] == item["name"] and e["uuid"] in current), None)
            if item.get("near"):  # the entity standing at this place, whatever code the scene gave it
                e0, n0 = item.pop("near")
                cand = [(math.hypot(e["position"][0] - e0, e["position"][1] - n0), e["code"]) for e in entities
                        if e["uuid"] in current and e["category"] in item.get("categories", ["lemon_tree", "plant", "tree", "shrub"]) and e["position"]]
                target = by_code.get(min(cand)[1]) if cand and min(cand)[0] < item.get("within_m", 1.5) else None
            for key in ("categories", "within_m"):
                item.pop(key, None)
            if not target:
                print(f"{item['code']}: not in the scene, skipped")
                continue
            item["code"] = target["code"]
            if item.get("group"):
                scene.update_entity(target["uuid"], parent=group(item["group"][0], item["group"][1], farm))
                item.pop("group")
            if item["code"] in have:
                if "notes" in item:
                    item["notes"] = item["notes"] + [n for n in have[item["code"]].get("notes", []) if n not in item["notes"]]
                have[item["code"]].update(item)
            else:
                spec.append(item)
        scene.db.commit()
    (p2 / "scene-spec.json").write_text(json.dumps(spec, indent=1))

    cats = {}
    for e in scene.entities(corrected=False):
        if e["uuid"] in current:
            cats[e["category"]] = cats.get(e["category"], 0) + 1
    report = dict(entities_current=len(current), earlier_entities_not_found_again=stale, categories=cats, plants=tally, instances=len(inst),
                  instances_confirmed=sum(1 for i in inst if consistent(i)), specification_items=len(spec))
    if opts.facts:
        facts = json.loads(Path(opts.facts).read_text())
        quality = dict(scene.get("quality") or {})
        for k in facts.get("drop", []):
            quality.pop(k, None)
        quality.update(facts.get("quality", {}))
        quality.update({"Probable lemon trees": cats.get("lemon_tree", 0), "  on the planting lattice": tally["lemon_lattice"], "  of those confirmed from several directions": tally["lemon_lattice_multi_view"],
                        "  off the lattice (multi-view, basin, size)": tally["lemon_off_lattice"], "Unclassified small plants": tally["plant_unclassified"],
                        "Plants with masks in the photographs": tally["with_instance"], "Earlier entities not found again": stale,
                        "Other entities": sum(v for k, v in cats.items() if k not in ("lemon_tree", "plant"))})
        scene.set("quality", quality)
        limits = dict(scene.get("limits") or {})
        for k in facts.get("drop_limits", []):
            limits.pop(k, None)
        limits.update(facts.get("limits", {}))
        scene.set("limits", limits)
        if facts.get("name"):
            scene.set("name", facts["name"])
        scene.db.commit()
    (out / "phase2-report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
