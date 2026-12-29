"""Embed a compiled world's data in the twin page: objects, attributes with provenance, terrain and sky.

    python page_data.py <world folder> <assets folder> <page template> <output page>
"""
import base64
import json
import sqlite3
import sys
from pathlib import Path


def main():
    world_dir, assets, template, out = (Path(a) for a in sys.argv[1:5])
    world = json.loads((world_dir / "world.json").read_text())
    data = {k: world[k] for k in ("id", "title", "grid", "sector", "frame", "start", "library", "compiler")}
    data["heights"] = base64.b64encode((world_dir / "heights.bin").read_bytes()).decode()
    data["sun"] = {k: world["sky"].get(k) for k in ("sun_azimuth", "sun_elevation")}
    report = json.loads((world_dir / "report.json").read_text())
    data["not_generated"] = report["not_generated"]
    data["compare"] = world.get("compare", "")
    db = sqlite3.connect(f"file:{world['database']}?mode=ro", uri=True) if world.get("database") else None
    keep = ("id", "code", "name", "class", "label", "gen", "x", "z", "yaw", "height", "radius", "basin", "spare", "context")
    data["objects"] = []
    for o in world["objects"]:
        record = {k: o[k] for k in keep if k in o}
        if db and "spare" not in o:
            record["attributes"] = [list(r) for r in db.execute("select name,value,unit,provenance,basis from attribute where entity=? order by rowid", (o["id"],))]
            record["photos"] = db.execute("select count(distinct photo) from observation where entity=?", (o["id"],)).fetchone()[0]
            record["representations"] = sorted({r[0] for r in db.execute("select kind from representation where entity=? and kind!='note'", (o["id"],))})
            row = db.execute("select version, capture_date from entity where uuid=?", (o["id"],)).fetchone()
            record["version"], record["captured"] = row[0], row[1]
        data["objects"].append(record)
    sky = assets / "sky.jpg"
    haze = [0.55, 0.62, 0.7]
    if sky.exists():  # the colour of the panorama at its horizon continues below it as haze
        import cv2
        picture = cv2.imread(str(sky))
        band = picture[int(picture.shape[0] * 0.485):int(picture.shape[0] * 0.497)].reshape(-1, 3).mean(0)[::-1]
        haze = [round(float((c / 255) ** 2.2), 4) for c in band]
    page = template.read_text().replace("/* TWIN_DATA */", "const twinData=" + json.dumps(data, separators=(",", ":")).replace("<", "\\u003c") + ";")
    page = page.replace("TWIN_HAZE", json.dumps(haze))
    page = page.replace("TWIN_SKY", "data:image/jpeg;base64," + base64.b64encode(sky.read_bytes()).decode() if sky.exists() else "")
    out.write_text(page)


if __name__ == "__main__":
    main()
