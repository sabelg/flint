"""Place several COLMAP text models in one local east/north/up frame from camera GPS.

Each model is fitted independently (similarity) to the GPS positions of its own
cameras, and the pose-only union is written for joint triangulation and bundle
adjustment. GPS only provides the starting point; the joint adjustment that
follows ties the models together with feature tracks.

Usage: gps_merge.py <manifest.json> <out txt> <report.json> <model txt>...
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from bridge_models import read  # noqa: E402
from merge_models import rot2qvec, umeyama  # noqa: E402


def main():
    manifest, out, report_path, *models = sys.argv[1:]
    rows = json.loads(Path(manifest).read_text())["photographs"]
    gps = {r["file"]: [r["east_m"], r["north_m"], r["gps_alt_m"]] for r in rows if r.get("east_m") is not None}
    merged, cameras, report = {}, {}, []
    for folder in models:
        images, _, cams = read(folder)
        cameras.update(cams)
        keys = [i for i, im in images.items() if Path(im["name"]).name in gps]
        c = np.array([-images[i]["R"].T @ images[i]["t"] for i in keys])
        g = np.array([gps[Path(images[i]["name"]).name] for i in keys])
        s, R, t = umeyama(c, g)
        res = np.linalg.norm((s * (R @ c.T)).T + t - g, axis=1)
        report.append({"model": folder, "cameras": len(keys), "metres_per_unit": float(s),
                       "gps_fit_rms_m": float(np.sqrt((res**2).mean())), "gps_fit_max_m": float(res.max())})
        for i, im in images.items():
            if i in merged:
                continue
            Rn = im["R"] @ R.T
            merged[i] = (rot2qvec(Rn), s * im["t"] - Rn @ t, im["camera"], im["name"])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cameras.txt").write_text("\n".join(c[0] for c in cameras.values()) + "\n")
    (out / "points3D.txt").write_text("")
    with (out / "images.txt").open("w") as f:
        for i in sorted(merged):
            q, tt, cam, name = merged[i]
            f.write(f"{i} {' '.join(repr(float(v)) for v in q)} {' '.join(repr(float(v)) for v in tt)} {cam} {name}\n\n")
    Path(report_path).write_text(json.dumps({"frame": "east, north, up in metres around the mean GPS position", "models": report, "cameras": len(merged)}, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
