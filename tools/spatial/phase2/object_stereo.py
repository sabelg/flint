"""Stages 6 to 9 of object-centric reconstruction: object-specific multi-view stereo on the
calibrated crops, fusion restricted to the object's masks, and a surface.

This is a new depth estimation at original pixel resolution with sources chosen for this object;
it does not reuse the global dense cloud. Usage: object_stereo.py <object dir> [--holdout PHOTO]
"""

import argparse
import json
import math
import subprocess
import os
from pathlib import Path

import numpy as np

COLMAP = "/home/user/.local/share/flint-platform-lab/sfm/.pixi/envs/default/bin/colmap"


def rot2q(R):
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1) * 2
        return [s / 4, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) * 2
    q = [0, 0, 0, 0]
    q[0] = (R[k, j] - R[j, k]) / s
    q[1 + i] = s / 4
    q[1 + j] = (R[j, i] + R[i, j]) / s
    q[1 + k] = (R[k, i] + R[i, k]) / s
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--holdout")
    ap.add_argument("--name", default="stereo")
    ap.add_argument("--min-angle", type=float, default=6.0, help="smallest triangulation angle between a reference and a source view, degrees")
    ap.add_argument("--min-pixels", type=int, default=3)
    a = ap.parse_args()
    folder = Path(a.folder)
    meta = json.loads((folder / "views.json").read_text())
    obj = meta["object"]
    centre = np.array(obj["position"]) + [0, 0, obj["size"][2] / 2]
    views = [v for v in meta["views"] if v["photo"] != a.holdout]
    ws = folder / a.name
    for d in ("sparse", "stereo/depth_maps", "stereo/normal_maps", "stereo/consistency_graphs"):
        (ws / d).mkdir(parents=True, exist_ok=True)
    if not (ws / "images").exists():
        os.symlink("../images", ws / "images")
    dirs = {v["photo"]: (centre - np.array(v["C"])) / np.linalg.norm(centre - np.array(v["C"])) for v in views}
    # COLMAP fusion learns which views overlap from shared sparse points. The object's box corners and
    # centre, projected into every view, serve as those visibility tracks; they carry no surface geometry.
    e, n, z = obj["position"]
    dx, dy, dz = obj["size"]
    anchors = [centre] + [np.array([e + sx * dx / 2, n + sy * dy / 2, z + sz * dz]) for sx in (-1, 1) for sy in (-1, 1) for sz in (0, 1)]
    tracks = [[] for _ in anchors]
    with open(ws / "sparse/cameras.txt", "w") as fc, open(ws / "sparse/images.txt", "w") as fi:
        for i, v in enumerate(views, 1):
            fc.write(f"{i} PINHOLE {v['size'][0]} {v['size'][1]} {v['K'][0]} {v['K'][1]} {v['K'][2]} {v['K'][3]}\n")
            R, C = np.array(v["R"]), np.array(v["C"])
            q, t = rot2q(R), -R @ C
            fi.write(f"{i} {' '.join(repr(float(x)) for x in q)} {' '.join(repr(float(x)) for x in t)} {i} {v['image']}\n")
            row = []
            for k, p in enumerate(anchors):
                c = R @ (p - C)
                row.append(f"{v['K'][0] * c[0] / c[2] + v['K'][2]:.2f} {v['K'][1] * c[1] / c[2] + v['K'][3]:.2f} {k + 1}")
                tracks[k].append(f"{i} {len(row) - 1}")
            fi.write(" ".join(row) + "\n")
    (ws / "sparse/points3D.txt").write_text("".join(f"{k + 1} {p[0]} {p[1]} {p[2]} 128 128 128 0 {' '.join(tracks[k])}\n" for k, p in enumerate(anchors)))
    pairs, used = {}, []
    for v in views:
        cand = []
        for o in views:
            if o is v:
                continue
            angle = math.degrees(math.acos(float(np.clip(dirs[v["photo"]] @ dirs[o["photo"]], -1, 1))))
            ratio = max(v["range_m"], o["range_m"]) / min(v["range_m"], o["range_m"])
            if a.min_angle <= angle <= 40 and ratio < 1.9:
                cand.append((abs(angle - 14) + 10 * (ratio - 1), o["image"], round(angle, 1)))
        cand.sort()
        if cand:
            pairs[v["image"]] = cand[:8]
            used.append(v)
    (ws / "stereo/patch-match.cfg").write_text("".join(f"{k}\n{', '.join(c[1] for c in v)}\n" for k, v in pairs.items()))
    (ws / "stereo/fusion.cfg").write_text("".join(k + "\n" for k in pairs))
    reach = max(obj["size"]) * 1.5 + 2
    near = max(0.5, min(v["range_m"] for v in views) - reach)
    far = max(v["range_m"] for v in views) + reach
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    log = open(ws / "stereo.log", "w")
    if not (ws / "stereo.done").exists():
        subprocess.run([COLMAP, "patch_match_stereo", "--workspace_path", str(ws), "--PatchMatchStereo.depth_min", str(near), "--PatchMatchStereo.depth_max", str(far),
                        "--PatchMatchStereo.geom_consistency", "1", "--PatchMatchStereo.max_image_size", "2400", "--PatchMatchStereo.window_radius", "5",
                        "--PatchMatchStereo.num_iterations", "6", "--PatchMatchStereo.filter_min_num_consistent", "1", "--PatchMatchStereo.cache_size", "16"],
                       check=True, stdout=log, stderr=subprocess.STDOUT, env=env)
        (ws / "stereo.done").write_text("")
    subprocess.run([COLMAP, "stereo_fusion", "--workspace_path", str(ws), "--output_path", str(ws / "fused.ply"), "--StereoFusion.mask_path", str(folder / "masks"),
                    "--StereoFusion.min_num_pixels", str(a.min_pixels), "--StereoFusion.max_reproj_error", "1.5", "--StereoFusion.max_depth_error", "0.02", "--StereoFusion.cache_size", "16"],
                   check=True, stdout=log, stderr=subprocess.STDOUT, env=env)
    subprocess.run([COLMAP, "stereo_fusion", "--workspace_path", str(ws), "--output_path", str(ws / "fused-context.ply"),
                    "--StereoFusion.min_num_pixels", str(a.min_pixels), "--StereoFusion.max_reproj_error", "1.5", "--StereoFusion.max_depth_error", "0.02", "--StereoFusion.cache_size", "16"],
                   check=True, stdout=log, stderr=subprocess.STDOUT, env=env)
    (ws / "stereo.json").write_text(json.dumps({"reference_views": len(pairs), "views_without_parallax_partner": [v["photo"] for v in views if v["image"] not in pairs],
                                                "pairs": {k: [[c[1], c[2]] for c in v] for k, v in pairs.items()}, "depth_range_m": [near, far], "holdout": a.holdout}, indent=1))
    print(obj["code"], "stereo reference views", len(pairs), "of", len(views))


if __name__ == "__main__":
    main()
