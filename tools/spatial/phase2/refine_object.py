"""Refine one object with more photographs, as a new version of that object only.

This reruns the object-centric pipeline for a single entity: calibrated crops and masks from
the photographs given, object-specific stereo, validation renders, and a new set of assets.
The entity keeps its UUID and code; its version number goes up; earlier versions and their
files stay where they are.

Photographs must already be registered in the model given as --model. Registering photographs
from a later session into the existing model is a separate step that this tool does not do
(match_learned.py and COLMAP image_registrator, written to a new model folder).

Usage: refine_object.py <phase2 folder> <object.json> --model <model txt> --originals <folder>
                        --name <run name> [--photos MAX_0001 ...] [--reason text] [--no-publish]
object.json: {"code", "kind", "position", "size", "max_range", "min_pixels", "clip": [dx, dy, z0, z1], ...}
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GPU_PYTHON = os.environ.get("FLINT_SPATIAL_PYTHON", "/home/user/.local/share/flint-spatial-env/bin/python")


def run(cmd, log):
    with open(log, "a") as f:
        f.write("$ " + " ".join(map(str, cmd)) + "\n")
        f.flush()
        subprocess.run(list(map(str, cmd)), check=True, stdout=f, stderr=subprocess.STDOUT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase2")
    ap.add_argument("object")
    ap.add_argument("--model", required=True)
    ap.add_argument("--originals", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--photos", nargs="*")
    ap.add_argument("--reason")
    ap.add_argument("--no-publish", action="store_true")
    opts = ap.parse_args()
    p2 = Path(opts.phase2)
    obj = json.loads(Path(opts.object).read_text())
    code = obj["code"]
    work = p2 / "refinements" / code / opts.name
    if (work / "result.json").exists():
        print(f"{work} already holds a finished run; choose another --name")
        return 1
    work.mkdir(parents=True, exist_ok=True)
    log = work / "refine.log"
    model = Path(opts.model)
    if opts.photos:  # a model restricted to the chosen photographs; the full model is not touched
        sub = work / "model"
        sub.mkdir(exist_ok=True)
        shutil.copyfile(model / "cameras.txt", sub / "cameras.txt")
        rows = [line for line in open(model / "images.txt") if not line.startswith("#")]
        with open(sub / "images.txt", "w") as f:
            for head, points in zip(rows[::2], rows[1::2]):
                if Path(head.split()[9]).stem in set(opts.photos):
                    f.write(head)
                    f.write(points)
        model = sub
    (work / "objects.json").write_text(json.dumps([{k: v for k, v in obj.items() if k != "clip"}]))
    env = dict(os.environ, HF_HOME=os.environ.get("HF_HOME", "/home/user/FlintProjects/models/hf"), QT_QPA_PLATFORM="offscreen")
    with open(log, "a") as f:
        subprocess.run([GPU_PYTHON, "-u", str(HERE / "object_views.py"), str(work / "objects.json"), str(model), opts.originals, str(work)], check=True, stdout=f, stderr=subprocess.STDOUT, env=env)
    folder = work / code
    views = json.loads((folder / "views.json").read_text())
    run([sys.executable, "-B", HERE / "object_sheet.py", folder], log)
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    run([sys.executable, "-B", HERE / "object_stereo.py", folder], log)
    run([sys.executable, "-B", HERE / "object_render.py", folder, "--cloud", "stereo/fused.ply"], log)
    render = json.loads((folder / "render.json").read_text())
    item = dict(code=code, dir=str(folder), position=obj["position"], cutouts=True, status=f"object-specific stereo on {len(views['views'])} photographs (run {opts.name})",
                clouds=[dict(kind="object_stereo", ply=str(folder / "stereo/fused.ply"), point_size_m=0.02, **({"clip": obj["clip"]} if obj.get("clip") else {}))],
                sheet=str(folder / "contact-sheet.jpg"), compare=str(folder / "compare.jpg"), orbit=str(folder / "orbit.jpg"), maturity="independently_reconstructed",
                metrics={"Stereo points": render["points"], "Silhouette agreement (median IoU)": render["median_silhouette_iou"]})
    (work / "spec.json").write_text(json.dumps([item], indent=1))
    result = dict(code=code, run=opts.name, photographs=[v["photo"] for v in views["views"]], azimuth_coverage_deg=views["azimuth_coverage_deg"],
                  largest_unseen_sector_deg=views["largest_unseen_sector_deg"], stereo_points=render["points"], median_silhouette_iou=render["median_silhouette_iou"])
    if not opts.no_publish:
        run([sys.executable, "-B", HERE / "build_phase2.py", p2 / "scene", work / "spec.json", "--only", code, "--reason", opts.reason or f"refined with {len(views['views'])} photographs (run {opts.name})"], log)
        result["published"] = True
    (work / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
