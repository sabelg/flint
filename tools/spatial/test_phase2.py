"""Checks for the Phase II object-centric tools that need no GPU and no capture data.

Run: python -B tools/spatial/test_phase2.py
"""

import json
import math
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "phase2"))

import build_phase2  # noqa: E402
import prepare_scene  # noqa: E402
import scene_spec  # noqa: E402
from model import Scene  # noqa: E402

FAIL = []


def check(ok, text):
    print(("ok   " if ok else "FAIL ") + text)
    if not ok:
        FAIL.append(text)


def look_at(c, target):
    """Camera rotation (world -> camera, z forward, y down) looking from c at target."""
    f = np.array(target, float) - c
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    return np.vstack([r, d, f])


def synthetic_view(photo, c, foot, height=1.0, width=0.6, f=3000.0, size=240, shift=(0, 0)):
    """A crop looking at a green plant standing on `foot`: view record, image and mask."""
    c = np.array(c, float)
    R = look_at(c, np.array(foot) + [0, 0, height / 2])
    K = [f, f, size / 2, size / 2]
    def px(p):
        q = R @ (np.array(p, float) - c)
        return f * q[0] / q[2] + K[2], f * q[1] / q[2] + K[3]
    u0, v0 = px(foot)
    u1, v1 = px(np.array(foot) + [0, 0, height])
    half = width / 2 * f / np.linalg.norm(np.array(foot) - c)
    x0, x1, y0, y1 = int(u0 - half) + shift[0], int(u0 + half) + shift[0], int(min(v0, v1)), int(max(v0, v1))
    image = np.full((size, size, 3), (60, 90, 120), np.uint8)
    mask = np.zeros((size, size), np.uint8)
    mask[y0:y1, x0:x1] = 255
    image[mask > 0] = (40, 170, 60)
    d = np.array(foot) - c
    rng = float(np.linalg.norm(d))
    view = dict(photo=photo, image=f"{photo}.png", size=[size, size], K=K, scale=1.0, R=R.tolist(), C=c.tolist(), mask_pixels=int((mask > 0).sum()), mask_score=0.9,
                prompt_box=[x0 - 2, y0 - 2, x1 + 2, y1 + 2], mask_box=[x0, y0, x1, y1], range_m=rng, pixels_per_m=f / rng,
                azimuth_deg=math.degrees(math.atan2(-d[1], -d[0])) % 360, elevation_deg=math.degrees(math.asin(-d[2] / rng)))
    return view, image, mask


def write_object(folder, views, obj):
    (folder / "images").mkdir(parents=True)
    (folder / "masks").mkdir()
    for view, image, mask in views:
        cv2.imwrite(str(folder / "images" / view["image"]), image)
        cv2.imwrite(str(folder / "masks" / (view["image"] + ".png")), mask)
    (folder / "views.json").write_text(json.dumps({"object": obj, "segmenter": "synthetic", "views": [v for v, _, _ in views], "azimuth_coverage_deg": 180, "largest_unseen_sector_deg": 180}))


def main():
    foot = [10.0, 20.0, 100.0]
    cams = [[30, 20, 108], [10, 42, 109], [-8, 12, 107], [24, 34, 108]]
    views = [synthetic_view(f"P{k}", c, foot) for k, c in enumerate(cams)]

    # Sight lines through the feet of the masks meet at the plant.
    fit = prepare_scene.refine([v for v, _, _ in views])
    check(fit is not None and np.linalg.norm(fit[0] - foot) < 0.08 and fit[1] < 0.05, f"sight lines intersect at the foot (error {np.linalg.norm(fit[0] - foot):.3f} m, rms {fit[1]:.3f} m)")
    wrong = [synthetic_view(f"Q{k}", c, [10.0 + 2.5 * k, 20.0, 100.0]) for k, c in enumerate(cams)]
    fit2 = prepare_scene.refine([v for v, _, _ in wrong])
    check(fit2 is not None and fit2[1] > 0.4 and not prepare_scene.consistent(dict(rays=fit2[2], ray_rms_m=fit2[1])), f"detections of different plants do not count as one object (rms {fit2[1]:.2f} m)")
    near = [synthetic_view(f"N{k}", [30, 20 + 0.5 * k, 108], foot) for k in range(3)]
    check(prepare_scene.refine([v for v, _, _ in near]) is None, "photographs from one direction give no intersection")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        obj_dir = tmp / "obj"
        write_object(obj_dir, views, dict(code="X", position=foot, detector_position=foot))
        # Scene with one plant and one tank.
        scene_dir = tmp / "scene"
        (scene_dir / "assets").mkdir(parents=True)
        scene = Scene(scene_dir / "scene.db")
        plant = scene.add_entity("plant", foot, attrs={"index": 1, "points": 30})
        tank = scene.add_entity("irrigation", [0, 0, 100], name="Tank", attrs={"index": 2})
        codes = {u: scene.entity(u)["code"] for u in (plant, tank)}
        scene.db.commit()
        scene.close()
        # A cloud for the tank: a ring of captured points and inferred points, plus a stray far away.
        ang = np.linspace(0, 2 * np.pi, 400)
        ring = np.column_stack([np.cos(ang), np.sin(ang), np.linspace(0, 1.8, 400)]) + [0, 0, 100]
        stray = np.array([[40.0, 40.0, 100.0]])
        build_scene = __import__("build_scene")
        build_scene.write_ply(tmp / "obs.ply", np.vstack([ring, stray]), np.full((401, 3), 200, np.uint8))
        build_scene.write_ply(tmp / "inf.ply", ring + [0, 0, 0.5], np.full((400, 3), 90, np.uint8))
        spec = [dict(code=codes[plant], dir=str(obj_dir), cutouts=True, status="cut-outs"),
                dict(code=codes[tank], status="revolve", maturity="independently_reconstructed",
                     clouds=[dict(kind="revolve", ply=str(tmp / "obs.ply"), clip=[3, 3, -0.1, 3]), dict(kind="revolve_inferred", ply=str(tmp / "inf.ply"), status="inferred")])]
        (tmp / "spec.json").write_text(json.dumps(spec))
        sys.argv = ["build_phase2.py", str(scene_dir), str(tmp / "spec.json")]
        build_phase2.main()
        manifest = json.loads((scene_dir / "assets/phase2.json").read_text())
        p, t = manifest["objects"][plant], manifest["objects"][tank]
        check(len(p["cutouts"]) == 4 and all((scene_dir / "assets" / c["file"]).exists() for c in p["cutouts"]), "a cut-out is written for each photographed direction")
        c0 = p["cutouts"][0]
        check(abs(c0["height_m"] - 1.0) < 0.12 and abs(c0["width_m"] - 0.6) < 0.08, f"cut-out size comes from the photograph scale ({c0['width_m']} x {c0['height_m']} m for a 0.6 x 1.0 m plant)")
        check(abs(c0["anchor"][0] - 0.5) < 0.08 and abs(c0["anchor"][1] - 1.0) < 0.12, f"cut-out stands on the object's position (anchor {c0['anchor']})")
        rgba = cv2.imread(str(scene_dir / "assets" / c0["file"]), cv2.IMREAD_UNCHANGED)
        check(rgba.shape[2] == 4 and rgba[..., 3].max() == 255 and (rgba[rgba[..., 3] > 0][:, 1] > 150).all(), "cut-out holds only the object's own pixels")
        kinds = {c["kind"]: c for c in t["clouds"]}
        check(kinds["revolve"]["count"] == 400 and kinds["revolve"]["status"] == "captured", "points outside the object's box are not attached to it")
        check(kinds["revolve_inferred"]["status"] == "inferred", "geometry that rests on an assumption is kept as its own inferred layer")
        raw = np.fromfile(scene_dir / "assets" / kinds["revolve"]["file"], dtype=[("p", "<f4", 3), ("c", "u1", 3), ("pad", "u1")])
        check(abs(float(np.abs(raw["p"][:, :2]).max()) - 1.0) < 0.01 and raw["p"][:, 2].min() >= -0.01, "object points are stored relative to the entity")
        scene = Scene(scene_dir / "scene.db")
        e = scene.entity(tank)
        reps = {r["kind"] for r in scene.representations(tank) if r["version"] == e["version"]}
        check(e["version"] == 2 and {"revolve", "revolve_inferred"} <= reps and e["maturity"] == "independently_reconstructed", "the reconstruction is a new version of the entity with its representations")
        check(scene.entity(plant)["maturity"] != "independently_reconstructed", "a plant drawn with cut-outs is not reported as independently reconstructed")
        # A mask that swallowed the surroundings is refused.
        bad_dir = tmp / "bad"
        bad = [synthetic_view("B0", cams[0], foot)]
        bad[0][0]["prompt_box"] = [100, 100, 110, 120]
        write_object(bad_dir, bad, dict(code="B", position=foot))
        (tmp / "t").mkdir()
        cuts, _ = build_phase2.cutouts(bad_dir, tmp / "t", foot, vegetation=True, limit=4)
        check(cuts == [], "a mask much larger than the detector's box is not used as a cut-out")
        # Refinement: running the builder again for one object starts another version and keeps the old one.
        sys.argv = ["build_phase2.py", str(scene_dir), str(tmp / "spec.json"), "--only", codes[tank], "--reason", "new photographs"]
        scene.close()
        build_phase2.main()
        scene = Scene(scene_dir / "scene.db")
        versions = sorted({r["version"] for r in scene.representations(tank)})
        kept = {r["kind"] for r in scene.representations(tank) if r["version"] == 2}
        check(versions == [2, 3] and {"revolve", "revolve_inferred"} <= kept and scene.entity(tank)["version"] == 3 and scene.entity(plant)["version"] == 2,
              "refining one object adds a version for it alone; the earlier version's representations remain")
        scene.close()

        # Planting basin cue.
        rast = tmp / "rasters"
        rast.mkdir()
        ortho = np.full((600, 600, 3), 150, np.uint8)
        cv2.circle(ortho, (150, 300), 25, (70, 70, 70), -1)
        cv2.imwrite(str(rast / "ortho.png"), ortho)
        (rast / "rasters.json").write_text(json.dumps(dict(ortho_cell=0.02, west=0.0, north=12.0)))
        b = scene_spec.Basin(rast)
        dark, plain = b.score(3.0, 6.0), b.score(9.0, 6.0)
        check(dark > 0.3 and abs(plain) < 0.02 and b.score(0.2, 6.0) is None, f"darker soil at the foot is measured ({dark:.2f} against {plain:.2f} on plain ground; unavailable at the edge)")

    x = np.random.default_rng(0).uniform(0, 1, (500_000, 3))
    thin, _, voxel = build_phase2.thin(x, np.zeros((len(x), 3), np.uint8))
    check(len(thin) <= build_phase2.MAX_POINTS and voxel is not None, f"large clouds are thinned to one point per {voxel * 100:.1f} cm voxel ({len(thin):,} points)")
    print("FAILED" if FAIL else "All Phase II checks passed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
