"""Score frozen camera estimates against a reserved target camera on the same scan."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion
from scipy.spatial.transform import Rotation

from .da3_registration import depth_support, pinhole, render, silhouette_iou
from .orb_review import Atlas, Scene, frame, photo, projection


def audit(root, anchor, registered, prediction, output):
    source = json.loads((anchor / "source.json").read_text())
    target = json.loads((registered / "source.json").read_text())
    estimate = target["da3_registration"]
    size = 512
    scene, name = target["scene"], target["frame"]
    atlas = Atlas(Scene.read(anchor / "mesh.glb"), source["atlas_size"])
    known = np.asarray(Image.open(anchor / "known.png")).ravel() > 0
    first, _ = frame(root, scene, source["frame"])
    second, fov = frame(root, scene, name)
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    actual = flip @ np.linalg.inv(second) @ first @ flip
    points = (atlas.points - first[:3, 3] @ first[:3, :3]) * np.diag(flip)[:3]
    mask = photo(root, scene, name, size, True) > 127
    edge = (mask & ~binary_erosion(mask, iterations=3)).ravel()
    k = np.array(estimate["intrinsics"])
    calibrated_k = pinhole(fov, size)
    truth, truth_bary = projection(
        atlas.points @ first[:3, :3].T, atlas.faces, second, fov, size
    )

    def intersections(owner, bary):
        hit = owner >= 0
        xyz = np.zeros((len(owner), 3))
        xyz[hit] = np.einsum("ij,ijk->ik", bary[hit], points[atlas.faces[owner[hit]]])
        return xyz

    xyz = intersections(truth, truth_bary)
    rgb = photo(root, scene, name, size)
    panels = []

    def panel(title, display):
        panels.append(
            (title, Image.fromarray(display.astype("uint8")).resize((256, 256)))
        )

    panel("Second photograph", rgb)
    results = {}
    with np.load(prediction, allow_pickle=False) as data:

        def upsample(key):
            return np.array(
                Image.fromarray(data[key][1]).resize(
                    (size, size), Image.Resampling.BILINEAR
                )
            ).ravel()

        depth, confidence = upsample("depth"), upsample("depth_conf")
    for label, pose in [
        ("raw", estimate["raw_transform"]),
        ("refined", estimate["transform"]),
        ("calibrated", actual),
    ]:
        pose = np.asarray(pose)
        owner, bary, z = render(
            points,
            atlas.faces,
            pose,
            calibrated_k if label == "calibrated" else k,
            size,
        )
        if label == "calibrated":
            owner, bary = truth, truth_bary
        hit = owner >= 0
        idx = np.flatnonzero(hit)
        uv = atlas.pixels(atlas.interpolate(atlas.uv, owner, bary))
        idx, uv = idx[atlas.surface[uv]], uv[atlas.surface[uv]]
        extent = estimate["scan_extent"]
        distances = np.linalg.norm(intersections(owner, bary) - xyz, axis=1) / extent
        correct = (truth >= 0) & (distances <= 0.02)
        support = mask.ravel() & hit
        outline = hit.reshape(size, size) & ~binary_erosion(
            hit.reshape(size, size), iterations=2
        )
        im = rgb.copy()
        im[outline] = [30, 240, 100]
        panel(label.capitalize() + " projection", im)
        centre = np.linalg.inv(pose)[:3, 3]
        result = dict(
            outline_iou=silhouette_iou(hit, mask.ravel()),
            rotation_error_degrees=float(
                np.degrees(
                    Rotation.from_matrix(pose[:3, :3] @ actual[:3, :3].T).magnitude()
                )
            ),
            camera_center_error_in_scan_extents=float(
                np.linalg.norm(centre - np.linalg.inv(actual)[:3, 3]) / extent
            ),
        )

        def summarize(selected):
            pix = idx[selected[idx]]
            tex = uv[selected[idx]]
            total = np.bincount(tex, minlength=len(known))
            good = np.bincount(tex[correct[pix]], minlength=len(known))
            boundary = pix[edge[pix]]
            paired = pix[truth[pix] >= 0]
            return dict(
                samples=len(pix),
                median_error_in_extents=(
                    float(np.median(distances[paired])) if len(paired) else None
                ),
                correct_fraction=float(correct[pix].mean()) if len(pix) else None,
                boundary_samples=len(boundary),
                boundary_correct_fraction=(
                    float(correct[boundary].mean()) if len(boundary) else None
                ),
                new_texels=int(np.sum((total > 0) & ~known)),
                majority_correct_new_texels=int(np.sum((2 * good > total) & ~known)),
            )

        result["silhouette_only"] = summarize(support)
        if label != "calibrated":
            offset = estimate["target_depth_offset"] if label == "refined" else 0.0
            keep, _, _ = (
                depth_support(
                    depth,
                    confidence,
                    z,
                    support,
                    estimate["depth_scale"],
                    offset,
                    estimate["depth_tolerance"],
                )
                if support.any()
                else (support, 0, 0.0)
            )
            result["depth_confidence"] = summarize(keep)
            if label == "refined":
                im = rgb.copy().reshape(-1, 3)
                im[support & ~keep] = [185, 66, 68]
                im[keep] = [41, 171, 101]
                panel("Accepted green / rejected red", im.reshape(size, size, 3))
        results[label] = result
    sheet = Image.new("RGB", (256 * len(panels), 282), "white")
    draw = ImageDraw.Draw(sheet)
    for j, (title, im) in enumerate(panels):
        sheet.paste(im, (256 * j, 26))
        draw.text((256 * j + 6, 6), title, fill="black")
    output.mkdir(parents=True)
    sheet.save(output / "registration.jpg", quality=93)
    (output / "audit.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "anchor", "registered", "prediction", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    audit(**vars(args))
