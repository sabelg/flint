"""Compare hidden-surface RGB predictions on calibrated Middlebury photographs.

Run as python -m asset_authoring.middlebury_review DATASET OUTPUT [--supra GLB].
Requires NumPy, SciPy, Pillow and scikit-image. The first camera supplies RGB.
Odd numbered silhouettes define shared geometry. Even images are evaluation only.
"""

import argparse
import json
import re
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import (
    binary_fill_holes,
    gaussian_filter,
    maximum_filter,
    minimum_filter,
)
from skimage.measure import marching_cubes

from .atlas_geometry import raster, vertex_normals
from .hidden_back import sample_supra
from .native import run


def project(points, camera):
    k, r, t = camera
    camera_xyz = points @ r.T + t
    xyw = camera_xyz @ k.T
    return xyw[:, :2] / xyw[:, 2:], camera_xyz[:, 2]


def foreground(photo):
    return binary_fill_holes(photo.max(axis=2) >= 48)


def read_cameras(folder, exclude_sparse=None):
    lines = next(folder.glob("*_par.txt")).read_text().splitlines()
    expected = (47, 48) if exclude_sparse else (16,)
    if int(lines[0]) not in expected or len(lines) != 1 + int(lines[0]):
        raise ValueError(f"Expected {expected} calibrated images in {folder}")
    cameras = {}
    for line in lines[1:]:
        name, *coeffs = line.split()
        c = np.array(coeffs, dtype=float)
        cameras[name] = (c[:9].reshape(3, 3), c[9:18].reshape(3, 3), c[18:])
    if exclude_sparse:

        def azimuths(directory):
            rows = next(directory.glob("*_ang.txt")).read_text().splitlines()
            return {
                name: float(azimuth)
                for _, azimuth, name in (line.split() for line in rows if line.strip())
            }

        old = azimuths(exclude_sparse)
        new = azimuths(folder)
        if len(old) != 16 or set(new) != set(cameras):
            raise ValueError(
                "Expected matching Ring calibration and a 16-view SparseRing exclusion"
            )
        eligible = [
            name
            for name in sorted(new)
            if all(
                abs((new[name] - angle + 180) % 360 - 180) > 2 for angle in old.values()
            )
        ]
        if len(eligible) < 16:
            raise ValueError(
                "Fewer than 16 distinct camera positions after SparseRing exclusion"
            )
        cameras = {
            eligible[i]: cameras[eligible[i]]
            for i in np.linspace(0, len(eligible), 16, endpoint=False, dtype=int)
        }
    return cameras


def build_hull(folder, cameras):
    bounds = re.findall(
        r"^\(([-.\d ]+)\)\s*$", (folder / "README.txt").read_text(), re.M
    )
    low, high = [np.fromstring(line, sep=" ") for line in bounds[:2]]
    step = np.max(high - low) / 72
    low -= 2 * step
    axes = [np.arange(a, b + 2 * step, step) for a, b in zip(low, high)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    points = grid.reshape(-1, 3)
    inside = np.ones(len(points), bool)
    for name in sorted(cameras)[::2]:
        photo = np.asarray(Image.open(folder / name).convert("RGB"))
        mask = maximum_filter(foreground(photo), size=7)
        xy, _ = project(points, cameras[name])
        x, y = np.rint(xy).astype(int).T
        visible = (x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0])
        inside[visible] &= mask[y[visible], x[visible]]
    volume = np.pad(inside.reshape(grid.shape[:3]).astype("float32"), 1)
    v, f, _, _ = marching_cubes(
        gaussian_filter(volume, 0.85), 0.5, allow_degenerate=False
    )
    # Orient outward, including the faces created at the bounding box.
    v = (v - 1) * step + low
    if np.sum(v[f[:, 0]] * np.cross(v[f[:, 1]], v[f[:, 2]])) < 0:
        f = f[:, ::-1]
    return v, f


def visible_faces(v, f, camera, image):
    xy, z = project(v, camera)
    h, w = image.shape[:2]
    size = max(h, w)
    owner, _ = raster(xy, f, size, 1 / z)
    return owner.reshape(size, size)[:h, :w]


def prepare(folder, out, cameras=None):
    cameras = read_cameras(folder) if cameras is None else cameras
    name = sorted(cameras)[0]
    v, f = build_hull(folder, cameras)
    front = np.asarray(Image.open(folder / name).convert("RGB"))
    owner = visible_faces(v, f, cameras[name], front)
    take = (owner >= 0) & foreground(front)
    ids = owner[take]
    count = np.bincount(ids, minlength=len(f))
    known = count > 0
    rgb = np.full((len(f), 3), 128, dtype="uint8")
    for c in range(3):
        sums = np.bincount(ids, weights=front[:, :, c][take], minlength=len(f))
        rgb[known, c] = np.rint(sums[known] / count[known])
    # Rotate into the SUPRA source-view frame. Keep calibrated world coordinates for evaluation.
    local = v @ cameras[name][1].T * np.array([1, -1, -1])
    local = (local - (local.max(0) + local.min(0)) / 2) * (
        0.96 / np.ptp(local, axis=0).max()
    )
    provider = out / "provider-input"
    provider.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        provider / "geometry.npz",
        verts=local.astype("float32"),
        faces=f.astype("int32"),
    )
    fov = np.deg2rad(38)
    z = 2 - local[:, 2]
    xy = local[:, :2] * [1, -1] * (512 / np.tan(fov / 2) / z[:, None]) + 511.5
    ids, _ = raster(xy, f, 1024, 1 / z)
    visible = (ids >= 0) & known[ids]
    cond = np.zeros((len(ids), 4), dtype="uint8")
    cond[visible, :3] = rgb[ids[visible]]
    cond[visible, 3] = 255
    cond = cond.reshape(1024, 1024, 4)
    Image.fromarray(cond).save(provider / "condition_rgba.png")
    Image.fromarray(cond[:, :, :3]).save(provider / "albedo.png")
    mra = np.zeros_like(cond[:, :, :3])
    mra[:, :, 1] = np.where(cond[:, :, 3] > 0, 230, 0)
    mra[:, :, 2] = cond[:, :, 3]
    Image.fromarray(mra).save(provider / "mra.png")
    (provider / "camera.json").write_text(
        json.dumps(dict(distance=2, mesh_scale=1, camera_angle_x=fov))
    )
    represented = np.zeros_like(known)
    represented[ids[visible]] = True
    np.savez_compressed(
        out / "samples.npz",
        v=v,
        f=f,
        local=local,
        rgb=rgb,
        known=known,
        represented=represented,
    )


def native_predictions(out, v, f, rgb, known, local=None):
    normal = vertex_normals(v, f)[f].mean(axis=1)
    normal /= np.maximum(1e-12, np.linalg.norm(normal, axis=1, keepdims=True))
    p = (v[f].mean(axis=1) - (v.min(0) + v.max(0)) / 2) * (
        0.96 / np.ptp(v, axis=0).max()
    )
    side = int(np.ceil(np.sqrt(len(f))))

    def padded(a, value=0):
        return np.pad(
            a,
            [(0, side * side - len(f))] + [(0, 0)] * (a.ndim - 1),
            constant_values=value,
        )

    with tempfile.TemporaryDirectory(dir=out) as tmp:
        root = Path(tmp)
        padded(np.uint8(np.rint((p + 0.5) * 255))).tofile(root / "xyz.u8")
        padded(np.uint8(np.rint((normal + 1) * 127.5))).tofile(root / "normals.u8")
        padded(known.astype("uint8")).tofile(root / "observed.u8")
        padded(np.ones(len(f), dtype="uint8")).tofile(root / "regions.u8")
        padded(np.column_stack([rgb, np.full(len(f), 255, "uint8")])).tofile(
            root / "input.rgba"
        )
        methods = {}
        for method in ("region", "surface", "adaptive", "selective"):
            run("completion", method, root, side)
            methods[method] = np.fromfile(root / "output.rgba", "uint8").reshape(-1, 4)[
                : len(f), :3
            ]
            if method == "selective":
                from .material_guidance import reflected_color

                frame = v if local is None else local
                front_normals = vertex_normals(frame, f)[f].mean(axis=1)
                front_normals /= np.maximum(
                    np.linalg.norm(front_normals, axis=1, keepdims=True), 1e-12
                )
                centers = frame[f].mean(axis=1)
                centers = (centers - (frame.max(0) + frame.min(0)) / 2) * (
                    0.96 / np.ptp(frame, axis=0).max()
                )
                reflected_color(
                    centers,
                    np.rint((front_normals + 1) * 127.5).astype("uint8"),
                    np.ones(len(f), "uint8"),
                    known,
                    rgb,
                    methods[method],
                )
            np.testing.assert_array_equal(methods[method][known], rgb[known])
    return methods


def evaluate(folder, out, supra, cameras=None):
    with np.load(out / "samples.npz") as data:
        v, f, local, rgb, known, represented = [
            data[k] for k in ("v", "f", "local", "rgb", "known", "represented")
        ]
    input_rgb = rgb.copy()
    input_rgb[~represented] = 128
    methods = native_predictions(out, v, f, input_rgb, represented, local)
    valid = np.ones(len(f), bool)
    if supra:
        distances, colors, _ = sample_supra(supra, local[f].mean(axis=1))
        valid = distances < 0.015
        if valid[~known].mean() < 0.90:
            raise ValueError("SUPRA geometry does not match this visual hull")
        methods["supra"] = colors[:, :3]
    cameras = read_cameras(folder) if cameras is None else cameras
    scores = {}
    totals = {m: 0.0 for m in methods}
    pixels = 0
    scales = (1, 3, 7)
    # Pair count, reference absolute/squared energy, predicted absolute/squared
    # energy, signed dot product and absolute error, pooled over both axes.
    gradients = {d: {m: np.zeros(7) for m in methods} for d in scales}
    for name in sorted(cameras)[1::2]:
        photo = np.asarray(Image.open(folder / name).convert("RGB"))
        owner = visible_faces(v, f, cameras[name], photo)
        fg = foreground(photo)
        inside = owner >= 0
        mask = minimum_filter(fg, size=3) & inside & ~known[owner] & valid[owner]
        if not mask.any():
            raise ValueError(f"No held-out surface in {name}")
        pred = {}
        for m, colors in methods.items():
            diff = np.abs(colors[owner[mask]].astype(float) - photo[mask])
            pred[m] = float(diff.mean())
            totals[m] += diff.sum() / 3
        for distance in scales:
            for axis in (0, 1):
                left = tuple(
                    slice(None, -distance) if i == axis else slice(None) for i in (0, 1)
                )
                right = tuple(
                    slice(distance, None) if i == axis else slice(None) for i in (0, 1)
                )
                keep = mask[left] & mask[right]
                ids_a, ids_b = owner[left][keep], owner[right][keep]
                reference = photo[left][keep].astype(float) - photo[right][keep]
                for method, colors in methods.items():
                    delta = colors[ids_a].astype(float) - colors[ids_b]
                    gradients[distance][method] += (
                        len(delta),
                        np.abs(reference).sum(),
                        np.square(reference).sum(),
                        np.abs(delta).sum(),
                        np.square(delta).sum(),
                        (delta * reference).sum(),
                        np.abs(delta - reference).sum(),
                    )
        pixels += int(mask.sum())
        if name == sorted(cameras)[7]:
            tiles = [("Held-out photograph", photo)]
            for m, colors in methods.items():
                comparison = np.zeros_like(photo)
                comparison[mask] = colors[owner[mask]]
                tiles.append((m + " / scored pixels", comparison))
            sheet = Image.new("RGB", (len(tiles) * 320, 267), "white")
            draw = ImageDraw.Draw(sheet)
            for col, (label, tile) in enumerate(tiles):
                img = Image.fromarray(tile)
                img.thumbnail((320, 240))
                sheet.paste(img, (col * 320, 25))
                draw.text((col * 320 + 5, 6), label, fill="black")
            sheet.save(out / "held-out.jpg", quality=94)
        scores[name] = dict(
            pixels=int(mask.sum()),
            iou=float((inside & fg).sum() / (inside | fg).sum()),
            mae=pred,
        )
    detail = {}
    for distance, measurements in gradients.items():
        detail[distance] = {}
        for method, (
            count,
            ref_abs,
            ref_sq,
            pred_abs,
            pred_sq,
            dot,
            err,
        ) in measurements.items():
            detail[distance][method] = dict(
                pairs=int(count),
                gradient_mae=err / (3 * count) if count else None,
                energy_ratio=pred_abs / ref_abs if ref_abs else None,
                signed_alignment=(
                    dot / np.sqrt(ref_sq * pred_sq) if ref_sq * pred_sq else None
                ),
            )
    result = dict(
        source=sorted(cameras)[0],
        geometry_masks=sorted(cameras)[::2],
        source_visible_faces=int(known.sum()),
        input_faces=int(represented.sum()),
        hidden_faces=int((~known).sum()),
        hidden_transfer_coverage=float(valid[~known].mean()),
        views=scores,
        pixels=pixels,
        mean_absolute_rgb={m: e / pixels for m, e in totals.items()},
        detail_by_pixel_spacing=detail,
        gradient_pairs=detail[3]["region"]["pairs"],
        gradient_error={m: detail[3][m]["gradient_mae"] for m in methods},
        gradient_energy_ratio={m: detail[3][m]["energy_ratio"] for m in methods},
    )
    (out / "evaluation.json").write_text(json.dumps(result, indent=2))
    print(out.name, result["mean_absolute_rgb"], pixels)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--supra", type=Path)
    p.add_argument(
        "--exclude-sparse",
        type=Path,
        help="For a full Ring capture, select 16 views over two degrees from every camera in the matching SparseRing",
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    selected = read_cameras(args.dataset, args.exclude_sparse)
    prepare(args.dataset, args.out, selected)
    if not args.prepare_only:
        evaluate(args.dataset, args.out, args.supra, selected)
