"""Fit opaque nonmetal material regions from registered images with calibrated neutral lights.

Usage: python fit_capture.py capture.json output-directory
The manifest names a float32 camera-space normals .npy, a grayscale region-label PNG
(0 = background), an aligned Flint reference camera JSON, and 'frames'.
Each frame supplies image, direction (toward the light), ambient and irradiance.
The camera looks toward -Z. Inputs are sRGB and must have matching exposure.
"""

import argparse
import json
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image


def srgb(value):
    return np.where(
        value <= 0.0031308,
        12.92 * value,
        1.055 * np.maximum(value, 0) ** (1 / 2.4) - 0.055,
    )


def linear(value):
    return np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)


def norm(vector):
    return vector / np.maximum(np.linalg.norm(vector, axis=-1, keepdims=True), 1e-9)


def coefficients(n, r, direction, ambient, irradiance):
    l = norm(np.asarray(direction, dtype=float))
    h = norm(l + [0, 0, 1])
    nl = np.clip(n @ l, 0, 1)
    nv = np.clip(n[:, 2], 1e-5, 1)
    nh = np.clip(n @ h, 0, 1)
    a2 = r**4
    d = a2 / (np.pi * (nh**2 * (a2 - 1) + 1) ** 2)
    g = (
        2
        * nv
        / (nv + np.sqrt(a2 + (1 - a2) * nv**2))
        * 2
        * nl
        / np.maximum(nl + np.sqrt(a2 + (1 - a2) * nl**2), 1e-8)
    )
    fresnel = 0.04 + 0.96 * (1 - h[2]) ** 5
    return ambient + irradiance * nl * (
        1 - fresnel
    ) / np.pi, irradiance * d * g * fresnel / (4 * nv)


def main(manifest, destination):
    spec = json.loads(manifest.read_text())
    folder = manifest.parent
    normals = np.load(folder / spec["normals"], allow_pickle=False)
    with Image.open(folder / spec["labels"]) as labels:
        if (
            labels.mode != "L"
            or labels.width != labels.height
            or not 8 <= labels.width <= 4096
        ):
            raise ValueError(
                "Expected a square 8-bit region-label image, 8 to 4096 pixels"
            )
        ids = np.array(labels)
    if normals.shape != (*ids.shape, 3) or not np.isfinite(normals).all():
        raise ValueError("Normals and labels must be aligned")
    length = np.linalg.norm(normals, axis=-1)
    normals = norm(normals)
    if np.any((ids != 0) & (length < 0.001)):
        raise ValueError("Every labeled pixel needs a valid normal")
    frames = []
    for frame in spec["frames"]:
        rgb = (
            np.asarray(Image.open(folder / frame["image"]).convert("RGB"), dtype=float)
            / 255
        )
        direction = np.asarray(frame["direction"])
        lighting = [frame["ambient"], frame["irradiance"]]
        if (
            rgb.shape != normals.shape
            or direction.shape != (3,)
            or not np.isfinite(direction).all()
            or np.linalg.norm(direction) < 1e-6
            or not np.isfinite(lighting).all()
            or min(lighting) < 0
        ):
            raise ValueError("Invalid capture frame")
        frames.append((rgb, direction, *lighting))
    if not frames or not ids.any():
        raise ValueError("Empty capture")
    colors = np.zeros((*ids.shape, 4), dtype=np.uint8)
    mr = np.zeros((*ids.shape, 3), dtype=np.uint8)
    mr[:, :, 0] = 255
    report = {}
    for label in np.unique(ids[ids != 0]):
        region = ids == label
        samples = np.flatnonzero((region & (normals[:, :, 2] > 0.2)).ravel())
        if len(samples) < 24:
            raise ValueError(f"Too few front-facing samples for region {label}")
        indices = samples[:: max(1, len(samples) // 4096)]
        n = normals.reshape(-1, 3)[indices]
        pixels = np.concatenate([rgb.reshape(-1, 3)[indices] for rgb, *_ in frames])
        good = pixels.max(axis=1) < 0.98
        if good.sum() < 24:
            raise ValueError(f"Too few unclipped samples in region {label}")
        observed = pixels[good]
        radiance = linear(observed)
        fits = []
        for roughness in np.arange(0.12, 0.99, 0.01):
            terms = [coefficients(n, roughness, *light) for _, *light in frames]
            diffuse = np.concatenate([d for d, _ in terms])[good, None]
            specular = np.concatenate([s for _, s in terms])[good, None]
            if np.sum(diffuse**2) < 1.0e-8:
                raise ValueError("Region has no incident diffuse light")
            base = np.clip(
                np.sum(diffuse * (radiance - specular), axis=0) / np.sum(diffuse**2),
                0,
                1,
            )
            error = float(
                np.mean(abs(srgb(np.maximum(0, diffuse * base + specular)) - observed))
            )
            fits.append((error, float(roughness), srgb(base)))
        error, roughness, base = min(fits, key=lambda row: row[0])
        plausible = [r for e, r, _ in fits if e <= error + 1 / 255]
        colors[region] = [*np.uint8(base * 255 + 0.5), 255]
        mr[region, 1] = round(255 * roughness)
        report[int(label)] = dict(
            roughness=roughness,
            base_srgb=base.tolist(),
            fit_mae_255=error * 255,
            near_optimal_range=[min(plausible), max(plausible)],
        )
    camera = json.loads((folder / spec["camera"]).read_text())
    out = {k: camera[k] for k in ("center", "width_m", "azimuth_deg", "elevation_deg")}
    out.update(albedo="albedo.png", metal_rough="metal-rough.png")
    if (
        len(out["center"]) != 3
        or not np.isfinite(
            [*out["center"], out["width_m"], out["azimuth_deg"], out["elevation_deg"]]
        ).all()
        or out["width_m"] <= 0
    ):
        raise ValueError("Invalid Flint reference camera")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "fit"
        stage.mkdir()
        Image.fromarray(colors).save(stage / "albedo.png")
        Image.fromarray(mr).save(stage / "metal-rough.png")
        (stage / "reference.json").write_text(json.dumps(out, indent=2) + "\n")
        (stage / "fit.json").write_text(json.dumps(report, indent=2) + "\n")
        stage.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.capture, args.output)
