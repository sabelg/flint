"""Restricted compute entry point. Paths are staged by the supervisor."""

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont, ImageOps

Image.MAX_IMAGE_PIXELS = 32_000_000
cv2.setNumThreads(1)
OUT = Path("output")
PROFILES = {
    "fast": (960, 1600),
    "mobile": (1280, 2200),
    "standard": (1800, 4000),
    "ultra": (2600, 8000),
    "precision": (2400, 7000),
    "geospatial": (2200, 6000),
}


def stage(label):
    print(label, flush=True)


def write_json(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False, ensure_ascii=False))


def image(path):
    im = Image.open(path, formats=("JPEG", "PNG"))
    if im.width * im.height > Image.MAX_IMAGE_PIXELS:
        raise ValueError("Image exceeds decoder limit")
    return im


def gps_value(values, ref, negative):
    degrees, minutes, seconds = map(float, values)
    return (-1 if ref == negative else 1) * (degrees + minutes / 60 + seconds / 3600)


def inspect_images(spec, inputs):
    records = []
    previous = {}
    orb = cv2.ORB_create(nfeatures=500)
    last = None
    overlap = []
    for item in inputs:
        if item["media"] not in ("image/jpeg", "image/png"):
            continue
        with image(item["path"]) as src:
            exif = src.getexif()
            record = {
                "asset": item["id"],
                "name": item["name"],
                "width": src.width,
                "height": src.height,
                "make": str(exif.get(271, "")),
                "device": str(exif.get(272, "")),
                "exif_orientation": exif.get(274),
                "duplicate_of": previous.get(item["digest"]),
            }
            previous[item["digest"]] = item["id"]
            camera = exif.get_ifd(34665)
            record["date"] = str(camera.get(36867, exif.get(306, "")))
            if camera.get(37386):
                record["focal_mm"] = float(camera[37386])
            gps = exif.get_ifd(34853)
            if all(gps.get(i) for i in (1, 2, 3, 4)):
                record["latitude"] = gps_value(gps[2], gps[1], "S")
                record["longitude"] = gps_value(gps[4], gps[3], "W")
            if 6 in gps:
                record["altitude_exif_m"] = float(gps[6]) * (
                    -1 if gps.get(5) in (1, b"\x01") else 1
                )
            thumb = ImageOps.exif_transpose(src).convert("L")
            thumb.thumbnail((640, 640))
            gray = np.asarray(thumb)
            record.update(
                laplacian_variance=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
                dark_fraction=float(np.mean(gray < 6)),
                white_fraction=float(np.mean(gray > 249)),
            )
            if spec["operation"] == "analysis":
                kp, desc = orb.detectAndCompute(gray, None)
                if last is not None:
                    last_id, last_kp, last_desc = last
                    good = []
                    if last_desc is not None and desc is not None and len(desc) >= 2:
                        matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(
                            last_desc, desc, k=2
                        )
                        good = [
                            a
                            for pair in matches
                            if len(pair) == 2
                            for a, b in [pair]
                            if a.distance < 0.75 * b.distance
                        ]
                    inliers = 0
                    if len(good) >= 8:
                        uv = np.float32([last_kp[m.queryIdx].pt for m in good])
                        vw = np.float32([kp[m.trainIdx].pt for m in good])
                        _, mask = cv2.findHomography(uv, vw, cv2.RANSAC, 3)
                        if mask is not None:
                            inliers = int(mask.sum())
                    overlap.append(
                        {
                            "from": last_id,
                            "to": item["id"],
                            "homography_inliers": inliers,
                            "guidance": "add an intermediate view"
                            if inliers < 12
                            else "shared features detected",
                        }
                    )
                last = (item["id"], kp, desc)
            records.append(record)
    if not records:
        raise ValueError("Analysis requires JPEG or PNG photographs")
    return {
        "images": records,
        "adjacent_pair_evidence": overlap,
        "unique": len(previous),
        "coverage": "unknown without registered camera poses",
        "guidance": "Review the lowest sharpness scores, clipped regions and duplicate frames before mapping.",
    }


def analyze(s, inputs):
    report = inspect_images(s, inputs)
    write_json(OUT / "capture.json", report)
    return {"images": len(report["images"]), "unique": report["unique"]}


def run_colmap(*args):
    with Path("colmap.log").open("ab") as log:
        subprocess.run(
            [os.environ["FLINT_COLMAP"], *map(str, args)],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


def photo_reconstruction(spec, inputs):
    width, features = PROFILES.get(spec["profile"], PROFILES["standard"])
    width = spec.get("max_image_size") or width
    features = spec.get("max_features") or features
    photos = Path("photos")
    photos.mkdir(exist_ok=True)
    report = inspect_images(spec, inputs)
    mapping = {i["id"]: i for i in inputs}
    unique = [r for r in report["images"] if not r["duplicate_of"]]
    if len(unique) < 3:
        raise ValueError("At least three distinct overlapping photos required")
    for i, row in enumerate(unique):
        name = f"img_{i:04}.jpg"
        row["sfm_name"] = name
        with image(mapping[row["asset"]]["path"]) as src:
            rgb = ImageOps.exif_transpose(src).convert("RGB")
            rgb.thumbnail((width, width), Image.Resampling.LANCZOS)
            rgb.save(photos / name, quality=94)
    # Pool intrinsics only when native EXIF identifies matching optics and raster dimensions.
    signatures = {
        (
            r["make"],
            r["device"],
            r.get("focal_mm"),
            r["width"],
            r["height"],
            r["exif_orientation"],
        )
        for r in unique
    }
    shared = len(signatures) == 1 and bool(
        unique[0]["device"] and unique[0].get("focal_mm")
    )
    threads = os.environ.get("FLINT_THREADS", "2")
    import shutil
    import sqlite3

    checkpoint = spec.get("checkpoint_stage", 0)
    if checkpoint:
        shutil.copyfile("/inputs/resume.db", "features.db")

    def snapshot(number):
        # SQLite backup includes committed WAL pages. Rename only a complete snapshot.
        with (
            sqlite3.connect("features.db") as src,
            sqlite3.connect("snapshot.tmp") as dest,
        ):
            src.backup(dest)
        os.replace("snapshot.tmp", f"checkpoint-{number}.db")

    if checkpoint < 1:
        stage("SIFT features")
        run_colmap(
            "feature_extractor",
            "--database_path",
            "features.db",
            "--image_path",
            photos,
            "--FeatureExtraction.use_gpu",
            0,
            "--FeatureExtraction.num_threads",
            threads,
            "--SiftExtraction.max_num_features",
            features,
            "--ImageReader.single_camera",
            int(shared),
            "--ImageReader.camera_model",
            "SIMPLE_RADIAL",
        )
        snapshot(1)
    if checkpoint < 2:
        stage("Matching views")
        run_colmap(
            "exhaustive_matcher" if len(unique) <= 70 else "sequential_matcher",
            "--database_path",
            "features.db",
            "--FeatureMatching.use_gpu",
            0,
            "--FeatureMatching.num_threads",
            threads,
        )
        snapshot(2)
    sparse = Path("sparse")
    sparse.mkdir(exist_ok=True)
    stage("Triangulating")
    try:
        run_colmap(
            "mapper",
            "--database_path",
            "features.db",
            "--image_path",
            photos,
            "--output_path",
            sparse,
            "--Mapper.num_threads",
            threads,
            "--Mapper.min_model_size",
            3,
            "--Mapper.ba_use_gpu",
            0,
        )
    except subprocess.CalledProcessError as exc:
        raise ValueError(
            "COLMAP could not build a connected model. Add intermediate overlapping views."
        ) from exc
    candidates = []
    for model in sparse.iterdir():
        if (model / "images.bin").is_file():
            import struct

            with (model / "images.bin").open("rb") as f:
                candidates.append((struct.unpack("<Q", f.read(8))[0], model))
    if not candidates:
        raise ValueError(
            "No connected model. Add overlapping photographs with parallax."
        )
    registered, best = max(candidates)
    txt = Path("text")
    txt.mkdir(exist_ok=True)
    run_colmap(
        "model_converter",
        "--input_path",
        best,
        "--output_path",
        txt,
        "--output_type",
        "TXT",
    )
    points = np.loadtxt(
        txt / "points3D.txt", comments="#", usecols=(1, 2, 3, 4, 5, 6, 7), ndmin=2
    )
    if len(points) < 3:
        raise ValueError("Insufficient triangulated landmarks")
    cloud = trimesh.points.PointCloud(
        points[:, :3], colors=points[:, 3:6].astype("uint8")
    )
    cloud.export(OUT / "landmarks.glb")
    cloud.export(OUT / "landmarks.ply")
    import zipfile

    with zipfile.ZipFile(OUT / "cameras.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for f in sorted(txt.glob("*.txt")):
            archive.write(f, f.name)
    write_json(OUT / "capture.json", report)
    return {
        "representation": "observed sparse landmarks",
        "registered": registered,
        "input_views": len(unique),
        "points": len(points),
        "median_reprojection_px": float(np.median(points[:, 6])),
        "coordinate_system": "local SfM, scale unknown",
        "components": len(candidates),
        "shared_intrinsics": shared,
        "held_out_quality": "not evaluated",
    }


def customization(spec, inputs):
    diameter, height = spec["diameter_mm"], spec["height_mm"]
    circumference = math.pi * diameter
    w, h = spec["design_width_mm"], spec["design_height_mm"]
    if w > circumference or h > height:
        raise ValueError("Design exceeds usable cylindrical area")
    palette = {
        "metal": ("#abb6bd", "#343e42"),
        "leather": ("#9b6043", "#502f24"),
        "wood": ("#c8a27a", "#725439"),
        "plastic": ("#6e8e87", "#284c46"),
    }
    base, ink = palette[spec["material"]]
    tw, th = 1536, 1024
    atlas = Image.new("RGB", (tw, th), base)
    dw, dh = max(1, round(w * tw / circumference)), max(1, round(h * th / height))
    if inputs:
        with image(inputs[0]["path"]) as im:
            design = ImageOps.contain(im.convert("RGBA"), (dw, dh))
    else:
        family = {
            "sans": "DejaVuSans",
            "serif": "DejaVuSerif",
            "mono": "DejaVuSansMono",
        }[spec.get("font", "sans")]
        font = ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{family}.ttf", 96)
        box = font.getbbox(spec["text"])
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError("Text has no visible glyphs")
        layer = Image.new("RGBA", (box[2] - box[0], box[3] - box[1]))
        ImageDraw.Draw(layer).text(
            (-box[0], -box[1]), spec["text"], fill=ink, font=font
        )
        design = layer.resize((dw, dh), Image.Resampling.LANCZOS)
    if spec.get("rotation_deg"):
        # Rotate in metric space before returning to the anisotropic cylinder atlas.
        square = design.resize(
            (
                design.width,
                max(1, round(design.height * (height / th) / (circumference / tw))),
            ),
            Image.Resampling.LANCZOS,
        )
        turned = square.rotate(
            spec["rotation_deg"], Image.Resampling.BICUBIC, expand=True
        )
        design = turned.resize(
            (
                turned.width,
                max(1, round(turned.height * (circumference / tw) / (height / th))),
            ),
            Image.Resampling.LANCZOS,
        )
    if design.height > th or design.width > tw:
        raise ValueError("Rotated design exceeds the unwrapped printable area")
    outline = Image.new("L", (tw, th))
    alpha = np.asarray(design.getchannel("A")) > 127
    if inputs and alpha.all():
        alpha = np.asarray(design.convert("L")) < 180
    stencil = Image.fromarray((alpha * 255).astype("uint8"))
    cx = tw * (0.5 + spec["angle_deg"] / 360)
    for wrap in (-tw, 0, tw):
        outline.paste(
            stencil, (round(cx - design.width / 2 + wrap), (th - design.height) // 2)
        )
        atlas.paste(
            design,
            (round(cx - design.width / 2 + wrap), (th - design.height) // 2),
            design,
        )
    segments = 128
    theta = np.linspace(0, 2 * np.pi, segments + 1)
    verts = []
    uv = []
    faces = []
    for level in (0, 1):
        verts.extend(
            np.column_stack(
                (
                    diameter * 0.0005 * np.sin(theta),
                    np.full_like(theta, level * height * 0.001),
                    diameter * 0.0005 * np.cos(theta),
                )
            )
        )
        uv.extend(zip(np.linspace(0, 1, segments + 1), [level] * len(theta)))
    n = segments + 1
    for i in range(segments):
        faces.extend([[i, i + 1, i + n], [i + 1, i + 1 + n, i + n]])
    material = trimesh.visual.material.PBRMaterial(
        name=spec["material"],
        baseColorTexture=atlas,
        baseColorFactor=[255, 255, 255, 255],
        metallicFactor=0.65 if spec["material"] == "metal" else 0.02,
        roughnessFactor=0.44 if spec["material"] == "metal" else 0.73,
    )
    side = trimesh.Trimesh(
        verts,
        faces,
        process=False,
        visual=trimesh.visual.TextureVisuals(uv=uv, material=material),
    )
    scene = trimesh.Scene()
    scene.add_geometry(side, node_name="Printable wall")
    for level in (0, 1):
        ring = np.asarray(verts[level * n : level * n + segments])
        capfaces = [[segments, i, (i + 1) % segments] for i in range(segments)]
        if level == 0:
            capfaces = [f[::-1] for f in capfaces]
        cap = trimesh.Trimesh(
            np.vstack((ring, [0, level * height * 0.001, 0])), capfaces, process=False
        )
        cap.visual.face_colors = [150, 158, 156, 255]
        scene.add_geometry(cap, node_name=f"End {level}")
    scene.export(OUT / "cylinder.glb")
    import base64
    import io

    buf = io.BytesIO()
    design.save(buf, format="PNG")
    svg = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        width=f"{circumference}mm",
        height=f"{height}mm",
        viewBox=f"0 0 {circumference} {height}",
    )
    actual_w = design.width * circumference / tw
    actual_h = design.height * height / th
    for wrap in (-circumference, 0, circumference):
        x = cx * circumference / tw - actual_w / 2 + wrap
        if x < circumference and x + actual_w > 0:
            ET.SubElement(
                svg,
                "image",
                x=str(x),
                y=str((height - actual_h) / 2),
                width=str(actual_w),
                height=str(actual_h),
                preserveAspectRatio="none",
                href="data:image/png;base64,"
                + base64.b64encode(buf.getvalue()).decode(),
            )
    ET.ElementTree(svg).write(
        OUT / "design.svg", encoding="utf-8", xml_declaration=True
    )
    # Closed dimensional outlines, including holes. DXF uses millimetres, Y up.
    curves, _ = cv2.findContours(
        np.asarray(outline), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )
    dxf = [
        "0",
        "SECTION",
        "2",
        "HEADER",
        "9",
        "$INSUNITS",
        "70",
        "4",
        "0",
        "ENDSEC",
        "0",
        "SECTION",
        "2",
        "ENTITIES",
    ]
    paths = []
    for curve in curves:
        points = cv2.approxPolyDP(curve, 0.65, True).reshape(-1, 2)
        if len(points) < 3:
            continue
        coords = (points + 0.5) * [circumference / tw, height / th]
        dxf.extend(
            [
                "0",
                "LWPOLYLINE",
                "100",
                "AcDbEntity",
                "8",
                "Design",
                "100",
                "AcDbPolyline",
                "90",
                str(len(points)),
                "70",
                "1",
            ]
        )
        for x, y in coords:
            dxf.extend(["10", f"{x:.5f}", "20", f"{height - y:.5f}"])
        paths.append("M " + " L ".join(f"{x:.5f} {y:.5f}" for x, y in coords) + " Z")
    if paths:
        (OUT / "outlines.dxf").write_text(
            "\n".join(dxf + ["0", "ENDSEC", "0", "EOF", ""])
        )
        vector = ET.Element("svg", svg.attrib)
        ET.SubElement(vector, "path", {"d": " ".join(paths), "fill-rule": "evenodd"})
        ET.ElementTree(vector).write(
            OUT / "outlines.svg", encoding="utf-8", xml_declaration=True
        )
    return {
        "outline_loops": len(paths),
        "contour_pixel_pitch_mm": [circumference / tw, height / th],
        "representation": "parametric visual preview",
        "diameter_mm": diameter,
        "height_mm": height,
        "unwrapped_width_mm": circumference,
        "machine_validated": False,
    }


def terrain(spec, inputs):
    import rasterio
    from rasterio.features import geometry_mask
    from rasterio.warp import transform as reproject
    from skimage.measure import find_contours

    if len(inputs) != 1 or inputs[0]["media"] != "image/tiff":
        raise ValueError("Select a single-band elevation GeoTIFF")
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_CACHEMAX=64 << 20):
        with rasterio.open(inputs[0]["path"], driver="GTiff") as ds:
            if (
                ds.count != 1
                or not ds.crs
                or not ds.crs.is_projected
                or abs(ds.crs.linear_units_factor[1] - 1) > 1e-6
            ):
                raise ValueError("A single-band projected metre CRS is required")
            if max(ds.width, ds.height) > 2048 or min(ds.width, ds.height) < 2:
                raise ValueError(
                    "Use an elevation tile between 2 and 2048 samples per axis"
                )
            if ds.units[0] and ds.units[0].lower() not in (
                "m",
                "metre",
                "meter",
                "metres",
                "meters",
            ):
                raise ValueError("Elevation band unit conflicts with metre input")
            z = (
                ds.read(1, masked=True).astype("float64").filled(np.nan) * ds.scales[0]
                + ds.offsets[0]
            )
            transform, crs = ds.transform, ds.crs
    if not np.isfinite(z).any():
        raise ValueError("Elevation tile contains no finite samples")
    proposal = {}
    polygon = spec.get("platform_polygon_xy")
    if polygon:
        zone = geometry_mask(
            [{"type": "Polygon", "coordinates": [polygon + [polygon[0]]]}],
            out_shape=z.shape,
            transform=transform,
            invert=True,
        )
        area = abs(transform.a * transform.e - transform.b * transform.d)
        chosen = zone & np.isfinite(z)
        if not chosen.any():
            raise ValueError("Proposal does not intersect valid terrain cells")
        delta = spec["platform_elevation_m"] - z[chosen]
        proposal = {
            "cut_m3": float(-np.minimum(delta, 0).sum() * area),
            "fill_m3": float(np.maximum(delta, 0).sum() * area),
            "sampled_plan_area_m2": float(chosen.sum() * area),
            "volume_method": "pixel centres; concept estimate",
        }
        z[chosen] = spec["platform_elevation_m"]
        with rasterio.open(
            OUT / "proposal.tif",
            "w",
            driver="GTiff",
            width=z.shape[1],
            height=z.shape[0],
            count=1,
            dtype="float32",
            nodata=-9999,
            crs=crs,
            transform=transform,
            compress="deflate",
        ) as dst:
            dst.write(np.nan_to_num(z, nan=-9999).astype("float32"), 1)
    dy, dx = np.gradient(z)
    inv = np.linalg.inv([[transform.a, transform.b], [transform.d, transform.e]]).T
    slope = np.degrees(
        np.arctan(
            np.hypot(inv[0, 0] * dx + inv[0, 1] * dy, inv[1, 0] * dx + inv[1, 1] * dy)
        )
    )
    with rasterio.open(
        OUT / "slope-degrees.tif",
        "w",
        driver="GTiff",
        width=z.shape[1],
        height=z.shape[0],
        count=1,
        dtype="float32",
        nodata=-9999,
        crs=crs,
        transform=transform,
        compress="deflate",
    ) as dst:
        dst.write(
            np.where(np.isfinite(z) & np.isfinite(slope), slope, -9999).astype(
                "float32"
            ),
            1,
        )
    profiles = {}
    for name, line, spacing in [
        ("central_row", z[z.shape[0] // 2], math.hypot(transform.a, transform.d)),
        ("central_column", z[:, z.shape[1] // 2], math.hypot(transform.b, transform.e)),
    ]:
        profiles[name] = [
            [i * spacing, float(val) if np.isfinite(val) else None]
            for i, val in enumerate(line)
        ]
    write_json(OUT / "profiles.json", {"axes": "distance_m, elevation_m", **profiles})
    lo, hi = float(np.nanmin(z)), float(np.nanmax(z))
    interval = spec["interval_m"]
    start = math.ceil(lo / interval)
    stop = math.floor(hi / interval)
    if stop - start > 256:
        raise ValueError("Choose a coarser contour interval")
    features = []
    for n in range(start, stop + 1):
        for line in find_contours(z, n * interval, mask=np.isfinite(z)):
            if len(line) < 2:
                continue
            x, y = transform * (line[:, 1] + 0.5, line[:, 0] + 0.5)
            lon, lat = reproject(crs, "EPSG:4326", x, y)
            features.append(
                {
                    "type": "Feature",
                    "properties": {"elevation_m": n * interval, "index": n % 5 == 0},
                    "geometry": {
                        "type": "LineString",
                        "coordinates": list(zip(lon, lat)),
                    },
                }
            )
    write_json(
        OUT / "contours.geojson", {"type": "FeatureCollection", "features": features}
    )
    step = max(1, math.ceil(max(z.shape) / 256))
    zi = z[::step, ::step]
    rr, cc = np.indices(zi.shape)
    x, y = transform * (cc * step + 0.5, rr * step + 0.5)
    idx = np.arange(zi.size).reshape(zi.shape)
    # Preserve holes in the source, including missing cells between downsampled vertices.
    from scipy.ndimage import maximum_filter

    invalid = maximum_filter(
        (~np.isfinite(z)).astype("uint8"), size=(2 * step - 1, 2 * step - 1)
    )[::step, ::step].astype(bool)
    cell = ~(invalid[:-1, :-1] | invalid[1:, :-1] | invalid[:-1, 1:] | invalid[1:, 1:])
    a, b, c, d = (
        v[cell] for v in (idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:])
    )
    if not len(a):
        raise ValueError("No connected valid elevation cells")
    faces = np.vstack((np.column_stack((a, c, b)), np.column_stack((b, c, d))))
    origin = [float(x.mean()), float(y.mean()), lo]
    vertices = np.column_stack(
        (
            x.ravel() - origin[0],
            np.nan_to_num(zi.ravel(), nan=lo) - lo,
            origin[1] - y.ravel(),
        )
    )
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    mesh.remove_unreferenced_vertices()
    t = (mesh.vertices[:, 1] / max(hi - lo, 1e-9)).clip(0, 1)
    mesh.visual.vertex_colors = np.column_stack(
        (65 + 145 * t, 105 + 99 * t, 93 + 61 * t, 255 * np.ones_like(t))
    ).astype("uint8")
    mesh.export(OUT / "terrain.glb")
    return {
        **proposal,
        "surface": spec["surface"],
        "crs": str(crs),
        "vertical_reference": spec["vertical_reference"],
        "source_vertical_rmse_m": spec["vertical_rmse_m"],
        "interval_m": interval,
        "contours": len(features),
        "min_m": lo,
        "max_m": hi,
        "origin_easting_northing_height": origin,
        "valid_fraction": float(np.isfinite(z).mean()),
        "mesh_stride": step,
    }


def main():
    spec = json.loads(Path("input.json").read_text())
    OUT.mkdir(exist_ok=True)
    start = time.monotonic()
    from aerial import aerial
    from models import depth_cloud, hinge, imported

    funcs = {
        "depth": depth_cloud,
        "aerial": aerial,
        "model": imported,
        "articulation": hinge,
        "analysis": analyze,
        "reconstruction": photo_reconstruction,
        "customization": customization,
        "terrain": terrain,
    }
    if spec["operation"] == "gaussian":
        from training import train

        funcs["gaussian"] = train
    metrics = funcs[spec["operation"]](spec, spec["inputs"])
    metrics["seconds"] = round(time.monotonic() - start, 3)
    write_json(OUT / "metrics.json", metrics)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        print(str(exc)[:250], file=sys.stderr)
        sys.exit(2)
