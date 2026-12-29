"""Validate a capture folder and write its manifest, metadata inventory and previews.

Originals are opened read-only. Everything generated goes to the output folder.
Usage: inventory.py <originals> <out> [--jobs N]
"""

import argparse
import hashlib
import json
import math
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import ExifTags, Image

Image.MAX_IMAGE_PIXELS = None
XMP = re.compile(rb"<x:xmpmeta.*?</x:xmpmeta>", re.S)
ATTR = re.compile(r'Camera:(\w+)="([^"]*)"')


def degrees(value, ref):
    d, m, s = (float(x) for x in value)
    sign = -1 if ref in ("S", "W") else 1
    return sign * (d + m / 60 + s / 3600)


def inspect(args):
    path, out = Path(args[0]), Path(args[1])
    row = {"file": path.name, "bytes": path.stat().st_size, "problems": []}
    data = path.read_bytes()
    row["sha256"] = hashlib.sha256(data).hexdigest()
    row["starts_with_soi"] = data[:2] == b"\xff\xd8"
    row["ends_with_eoi"] = data.rstrip(b"\x00")[-2:] == b"\xff\xd9"
    if not row["starts_with_soi"]:
        row["problems"].append("missing JPEG start marker")
    if not row["ends_with_eoi"]:
        row["problems"].append("missing JPEG end marker (possible truncation)")
    try:
        im = Image.open(path)
        row["format"] = im.format
        row["width"], row["height"] = im.size
        exif = im.getexif()
        im.load()  # strict full decode; raises on truncated data
        rgb = np.asarray(im.convert("RGB"))
        row["decoded"] = True
    except Exception as error:  # noqa: BLE001
        row["decoded"] = False
        row["problems"].append(f"decode failed: {error}")
        return row

    # A torn transfer can decode yet leave the tail of the frame flat grey.
    tail = rgb[-64:].reshape(-1, 3).astype(np.float32)
    row["tail_rows_std"] = round(float(tail.std()), 2)
    if row["tail_rows_std"] < 1.0:
        row["problems"].append("last rows are flat (possible partial data)")

    base = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
    sub = {ExifTags.TAGS.get(k, k): v for k, v in exif.get_ifd(ExifTags.IFD.Exif).items()}
    gps = {ExifTags.GPSTAGS.get(k, k): v for k, v in exif.get_ifd(ExifTags.IFD.GPSInfo).items()}
    text = lambda v: str(v).strip() if v is not None else None
    num = lambda v: float(v) if v is not None else None
    row.update(
        make=text(base.get("Make")),
        model=text(base.get("Model")),
        firmware=text(base.get("Software")),
        body_serial=text(sub.get("BodySerialNumber")),
        lens_serial=text(sub.get("LensSerialNumber")),
        timestamp=text(sub.get("DateTimeOriginal") or base.get("DateTime")),
        focal_mm=num(sub.get("FocalLength")),
        focal_35mm=num(sub.get("FocalLengthIn35mmFilm")),
        exposure_s=num(sub.get("ExposureTime")),
        iso=num(sub.get("ISOSpeedRatings")),
        f_number=num(sub.get("FNumber")),
        focal_plane_res=num(sub.get("FocalPlaneXResolution")),
    )
    if "GPSLatitude" in gps:
        row["lat"] = degrees(gps["GPSLatitude"], gps.get("GPSLatitudeRef", "N"))
        row["lon"] = degrees(gps["GPSLongitude"], gps.get("GPSLongitudeRef", "E"))
        row["gps_alt_m"] = num(gps.get("GPSAltitude"))
    else:
        row["lat"] = row["lon"] = row["gps_alt_m"] = None
        row["problems"].append("no GPS position")
    found = XMP.search(data)
    xmp = dict(ATTR.findall(found.group(0).decode("utf8", "replace"))) if found else {}
    get = lambda k: float(xmp[k]) if k in xmp else None
    # Autel writes pitch 0 for straight down and 90 for the horizon.
    row.update(
        gimbal_pitch_autel=get("Pitch"),
        gimbal_yaw=get("Yaw"),
        gimbal_roll=get("Roll"),
        above_ground_m=get("AboveGroundAltitude"),
        gps_xy_accuracy=get("GPSXYAccuracy"),
        gps_z_accuracy=get("GPSZAccuracy"),
        vertical_cs=xmp.get("VertCS"),
    )

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    half = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    row["sharpness_laplacian"] = round(float(cv2.Laplacian(half, cv2.CV_64F).var()), 2)
    gx = cv2.Sobel(half, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(half, cv2.CV_32F, 0, 1)
    ex, ey = float((gx**2).mean()), float((gy**2).mean())
    row["gradient_anisotropy"] = round(abs(ex - ey) / (ex + ey + 1e-9), 3)
    row["mean_luma"] = round(float(gray.mean()), 1)
    row["clipped_high_pct"] = round(float((gray >= 250).mean() * 100), 2)
    row["clipped_low_pct"] = round(float((gray <= 5).mean() * 100), 2)

    for name, side, quality in (("thumb", 640, 82), ("view", 2048, 88)):
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        scale = side / max(rgb.shape[:2])
        small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.imwrite(
            str(folder / (path.stem + ".jpg")),
            cv2.cvtColor(small, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, quality],
        )
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("originals")
    parser.add_argument("out")
    parser.add_argument("--jobs", type=int, default=8)
    opts = parser.parse_args()
    src, out = Path(opts.originals), Path(opts.out)
    out.mkdir(parents=True, exist_ok=True)
    everything = sorted(p for p in src.iterdir() if p.is_file())
    photos = [p for p in everything if p.suffix.lower() in (".jpg", ".jpeg")]
    ignored = [
        {"file": p.name, "bytes": p.stat().st_size, "reason": "not a still photograph; left untouched"}
        for p in everything
        if p not in photos
    ]
    with ProcessPoolExecutor(opts.jobs) as pool:
        rows = list(pool.map(inspect, [(str(p), str(out)) for p in photos]))

    # Local metric frame (east, north) around the mean position, for spacing and coverage.
    located = [r for r in rows if r.get("lat") is not None]
    if located:
        lat0 = sum(r["lat"] for r in located) / len(located)
        lon0 = sum(r["lon"] for r in located) / len(located)
        for r in located:
            r["east_m"] = round((r["lon"] - lon0) * 111320 * math.cos(math.radians(lat0)), 2)
            r["north_m"] = round((r["lat"] - lat0) * 110574, 2)
    sharp = sorted(r["sharpness_laplacian"] for r in rows if r.get("decoded"))
    median = sharp[len(sharp) // 2] if sharp else 0
    for r in rows:
        if r.get("decoded"):
            r["sharpness_vs_median"] = round(r["sharpness_laplacian"] / median, 2) if median else None
    manifest = {
        "source": str(src),
        "note": "SHA-256 of files as received on the workstation. No source-side checksums "
        "exist, so equality with the memory card is not established.",
        "discovered_photographs": len(photos),
        "decoded": sum(1 for r in rows if r.get("decoded")),
        "with_problems": [r["file"] for r in rows if r["problems"]],
        "ignored": ignored,
        "photographs": rows,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (out / "SHA256SUMS").write_text("".join(f"{r['sha256']}  {r['file']}\n" for r in rows))
    print(json.dumps({k: manifest[k] for k in ("discovered_photographs", "decoded", "with_problems")}))
    return 0 if not manifest["with_problems"] else 1


if __name__ == "__main__":
    sys.exit(main())
