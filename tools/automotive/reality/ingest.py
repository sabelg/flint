"""Import one authenticated Flint HQ capture, preserving its original JPEG bytes and ZIP clock."""

import datetime
import hashlib
import json
import os
import shutil
import struct
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from coverage import coverage
from PIL import Image


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stamps(index, vehicle):
    data = index.read_bytes()
    out = {}
    pos = 0
    while data[pos : pos + 4] == b"PK\x01\x02":
        header = struct.unpack_from("<4s6H3L5H2L", data, pos)
        n, e, c = header[10:13]
        path = data[pos + 46 : pos + 46 + n].decode()
        name = Path(path).name
        t, d = header[5:7]
        if vehicle in path and d and not path.endswith("/"):
            stamp = datetime.datetime(
                1980 + (d >> 9),
                (d >> 5) & 15,
                d & 31,
                t >> 11,
                (t >> 5) & 63,
                (t & 31) * 2,
            )
            # Prefer the archive's extended, unambiguous UTC mtime when available.
            extra = data[pos + 46 + n : pos + 46 + n + e]
            while len(extra) >= 4:
                kind, size = struct.unpack_from("<HH", extra)
                if kind == 0x5455 and size >= 5 and extra[4] & 1:
                    stamp = datetime.datetime.fromtimestamp(
                        struct.unpack_from("<I", extra, 5)[0], datetime.UTC
                    )
                extra = extra[4 + size :]
            out[name] = stamp
        pos += 46 + n + e + c
    return out


def run(raw, workspace, reference, cache, index):
    meta = json.loads((reference / "capture.json").read_text())
    if raw.name != meta["id"] or sha(cache) != meta["expected"]["whole.tmp"]["sha256"]:
        raise ValueError("Invalid capture archive")
    times = stamps(index, raw.name)

    def save(p, dest):
        target = dest / p.name
        if not target.exists():
            shutil.copy2(p, target)

        digest = sha(p)
        if sha(target) != digest:
            raise ValueError("Existing file differs")
        if p.name not in times:
            raise ValueError(p.name)
        if times[p.name].tzinfo:
            os.utime(target, (target.stat().st_atime, times[p.name].timestamp()))
        return {
            "path": str(target.relative_to(workspace)),
            "sha256": digest,
            "bytes": p.stat().st_size,
            "zipModified": times[p.name].isoformat() if p.name in times else None,
        }

    rows = []
    seen = set()
    dirs = []
    for i, p in enumerate(sorted(raw.glob("frame_*.jpg"))):
        uid = p.stem.split("_")[1]
        pose = p.with_suffix(".json")
        d = raw / f"depth_{uid}.png"
        c = raw / f"conf_{uid}.png"
        dig = sha(p)
        if dig in seen:
            continue
        seen.add(dig)
        if meta["photographs"][p.name] != {
            "rgb_sha256": dig,
            "pose_sha256": sha(pose),
        }:
            raise ValueError("Unverified image or calibration")
        frame = json.loads(pose.read_text())
        with Image.open(p) as im:
            if im.getexif().get(274, 1) != 1:
                raise ValueError("Unexpected rotation")
            size = im.size
        hold = i % 10 == 4
        pixels = cv2.imread(str(p), cv2.IMREAD_REDUCED_GRAYSCALE_2)
        center = np.asarray(frame["cameraPoseARFrame"]).reshape(4, 4)[:3, 3]
        if not hold:
            dirs.append(SimpleNamespace(center=center))
        rows.append(
            {
                "source": p.name,
                "size": size,
                "role": "validation" if hold else "training",
                "group": "exterior-closed",
                "image": save(p, workspace / "originals/exterior"),
                "pose": save(pose, workspace / "derived/cameras"),
                "depth": save(d, workspace / "derived/depth"),
                "confidence": save(c, workspace / "derived/depth"),
                "seconds": frame["time"],
                "laplacianVariance": float(cv2.Laplacian(pixels, cv2.CV_32F).var()),
                "clipped": float(((pixels < 5) | (pixels > 250)).mean()),
            }
        )
    report = {
        "id": raw.name,
        "subject": "White Honda Vezel, model year unverified",
        "year": None,
        "vin": None,
        "identityBasis": "Rear badge and capture ID",
        "originalUrl": "https://drive.usercontent.google.com/download?export=download&confirm=t&id=1OdLv3_tJeO4fQa6rPaR8fxfVqLHMloqN",
        "captureGroups": {
            "exterior-closed": len(rows),
            **dict.fromkeys(
                [
                    "interior",
                    "doors-open",
                    "hood-open",
                    "engine",
                    "trunk",
                    "underbody",
                    "details",
                    "videos",
                ],
                0,
            ),
        },
        "source": meta["source"],
        "archive": meta["archive"],
        "sha256": meta["expected"]["whole.tmp"]["sha256"],
        "bytes": cache.stat().st_size,
        "range": [0, cache.stat().st_size - 1],
        "license": meta["license"],
        "terms": "https://github.com/xiaobiaodu/3DRealCar_Toolkit",
        "device": json.loads((raw / "info.json").read_text())["device"],
        "timestampPolicy": "ZIP mtime (UTC when extended, otherwise local) and original ARKit times. No EXIF rewrite.",
        "cameraSource": "Registered device ARKit, OpenCV convention after Y and Z reversal",
        "videos": 0,
        "training": len(dirs),
        "heldOut": len(rows) - len(dirs),
        "coverage": coverage(dirs, np.array([0.0, 0.0, 0.42])),
        "frames": rows,
    }
    print({k: report[k] for k in ["training", "heldOut", "coverage"]}, len(times))
    with (workspace / "metadata/manifest-v2.json").open("x") as out:
        json.dump(report, out, indent=2)
    if (workspace / "metadata/NOTICE.txt").exists():
        return
    shutil.copy2(reference / "APACHE-2.0.txt", workspace / "metadata")
    (workspace / "metadata/NOTICE.txt").write_text(
        (reference / "NOTICE.txt").read_text().split("Changes by Flint")[0]
        + "Changes by Flint Automotive Reality. Calibrated depth fusion, segmentation, photographic texture projection and Gaussian optimization. No supplied mesh, atlas or external vehicle is used.\n"
    )


if __name__ == "__main__":
    import sys

    run(*map(Path, sys.argv[1:]))
