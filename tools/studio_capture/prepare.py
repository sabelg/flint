"""Read-only source ingest inside the existing network-isolated ODX image."""

import datetime as dt
import hashlib
import json
import re
import shutil
from pathlib import Path

import cv2
import numpy as np
import piexif
from modules.video.video2dataset import (
    GpxFileParser,
    SrtFileParser,
    get_gps_location,
    get_video_start_time,
)
from PIL import Image


# Adapted from the v37 Drone Studio capture.keyframes and platform video_frames.
# Motion and tracked-feature retention are indicators, not surveyed overlap.
def measure(gray, previous):
    sharp = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    exposed = float(((gray > 10) & (gray < 245)).mean())
    motion, retained, overlap, support = None, None, None, None
    if previous is not None and previous.shape == gray.shape:
        corners = cv2.goodFeaturesToTrack(previous, 200, 0.01, 6)
        if corners is not None and len(corners) > 12:
            nxt, active, _ = cv2.calcOpticalFlowPyrLK(previous, gray, corners, None)
            back, reverse, _ = cv2.calcOpticalFlowPyrLK(gray, previous, nxt, None)
            ok = (active & reverse).ravel().astype(bool)
            ok &= np.linalg.norm(back - corners, axis=2).ravel() < 1.5
            retained = float(ok.mean())
            if ok.sum() > 12:
                motion = float(
                    np.median(np.linalg.norm(nxt[ok] - corners[ok], axis=2)) / 320
                )
                # Robust 2D footprint proxy only. Avoid interpreting a cluster
                # of moving foreground features as motion of the entire camera.
                a, b = corners[ok].reshape(-1, 2), nxt[ok].reshape(-1, 2)
                warp, inliers = cv2.estimateAffinePartial2D(
                    a, b, method=cv2.RANSAC, ransacReprojThreshold=2.5
                )
                if warp is not None and np.isfinite(warp).all():
                    support = int(inliers.sum())
                    h, w = gray.shape
                    area = cv2.contourArea(cv2.convexHull(a[inliers.ravel() > 0]))
                    if (
                        support >= 12
                        and support >= 0.5 * len(a)
                        and area > 0.1 * w * h
                        and 0.25 < np.linalg.det(warp[:, :2]) < 4
                    ):
                        border = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
                        other = cv2.transform(border[None], warp)[0]
                        intersection, _ = cv2.intersectConvexConvex(border, other)
                        overlap = max(
                            0.0,
                            min(1.0, intersection / max(w * h, cv2.contourArea(other))),
                        )
    return sharp, exposed, motion, retained, overlap, support


def frames(path, recent, stats):
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not 0 < fps < 1000:
            raise ValueError(f"Unsupported video or frame rate in {path.name}")
        stats.update(
            decoder=cap.getBackendName(),
            fps=fps,
            decoded=0,
            rejected={},
            timestampFallbacks=0,
        )
        anchor = best = None
        index, last, previous = -1, -10.0, -1.0
        stride = max(1, round(fps / 3))
        while cap.grab():
            index += 1
            stats["decoded"] += 1
            if index % stride:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError(f"Cannot decode {path.name} frame {index}")
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not np.isfinite(t) or t <= previous:
                t = max(index / fps, previous + stride / fps)
                stats["timestampFallbacks"] += 1
            previous = t
            h, w = frame.shape[:2]
            if not index:
                stats["decodedSize"] = [w, h]
            small = cv2.cvtColor(
                cv2.resize(
                    frame,
                    (320, max(2, round(h * 320 / w))),
                    interpolation=cv2.INTER_AREA,
                ),
                cv2.COLOR_BGR2GRAY,
            )
            sig = cv2.resize(small, (32, 24), interpolation=cv2.INTER_AREA)
            sharp, exposed, motion, retain, overlap, support = measure(small, anchor)
            reason = None
            if sharp < 5:
                reason = "blur"
            elif exposed < 0.35:
                reason = "exposure"
            elif any(cv2.absdiff(sig, old).mean() < 3 for old in recent):
                reason = "duplicate"
            elif motion is not None and motion < 0.008 and t - last < 2:
                reason = "littleMotion"
            if reason:
                stats["rejected"][reason] = stats["rejected"].get(reason, 0) + 1
                continue
            score = sharp * exposed * (1 if motion is None else min(1, motion / 0.08))
            if overlap is not None:
                score *= max(0.25, 1 - abs(0.82 - overlap)) * min(1.0, support / 45.0)
            if best is None or score > best[0]:
                best = (
                    score,
                    small,
                    sig,
                    frame,
                    {
                        "frame": index,
                        "seconds": t,
                        "sharpness": sharp,
                        "exposure": exposed,
                        "motion": motion,
                        "trackRetention": retain,
                        "estimatedImageOverlap": overlap,
                        "motionInliers": support,
                    },
                )
            if (
                anchor is None
                or t - last >= 1.5
                or motion is None
                or motion >= 0.13
                or (overlap is not None and overlap < 0.77)
            ):
                _, anchor, signature, image, item = best
                last = item["seconds"]
                recent.append(signature)
                del recent[:-10]
                yield image, item
                best = None
        if not stats["decoded"] or stats["decoded"] + 2 < cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        ):
            raise ValueError("Incomplete decoding of " + path.name)
        stats["duration"] = max(stats["decoded"] / fps, previous + 1 / fps)
        if best:
            recent.append(best[2])
            del recent[:-10]
            yield best[3], best[4]
    finally:
        cap.release()


def prepare(src, dest):
    out = dest / "images"
    out.mkdir(exist_ok=True)
    calib = src / "camera.json"
    if calib.exists() and calib.stat().st_size > 65536:
        raise ValueError("Camera configuration is too large")
    lenses = json.loads(calib.read_text()) if calib.exists() else {}
    if not isinstance(lenses, dict):
        raise TypeError("Expected camera.json to map filenames to focal lengths")
    clips, stills, side = [], [], {}
    seen, duplicates = {}, {}
    for path in sorted(src.iterdir()):
        if path.name.startswith(".") or path.is_symlink() or not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext in (
            ".mp4",
            ".mov",
            ".m4v",
            ".mkv",
            ".jpg",
            ".jpeg",
            ".tif",
            ".tiff",
            ".png",
        ):
            h = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(524288), b""):
                    h.update(block)
            key = h.hexdigest()
            if key in seen:
                duplicates[path.name] = seen[key]
                continue
            seen[key] = path.name
        if ext in (".mp4", ".mov", ".m4v", ".mkv"):
            clips.append((path, get_video_start_time(str(path))))
        elif ext in (".jpg", ".jpeg", ".tif", ".tiff", ".png"):
            with Image.open(path) as im:
                im.load()
            shutil.copyfile(path, out / path.name)
            stills.append(path.name)
        elif ext in (".gpx", ".srt"):
            side[path.stem.lower(), ext] = path

    def natural(pair):
        return [
            int(s) if s.isdigit() else s
            for s in re.split(r"(\d+)", pair[0].name.lower())
        ]

    dated = all(start is not None for _, start in clips)
    clips.sort(key=natural)
    if dated:
        clips.sort(key=lambda pair: pair[1])
    warnings, segments, recent = [], [], []
    if duplicates:
        warnings.append(
            f"Skipped {len(duplicates)} byte-identical media files. Check sidecar and GCP names."
        )
    if clips and not dated:
        warnings.append(
            "No common capture clock. Natural filename order, relative timeline only."
        )
    end = None
    offset = 0.0
    for ci, (path, start) in enumerate(clips):
        print(f"Selecting frames from segment {ci + 1}/{len(clips)}", flush=True)
        suffix = path.stem.lower()
        parser = None
        srt, gpx = side.get((suffix, ".srt")), side.get((suffix, ".gpx"))
        if srt:
            parser = SrtFileParser(str(srt))
        elif gpx and start is not None:
            parser = GpxFileParser(str(gpx), start)
        elif gpx:
            warnings.append(
                f"{path.name} has no creation time for GPX synchronization."
            )
        if parser:
            parser.parse()
        gap = (start - end).total_seconds() if start and end else None
        if gap is not None and abs(gap) > 1:
            warnings.append(f"{path.name} clock gap or overlap {gap:.3f} seconds.")
        focal = lenses.get(path.name)
        if focal is not None and (type(focal) is not int or not 3 <= focal <= 1000):
            raise ValueError("Expected integer 35mm-equivalent focal length")
        if focal is None:
            warnings.append(
                f"{path.name} has no calibrated focal length. Camera estimation may drift."
            )
        rows = []
        stats = {
            "source": path.name,
            "focal35": focal,
            "startUTC": start.isoformat() if start else None,
            "gapSeconds": gap,
            "frames": rows,
        }
        for frame, item in frames(path, recent, stats):
            local = item["seconds"]
            stamp = dt.datetime(1900, 1, 1) + dt.timedelta(seconds=local)
            gps = parser.get_gps(stamp) if parser else None
            item.update(sequenceSeconds=offset + local, gps=gps)
            name = f"flint_segment{ci:04d}_{item['frame']:09d}.jpg"
            if name in stills:
                raise ValueError("Conflicting photo name " + name)
            item["file"] = name
            if not cv2.imwrite(str(out / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 96]):
                raise OSError(name)
            meta = {"Exif": {}, "GPS": {}}
            if focal:
                meta["Exif"][piexif.ExifIFD.FocalLengthIn35mmFilm] = focal
            if gps:
                meta["GPS"] = get_gps_location(stamp, gps[1], gps[0], gps[2])
            if start:
                actual = start + dt.timedelta(seconds=local)
                item["utc"] = actual.isoformat()
                meta["Exif"][piexif.ExifIFD.DateTimeOriginal] = actual.strftime(
                    "%Y:%m:%d %H:%M:%S"
                )
                meta["Exif"][piexif.ExifIFD.SubSecTimeOriginal] = actual.strftime("%f")
            piexif.insert(piexif.dump(meta), str(out / name))
            rows.append(item)
        if not rows or any(r["gps"] is None for r in rows):
            warnings.append(
                f"{path.name} has no usable views or incomplete GPS coverage."
            )
        stats["weakTracks"] = sum(
            r["trackRetention"] is not None and r["trackRetention"] < 0.25 for r in rows
        )
        if stats["timestampFallbacks"]:
            warnings.append(
                f"{path.name} has estimated timestamps. Verify synchronization."
            )
        segments.append(stats)
        offset += stats["duration"]
        end = start + dt.timedelta(seconds=stats["duration"]) if start else None
    for stem, ext in side:
        if not any(p.stem.lower() == stem for p, _ in clips):
            warnings.append(f"Unmatched telemetry {stem}{ext}")
    count = len(stills) + sum(len(s["frames"]) for s in segments)
    report = {
        "order": "creation time" if dated else "natural filename",
        "stills": stills,
        "duplicateOf": duplicates,
        "sourceBySHA256": seen,
        "selected": count,
        "segments": segments,
        "warnings": warnings,
        "provenance": "Original stills and selected frames. Track retention is a proxy, not measured area overlap.",
    }
    (dest / "selection.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    if count < 3:
        raise ValueError(
            "Fewer than three distinct usable images. Check overlap and exposure."
        )
    print(
        f"Selected {count} reconstruction inputs. {len(warnings)} warnings.", flush=True
    )


if __name__ == "__main__":
    prepare(Path("/source"), Path("/datasets/flight"))
