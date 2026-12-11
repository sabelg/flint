"""Check the roll and bounce examples in decoded frames in image coordinates."""
import argparse
import json
import math
from pathlib import Path

import av
import numpy as np
from PIL import Image
from scipy import ndimage, signal
from safetensors.numpy import load_file


def frames(path):
    if path.suffix == ".safetensors":
        return np.rint(load_file(str(path))["value"][0].transpose(1, 2, 3, 0) * 255).clip(0, 255).astype(np.uint8)
    with av.open(str(path)) as container:
        return np.stack([f.to_ndarray(format="rgb24") for f in container.decode(video=0)])


def storyboard(path, n, w, h):
    cols = math.isqrt(n - 1) + 1
    with Image.open(path) as image:
        grid = np.asarray(image.convert("RGB"))
    if grid.shape[:2] != (math.ceil(n / cols) * h, cols * w):
        raise ValueError("Storyboard dimensions disagree with the decoded clip")
    return [grid[i // cols * h:(i // cols + 1) * h, i % cols * w:(i % cols + 1) * w] for i in range(n)]


def colored_components(image, kind):
    r, g, b = image.astype(float).transpose(2, 0, 1)
    mask = ((r > g * 1.45 + 24) & (r > b * 1.35 + 18)) if kind == "ball" else (
        (b > r * 1.3 + 10) & (b > g * 1.08 + 5))
    labels, count = ndimage.label(mask)
    return labels, np.bincount(labels.ravel(), minlength=count + 1)[1:]


def subject(image, kind):
    labels, areas = colored_components(image, kind)
    if not len(areas):
        return None
    region = labels == (int(np.argmax(areas)) + 1)
    yy, xx = np.where(region)
    h, w = region.shape
    if len(xx) < .0015 * h * w or len(xx) > .3 * h * w:
        return None
    if kind == "ball":
        width, height = np.ptp(xx) + 1, np.ptp(yy) + 1
        if not .52 <= width / height <= 1.75 or len(xx) < .48 * width * height:
            return None
    return region, float(xx.mean()), float(yy.mean()), bool(xx.min() > 0 and xx.max() < w-1 and yy.min() > 0 and yy.max() < h-1)


def other_ball_frames(images):
    """Flag another similarly sized, compact red region. Shadows are often thin."""
    flagged = []
    for i, image in enumerate(images):
        labels, areas = colored_components(image, "ball")
        if len(areas) < 2:
            continue
        order = np.argsort(areas)[::-1]
        for label in order[1:]:
            if areas[label] < max(.0015 * labels.size, .30 * areas[order[0]]):
                break
            yy, xx = np.where(labels == label + 1)
            width, height = np.ptp(xx) + 1, np.ptp(yy) + 1
            if .52 <= width / height <= 1.75 and len(xx) >= .48 * width * height:
                flagged.append(i)
                break
    return flagged


def loop_angle(obj):
    """Angle of an enclosed handle opening around a single blue body, in screen coordinates."""
    region, x, y, inside = obj
    if not inside:
        return None
    yy, xx = np.where(region)
    left, top = int(xx.min()), int(yy.min())
    crop = region[top:yy.max() + 1, left:xx.max() + 1]
    closing = max(1, round(min(crop.shape) * .045))
    border = closing + 1
    crop = ndimage.binary_closing(np.pad(crop, border), iterations=closing)
    holes, _ = ndimage.label(ndimage.binary_fill_holes(crop) & ~crop)
    body_radius = math.sqrt(region.sum() / math.pi)
    area = region.sum()
    candidates = []
    for label, box in enumerate(ndimage.find_objects(holes), 1):
        coords = np.argwhere(holes[box] == label)
        if not .012 * area <= len(coords) <= .45 * area:
            continue
        dy, dx = coords.mean(axis=0)
        dx += box[1].start + left - border - x
        dy += box[0].start + top - border - y
        distance = math.hypot(dx, dy)
        if distance > .60 * body_radius:
            candidates.append((distance, math.atan2(dy, dx)))
    return max(candidates)[1] if candidates else None


def unguided_roll(objects, width):
    """Track the loop through short occlusions and require rotation with lateral travel."""
    tracks = []
    track = []
    for i, obj in enumerate(objects):
        angle = loop_angle(obj) if obj is not None else None
        if angle is None:
            continue
        if track:
            gap = i - track[-1][0]
            difference = abs(math.remainder(angle - track[-1][1], math.tau))
            if gap > 7 or difference > min(math.pi / 2, gap * math.pi / 3):
                tracks.append(track)
                track = []
        track.append((i, angle, obj[1]))
    tracks.append(track)
    track = max(tracks, key=len)
    if len(track) < 5:
        return dict(passed=False, tracked_handle_frames=len(track))
    indices, angles, xs = zip(*track)
    angles = np.unwrap(angles)
    turn = float(angles[-1] - angles[0])
    travel = float(xs[-1] - xs[0])
    coverage = len(indices) / (indices[-1] - indices[0] + 1)
    return dict(tracked_handle_frames=len(indices), tracked_frame_range=[indices[0], indices[-1]],
                handle_turn_deg=round(math.degrees(turn), 1), tracked_horizontal_travel_px=round(travel, 1),
                passed=coverage >= .5 and abs(turn) > math.pi and abs(travel) > .25 * width and turn * travel > 0)


def silhouette(image, obj):
    """Align by the colored body centroid. Keep the handle and the dark cavity."""
    region, x, y, _ = obj
    r, g, b = image.astype(float).transpose(2, 0, 1)
    masks = [region, region & (np.maximum.reduce([r, g, b]) < 78)]
    result = []
    for mask in masks:
        patch = np.zeros((160, 160), bool)
        yy, xx = np.where(mask)
        xx = xx - round(x) + 80
        yy = yy - round(y) + 80
        keep = (xx >= 0) & (xx < 160) & (yy >= 0) & (yy < 160)
        patch[yy[keep], xx[keep]] = True
        result.append(patch)
    return result


def motion(images, kind, guide=None):
    n, h, w, _ = images.shape
    objects = [subject(im, kind) for im in images]
    visible = [i for i, obj in enumerate(objects) if obj is not None and obj[3]]
    report = dict(frames=n, fully_visible_frames=len(visible), missing_or_clipped_frames=sorted(set(range(n))-set(visible)))
    if len(visible) < 2:
        return dict(report, passed=False)
    xs = [objects[i][1] for i in visible]
    ys = np.array([objects[i][2] for i in visible])
    report["horizontal_travel_px"] = round(xs[-1] - xs[0], 1)
    if kind == "ball":
        # The final resting position can be lower than the first impact.
        # Match each contact to its adjacent apices, then select the strongest complete bounce.
        floor_peaks = signal.find_peaks(ys, prominence=.025 * h)[0]
        apices = [0, *signal.find_peaks(-ys, prominence=.025 * h)[0], len(ys) - 1]
        drop = rise = 0.
        impact = None
        for contact in floor_peaks:
            before = max(i for i in apices if i < contact)
            after = min(i for i in apices if i > contact)
            descent, rebound = ys[contact] - ys[before], ys[contact] - ys[after]
            if min(descent, rebound) > min(drop, rise):
                drop, rise, impact = descent, rebound, visible[contact]
        report.update(lowest_frame=visible[int(np.argmax(ys))], impact_frame=impact,
                      descent_px=round(float(drop), 1), rebound_px=round(float(rise), 1))
        report["additional_ball_candidate_frames"] = other_ball_frames(images)
        report["passed"] = bool(len(visible) == n and not report["additional_ball_candidate_frames"]
                                and drop > h * .25 and rise > h * .22)
    elif guide is None:
        report.update(unguided_roll(objects, w))
    else:
        templates = []
        for im in storyboard(guide, n, w, h):
            example = subject(im, kind)
            if example is None:
                raise ValueError("A storyboard frame has no detectable blue mug")
            templates.append(silhouette(im, example))
        angles, fits = [], []
        for i in visible:
            obs = silhouette(images[i], objects[i])
            scores = [sum(weight * (a & b).sum() / max(1, (a | b).sum()) for weight, a, b in zip((.8,.2), obs, tpl)) for tpl in templates]
            j = int(np.argmax(scores))
            angles.append(math.degrees(4.65) * j / (n - 1))
            fits.append(scores[j])
        turn = np.median(angles[-3:]) - np.median(angles[:3])
        report.update(estimated_clockwise_turn_deg=round(float(turn)), median_template_iou=round(float(np.median(fits)), 3))
        report["passed"] = bool(len(visible) == n and xs[-1] - xs[0] > .25 * w and turn > 180 and np.median(fits) > .55)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["rolling", "ball"])
    parser.add_argument("clip", type=Path)
    parser.add_argument("--guide", type=Path)
    args = parser.parse_args()
    report = motion(frames(args.clip), args.kind, args.guide)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)
