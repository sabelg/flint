"""Estimate a level inspection camera and report gaps in registered viewpoints."""

import json
import sys
from types import SimpleNamespace

import numpy as np
from scipy.optimize import least_squares


def matched_view(landmarks, pixels, initial):
    """Fit a Y-up pinhole camera with centred principal point and zero roll.

    Each landmark supplies object X,Y,Z in metres and image u,v in pixels.
    Initial parameters are eye X,Y,Z, aim X,Y on Z=0, and focal length in pixels.
    Reprojection error includes asset differences and manual picking error.
    """
    points = np.asarray(landmarks, dtype=float)
    seed = np.asarray(initial, dtype=float)
    frame = np.asarray(pixels, dtype=float)
    if (
        points.ndim != 2
        or points.shape[1] != 5
        or len(points) < 6
        or seed.shape != (6,)
        or frame.shape != (2,)
        or not all(np.isfinite(a).all() for a in (points, seed, frame))
        or (frame <= 0).any()
        or seed[5] <= 0
        or abs(seed[2]) < 1e-5
        or np.linalg.matrix_rank(points[:, :3] - points[0, :3]) < 3
        or (points[:, 3:] < 0).any()
        or (points[:, 3:] > frame).any()
    ):
        raise ValueError(
            "Provide a valid image, initial camera and six noncoplanar correspondences"
        )

    def project(v):
        sight = np.r_[v[3:5], 0] - v[:3]
        sight /= np.linalg.norm(sight)
        right = np.cross(sight, [0, 1, 0])
        right /= np.linalg.norm(right)
        down = np.cross(sight, right)
        relative = points[:, :3] - v[:3]
        depth = relative @ sight
        return (relative @ np.stack((right, down)).T) * v[5] / np.maximum(
            depth[:, None], 1.0e-6
        ) + frame / 2, depth

    if (project(seed)[1] <= 0).any():
        raise ValueError("Initial view must place all landmarks in front of the camera")
    lo, hi = np.full(6, -np.inf), np.full(6, np.inf)
    lo[5], hi[5] = frame[1] / 5, frame[1] * 30
    if seed[2] > 0:
        lo[2] = 1e-5
    else:
        hi[2] = -1e-5
    fit = least_squares(
        lambda v: (project(v)[0] - points[:, 3:]).ravel(), seed, bounds=(lo, hi)
    )
    v = fit.x
    uv, depth = project(v)
    if not fit.success or (depth <= 0).any() or np.linalg.matrix_rank(fit.jac) < 6:
        raise ValueError("Camera is unconstrained or the fit did not converge")
    residual = np.linalg.norm(uv - points[:, 3:], axis=1)
    return {
        "eye": v[:3].tolist(),
        "aim": [*v[3:5].tolist(), 0],
        "verticalFov": float(np.degrees(2 * np.arctan(frame[1] / (2 * v[5])))),
        "errorsPixels": residual.tolist(),
        "rmsPixels": float(np.sqrt(np.mean(residual**2))),
        "approval": "Unreviewed",
    }


def region_views(centres, regions):
    """Count directions per region in a common registered frame.

    Only include cameras with confirmed visibility for the nominated region.
    Camera indices are zero-based. This measures sampling, not surface coverage.
    """
    from coverage import coverage

    cameras = np.asarray(centres, float)
    if cameras.ndim != 2 or cameras.shape[1] != 3 or not np.isfinite(cameras).all():
        raise ValueError("Expected registered camera centres")
    result = {}
    for name, item in regions.items():
        center = np.asarray(item["center"], float)
        if center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError("Expected a finite component centre")
        indices = set(item["visible"])
        if any(type(i) is not int or i < 0 or i >= len(cameras) for i in indices):
            raise ValueError("Unknown camera")
        views = [
            SimpleNamespace(center=cameras[i])
            for i in sorted(indices)
            if np.linalg.norm(cameras[i] - center) > 1e-6
        ]
        result[name] = (
            coverage(views, center)
            if views
            else {"views": 0, "missing_sectors": list(range(0, 360, 30))}
        )
    return result


if __name__ == "__main__":
    job = json.load(sys.stdin)
    operation = {"match": matched_view, "coverage": region_views}[job.pop("operation")]
    print(json.dumps(operation(**job), indent=2))
