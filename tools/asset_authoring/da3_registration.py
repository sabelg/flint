"""Register a second view in the coordinate system of an already registered first camera."""

import hashlib
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .atlas_geometry import raster


def pinhole(fov, size):
    f = size / (2 * np.tan(fov / 2))
    c = (size - 1) / 2
    return np.array([[f, 0, c], [0, f, c], [0, 0, 1.0]])


def camera_points(points, transform):
    return points @ transform[:3, :3].T + transform[:3, 3]


def pixels(xyz, k):
    xy = xyz @ k.T
    return xy[:, :2] / xy[:, 2:3]


def render(points, faces, transform, k, size):
    xyz = camera_points(points, transform)
    if xyz[:, 2].min() <= 0:
        raise ValueError("Predicted camera puts the scan across its near plane")
    owner, bary = raster(pixels(xyz, k), faces, size, 1 / xyz[:, 2])
    hit = owner >= 0
    depth = np.zeros(len(owner))
    depth[hit] = np.einsum("ij,ij->i", bary[hit], xyz[faces[owner[hit]], 2])
    return owner, bary, depth


def scaled_k(k, ratio):
    out = k.copy()
    out[:2] *= ratio
    out[:2, 2] += (ratio - 1) / 2
    return out


def silhouette_iou(a, b):
    return float(np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b)))


def refine_pose(points, faces, pose, k, mask):
    """Fit a local rigid pose to the second source silhouette at fixed intrinsics."""
    size = 192
    k = scaled_k(k, size / mask.shape[0])
    mask = np.array(
        Image.fromarray(mask).resize((size, size), Image.Resampling.NEAREST)
    )
    boundary = mask & ~binary_erosion(mask)
    target = np.argwhere(boundary)[:, ::-1].astype(float)
    if len(target) < 8:
        raise ValueError("Too few target silhouette pixels")
    center = (points.min(0) + points.max(0)) / 2
    extent = np.ptp(points, axis=0).max()
    init = pose.copy()
    area = mask.sum()
    owner, _, _ = render(points, faces, pose, k, size)
    hit = (owner >= 0).reshape(size, size)
    best, best_iou = pose.copy(), silhouette_iou(hit, mask)
    if hit.sum():
        # Match image centre and size before solving contour correspondences.
        c = camera_points(center[None], init)[0]
        scale = np.sqrt(hit.sum() / area).clip(0.5, 2.0)
        new_z = c[2] * scale
        offset = (np.argwhere(mask).mean(0) - np.argwhere(hit).mean(0))[::-1]
        init[:3, 3] += (scale - 1) * c
        init[:2, 3] += offset / np.diag(k)[:2] * new_z
    state = init
    tree = cKDTree(target)
    for _ in range(16):
        owner, bary, _ = render(points, faces, state, k, size)
        hit = (owner >= 0).reshape(size, size)
        iou = silhouette_iou(hit, mask)
        if iou > best_iou:
            best, best_iou = state.copy(), iou
        ids = np.flatnonzero(hit & ~binary_erosion(hit))
        if len(ids) < 8:
            break
        uv = np.column_stack((ids % size, ids // size))
        obj = np.einsum("ij,ijk->ik", bary[ids], points[faces[owner[ids]]])
        nearest = tree.query(uv)[1]
        reverse = cKDTree(uv).query(target)[1]
        xyz = camera_points(np.concatenate((obj, obj[reverse])), state)
        target_xy = np.concatenate((target[nearest], target))
        pivot = camera_points(center[None], state)[0]

        def residual(delta):
            trial = (
                Rotation.from_rotvec(delta[:3]).apply(xyz - pivot)
                + pivot
                + extent * delta[3:]
            )
            return (pixels(trial, k) - target_xy).ravel()

        params = least_squares(
            residual, np.zeros(6), bounds=(-0.12, 0.12), loss="soft_l1"
        ).x
        step = Rotation.from_rotvec(params[:3]).as_matrix()
        new = state.copy()
        new[:3, :3] = step @ state[:3, :3]
        new[:3, 3] = step @ (state[:3, 3] - pivot) + pivot + extent * params[3:]
        state = new
    return best


def depth_support(depth, confidence, mesh_depth, support, scale, offset, tolerance):
    if not support.any():
        raise ValueError(
            "No overlap between the second source silhouette and projected scan"
        )
    cutoff = float(np.quantile(confidence[support], 0.1))
    consistent = (depth > 0) & (
        np.abs(mesh_depth - (scale * depth + offset)) <= tolerance
    )
    return (
        support & consistent & (confidence >= cutoff),
        int((support & ~consistent).sum()),
        cutoff,
    )


def registered_view(
    prediction, paths, points, faces, anchor_k, masks, refine=False, shared_lens=False
):
    size = len(masks[0])
    with np.load(prediction, allow_pickle=False) as p:
        if list(p["image_sha256"]) != [
            hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
        ]:
            raise ValueError(
                "Prediction does not correspond to the ordered source photographs"
            )
        depth = np.asarray(p["depth"])
        conf = np.asarray(p["depth_conf"])
        ks = p["intrinsics"].astype(float)
        extr = p["extrinsics"].astype(float)
    if (
        depth.ndim != 3
        or depth.shape[0] != 2
        or depth.shape[1] != depth.shape[2]
        or conf.shape != depth.shape
    ):
        raise ValueError("Expected two square DA3 depth and confidence maps")
    if ks.shape != (2, 3, 3) or extr.shape not in ((2, 3, 4), (2, 4, 4)):
        raise ValueError("Invalid DA3 camera matrices")
    if not all(np.isfinite(x).all() for x in (depth, conf, ks, extr)):
        raise ValueError("Nonfinite DA3 output")
    if extr.shape[1] == 3:
        extr = np.concatenate(
            (extr, np.tile([[[0.0, 0.0, 0.0, 1.0]]], (2, 1, 1))), axis=1
        )

    def resize(v):
        return np.asarray(
            Image.fromarray(v.astype("float32")).resize(
                (size, size), Image.Resampling.BILINEAR
            )
        ).ravel()

    d0, d1 = map(resize, depth)
    confidence = resize(conf[1])
    _, _, z0 = render(points, faces, np.eye(4), anchor_k, size)
    valid = binary_erosion(masks[0], iterations=2).ravel() & (z0 > 0) & (d0 > 0)
    if valid.sum() < 32:
        raise ValueError("Insufficient first-view depth to establish scale")
    scale = float(np.median(z0[valid] / d0[valid]))
    extent = float(np.ptp(points, axis=0).max())
    err0 = np.abs(z0[valid] - scale * d0[valid])
    tolerance = float(np.clip(3 * np.median(err0), 0.025 * extent, 0.10 * extent))
    pose = extr[1] @ np.linalg.inv(extr[0])
    pose[:3, 3] *= scale
    # DA3 intrinsics use image-centred pixel coordinates. The Flint raster uses integer pixel centres.
    k = ks[1].copy()
    k[:2, 2] -= 0.5
    k = scaled_k(k, size / depth.shape[1])
    if shared_lens:
        k = anchor_k.copy()
    raw = pose.copy()
    if refine:
        pose = refine_pose(points, faces, pose, k, masks[1])
    owner, bary, z = render(points, faces, pose, k, size)
    support = (owner >= 0) & masks[1].ravel()
    # Refining the translation changes the target depth origin. Estimate one
    # offset on the eroded source silhouette, preserving local depth differences.
    interior = binary_erosion(masks[1], iterations=3).ravel() & support & (d1 > 0)
    if refine and interior.sum() < 32:
        raise ValueError("Insufficient interior support to align refined depth")
    offset = float(np.median(z[interior] - scale * d1[interior])) if refine else 0.0
    accept, rejected, confidence_cut = depth_support(
        d1, confidence, z, support, scale, offset, tolerance
    )
    return (
        owner,
        bary,
        accept,
        dict(
            transform=pose.tolist(),
            raw_transform=raw.tolist(),
            intrinsics=k.tolist(),
            target_depth_offset=offset,
            depth_scale=scale,
            depth_tolerance=tolerance,
            scan_extent=extent,
            anchor_depth_median_error=float(np.median(err0)),
            silhouette_pixels=int(support.sum()),
            depth_rejected=rejected,
            accepted_pixels=int(accept.sum()),
            confidence_threshold=confidence_cut,
            refined=refine,
            shared_lens=shared_lens,
        ),
    )
