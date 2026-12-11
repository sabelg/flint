"""Geometry correspondence and capture planning for registered material observations."""

import numpy as np
from scipy.spatial import cKDTree


def match_components(atlas, original, obs):
    """Assign sparsely seen pieces to compatible observed instances of the same shape."""
    known, color, mr = obs
    parts = {}
    component_faces = atlas.component_faces()
    for label in np.unique(original[atlas.surface]):
        pixels = np.flatnonzero(original == label)
        faces = np.flatnonzero(component_faces == label)
        vertices = np.unique(
            atlas.vertices[atlas.faces[faces]].reshape(-1, 3).round(5), axis=0
        )
        # PCA alignment handles rotated repeat instances. Sign ambiguity permits
        # either handedness. Symmetric eigenspaces can still be ambiguous.
        vertices -= vertices.mean(0)
        _, axes = np.linalg.eigh(vertices.T @ vertices)
        vertices = vertices @ axes
        size = np.ptp(vertices, axis=0)
        seen = pixels[known[pixels]]
        finish = (
            np.median(np.column_stack((color[seen, :3], mr[seen, 1:3])), axis=0)
            if len(seen)
            else None
        )
        parts[int(label)] = (
            pixels,
            vertices,
            size,
            len(seen),
            finish,
            cKDTree(vertices),
        )
    labels = original.copy()
    decisions = []
    for label, (pixels, vertices, extent, count, finish, tree) in parts.items():
        # Anchors stay independent. Avoid propagating through inferred matches.
        if count >= 24:
            continue
        matches = []
        for donor, (_, v, size, seeds, sample, other) in parts.items():
            if (
                donor == label
                or seeds < max(24, 2 * count)
                or max(len(v), len(vertices)) > 1.08 * min(len(v), len(vertices))
            ):
                continue
            scale = max(extent.max(), size.max(), 1e-6)
            if np.max(np.abs(extent - size)) > 0.035 * scale:
                continue
            if count >= 8 and np.max(np.abs(finish - sample)) > 24:
                continue
            for orientation in range(8):
                flip = np.array(
                    [(-1 if orientation & (1 << k) else 1) for k in range(3)]
                )
                distances = np.r_[
                    other.query(vertices * flip)[0], tree.query(v * flip)[0]
                ]
                error = float(np.quantile(distances, 0.95) / scale)
                if error < 0.035:
                    matches.append((error, donor, orientation))
        if not matches:
            decisions.append(
                dict(component=label, observed=count, status="no supported match")
            )
            continue
        matches.sort(key=lambda item: item[0])
        err, donor, orientation = matches[0]
        peers = [p for e, p, _ in matches if e <= err + 0.01]
        finishes = np.stack([parts[p][4] for p in peers])
        if np.ptp(finishes, axis=0).max() > 24:
            decisions.append(
                dict(component=label, observed=count, status="ambiguous finish")
            )
            continue
        labels[pixels] = donor
        decisions.append(
            dict(
                component=label,
                donor=donor,
                observed=count,
                donor_observed=parts[donor][3],
                shape_error=err,
                principal_axis_sign_mask=orientation,
                status="shape and finish" if count >= 8 else "shape only",
            )
        )
    return labels, decisions


def symmetry_plane(points):
    """Fit a near-front/back reflection plane to geometry in the camera frame."""
    from scipy.optimize import minimize

    occupied = np.unique(np.rint(points * 90).astype(int), axis=0) / 90
    tree = cKDTree(occupied)
    sample = occupied[:: max(1, len(occupied) // 3000)]

    def plane(params):
        return np.array([*params[:2], 1]) / np.sqrt(1 + np.dot(params[:2], params[:2]))

    def cost(params):
        normal = plane(params)
        mirrored = sample - 2 * (sample @ normal - params[2])[:, None] * normal
        distances = tree.query(mirrored)[0]
        return np.minimum(distances, 0.05).mean()

    initial = np.zeros(3)
    fit = minimize(
        cost,
        initial,
        method="Powell",
        bounds=[(-0.25, 0.25), (-0.25, 0.25), (-0.06, 0.06)],
        options={"xtol": 0.0005, "ftol": 0.001},
    )
    params = fit.x if fit.success and fit.fun < 0.95 * cost(initial) else initial
    return plane(params), params[2]


def reflected_color(points, normals, labels, known, rgb, output, provenance=None):
    """Transfer across the source-frame Z symmetry plane when observed overlap agrees."""
    normal = normals.astype(float) / 127.5 - 1
    plane, offset = symmetry_plane(points[labels != 0])
    evidence = {}
    for label in np.unique(labels[labels != 0]):
        ids = np.flatnonzero(labels == label)
        seeds = ids[known[ids]]
        if len(seeds) < 64:
            continue
        # Keep small recorded features across sub-texel sampling holes before
        # attempting a more distant correspondence on the opposite side.
        hidden = ids[~known[ids]]
        distance, near = cKDTree(points[seeds]).query(points[hidden])
        adjacent = seeds[near]
        local = (distance < 0.008) & ((normal[hidden] * normal[adjacent]).sum(1) > 0.96)
        output[hidden[local], :3] = rgb[adjacent[local], :3]
        locally_filled = hidden[local]
        if provenance is not None:
            provenance[locally_filled] = 4
        evidence[str(label)] = dict(local_texels=len(locally_filled), transferred=0)
        # Compare separated opposite sides. Points on the plane cannot validate symmetry.
        ids = ids[np.abs(points[ids] @ plane - offset) > 0.025]
        if not len(ids):
            continue
        signed = points[ids] @ plane - offset
        mirrored = points[ids] - 2 * signed[:, None] * plane
        mirrored_normals = normal[ids] - 2 * (normal[ids] @ plane)[:, None] * plane
        # A curved or slightly asymmetric surface can move in depth without
        # shifting a painted feature along its silhouette. Search in-plane first
        # and verify depth and normal agreement on the actual opposite side.
        tangent = np.cross(plane, [0, 1, 0])
        tangent /= np.linalg.norm(tangent)
        basis = np.stack([tangent, np.cross(plane, tangent)], axis=1)
        seed_depth = points[seeds] @ plane - offset
        donors = np.zeros(len(ids), dtype=int)
        close = np.zeros(len(ids), dtype=bool)
        for sign in (-1, 1):
            side = seeds[seed_depth * sign > 0.025]
            take = signed * sign < -0.025
            if not len(side) or not take.any():
                continue
            distances, nearest = cKDTree(points[side] @ basis).query(
                mirrored[take] @ basis
            )
            hits = side[nearest]
            donors[take] = hits
            close[take] = (
                (distances < 0.008)
                & (np.abs((mirrored[take] - points[hits]) @ plane) < 0.055)
                & ((mirrored_normals[take] * normal[hits]).sum(1) > 0.88)
            )
        check = close & known[ids]
        # Require a physical span of overlap and enough independently located pairs.
        cells = np.unique(np.floor(points[ids[check]] * 64).astype(int), axis=0)
        error = np.abs(rgb[ids[check], :3].astype(float) - rgb[donors[check], :3])
        validated = (
            len(cells) >= 16
            and float(error.mean()) <= 8
            and float(np.quantile(error, 0.9)) <= 20
        )
        target = close & ~known[ids] & validated & ~np.isin(ids, locally_filled)
        output[ids[target], :3] = rgb[donors[target], :3]
        if provenance is not None:
            provenance[ids[target]] = 3
        evidence[str(label)].update(
            overlap_cells=len(cells),
            overlap_mae=float(error.mean()) if error.size else None,
            transferred=int(target.sum()),
        )
    return evidence


def suggest_camera(atlas, labels, known):
    """Return an evidence map and the azimuth exposing the most weakly supported texels."""
    confidence = np.zeros(len(labels), dtype="uint8")
    for label in np.unique(labels[atlas.surface]):
        seeds = np.flatnonzero((labels == label) & known)
        hidden = np.flatnonzero((labels == label) & ~known)
        if len(seeds) and len(hidden):
            distance = cKDTree(atlas.xyz[seeds]).query(atlas.xyz[hidden])[0]
            confidence[hidden] = np.rint(224 * np.exp(-distance / 0.12)).astype("uint8")
    confidence[known] = 255
    return confidence, rank_cameras(
        atlas, known, 1 - confidence.astype(float) / 255, min(512, 2 * atlas.size)
    )


def rank_cameras(atlas, known, uncertainty, size=1024):
    views = []
    for angle in range(0, 360, 30):
        revealed = np.flatnonzero(atlas.camera_mask(angle, size) & ~known)
        views.append(
            dict(
                azimuth=angle,
                new_texels=len(revealed),
                gain=float(uncertainty[revealed].sum()),
            )
        )
    best = max(views, key=lambda entry: entry["gain"])
    return dict(azimuth=best["azimuth"] if best["gain"] else None, candidates=views)
