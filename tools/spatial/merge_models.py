"""Align one COLMAP text model to another through shared feature matches.

The two models share no photographs, so they cannot be merged on common cameras.
Instead, verified feature matches between a photograph of model A and one of
model B are used: where both features are triangulated, the pair gives a 3D-3D
correspondence. A RANSAC similarity is fitted and model B's cameras are moved
into A's frame. Output is a pose-only text model for `colmap point_triangulator`.

Usage: merge_models.py <db> <modelA txt> <modelB txt> <out txt> [report.json]
"""

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np


def qvec2rot(q):
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
            [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
            [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
        ]
    )


def rot2qvec(R):
    R = np.asarray(R).T  # the expression below follows COLMAP's column-major naming
    k = np.array(
        [
            [R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0],
            [R[1, 0] + R[0, 1], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
            [R[2, 0] + R[0, 2], R[2, 1] + R[1, 2], R[2, 2] - R[0, 0] - R[1, 1], 0],
            [R[1, 2] - R[2, 1], R[2, 0] - R[0, 2], R[0, 1] - R[1, 0], R[0, 0] + R[1, 1] + R[2, 2]],
        ]
    ) / 3
    vals, vecs = np.linalg.eigh(k)
    q = vecs[[3, 0, 1, 2], np.argmax(vals)]
    return q if q[0] >= 0 else -q


def read_model(folder):
    folder = Path(folder)
    images, lines = {}, [l for l in (folder / "images.txt").read_text().splitlines() if not l.startswith("#")]
    for head, pts in zip(lines[0::2], lines[1::2]):
        f = head.split()
        ids = np.array(pts.split()[2::3], dtype=np.int64) if pts.strip() else np.zeros(0, np.int64)
        images[int(f[0])] = {
            "q": np.array(f[1:5], float),
            "t": np.array(f[5:8], float),
            "camera": int(f[8]),
            "name": f[9],
            "point_ids": ids,
        }
    points = {}
    for line in (folder / "points3D.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            f = line.split()
            points[int(f[0])] = np.array(f[1:4], float)
    cameras = [l for l in (folder / "cameras.txt").read_text().splitlines() if l and not l.startswith("#")]
    return images, points, cameras


def umeyama(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / a.var(0).sum()
    return s, R, mu_d - s * R @ mu_s


def correspondences(db, A, B):
    """3D points of B and of A joined by verified matches between their photographs."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    src, dst, pairs = [], [], {}
    for pair_id, rows, blob in con.execute("select pair_id, rows, data from two_view_geometries where rows>0"):
        i2 = pair_id % 2147483647
        i1 = (pair_id - i2) // 2147483647
        if i1 in B[0] and i2 in A[0]:
            ia, ib, col_a, col_b = i2, i1, 1, 0
        elif i1 in A[0] and i2 in B[0]:
            ia, ib, col_a, col_b = i1, i2, 0, 1
        else:
            continue
        m = np.frombuffer(blob, np.uint32).reshape(rows, 2)
        pa = A[0][ia]["point_ids"][m[:, col_a]]
        pb = B[0][ib]["point_ids"][m[:, col_b]]
        ok = (pa >= 0) & (pb >= 0)
        for x, y in zip(pa[ok], pb[ok]):
            if x in A[1] and y in B[1]:
                dst.append(A[1][x])
                src.append(B[1][y])
                key = f"{A[0][ia]['name']}|{B[0][ib]['name']}"
                pairs[key] = pairs.get(key, 0) + 1
    return np.array(src), np.array(dst), pairs


def main():
    db, a_dir, b_dir, out = sys.argv[1:5]
    A, B = read_model(a_dir), read_model(b_dir)
    src, dst, pairs = correspondences(db, A, B)
    # Deduplicate identical correspondences seen through several photo pairs.
    both = np.unique(np.hstack([src, dst]).round(6), axis=0)
    src, dst = both[:, :3], both[:, 3:]
    extent = np.linalg.norm(np.percentile(dst, 95, 0) - np.percentile(dst, 5, 0))
    threshold = 0.01 * extent
    rng, best = np.random.default_rng(7), None
    for _ in range(5000):
        pick = rng.choice(len(src), 3, replace=False)
        try:
            s, R, t = umeyama(src[pick], dst[pick])
        except np.linalg.LinAlgError:
            continue
        if not np.isfinite(s) or s <= 0:
            continue
        err = np.linalg.norm((s * (R @ src.T)).T + t - dst, axis=1)
        inl = err < threshold
        if best is None or inl.sum() > best.sum():
            best = inl
    s, R, t = umeyama(src[best], dst[best])
    err = np.linalg.norm((s * (R @ src[best].T)).T + t - dst[best], axis=1)
    report = {
        "correspondences": int(len(src)),
        "inliers": int(best.sum()),
        "threshold_model_units": float(threshold),
        "inlier_rms_model_units": float(np.sqrt((err**2).mean())),
        "inlier_rms_fraction_of_extent": float(np.sqrt((err**2).mean()) / extent),
        "scale_b_to_a": float(s),
        "photo_pairs": dict(sorted(pairs.items(), key=lambda kv: -kv[1])[:12]),
    }
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cameras = {c.split()[0]: c for c in A[2] + B[2]}
    (out / "cameras.txt").write_text("\n".join(cameras.values()) + "\n")
    (out / "points3D.txt").write_text("")
    rows = []
    for ident, im in A[0].items():
        rows.append((ident, im["q"], im["t"], im["camera"], im["name"]))
    for ident, im in B[0].items():
        if ident in A[0]:
            continue
        Rn = qvec2rot(im["q"]) @ R.T
        rows.append((ident, rot2qvec(Rn), s * im["t"] - Rn @ t, im["camera"], im["name"]))
    with (out / "images.txt").open("w") as f:
        for ident, q, tt, cam, name in sorted(rows):
            f.write(f"{ident} {' '.join(repr(float(v)) for v in q)} {' '.join(repr(float(v)) for v in tt)} {cam} {name}\n\n")
    report["cameras_in_merged_model"] = len(rows)
    if len(sys.argv) > 5:
        Path(sys.argv[5]).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
