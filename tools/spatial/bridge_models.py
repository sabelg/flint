"""Bridge two COLMAP models that share matches but no jointly triangulated points.

Photographs of model A are located inside model B by PnP against B's points
(through verified feature matches). Each such photograph then has a pose in both
frames, which fixes rotation and translation between the models. Relative scale
comes from fitting each model's camera centres to GPS. The result is a pose-only
text model in A's frame, to be re-triangulated and bundle-adjusted jointly so
the final geometry rests on tie points rather than on GPS.

Usage: bridge_models.py <db> <modelA txt> <modelB txt> <manifest.json> <out txt> <report.json>
"""

import json
import sqlite3
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from merge_models import qvec2rot, rot2qvec, umeyama  # noqa: E402


def read(folder):
    folder = Path(folder)
    lines = [l for l in (folder / "images.txt").read_text().splitlines() if not l.startswith("#")]
    images = {}
    for head, pts in zip(lines[0::2], lines[1::2]):
        f = head.split()
        v = np.array(pts.split(), float).reshape(-1, 3) if pts.strip() else np.zeros((0, 3))
        images[int(f[0])] = dict(
            R=qvec2rot(np.array(f[1:5], float)), t=np.array(f[5:8], float), camera=int(f[8]), name=f[9],
            xy=v[:, :2], ids=v[:, 2].astype(np.int64),
        )
    points = {}
    for line in (folder / "points3D.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            f = line.split()
            points[int(f[0])] = np.array(f[1:4], float)
    cams = {}
    for line in (folder / "cameras.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            f = line.split()
            cams[int(f[0])] = (line, np.array(f[4:], float))
    return images, points, cams


def gps_scale(images, gps):
    """Metres per model unit, from camera centres against GPS east/north/up."""
    c, g = [], []
    for im in images.values():
        key = Path(im["name"]).name
        if key in gps:
            c.append(-im["R"].T @ im["t"])
            g.append(gps[key])
    s, R, t = umeyama(np.array(c), np.array(g))
    res = np.linalg.norm((s * (R @ np.array(c).T)).T + t - np.array(g), axis=1)
    return s, float(np.sqrt((res**2).mean())), len(c)


def main():
    db, a_dir, b_dir, manifest, out, report_path = sys.argv[1:7]
    A, B = read(a_dir), read(b_dir)
    rows = json.loads(Path(manifest).read_text())["photographs"]
    gps = {r["file"]: [r["east_m"], r["north_m"], r["gps_alt_m"]] for r in rows if r.get("east_m") is not None}
    ga, rms_a, na = gps_scale(A[0], gps)
    gb, rms_b, nb = gps_scale(B[0], gps)
    s = gb / ga

    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    obs = {}
    for pair_id, n, blob in con.execute("select pair_id, rows, data from two_view_geometries where rows>0"):
        i2 = pair_id % 2147483647
        i1 = (pair_id - i2) // 2147483647
        m = np.frombuffer(blob, np.uint32).reshape(n, 2)
        for ia, ib, ca, cb in ((i1, i2, 0, 1), (i2, i1, 1, 0)):
            if ia in A[0] and ib in B[0]:
                ids = B[0][ib]["ids"][m[:, cb]]
                keep = ids >= 0
                for k, pid in zip(m[keep, ca], ids[keep]):
                    if pid in B[1]:
                        obs.setdefault(ia, {})[int(k)] = B[1][pid]
    located = []
    for ia, found in obs.items():
        if len(found) < 30:
            continue
        im = A[0][ia]
        p = A[2][im["camera"]][1]
        K = np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1]])
        xy = np.array([im["xy"][k] for k in found])
        X = np.array(list(found.values()))
        ok, rvec, tvec, inl = cv2.solvePnPRansac(X, xy, K, p[4:8], reprojectionError=4.0, iterationsCount=5000, confidence=0.9999)
        if not ok or inl is None or len(inl) < 25:
            continue
        Rab = cv2.Rodrigues(rvec)[0]
        located.append(dict(name=im["name"], inliers=int(len(inl)), candidates=len(found),
                            Rs=im["R"].T @ Rab, Ca=-im["R"].T @ im["t"], Cb=-Rab.T @ tvec.ravel()))
    if not located:
        raise SystemExit("No photograph of model A could be located in model B")
    # Rotation: chordal mean weighted by inliers, projected back to a rotation.
    w = np.array([l["inliers"] for l in located], float)
    M = sum(wi * l["Rs"] for wi, l in zip(w, located))
    U, _, Vt = np.linalg.svd(M)
    Rs = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    ts = np.array([l["Ca"] - s * Rs @ l["Cb"] for l in located])
    t = (ts * w[:, None]).sum(0) / w.sum()
    spread = np.linalg.norm(ts - t, axis=1) * ga
    angles = [float(np.degrees(np.arccos(np.clip((np.trace(Rs.T @ l["Rs"]) - 1) / 2, -1, 1)))) for l in located]

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cameras.txt").write_text("\n".join(c[0] for c in {**B[2], **A[2]}.values()) + "\n")
    (out / "points3D.txt").write_text("")
    merged = [(i, rot2qvec(im["R"]), im["t"], im["camera"], im["name"]) for i, im in A[0].items()]
    for i, im in B[0].items():
        if i not in A[0]:
            Rn = im["R"] @ Rs.T
            merged.append((i, rot2qvec(Rn), s * im["t"] - Rn @ t, im["camera"], im["name"]))
    with (out / "images.txt").open("w") as f:
        for i, q, tt, cam, name in sorted(merged, key=lambda r: r[0]):
            f.write(f"{i} {' '.join(repr(float(v)) for v in q)} {' '.join(repr(float(v)) for v in tt)} {cam} {name}\n\n")
    report = {
        "method": "PnP of model-A photographs against model-B points; scale from GPS; to be refined by joint bundle adjustment",
        "metres_per_unit": {"A": ga, "B": gb},
        "gps_fit_rms_m": {"A": rms_a, "B": rms_b},
        "gps_cameras": {"A": na, "B": nb},
        "scale_b_to_a": s,
        "bridging_photographs": [
            {"name": l["name"], "pnp_inliers": l["inliers"], "candidates": l["candidates"],
             "rotation_disagreement_deg": a, "translation_disagreement_m": float(d)}
            for l, a, d in zip(located, angles, spread)
        ],
        "cameras_in_merged_model": len(merged),
    }
    Path(report_path).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
