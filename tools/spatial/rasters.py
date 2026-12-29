"""Surface model, terrain model with provenance, and orthophoto from a dense cloud.

Inputs are a fused COLMAP cloud in a local east/north/up metric frame and the
undistorted workspace it came from. Outputs are float32/uint8 .npy grids plus
a JSON description; row 0 is the northern edge.

Terrain provenance per cell:
  1 observed      ground seen directly in the dense cloud
  2 interpolated  small gap or the footprint of a low object, filled from ground around it
  3 inferred      under large canopies or structures, filled from ground farther away
  0 unavailable   no data within reach

Usage: rasters.py <dense workspace> <out> [--cell 0.05] [--ortho-cell 0.02]
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage


def read_ply(path):
    with open(path, "rb") as f:
        header, props = b"", []
        while not header.endswith(b"end_header\n"):
            line = f.readline()
            header += line
            parts = line.split()
            if parts[:1] == [b"element"] and parts[1] == b"vertex":
                count = int(parts[2])
            if parts[:1] == [b"property"]:
                props.append((parts[2].decode(), {b"float": "<f4", b"uchar": "u1", b"double": "<f8"}[parts[1]]))
        data = np.fromfile(f, dtype=np.dtype(props), count=count)
    xyz = np.column_stack([data["x"], data["y"], data["z"]]).astype(np.float32)
    rgb = np.column_stack([data["red"], data["green"], data["blue"]])
    return xyz, rgb


def read_cameras(workspace):
    """Pinhole cameras of the undistorted workspace: name -> K, R, t, size."""
    sparse = Path(workspace) / "sparse"
    import struct

    cams = {}
    with open(sparse / "cameras.bin", "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            cid, model, w, h = struct.unpack("<iiQQ", f.read(24))
            if model != 1:
                raise ValueError("Expected PINHOLE cameras in the undistorted workspace")
            cams[cid] = (w, h, struct.unpack("<4d", f.read(32)))
    out = {}
    with open(sparse / "images.bin", "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            f.read(4)
            q = np.array(struct.unpack("<4d", f.read(32)))
            t = np.array(struct.unpack("<3d", f.read(24)))
            cid = struct.unpack("<i", f.read(4))[0]
            name = b""
            while (c := f.read(1)) != b"\0":
                name += c
            f.read(24 * struct.unpack("<Q", f.read(8))[0])
            w, x, y, z = q
            R = np.array(
                [
                    [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
                    [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
                    [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
                ]
            )
            width, height, (fx, fy, cx, cy) = cams[cid]
            out[name.decode()] = dict(
                K=np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), R=R, t=t, width=width, height=height,
                centre=-R.T @ t, down=float(-(R.T @ np.array([0, 0, 1.0]))[2]),
            )
    return out


def fill(grid, valid, reach):
    """Fill invalid cells from the nearest valid cell within `reach` cells; return grid and distance."""
    dist, (iy, ix) = ndimage.distance_transform_edt(~valid, return_indices=True)
    out = grid[iy, ix]
    out[dist > reach] = np.nan
    return out, dist


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("workspace")
    parser.add_argument("out")
    parser.add_argument("--cell", type=float, default=0.05)
    parser.add_argument("--ortho-cell", type=float, default=0.02)
    parser.add_argument("--margin", type=float, default=2.0)
    opts = parser.parse_args()
    ws, out = Path(opts.workspace), Path(opts.out)
    out.mkdir(parents=True, exist_ok=True)
    xyz, rgb = read_ply(ws / "fused.ply")
    cams = read_cameras(ws)

    # Region: where the cloud is dense. Coarse 1 m occupancy, largest connected block.
    lo, hi = np.percentile(xyz[:, :2], 0.5, 0), np.percentile(xyz[:, :2], 99.5, 0)
    coarse, _, _ = np.histogram2d(xyz[:, 0], xyz[:, 1], bins=[np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1)])
    block = ndimage.binary_closing(coarse >= 20, iterations=2)
    labels, n = ndimage.label(block)
    if n == 0:
        raise SystemExit("The dense cloud has no populated region")
    main_block = labels == (np.bincount(labels.ravel())[1:].argmax() + 1)
    xs, ys = np.where(main_block)
    west, east = lo[0] + xs.min() - opts.margin, lo[0] + xs.max() + 1 + opts.margin
    south, north = lo[1] + ys.min() - opts.margin, lo[1] + ys.max() + 1 + opts.margin
    cell = opts.cell
    W, H = int(np.ceil((east - west) / cell)), int(np.ceil((north - south) / cell))

    keep = (xyz[:, 0] >= west) & (xyz[:, 0] < east) & (xyz[:, 1] >= south) & (xyz[:, 1] < north)
    xyz, rgb = xyz[keep], rgb[keep]
    col = ((xyz[:, 0] - west) / cell).astype(np.int32)
    row = ((north - xyz[:, 1]) / cell).astype(np.int32).clip(0, H - 1)
    flat = row * W + col
    order = np.argsort(xyz[:, 2], kind="stable")  # ascending, so the last write per cell is the top point
    dsm = np.full(H * W, np.nan, np.float32)
    dsm[flat[order]] = xyz[order, 2]
    low = np.full(H * W, np.nan, np.float32)
    low[flat[order[::-1]]] = xyz[order[::-1], 2]
    colour = np.zeros((H * W, 3), np.uint8)
    colour[flat[order]] = rgb[order]
    count = np.bincount(flat, minlength=H * W).reshape(H, W)
    dsm, low, colour = dsm.reshape(H, W), low.reshape(H, W), colour.reshape(H, W, 3)
    have = count > 0

    # Vegetation index on the point colours (excess green), used to keep plants out of the ground set.
    c = colour.astype(np.float32)
    total = c.sum(2) + 1e-3
    exg = (2 * c[..., 1] - c[..., 0] - c[..., 2]) / total
    green = have & (exg > 0.10)

    # Ground: lowest point per cell, not green, and close to a robust local floor.
    filled_low, _ = fill(low.copy(), have, 40)
    step = max(1, int(round(0.25 / cell)))
    small = filled_low[::step, ::step]
    # Morphological opening over 3 m: removes saplings and clutter but follows the slope.
    size = int(round(3 / (cell * step))) | 1
    floor = ndimage.grey_opening(ndimage.median_filter(np.nan_to_num(small, nan=np.nanmedian(small)), 3), size=size)
    floor = cv2.resize(floor, (W, H), interpolation=cv2.INTER_LINEAR)
    above = low - floor
    ground = have & ~green & (above < 0.18)
    ground &= ~ndimage.binary_dilation(green, iterations=max(1, int(round(0.10 / cell))))

    dtm = np.where(ground, low, np.nan).astype(np.float32)
    dtm_filled, dist = fill(dtm.copy(), ground, int(round(15 / cell)))
    # Smooth only the filled cells so observed ground keeps its measured heights.
    smooth = ndimage.gaussian_filter(np.nan_to_num(dtm_filled, nan=float(np.nanmedian(dtm_filled))), 0.5 / cell)
    dtm_out = np.where(ground, low, smooth).astype(np.float32)
    dtm_out[np.isnan(dtm_filled)] = np.nan
    provenance = np.zeros((H, W), np.uint8)
    provenance[ground] = 1
    provenance[~ground & (dist <= 1.0 / cell) & ~np.isnan(dtm_filled)] = 2
    provenance[~ground & (dist > 1.0 / cell) & ~np.isnan(dtm_filled)] = 3
    # Outside the populated block nothing is claimed.
    region = cv2.resize(main_block.T[::-1].astype(np.uint8), None, fx=1 / cell, fy=1 / cell, interpolation=cv2.INTER_NEAREST)
    reg = np.zeros((H, W), bool)
    oy, ox = int(round(opts.margin / cell)), int(round(opts.margin / cell))
    hh, ww = min(region.shape[0], H - oy), min(region.shape[1], W - ox)
    reg[oy : oy + hh, ox : ox + ww] = region[:hh, :ww] > 0
    reg = ndimage.binary_dilation(reg, iterations=int(round(1 / cell)))
    provenance[~reg] = 0
    dtm_out[~reg] = np.nan

    dsm_filled, _ = fill(dsm.copy(), have, int(round(0.5 / cell)))
    height = (dsm_filled - dtm_out).astype(np.float32)

    # Orthophoto: sample undistorted nadir photographs on the surface model, highest first so that
    # closer photographs overwrite; a photograph only paints cells seen within 36 degrees of vertical.
    oc = opts.ortho_cell
    OW, OH = int(np.ceil((east - west) / oc)), int(np.ceil((north - south) / oc))
    surface = cv2.resize(np.nan_to_num(dsm_filled, nan=float(np.nanmedian(dsm_filled))), (OW, OH), interpolation=cv2.INTER_LINEAR)
    ortho = np.zeros((OH, OW, 3), np.uint8)
    source = np.zeros((OH, OW), np.uint8)
    nadir = sorted((c for c in cams.items() if c[1]["down"] > 0.9), key=lambda kv: -kv[1]["centre"][2])
    names = [""]
    for name, cam in nadir:
        image = cv2.imread(str(ws / "images" / name))
        if image is None:
            continue
        cx, cy, cz = cam["centre"]
        ground_z = float(np.nanmedian(dsm_filled))
        reach = (cz - ground_z) * np.tan(np.radians(48))
        c0, c1 = int((cx - reach - west) / oc), int((cx + reach - west) / oc) + 1
        r0, r1 = int((north - cy - reach) / oc), int((north - cy + reach) / oc) + 1
        c0, c1, r0, r1 = max(c0, 0), min(c1, OW), max(r0, 0), min(r1, OH)
        if c0 >= c1 or r0 >= r1:
            continue
        gx = west + (np.arange(c0, c1) + 0.5) * oc
        gy = north - (np.arange(r0, r1) + 0.5) * oc
        X, Y = np.meshgrid(gx, gy)
        Z = surface[r0:r1, c0:c1]
        P = np.stack([X, Y, Z], -1) @ cam["R"].T + cam["t"]
        u = (cam["K"][0, 0] * P[..., 0] / P[..., 2] + cam["K"][0, 2]).astype(np.float32)
        v = (cam["K"][1, 1] * P[..., 1] / P[..., 2] + cam["K"][1, 2]).astype(np.float32)
        inside = (P[..., 2] > 0) & (u >= 1) & (v >= 1) & (u < cam["width"] - 2) & (v < cam["height"] - 2)
        inside &= (X - cx) ** 2 + (Y - cy) ** 2 < ((cz - Z) * np.tan(np.radians(36))) ** 2
        sample = cv2.remap(image, u, v, cv2.INTER_LINEAR)
        # Exposure differs between photographs: match each one to what is already painted beneath it.
        overlap = inside & (source[r0:r1, c0:c1] > 0)
        if overlap.sum() > 5000:
            under = ortho[r0:r1, c0:c1][overlap][::7].astype(np.float32).mean()
            over = sample[overlap][::7].astype(np.float32).mean()
            gain = float(np.clip(under / max(over, 1.0), 0.6, 1.7))  # brightness only; colour balance is kept
            sample = np.clip(sample.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        ortho[r0:r1, c0:c1][inside] = sample[inside]
        names.append(name)
        source[r0:r1, c0:c1][inside] = len(names) - 1
    reg_o = cv2.resize(reg.astype(np.uint8), (OW, OH), interpolation=cv2.INTER_NEAREST) > 0
    ortho[~reg_o] = 0
    source[~reg_o] = 0

    np.save(out / "dsm.npy", dsm_filled.astype(np.float32))
    np.save(out / "dtm.npy", dtm_out)
    np.save(out / "height.npy", height)
    np.save(out / "provenance.npy", provenance)
    np.save(out / "count.npy", count.astype(np.uint16))
    np.save(out / "ortho_source.npy", source)
    cv2.imwrite(str(out / "ortho.png"), ortho)
    cv2.imwrite(str(out / "ortho_points.png"), cv2.cvtColor(colour, cv2.COLOR_RGB2BGR))
    valid = reg & ~np.isnan(dtm_out)
    meta = {
        "frame": "local east/north/up, metres; origin at the mean camera GPS position of the capture",
        "west": float(west), "north": float(north), "east": float(east), "south": float(south),
        "cell": cell, "width": W, "height": H,
        "ortho_cell": oc, "ortho_width": OW, "ortho_height": OH,
        "ortho_photographs": names,
        "points_used": int(len(xyz)),
        "area_m2": {
            "mapped": float(reg.sum() * cell * cell),
            "observed_ground": float((provenance == 1).sum() * cell * cell),
            "interpolated_ground": float((provenance == 2).sum() * cell * cell),
            "inferred_ground": float((provenance == 3).sum() * cell * cell),
        },
        "elevation_range_m": [float(np.nanmin(dtm_out[valid])), float(np.nanmax(dtm_out[valid]))],
        "median_points_per_cell": float(np.median(count[reg & have])),
        "ortho_coverage": float((source > 0).sum() / max(1, reg_o.sum())),
    }
    (out / "rasters.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
