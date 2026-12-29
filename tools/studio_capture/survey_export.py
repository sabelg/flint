"""Read the analysis cache, never a Studio design or generated scene."""

import json
import struct
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform

from cartography import isolines


def read(path):
    with path.open("rb") as f:
        length = int.from_bytes(f.read(4), "little")
        info = json.loads(f.read(length))
    shape = (info["height"], info["width"])
    n = shape[0] * shape[1]
    return info, [
        np.memmap(path, dtype=fmt, mode="r", offset=4 + length + n * i, shape=shape)
        for i, fmt in [
            (0, "<f4"),
            (4, "<f4"),
            (8, "<f4"),
            (12, "<u2"),
            (14, "u1"),
            (15, "u1"),
        ]
    ]


def contours(path, grid, origin, step):
    if path.is_file():
        arr = np.fromfile(path, dtype="<f4")
        i = 0
        while i < len(arr):
            level, count = arr[i : i + 2]
            end = i + 2 + 2 * int(count)
            if count < 2 or end > len(arr):
                raise ValueError("Invalid isoline")
            if abs(float(level) - round(float(level) / step) * step) <= max(
                1e-6, abs(float(np.spacing(level)))
            ):
                xy = arr[i + 2 : end].astype(float).reshape(-1, 2)
                yield float(level), xy[:, 0] + origin[0], origin[1] - xy[:, 1]
            i = end
    else:
        z, m = grid
        if (np.nanmax(z) - np.nanmin(z)) / step > 620:
            raise ValueError("Too many levels. Increase contour spacing.")
        yield from isolines(z, m, step)


def generate(grid, meta, lines, step, kind, out):
    info, (z, slope, area, counts, flags, direction) = read(grid)
    crs = info["crs"]
    m = from_origin(info["left"], info["top"], info["dx"], info["dy"])
    mode = info["mode"]
    origin = meta["origin"]
    if kind in {"lines", "geojson", "dxf", "csv"}:
        total = 0
        with out.open("xb") as f:
            if kind == "geojson":
                f.write(b'{"type":"FeatureCollection","features":[')
            if kind == "dxf":
                f.write(
                    f"999\n{crs} estimated {mode}\n0\nSECTION\n2\nHEADER\n9\n$INSUNITS\n70\n6\n0\nENDSEC\n0\nSECTION\n2\nENTITIES\n".encode()
                )
            if kind == "csv":
                f.write(b"contour,vertex,east_m,north_m,estimated_height_m,crs,model\n")
            for j, (h, x, y) in enumerate(contours(lines, (z, m), origin, step)):
                total += len(x)
                if total > 1400000:
                    raise ValueError(
                        "Too many vertices. Use the smoothed DTM or increase spacing."
                    )
                major = round(h / step) % 5 == 0
                if kind == "lines":
                    f.write(struct.pack("<ff", h, len(x)))
                    f.write(
                        np.column_stack((x - origin[0], origin[1] - y))
                        .astype("<f4")
                        .tobytes()
                    )
                elif kind == "geojson":
                    lon, lat = transform(crs, "EPSG:4326", x, y)
                    feature = {
                        "type": "Feature",
                        "properties": {
                            "elevation_m": h,
                            "source": mode,
                            "index": major,
                            "interval_m": step,
                            "accuracy": "unverified",
                        },
                        "geometry": {
                            "type": "LineString",
                            "coordinates": list(zip(lon, lat, strict=True)),
                        },
                    }
                    if j:
                        f.write(b",")
                    f.write(json.dumps(feature, separators=(",", ":")).encode())
                else:
                    if kind == "dxf":
                        layer = mode.upper() + ("_INDEX" if major else "_MINOR")
                        f.write(
                            f"0\nPOLYLINE\n8\n{layer}\n66\n1\n70\n8\n10\n0\n20\n0\n30\n0\n".encode()
                        )
                    for k, (a, b) in enumerate(zip(x, y, strict=True)):
                        if kind == "csv":
                            row = f"{j},{k},{a:.4f},{b:.4f},{h:.4f},{crs},{mode}\n"
                        else:
                            row = f"0\nVERTEX\n8\n{layer}\n10\n{a:.4f}\n20\n{b:.4f}\n30\n{h:.4f}\n70\n32\n"
                        f.write(row.encode())
                    if kind == "dxf":
                        f.write(b"0\nSEQEND\n")
            if kind == "geojson":
                f.write(b"]}")
            if kind == "dxf":
                f.write(b"0\nENDSEC\n0\nEOF\n")
        return
    datasets = {
        "height": z,
        "percent": slope,
        "slope": np.degrees(np.arctan(slope / 100)),
        "flow": np.where(direction == 255, np.nan, direction),
        "accum": area,
        "flags": flags,
        "coverage": counts,
    }
    values = np.where(np.isfinite(z), datasets[kind], np.nan).astype("f4")
    with rasterio.open(
        out,
        "w",
        driver="GTiff",
        width=z.shape[1],
        height=z.shape[0],
        count=1,
        dtype="float32",
        crs=crs,
        transform=m,
        nodata=np.nan,
        compress="deflate",
    ) as ds:
        ds.write(values, 1)
        ds.set_band_description(1, kind)
        ds.update_tags(
            model=mode,
            vertical=meta["vertical"],
            source="estimated elevation grid",
            filter=info["filter"],
            unit={
                "height": "m",
                "percent": "percent",
                "slope": "degrees",
                "flow": "D8 code",
                "accum": "square metres",
                "coverage": "footprint count",
                "flags": "flag bits",
            }[kind],
            flags="1 edge, 2 spike, 4 sparse, 8 surface gap, 16 low view count, 32 flow sensitivity",
            direction="0 sink or flat, 1 E, 2 SE, 3 S, 4 SW, 5 W, 6 NW, 7 N, 8 NE",
        )


if __name__ == "__main__":
    grid, meta, lines, step, kind, out = sys.argv[1:]
    generate(
        Path(grid),
        json.loads(Path(meta).read_text()),
        Path(lines),
        float(step),
        kind,
        Path(out),
    )
