"""Flint platform terrain isolines in the local coordinates of the published GLB."""

import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform
from skimage.measure import find_contours


def metadata(path):
    with path.open("rb") as src:
        magic, version, size, n, kind = struct.unpack("<4sIII4s", src.read(20))
        if (
            magic != b"glTF"
            or version != 2
            or kind != b"JSON"
            or n > 16_000_000
            or size != path.stat().st_size
        ):
            raise ValueError("Invalid terrain container")
        return json.loads(src.read(n))["asset"]["extras"]


def surface_grid(dem):
    factor = min(1, 1536 / max(dem.shape))
    shape = tuple(max(2, round(dim * factor)) for dim in dem.shape)
    z = (
        dem.read(1, out_shape=shape, masked=True, resampling=Resampling.average)
        .astype("float64")
        .filled(np.nan)
    )
    matrix = dem.transform * dem.transform.scale(
        dem.width / shape[1], dem.height / shape[0]
    )
    return z, matrix


def isolines(z, matrix, interval):
    valid = np.isfinite(z)
    lo, hi = float(np.nanmin(z)), float(np.nanmax(z))
    for n in range(math.ceil(lo / interval), math.floor(hi / interval) + 1):
        level = n * interval
        for line in find_contours(z, level, mask=valid):
            if len(line) < 2:
                continue
            x, y = matrix * (line[:, 1] + 0.5, line[:, 0] + 0.5)
            yield level, x, y


def products(project, out):
    out.mkdir(parents=True, exist_ok=True)
    data = metadata(project / "terrain.glb")
    origin = data["originEastNorthHeight"]
    with rasterio.open(project / "odm_dem/dtm.tif") as dem:
        metric = (
            not data["relative"]
            and dem.crs
            and dem.crs.is_projected
            and dem.crs.linear_units in ("metre", "meter")
            and dem.crs == rasterio.crs.CRS.from_wkt(data["crs"])
        )
        description = {
            "source": "ODX ground model",
            "surface": "estimated DTM",
            "origin": origin,
            "crs": str(dem.crs) if metric else "local coordinates",
            "metric": bool(metric),
            "vertical": "Vertical datum and accuracy unverified",
            "axes": ["east", "height", "negative north"],
            "line_offset": [0, 0],
            "provenance": {
                "images": "observed",
                "ground": "estimated",
                "texture": "orthomosaic",
                "mesh": "reconstructed from DTM",
                "points": "sampled mesh vertices",
            },
        }
        if not metric:
            (out / "map.json").write_text(json.dumps(description))
            return
        z, matrix = surface_grid(dem)
        shape = z.shape
        lo, hi = float(np.nanmin(z)), float(np.nanmax(z))
        if not math.isfinite(lo + hi):
            raise ValueError("No finite elevation data")
        interval = next(
            (v for v in (0.25, 0.5, 1, 2, 5, 10, 20, 50, 100) if (hi - lo) / v <= 120),
            100,
        )
        description.update(
            interval=interval,
            range=[lo, hi],
            resolution=[matrix.a, -matrix.e],
            rasterShape=list(dem.shape),
            units="m",
            analysisShape=list(shape),
        )
        # Adapted from tools/platform/pipelines.py at 6ca069f. The exported GLB
        # uses a median origin, not the geometric center of the raster.
        features = []
        with (out / "contours.isolines").open("wb") as stream:
            for level, x, y in isolines(z, matrix, interval):
                xy = np.column_stack((x - origin[0], origin[1] - y)).astype("<f4")
                stream.write(struct.pack("<ff", level, len(xy)))
                stream.write(xy.tobytes())
                lon, lat = transform(dem.crs, "EPSG:4326", x, y)
                features.append(
                    {
                        "type": "Feature",
                        "properties": {
                            "elevation_m": level,
                            "source": "estimated DTM",
                        },
                        "geometry": {
                            "type": "LineString",
                            "coordinates": list(zip(lon, lat)),
                        },
                    }
                )
        description["contours"] = len(features)
        (out / "contours.geojson").write_text(
            json.dumps(
                {"type": "FeatureCollection", "features": features},
                separators=(",", ":"),
            )
        )
        (out / "map.json").write_text(json.dumps(description, indent=2))
        print(f"Computed {len(features)} DTM contours at {interval} m", flush=True)


if __name__ == "__main__":
    products(Path(sys.argv[1]), Path(sys.argv[2]))
