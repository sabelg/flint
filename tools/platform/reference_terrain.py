"""Drape an aligned RGB raster over a metric north-up DEM for a display GLB."""

import argparse
from pathlib import Path

import numpy as np
import rasterio
import trimesh
from PIL import Image


def export(dem, imagery, output):
    with rasterio.open(dem) as ds, rasterio.open(imagery) as photo:
        if (
            ds.crs != photo.crs
            or not ds.crs.is_projected
            or ds.crs.linear_units != "metre"
            or ds.transform.b
            or ds.transform.d
        ):
            raise ValueError("Requires aligned projected metre rasters")
        if not np.allclose(ds.bounds, photo.bounds, rtol=0, atol=0.01):
            raise ValueError("Image and DEM extents must match")
        z = ds.read(1, masked=True)
        if z.size > 1_000_000:
            raise ValueError("Tile large surveys first")
        valid = ~np.ma.getmaskarray(z) & np.isfinite(z.data)
        grid = np.arange(z.size).reshape(z.shape)
        a, b, c, d = grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]
        faces = np.concatenate(
            [
                np.stack([a, d, b], axis=-1).reshape(-1, 3),
                np.stack([d, c, b], axis=-1).reshape(-1, 3),
            ]
        )
        faces = faces[valid.ravel()[faces].all(axis=1)]
        if not faces.size:
            raise ValueError("No observed terrain")
        rows, cols = np.indices(z.shape)
        x = (cols + 0.5) * ds.transform.a
        south = -(rows + 0.5) * ds.transform.e
        mesh = trimesh.Trimesh(
            np.stack(
                [
                    x - x.mean(),
                    np.where(valid, z.data, 0) - z.min(),
                    south - south.mean(),
                ],
                axis=-1,
            ).reshape(-1, 3),
            faces,
            process=False,
        )
        uv = np.stack(
            [(cols + 0.5) / ds.width, 1 - (rows + 0.5) / ds.height], axis=-1
        ).reshape(-1, 2)
        mat = trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.fromarray(photo.read([1, 2, 3]).transpose(1, 2, 0)),
            metallicFactor=0,
            roughnessFactor=1,
        )
        mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
        scene = trimesh.Scene(
            mesh,
            metadata={
                "horizontal_crs": str(ds.crs),
                "origin_east": (ds.bounds.left + ds.bounds.right) / 2,
                "origin_north": (ds.bounds.bottom + ds.bounds.top) / 2,
                "origin_elevation": float(z.min()),
                "axes": "east, up, south",
                "source": ds.tags().get("source"),
                "imagery": photo.tags().get("source"),
            },
        )
        scene.export(output)
        return len(faces)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dem", "imagery", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(export(args.dem, args.imagery, args.output))
