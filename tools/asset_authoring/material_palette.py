"""Transfer measured PBR values using a generated surface field as a matching feature."""

import argparse
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from acvd.scene import Scene
from .atlas_geometry import Atlas
from .hidden_back import save_asset, truth


def match_palette(atlas, maps, coverage, regions, provenance, positions, features):
    """Rows follow the covered texels of the native atlas in raster order."""
    xyz = atlas.xyz[atlas.surface]
    if positions.shape != xyz.shape or not np.allclose(positions, xyz, rtol=0, atol=1e-6):
        raise ValueError("Generated field positions must match the ordered UV samples")
    if features.shape != (len(xyz), 5) or features.dtype != np.uint8:
        raise ValueError("Expected five uint8 features per surface texel")
    if any(mask.shape != atlas.surface.shape for mask in (coverage, regions, provenance)):
        raise ValueError("Native masks must match the UV atlas dimensions")
    measured = (provenance == 5) & atlas.surface
    all_seeds = np.flatnonzero(measured)
    if not all_seeds.size:
        raise ValueError("The palette requires at least one directly observed sample")

    field = np.zeros((len(measured), 5), dtype=np.float32)
    field[atlas.surface] = features
    base, finish = (values.copy() for values in maps)
    status = coverage.copy()
    eligible = (provenance <= 2) & atlas.surface
    for label in np.unique(regions[eligible]):
        target = eligible & (regions == label)
        seeds = np.flatnonzero(measured & (regions == label))
        if len(seeds) < 16:
            seeds = all_seeds
        count = min(16, len(seeds))
        tree = cKDTree(field[seeds])
        _, indices = tree.query(field[target], k=list(range(1, count + 1)))
        matches = seeds[indices]
        base[target, :3] = np.rint(np.median(maps[0][matches, :3], axis=1))
        finish[target, 1:3] = np.rint(np.median(maps[1][matches, 1:3], axis=1))
        status[target] = 128
    return base, finish, status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Flint completion directory with channel-select output")
    parser.add_argument("field", type=Path, help="NPZ with positions and features in surface order")
    parser.add_argument("output", type=Path, help="New directory for the candidate GLB and maps")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory")
    source = args.run / "channel-select" / "asset.glb"
    scene = Scene.read(source)
    masks = []
    for filename in ("channel-select/coverage.png", "regions.png", "provenance.png"):
        with Image.open(args.run / filename) as im:
            if im.width != im.height or (masks and im.size != (size, size)):
                raise ValueError("Expected matching square native masks")
            size = im.width
            masks.append(np.asarray(im.convert("L")).ravel())
    atlas = Atlas(scene, size)
    with np.load(args.field, allow_pickle=False) as data:
        result = match_palette(atlas, truth(scene, size), *masks, data["positions"], data["features"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "palette"
        save_asset(source, stage, atlas, *result)
        stage.rename(args.output)


if __name__ == "__main__":
    main()
