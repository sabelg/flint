"""Rebake a generated per-face view atlas onto the original mesh's UVs."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from acvd.scene import Scene
from .atlas_geometry import Atlas, raster
from .hidden_back import layout, save_asset, truth
from .material import image_from_texture


def transfer(atlas, generated, anchor, known):
    # Reuse the static mesh, transform, index and UV checks. Only the original atlas is sampled.
    donor = Atlas(generated, 1)
    faces = donor.faces
    triangles = donor.points[faces]
    if faces.shape != atlas.faces.shape or not np.array_equal(
        triangles, atlas.points[atlas.faces]
    ):
        raise ValueError("The generated mesh must preserve ordered triangle positions")
    if known.shape != atlas.surface.shape or np.any(known & ~atlas.surface):
        raise ValueError("Observation mask must lie on the original UV surface")
    owner, weights = raster(atlas.uv * atlas.size - 0.5, atlas.faces, atlas.size)
    donor_uv = donor.uv
    uv = np.einsum(
        "ni,nij->nj", weights[atlas.surface], donor_uv[faces[owner[atlas.surface]]]
    )
    if not np.isfinite(uv).all() or np.any((uv < 0) | (uv > 1)):
        raise ValueError("Expected finite normalized view-atlas UVs")
    pbr = layout(generated)
    if any(
        pbr.get(k, d) != d
        for k, d in (
            ("roughnessFactor", 1),
            ("metallicFactor", 1),
            ("baseColorFactor", [1, 1, 1, 1]),
        )
    ):
        raise ValueError(
            "Bake material factors into the generated textures before transfer"
        )
    outputs = []
    for slot, previous in zip(("baseColorTexture", "metallicRoughnessTexture"), anchor):
        tex = np.asarray(image_from_texture(generated, pbr[slot]).convert("RGBA"))
        h, w = tex.shape[:2]
        xy = np.minimum((uv * [w, h]).astype(int), [w - 1, h - 1])
        values = np.zeros_like(previous)
        values[atlas.surface] = tex[xy[:, 1], xy[:, 0]]
        values[known] = previous[known]
        outputs.append(values)
    status = np.where(known, 255, atlas.surface.astype(np.uint8) * 128).astype(np.uint8)
    return outputs[0], outputs[1], status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "anchor", type=Path, help="Original registered GLB carrying the observed maps"
    )
    parser.add_argument(
        "generated", type=Path, help="Same triangles carrying the generated UVs"
    )
    parser.add_argument(
        "mask", type=Path, help="Binary observation mask in the original UV atlas"
    )
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    with Image.open(a.mask) as image:
        if image.width != image.height:
            parser.error("Observation atlas must be square")
        size = image.width
        known = np.asarray(image.convert("L")).ravel() != 0
    src = Scene.read(a.anchor)
    atlas = Atlas(src, size)
    result = transfer(atlas, Scene.read(a.generated), truth(src, size), known)
    save_asset(a.anchor, a.output, atlas, *result)


if __name__ == "__main__":
    main()
