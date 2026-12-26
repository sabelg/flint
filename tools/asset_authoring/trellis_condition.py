"""Optional TRELLIS.2 GPU worker for prepared Flint material validation folds."""

import argparse
import json
from pathlib import Path
import time
import tempfile
import os

import flex_gemm
import numpy as np
from PIL import Image
import torch
import trimesh

from trellis2 import models
from trellis2.modules.sparse import SparseTensor
from trellis2.pipelines.trellis2_texturing import (
    Trellis2TexturingPipeline,
    image_feature_extractor,
    samplers,
)


class ObservedFlow(samplers.FlowEulerGuidanceIntervalSampler):
    """Correct the Euler endpoint on latent cells that carry measured surface samples."""

    anchors = None

    def _get_model_prediction(self, model, x_t, t, cond=None, **kwargs):
        clean, noise, velocity = super()._get_model_prediction(
            model, x_t, t, cond, **kwargs
        )
        if self.anchors is None:
            return clean, noise, velocity
        target, support = self.anchors
        # The clean endpoint is in the sampler's standardized latent coordinates.
        # Blend late in the trajectory as the predicted endpoint becomes more reliable.
        clean = clean.replace(
            clean.feats + (0.6 * (1 - 0.5 * t)) * support * (target - clean.feats)
        )
        velocity = self._xstart_to_pred(x_t, t, clean)
        return clean, x_t + (1 - t) * velocity, velocity


def material_anchors(pipeline, encoder, shape, grid, rows, pbr):
    if not len(rows):
        raise ValueError("No measured material samples")
    observed = grid[rows].floor().int().clamp(0, 511)
    coords, inverse, counts = torch.unique(
        observed, dim=0, return_inverse=True, return_counts=True
    )
    values = torch.zeros((len(coords), 6), device=grid.device)
    colors = torch.as_tensor(pbr, device=grid.device, dtype=torch.float32) / 127.5 - 1
    values[:, :5].index_add_(0, inverse, colors)
    values[:, :5] /= counts[:, None]
    values[:, 5] = 1  # opaque alpha in the encoder's [-1, 1] scale
    indices = torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=1)
    encoded = encoder(SparseTensor(feats=values, coords=indices))

    # Coordinate joins also handle independent sparse encoder and geometry ordering.
    def key(x):
        return (x[:, 0].long() * 32 + x[:, 1]) * 32 + x[:, 2]

    ids = key(shape.coords[:, 1:])
    source = key(encoded.coords[:, 1:])
    positions = torch.full((32**3,), -1, device=grid.device, dtype=torch.long)
    positions[source] = torch.arange(len(source), device=grid.device)
    matches = positions[ids]
    all_cells = key(grid.floor().int().clamp(0, 511) // 16)
    total = torch.bincount(all_cells, minlength=32**3)
    measured = torch.bincount(all_cells[rows], minlength=32**3)
    weight = (measured[ids] / total[ids].clamp_min(1)) * (matches >= 0)
    norm = pipeline.tex_slat_normalization
    mean = torch.as_tensor(norm["mean"], device=grid.device)
    std = torch.as_tensor(norm["std"], device=grid.device)
    target = (encoded.feats[matches.clamp_min(0)].float() - mean) / std
    return target, weight[:, None]


def process(pipeline, encoder, case):
    with np.load(case / "geometry.npz") as geom:
        mesh = pipeline.preprocess_mesh(
            trimesh.Trimesh(
                vertices=geom["vertices"], faces=geom["faces"], process=False
            )
        )
        positions = geom["positions"]
    shape = pipeline.encode_shape_slat(mesh, 512)
    xyz = positions[:, [0, 2, 1]].copy() * (0.99999 / 0.96)
    xyz[:, 1] *= -1
    grid = (torch.as_tensor(xyz, dtype=torch.float32, device="cuda") + 0.5) * 512
    stages = ["full", "fold0", "fold1"]
    if (case / "region0").is_dir():
        stages.extend(("region0", "region1"))
    for tag in stages:
        folder = case / tag
        with Image.open(folder / "front.png") as image:
            photo = pipeline.preprocess_image(image.convert("RGBA"))
        cond = pipeline.get_cond([photo], 512)
        with np.load(folder / "observations.npz") as obs:
            anchors = material_anchors(
                pipeline, encoder, shape, grid, obs["rows"], obs["pbr"]
            )
        for name in ("raw", "conditioned"):
            start = time.monotonic()
            pipeline.tex_slat_sampler.anchors = (
                anchors if name == "conditioned" else None
            )
            torch.manual_seed(42)
            slat = pipeline.sample_tex_slat(
                cond, pipeline.models["tex_slat_flow_model_512"], shape
            )
            pbr = pipeline.decode_tex_slat(slat)
            result = (
                flex_gemm.ops.grid_sample.grid_sample_3d(
                    pbr.feats,
                    pbr.coords,
                    shape=torch.Size([*pbr.shape, *pbr.spatial_shape]),
                    grid=grid[None],
                    mode="trilinear",
                )
                .reshape(-1, 6)
                .float()
                .cpu()
                .numpy()
            )
            if result.shape != (len(positions), 6) or not np.isfinite(result).all():
                raise ValueError("Invalid decoded PBR field")
            with tempfile.NamedTemporaryFile(
                dir=folder, suffix=".npy", delete=False
            ) as temp:
                try:
                    np.save(temp, (result[:, :5].clip(0, 1) * 255).astype(np.uint8))
                    temp.flush()
                    os.fchmod(
                        temp.fileno(), (folder / "front.png").stat().st_mode & 0o666
                    )
                    os.replace(temp.name, folder / (name + ".npy"))
                finally:
                    Path(temp.name).unlink(missing_ok=True)
            print(
                case.name,
                tag,
                name,
                "supported cells",
                int((anchors[1] > 0).sum()),
                "seconds",
                round(time.monotonic() - start, 2),
                flush=True,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--vae", required=True, type=Path)
    p.add_argument("--dino", required=True, type=Path)
    p.add_argument("cases", nargs="+", type=Path)
    args = p.parse_args()
    config = json.loads(args.config.read_text())["args"]
    modules = {}
    for key, path in config["models"].items():
        if key.endswith("1024"):
            continue
        base = args.model if key.endswith("512") else args.vae
        modules[key] = models.from_pretrained(str(base / path))
    encoder = models.from_pretrained(
        str(args.vae / "ckpts/tex_enc_next_dc_f16c32_fp16")
    )
    cond = image_feature_extractor.DinoV3FeatureExtractor(str(args.dino))
    sampler = config["tex_slat_sampler"]
    pipeline = Trellis2TexturingPipeline(
        modules,
        ObservedFlow(**sampler["args"]),
        sampler["params"],
        config["shape_slat_normalization"],
        config["tex_slat_normalization"],
        cond,
        None,
        False,
    )
    for module in [*modules.values(), encoder, cond.model]:
        module.eval()
        module._apply(
            lambda t: (
                t.pin_memory().to("cuda")
                if t.device.type == "cpu" and t.numel()
                else t.cuda()
            )
        )
    pipeline._device = "cuda"
    with torch.inference_mode():
        for case in args.cases:
            process(pipeline, encoder, case)


if __name__ == "__main__":
    main()
