"""Run the optional official DA3 network on two RGB images without camera inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from omegaconf import OmegaConf
from safetensors.torch import load_model
import torch

from depth_anything_3.cfg import create_object
from depth_anything_3.utils.io.input_processor import InputProcessor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output file")
    paths = [args.first, args.second]
    images = []
    for path in paths:
        with Image.open(path) as im:
            images.append(im.convert("RGB"))
    if images[0].size != images[1].size or images[0].width != images[0].height:
        parser.error(
            "the registered cup authoring path expects equal square source images"
        )
    config = json.loads((args.weights / "config.json").read_text())
    network = create_object(OmegaConf.create(config["config"])).eval()
    wrapper = torch.nn.Module()
    wrapper.model = network
    load_model(wrapper, str(args.weights / "model.safetensors"), strict=True)
    device = torch.device(args.device)
    if device.type == "cuda":
        network._apply(
            lambda t: (
                t.pin_memory().to(device)
                if t.device.type == "cpu" and t.numel()
                else t.to(device)
            )
        )
    else:
        network.to(device)
    batch, _, _ = InputProcessor()(images, sequential=True)
    if batch.ndim == 4:
        batch = batch.unsqueeze(0)
    with torch.inference_mode(), torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        out = network(batch.to(device), ref_view_strategy="first")
    arrays = {
        k: out[k][0].float().cpu().numpy()
        for k in ("depth", "depth_conf", "intrinsics", "extrinsics")
    }
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("DA3 produced nonfinite geometry")
    np.savez_compressed(
        args.output,
        **arrays,
        image_sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    )
    print({k: v.shape for k, v in arrays.items()})


if __name__ == "__main__":
    main()
