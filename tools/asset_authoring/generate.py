"""Run a single generator in its own configured Python environment."""

import os
import sys
from contextlib import nullcontext
from pathlib import Path

from PIL import Image


def main():
    provider, repo, weights, rgba, destination = sys.argv[1:]
    sys.path.insert(0, repo)
    with Image.open(rgba) as source:
        image = source.convert("RGBA")
    if provider == "sam3d":
        import numpy as np

        sys.path.insert(0, str(Path(repo) / "notebook"))
        if (Path(sys.prefix) / "conda-meta").is_dir():
            os.environ["CONDA_PREFIX"] = sys.prefix
        from inference import Inference

        pixels = np.asarray(image)
        result = Inference(weights, compile=False)(pixels, pixels[:, :, 3] > 0, seed=42)
        result["glb"].export(destination)
    elif provider == "sf3d":
        import torch
        from sf3d.system import SF3D
        from sf3d.utils import get_device, resize_foreground

        device = get_device()
        model = SF3D.from_pretrained(
            weights, config_name="config.yaml", weight_name="model.safetensors"
        )
        model.to(device).eval()
        precision = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if device == "cuda" and torch.cuda.is_bf16_supported()
            else nullcontext()
        )
        with torch.no_grad(), precision:
            mesh, _ = model.run_image(
                resize_foreground(image, 0.85), bake_resolution=1024
            )
        mesh.export(destination, include_normals=True)
    else:
        raise ValueError("unknown reconstruction provider")


if __name__ == "__main__":
    main()
