"""Prepare the pinned LTX and PixArt T5 weights for Flint's native video worker."""
import argparse
import json
import math
from pathlib import Path
import shutil
import struct
import tempfile

import torch
from safetensors import safe_open


def prepare(sources, destination, select, transform):
    """Stream tensors into a SafeTensors file without materializing the entire model."""
    entries = []
    header = {}
    offset = 0
    for source in sources:
        with safe_open(source, framework="pt") as weights:
            for key in weights.keys():
                if not select(key):
                    continue
                tensor = weights.get_slice(key)
                shape = tensor.get_shape()
                if len(shape) == 5:
                    shape = [shape[0], shape[1] * shape[2] * shape[3] * shape[4]]
                if not shape:
                    shape = [1]
                length = 2 * math.prod(shape)
                if key in header:
                    raise ValueError(f"Duplicate weight {key}")
                header[key] = dict(dtype="BF16", shape=shape, data_offsets=[offset, offset + length])
                entries.append((source, key))
                offset += length
    data = json.dumps(header, separators=(",", ":")).encode()
    data += b" " * (-len(data) % 8)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as output:
        staging = Path(output.name)
        try:
            output.write(struct.pack("<Q", len(data)))
            output.write(data)
            for source in sources:
                with safe_open(source, framework="pt") as weights:
                    for path, key in entries:
                        if path == source:
                            value = transform(weights.get_tensor(key)).to(torch.bfloat16).contiguous()
                            output.write(memoryview(value.reshape(-1).view(torch.uint8).numpy()))
            if output.tell() != 8 + len(data) + offset:
                raise ValueError("Incomplete converted checkpoint")
            output.flush()
            staging.replace(destination)
        finally:
            staging.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("t5", type=Path, nargs="?", help="Text encoder and tokenizer sources for a full conversion")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--encoder-only", action="store_true", help="Add motion-guide encoding to an existing installation")
    parser.add_argument("--dev", action="store_true", help="Prepare the 40-step 2B dev transformer and decoder alongside the shared T5")
    args = parser.parse_args()
    if args.dev and args.encoder_only:
        parser.error("Choose one checkpoint conversion mode")
    if args.t5 is None and not (args.encoder_only or args.dev):
        parser.error("Provide the T5 source directory for a full conversion")
    torch.set_num_threads(4)
    args.destination.mkdir(parents=True, exist_ok=True)
    with safe_open(args.checkpoint, framework="pt") as src:
        config = json.loads(src.metadata()["config"])
        if args.dev:
            architecture = config["transformer"]
            if (architecture["num_layers"] != 28 or architecture["attention_head_dim"] != 64
                    or architecture["num_attention_heads"] != 32 or config.get("allowed_inference_steps") is not None
                    or config["scheduler"]["sampler"] != "LinearQuadratic"):
                raise ValueError("Expected LTX-Video 2B v0.9.6 dev")
        elif config["transformer"]["num_layers"] != 28 or config.get("allowed_inference_steps") != [1.0, .9937, .9875, .9812, .975, .9094, .725, .4219]:
            raise ValueError("Expected LTX-Video 2B v0.9.6 distilled")
    if args.encoder_only:
        prepare([args.checkpoint], args.destination / "encoder.safetensors",
                lambda k: k.startswith(("vae.encoder.", "vae.per_channel_statistics.")),
                lambda v: v.permute(0, 2, 3, 4, 1) if v.ndim == 5 else v)
        return
    variant_dir = args.destination / "dev" if args.dev else args.destination
    variant_dir.mkdir(exist_ok=True)
    prepare([args.checkpoint], variant_dir / "video.safetensors",
            lambda k: k.startswith(("model.diffusion_model.", "vae.decoder.", "vae.per_channel_statistics.")),
            lambda v: v.permute(0, 2, 3, 4, 1) if v.ndim == 5 else v)
    if args.dev and args.t5 is None:
        return
    index = json.loads((args.t5 / "text_encoder/model.safetensors.index.json").read_text())
    sources = [args.t5 / "text_encoder" / p for p in sorted(set(index["weight_map"].values()))]
    prepare(sources, args.destination / "text.safetensors", lambda k: True, lambda v: v)
    shutil.copyfile(args.t5 / "tokenizer/spiece.model", args.destination / "spiece.model")


if __name__ == "__main__":
    main()
