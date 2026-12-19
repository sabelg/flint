"""Compare Flint's native movie against the pinned upstream LTX pipeline with shared noise."""

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import subprocess
from unittest.mock import patch

import av
import numpy as np
from safetensors.numpy import load_file, save_file


def reference(args):
    import torch
    from ltx_video import inference
    from ltx_video.models.autoencoders.vae_encode import normalize_latents
    from ltx_video.pipelines import pipeline_ltx_video
    from ltx_video.utils.skip_layer_strategy import SkipLayerStrategy
    from transformers import T5EncoderModel

    class ReferenceT5(T5EncoderModel):
        @classmethod
        def from_pretrained(cls, *pos, **kw):
            kw["torch_dtype"] = torch.bfloat16
            return T5EncoderModel.from_pretrained(*pos, **kw)

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    with patch.object(inference, "T5EncoderModel", ReferenceT5):
        pipeline = inference.create_ltx_video_pipeline(
            args.checkpoint, "bfloat16", str(args.t5), sampler="from_checkpoint",
            device="cpu", enhance_prompt=False,
        )
    device = getattr(args, "reference_device", "cpu")
    dev = getattr(args, "dev", False)
    if dev != (pipeline.allowed_inference_steps is None):
        raise ValueError("The checkpoint does not match the selected dev or distilled sampler")
    steps = 40 if dev else 8
    if device != "cpu":
        # Staging mmap-backed weights in ordinary RAM avoids page faults during GPU transfer.
        for component in (pipeline.text_encoder, pipeline.transformer, pipeline.vae):
            component._apply(lambda tensor: tensor.detach().clone(memory_format=torch.contiguous_format).to(device))
    noise = {}
    supplied = load_file(str(args.output / "noise.safetensors")) if getattr(args, "native_seed", False) else None
    guide = getattr(args, "guide", None)
    skip = 8 - args.guide_steps if guide else 0
    condition = {}
    if guide:
        from PIL import Image

        cols = math.isqrt(args.frames - 1) + 1
        with Image.open(guide) as image:
            if image.size != (cols * args.width, math.ceil(args.frames / cols) * args.height):
                raise ValueError("Guide PNG has the wrong grid dimensions")
            grid = np.asarray(image.convert("RGB"))
        frames = np.stack([
            grid[i // cols * args.height:(i // cols + 1) * args.height,
                 i % cols * args.width:(i % cols + 1) * args.width]
            for i in range(args.frames)
        ])
        pixels = torch.from_numpy(frames).permute(3, 0, 1, 2).unsqueeze(0)
        with torch.inference_mode():
            pixels = (pixels.float() / 127.5 - 1).to(device=device, dtype=pipeline.vae.dtype)
            posterior = pipeline.vae.encode(pixels).latent_dist
            condition["latents"] = normalize_latents(posterior.mode(), pipeline.vae, True)
        condition["skip_initial_inference_steps"] = skip

    def pack(tensor):
        return tensor.detach().float().cpu().contiguous().numpy()

    randn_like = torch.randn_like
    index = skip
    scheduler_step = pipeline.scheduler.step
    initial_randn = pipeline_ltx_video.randn_tensor

    def capture_initial(*pos, **kw):
        value = initial_randn(*pos, **kw)
        if supplied is not None:
            value = torch.from_numpy(supplied["initial"]).reshape(value.shape).to(value)
        noise["initial"] = pack(value.reshape(-1, 128))
        return value

    def capture_decode(x, *pos, **kw):
        result = randn_like(x, *pos, **kw)
        if x.ndim == 5:
            if supplied is not None:
                b, c, t, h, w = x.shape
                result = torch.from_numpy(supplied["decode"]).reshape(b, t, h, w, c).permute(0, 4, 1, 2, 3).to(x)
            noise["decode"] = pack(result.permute(0, 2, 3, 4, 1).reshape(-1, 128))
        return result

    def step(*pos, **kw):
        nonlocal index

        def capture(x, *p, **k):
            value = randn_like(x, *p, **k)
            if supplied is not None:
                value = torch.from_numpy(supplied[f"noise.{index}"]).reshape(x.shape).to(x)
            noise[f"noise.{index}"] = pack(value.reshape(-1, 128))
            return value

        with patch.object(torch, "randn_like", capture):
            result = scheduler_step(*pos, **kw)
        index += 1
        return result

    with ExitStack() as stack:
        stack.enter_context(torch.inference_mode())
        stack.enter_context(patch.object(torch, "randn_like", capture_decode))
        stack.enter_context(patch.object(pipeline_ltx_video, "randn_tensor", capture_initial))
        stack.enter_context(patch.object(pipeline.scheduler, "step", step))
        video = pipeline(
            prompt=args.prompt, negative_prompt=getattr(args, "negative", ""), height=args.height, width=args.width,
            num_frames=args.frames, frame_rate=getattr(args, "fps", 12),
            generator=torch.Generator(device=device).manual_seed(args.seed),
            num_inference_steps=steps, guidance_scale=getattr(args, "cfg", 1), stg_scale=0, rescaling_scale=1,
            stochastic_sampling=not dev, decode_timestep=.05, decode_noise_scale=.025,
            skip_layer_strategy=SkipLayerStrategy.AttentionValues, is_video=True,
            vae_per_channel_normalize=True, output_type="pt", device=device, enhance_prompt=False, **condition,
        ).images

    expected = {"initial", "decode"}
    if not dev:
        expected.update(f"noise.{i}" for i in range(skip, steps))
    if set(noise) != expected or index != steps:
        raise ValueError("Unexpected upstream noise schedule")
    save_file(noise, str(args.output / "replay.safetensors"))
    save_file({"value": pack(video)}, str(args.output / "video.safetensors"))


def score(reference_path, movie_path, expected_fps=12):
    expected = load_file(str(reference_path))["value"][0].transpose(1, 2, 3, 0)
    with av.open(str(movie_path)) as movie:
        stream = movie.streams.video[0]
        fps = float(stream.average_rate)
        actual = np.stack([f.to_ndarray(format="rgb24") for f in movie.decode(stream)])
    if actual.shape != expected.shape or fps != expected_fps:
        raise ValueError(f"Expected {expected.shape} at {expected_fps} fps, got {actual.shape} at {fps}")
    actual = actual.astype(np.float32) / 255
    residual = actual - expected
    rmse = float(np.sqrt(np.mean(residual ** 2)))
    return {
        "frames": len(actual), "width": actual.shape[2], "height": actual.shape[1],
        "fps": fps, "decoded_rgb_rmse": rmse,
        "decoded_rgb_psnr_db": float(-20 * np.log10(max(rmse, 1e-12))),
        "reference_frame_change_mae": float(np.abs(np.diff(expected, axis=0)).mean()),
        "native_frame_change_mae": float(np.abs(np.diff(actual, axis=0)).mean()),
        "frame_change_error_mae": float(np.abs(np.diff(residual, axis=0)).mean()),
    }


def export_reference(reference_path, destination, fps=12):
    rgb = load_file(str(reference_path))["value"][0].transpose(1, 2, 3, 0)
    with av.open(str(destination), "w") as movie:
        stream = movie.add_stream("libx264", rate=fps, options={"crf": "16"})
        stream.width, stream.height = rgb.shape[2], rgb.shape[1]
        stream.pix_fmt = "yuv420p"
        for pixels in rgb:
            pixels = np.rint(pixels * 255).clip(0, 255).astype(np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            for packet in stream.encode(frame):
                movie.mux(packet)
        for packet in stream.encode():
            movie.mux(packet)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--t5", type=Path, required=True)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--frames", type=int, default=17)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fps", type=int, choices=range(1, 61), default=12)
    parser.add_argument("--native-seed", action="store_true", help="Generate from the seed in Flint and replay only its random draws upstream")
    parser.add_argument("--dev", action="store_true", help="Use the 40-step non-distilled 2B checkpoint and deterministic Euler sampling")
    parser.add_argument("--reference-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cfg", type=float, help="Classifier-free text guidance scale")
    parser.add_argument("--negative", default="", help="Negative text conditioning when guidance exceeds one")
    parser.add_argument("--guide", type=Path, help="Row-major RGB PNG storyboard used independently by both VAEs")
    parser.add_argument("--guide-steps", type=int, choices=range(1, 8))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--min-psnr", type=float, help="Fail if the decoded clip misses this reference threshold in dB")
    args = parser.parse_args()
    if args.cfg is None:
        args.cfg = 3 if args.dev else 1
    if args.dev and args.guide:
        parser.error("The dev sampler requires a prompt-only run")
    if not 1 <= args.cfg <= 8 or (args.negative and args.cfg == 1):
        parser.error("Select --cfg from 1 to 8, and above one when using --negative")
    if args.guide_steps is not None and args.guide is None:
        parser.error("--guide-steps requires --guide")
    if args.guide_steps is None:
        args.guide_steps = 2
    args.output.mkdir(parents=True, exist_ok=True)
    worker = [
        str(args.worker.resolve()), str(args.models), args.prompt, str(args.output),
        str(args.width), str(args.height), str(args.frames), str(args.seed), "--fps", str(args.fps),
        *(["--dev"] if args.dev else []), "--cfg", str(args.cfg),
        *(["--negative", args.negative] if args.negative else []),
        *(["--guide", str(args.guide.resolve()), str(args.guide_steps)] if args.guide else []),
    ]
    if args.native_seed:
        subprocess.run([*worker, "--record-noise"], check=True)
    reference(args)
    if not args.native_seed:
        subprocess.run([*worker, "--replay", str(args.output / "replay.safetensors")], check=True)
    result = dict(prompt=args.prompt, seed=args.seed, guide=args.guide.name if args.guide else None,
                  denoising_steps=args.guide_steps if args.guide else (40 if args.dev else 8),
                  model_variant="dev" if args.dev else "distilled", reference_device=args.reference_device,
                  noise_source="Flint" if args.native_seed else "upstream",
                  guidance_scale=args.cfg, negative_prompt=args.negative,
                  **score(args.output / "video.safetensors", args.output / "movie.mp4", args.fps))
    export_reference(args.output / "video.safetensors", args.output / "upstream.mp4", args.fps)
    report = json.dumps(result, indent=2)
    (args.output / "comparison.json").write_text(report + "\n")
    print(report)
    if args.min_psnr is not None and result["decoded_rgb_psnr_db"] < args.min_psnr:
        raise SystemExit("Decoded clip fell below the requested PSNR threshold")


if __name__ == "__main__":
    main()
