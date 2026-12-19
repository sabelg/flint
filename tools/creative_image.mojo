"""Native FLUX.2 klein image worker. Model files are installed outside the engine."""
from std.sys import argv
from flint.ml.flux2_t2i import flux2_text_to_image
from flint.assets.image import write_png


def main() raises:
    var args = argv()
    if len(args) != 7:
        raise Error(
            "usage: flint-creative-image MODELS PROMPT OUT.png SIZE STEPS SEED"
        )
    var root = String(args[1])
    var img = flux2_text_to_image(
        String(args[2]),
        root + "/Qwen3-8B-hf",
        root + "/flux-2-klein-base-9b.safetensors",
        root + "/ae.safetensors",
        UInt32(Int(String(args[6]))),
        Int(String(args[4])),
        Int(String(args[5])),
        use_gpu=True,
        verbose=True,
        subject_framing=False,
    )
    if not img.valid or not write_png(
        String(args[3]), img.pixels, img.width, img.height, False
    ):
        raise Error("Could not save the generated image")
