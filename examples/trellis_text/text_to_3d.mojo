"""Text to image to textured GLB: FLUX.2 klein base 9B, white-background cutout, Pixal3D.

    text_to_3d MODELS_DIR "description" OUT_PREFIX [SEED] [STEPS] [SIZE] [--image-only]

Writes OUT_PREFIX.png (generated image), OUT_PREFIX_cutout.png (RGBA) and OUT_PREFIX.glb.
MODELS_DIR holds Qwen3-8B-hf/, flux-2-klein-base-9b.safetensors, ultratex/public-vae.safetensors,
pixal3d/ckpts/, pixal3d/naf.safetensors and the DINOv3 model.safetensors.
"""
from std.sys import argv
from flint.assets.glb_writer import write_native_glb
from flint.ml.text_image_3d_pipeline import generate_text_image, generate_text_image_3d, write_rgba_png
from flint.platform.os import get_time


def main() raises:
    var args = argv()
    var image_only = False
    var pos = List[String]()
    for i in range(1, len(args)):
        if String(args[i]) == "--image-only":
            image_only = True
        else:
            pos.append(String(args[i]))
    if len(pos) < 3 or len(pos) > 6:
        raise Error('Usage: text_to_3d MODELS_DIR "description" OUT_PREFIX [SEED] [STEPS] [SIZE] [--image-only]')
    var m = pos[0] + "/"
    var out = pos[2]
    var seed = Int(pos[3]) if len(pos) > 3 else 42
    var steps = Int(pos[4]) if len(pos) > 4 else 50
    var size = Int(pos[5]) if len(pos) > 5 else 1024
    if seed < 0 or seed > 0xFFFFFFFF or steps < 1 or size < 256 or size > 2048 or size % 16:
        raise Error("Invalid seed, steps or size (256..2048, a multiple of 16)")
    var start = get_time()
    var qwen = m + "Qwen3-8B-hf"
    var flux = m + "flux-2-klein-base-9b.safetensors"
    var vae = m + "ultratex/public-vae.safetensors"
    if image_only:
        var pair = generate_text_image(pos[1], qwen, flux, vae, UInt32(seed), size, steps, 4, True)
        write_rgba_png(out + ".png", pair[0])
        write_rgba_png(out + "_cutout.png", pair[1])
        print("Wrote", out + ".png and", out + "_cutout.png in", get_time() - start, "s")
        return
    var result = generate_text_image_3d(
        pos[1],
        qwen,
        flux,
        vae,
        m + "pixal3d/ckpts",
        m + "model.safetensors",
        m + "pixal3d/naf.safetensors",
        UInt32(seed),
        size,
        steps,
        image_out=out + ".png",
        cutout_out=out + "_cutout.png",
        verbose=True,
    )
    var model = result[1].copy()
    if not write_native_glb(out + ".glb", model):
        raise Error("Could not write the GLB")
    print("Exported", len(model.meshes[0].indices) // 3, "triangles to", out + ".glb in", get_time() - start, "s")
