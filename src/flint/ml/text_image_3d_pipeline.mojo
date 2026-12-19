"""Text to a textured GLB: FLUX.2 klein base 9B image, white-background cutout, Pixal3D.

    prompt -> Qwen3-8B states -> FLUX.2 klein base text-to-image -> RGBA cutout
           -> generate_pixal3d -> NativeModel (PBR, base colour in vertex colours)

Stages run one after another and release their weights, so peak memory is the
largest single stage rather than the sum.
"""
from flint.assets.image import NativeImage, encode_png
from flint.assets.model import NativeModel
from flint.ml.flux2_t2i import flux2_text_to_image
from flint.ml.image_cutout import white_background_cutout
from flint.ml.pixal3d_pipeline import generate_pixal3d
from flint.platform.os import file_size, write_bytes


def write_rgba_png(path: String, image: NativeImage) raises:
    var pixels = image.pixels.copy()
    var data = encode_png(pixels, image.width, image.height, "", True)
    if len(data) == 0 or not write_bytes(path, data):
        raise Error("Could not write " + path)


def generate_text_image(
    prompt: String,
    qwen_dir: String,
    flux_path: String,
    vae_path: String,
    seed: UInt32 = 42,
    size: Int = 1024,
    steps: Int = 50,
    guidance: Float32 = 4,
    verbose: Bool = False,
) raises -> Tuple[NativeImage, NativeImage]:
    """(opaque generated image, RGBA cutout)."""
    var image = flux2_text_to_image(prompt, qwen_dir, flux_path, vae_path, seed, size, steps, guidance, True, verbose)
    var cutout = white_background_cutout(image)
    return (image^, cutout^)


def generate_text_image_3d(
    prompt: String,
    qwen_dir: String,
    flux_path: String,
    vae_path: String,
    pixal_dir: String,
    dino_path: String,
    naf_path: String,
    seed: UInt32 = 42,
    size: Int = 1024,
    steps: Int = 50,
    guidance: Float32 = 4,
    fov: Float32 = 0.85,
    resolution: Int = 1024,
    pixal_steps: Int = 12,
    image_out: String = "",
    cutout_out: String = "",
    verbose: Bool = False,
) raises -> Tuple[NativeImage, NativeModel]:
    """Return (RGBA cutout, textured model). `pixal_dir` is Pixal3D's `ckpts` directory.

    `image_out` and `cutout_out`, when set, receive the generated image and the cutout
    as PNGs before the 3D stage starts.
    """
    for name in [
        "ss_flow_img_dit_1_3B_64_bf16",
        "ss_dec_conv3d_16l8_fp16",
        "slat_flow_img2shape_dit_1_3B_512_bf16",
        "slat_flow_img2shape_dit_1_3B_1024_bf16",
        "slat_flow_imgshape2tex_dit_1_3B_1024_bf16",
        "shape_dec_next_dc_f16c32_fp16",
        "tex_dec_next_dc_f16c32_fp16",
    ]:
        if file_size(pixal_dir + "/" + name + ".safetensors") <= 0:
            raise Error("Missing Pixal3D checkpoint " + pixal_dir + "/" + name + ".safetensors")
    if file_size(dino_path) <= 0 or file_size(naf_path) <= 0:
        raise Error("Missing DINOv3 or NAF weights for Pixal3D")
    var pair = generate_text_image(prompt, qwen_dir, flux_path, vae_path, seed, size, steps, guidance, verbose)
    var image = pair[0].copy()
    var cutout = pair[1].copy()
    if image_out.byte_length() > 0:
        write_rgba_png(image_out, image)
    if cutout_out.byte_length() > 0:
        write_rgba_png(cutout_out, cutout)
    if verbose:
        print("Pixal3D: reconstructing the cut-out subject")
    var model = generate_pixal3d(cutout, pixal_dir, dino_path, naf_path, fov, resolution, seed, pixal_steps, verbose)
    return (cutout^, model^)
