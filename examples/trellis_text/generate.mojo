"""Text to a textured GLB with Flint's native TRELLIS Text XL pipeline.

    generate MODEL_DIR "description" OUTPUT.glb [SEED] [STEPS] [MAX_FACES]
             [--colors texture|vertex|mesh] [--texture SIZE] [--best-of N] [--keep-all] [--fast]

`texture` (default) bakes the Gaussian decoder's colour into a SIZE^2 atlas (4096),
`vertex` writes it as vertex colours, `mesh` keeps the mesh decoder's own colours.

--best-of N samples seeds SEED .. SEED+N-1, scores each model's renders against the
description with CLIP ViT-L/14, writes the winner to OUTPUT.glb with a three-quarter
render beside it (OUTPUT.png), and with --keep-all every candidate (mesh colours) as
OUTPUT_seedS.glb. --fast runs the flows' attention on fp16 tensor cores: several times
faster, but a seed no longer reproduces the default sample exactly.
"""
from std.sys import argv
from flint.assets.glb_writer import write_native_glb
from flint.assets.image import write_png
from flint.ml.mesh_render import render_model_rgba
from flint.ml.trellis_text_pipeline import (
    COLORS_GAUSSIAN_TEXTURE,
    COLORS_GAUSSIAN_VERTEX,
    COLORS_MESH,
    generate_trellis_text,
    generate_trellis_text_best,
)


def _stem(path: String) -> String:
    if path.endswith(".glb"):
        return String(path[byte = 0 : path.byte_length() - 4])
    return path


def main() raises:
    var args = argv()
    var positional = List[String]()
    var colors = COLORS_GAUSSIAN_TEXTURE
    var texture = 4096
    var best_of = 1
    var keep_all = False
    var fast = False
    var i = 1
    while i < len(args):
        var a = String(args[i])
        if a == "--colors" and i + 1 < len(args):
            var mode = String(args[i + 1])
            if mode == "texture":
                colors = COLORS_GAUSSIAN_TEXTURE
            elif mode == "vertex":
                colors = COLORS_GAUSSIAN_VERTEX
            elif mode == "mesh":
                colors = COLORS_MESH
            else:
                raise Error("--colors takes texture, vertex or mesh")
            i += 2
        elif a == "--texture" and i + 1 < len(args):
            texture = Int(String(args[i + 1]))
            i += 2
        elif a == "--best-of" and i + 1 < len(args):
            best_of = Int(String(args[i + 1]))
            i += 2
        elif a == "--keep-all":
            keep_all = True
            i += 1
        elif a == "--fast":
            fast = True
            i += 1
        elif a.startswith("--"):
            raise Error("Unknown option " + a)
        else:
            positional.append(a)
            i += 1
    if len(positional) < 3 or len(positional) > 6:
        raise Error(
            'Usage: generate MODEL_DIR "description" OUTPUT.glb [SEED] [STEPS] [MAX_FACES]'
            + " [--colors texture|vertex|mesh] [--texture SIZE] [--best-of N] [--keep-all] [--fast]"
        )
    var seed = Int(positional[3]) if len(positional) > 3 else 42
    var steps = Int(positional[4]) if len(positional) > 4 else 25
    var faces = Int(positional[5]) if len(positional) > 5 else 200000
    if (
        seed < 0
        or seed + best_of - 1 > 0xFFFFFFFF
        or steps < 1
        or faces < 0
        or texture < 256
        or texture > 16384
        or best_of < 1
        or best_of > 64
    ):
        raise Error("Invalid seed, steps, face budget, texture size or best-of count")
    var output = positional[2]
    if best_of == 1:
        var model = generate_trellis_text(
            positional[1], positional[0], UInt32(seed), steps, faces, True, colors, texture, fast
        )
        if not write_native_glb(output, model):
            raise Error("Could not write the GLB")
        print("Exported", len(model.meshes[0].indices) // 3, "triangles to", output)
        return
    var seeds = List[UInt32]()
    for k in range(best_of):
        seeds.append(UInt32(seed + k))
    var result = generate_trellis_text_best(
        positional[1], positional[0], seeds, steps, faces, True, fast, keep_all, colors, texture
    )
    for k in range(len(seeds)):
        var mark = String("  <- best") if k == result.best else String("")
        print("  seed", seeds[k], "CLIP score", result.scores[k], mark)
        if keep_all and len(result.candidates[k].meshes) > 0:
            var path = _stem(output) + "_seed" + String(seeds[k]) + ".glb"
            if not write_native_glb(path, result.candidates[k]):
                raise Error("Could not write " + path)
    if not write_native_glb(output, result.model):
        raise Error("Could not write the GLB")
    var image = render_model_rgba(result.model, 768, 45, 15)
    for k in range(len(image.pixels)):
        if image.pixels[k] >> 24 == 0:
            image.pixels[k] = 0xFFFFFFFF  # white background
    var png = _stem(output) + ".png"
    if not write_png(png, image.pixels, image.width, image.height, False):
        raise Error("Could not write " + png)
    print(
        "Exported seed",
        result.best_seed(),
        "with",
        len(result.model.meshes[0].indices) // 3,
        "triangles to",
        output,
        "and",
        png,
    )
