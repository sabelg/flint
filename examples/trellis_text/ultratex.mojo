"""Text to a PBR-textured GLB: TRELLIS shape and colours, then UltraTex materials.

    ultratex TRELLIS_DIR MODELS_ROOT "description" OUT [SEED] [STEPS] [VIEW_SIZE] [ULTRATEX_STEPS]
    ultratex - MODELS_ROOT --model IN.glb REFERENCE.png OUT [SEED] [-] [VIEW_SIZE] [ULTRATEX_STEPS]

MODELS_ROOT holds flux-2-klein-base-9b.safetensors, ae.safetensors and ultratex/ (see
examples/ultratex/README.md). Writes OUT.glb and, for text, OUT_reference.png. VIEW_SIZE is
the pixels per view (16..2048, multiple of 16; default 1024).
"""
from std.sys import argv
from flint.assets.glb_native import load_native_glb
from flint.assets.glb_writer import write_native_glb
from flint.assets.image import decode_png, write_png
from flint.ml.ultratex_pipeline import generate_text_ultratex, ultratex_texture
from flint.platform.os import read_bytes


def main() raises:
    var args = argv()
    var from_model = len(args) > 3 and String(args[3]) == "--model"
    var i = 6 if from_model else 4
    if len(args) < i + 1 or len(args) > i + 5:
        raise Error(
            'Usage: ultratex TRELLIS_DIR MODELS_ROOT ("description"|--model IN.glb REFERENCE.png) OUT'
            + " [SEED] [STEPS] [VIEW_SIZE] [ULTRATEX_STEPS]"
        )
    var out = String(args[i])
    var seed = Int(String(args[i + 1])) if len(args) > i + 1 else 42
    var steps = Int(String(args[i + 2])) if len(args) > i + 2 and String(args[i + 2]) != "-" else 25
    var view = Int(String(args[i + 3])) if len(args) > i + 3 else 1024
    var ut_steps = Int(String(args[i + 4])) if len(args) > i + 4 else 25
    if seed < 0 or seed > 0xFFFFFFFF or steps < 1 or ut_steps < 1 or view < 16 or view > 2048 or view % 16 != 0:
        raise Error("Invalid seed, steps or view size")
    if from_model:
        var reference = decode_png(read_bytes(String(args[5])), 40000000)
        var textured = ultratex_texture(load_native_glb(String(args[4])), reference, String(args[2]), view, ut_steps, UInt32(seed), True, True)
        if not write_native_glb(out + ".glb", textured):
            raise Error("Could not write the GLB")
    else:
        var result = generate_text_ultratex(
            String(args[3]), String(args[1]), String(args[2]), UInt32(seed), steps, 200000, view, ut_steps, True
        )
        _ = write_png(out + "_reference.png", result.reference.pixels, result.reference.width, result.reference.height, False)
        if not write_native_glb(out + ".glb", result.textured):
            raise Error("Could not write the GLB")
    print("Wrote", out + ".glb")
