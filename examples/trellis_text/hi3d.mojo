"""Text (or a coloured coarse GLB) to a Hi3D-refined, vertex-coloured GLB.

    hi3d TRELLIS_DIR HI3D_DIR "description" OUT [SEED] [TRELLIS_STEPS] [HI3D_STEPS]
    hi3d TRELLIS_DIR HI3D_DIR --coarse COARSE.glb OUT [SEED] [-] [HI3D_STEPS]

Writes OUT.glb (refined), OUT_coarse.glb (TRELLIS) and OUT_reference.png (the render
Hi3D was conditioned on).
"""
from std.sys import argv
from flint.assets.glb_native import load_native_glb
from flint.assets.glb_writer import write_native_glb
from flint.assets.image import write_png
from flint.ml.text_hi3d_pipeline import generate_text_hi3d, refine_coarse_hi3d


def main() raises:
    var args = argv()
    var coarse_path = String("")
    var i = 4
    if len(args) > 3 and String(args[3]) == "--coarse":
        coarse_path = String(args[4])
        i = 5
    if len(args) < i + 1 or len(args) > i + 5:
        raise Error('Usage: hi3d TRELLIS_DIR HI3D_DIR ("description"|--coarse COARSE.glb) OUT [SEED] [STEPS] [HI3D_STEPS]')
    var out = String(args[i])
    var seed = Int(String(args[i + 1])) if len(args) > i + 1 else 42
    var steps = Int(String(args[i + 2])) if len(args) > i + 2 and String(args[i + 2]) != "-" else 25
    var hi3d_steps = Int(String(args[i + 3])) if len(args) > i + 3 else 25
    if seed < 0 or seed > 0xFFFFFFFF or steps < 1 or hi3d_steps < 1:
        raise Error("Invalid seed or steps")
    var result = (
        refine_coarse_hi3d(load_native_glb(coarse_path), String(args[2]), UInt32(seed), hi3d_steps, True)
        if coarse_path.byte_length() > 0
        else generate_text_hi3d(String(args[3]), String(args[1]), String(args[2]), UInt32(seed), steps, hi3d_steps, True)
    )
    if coarse_path.byte_length() == 0 and not write_native_glb(out + "_coarse.glb", result.coarse):
        raise Error("Could not write the coarse GLB")
    if not write_png(out + "_reference.png", result.reference.pixels, result.reference.width, result.reference.height, False):
        raise Error("Could not write the reference render")
    if not write_native_glb(out + ".glb", result.refined):
        raise Error("Could not write the refined GLB")
    print("Exported", len(result.refined.meshes[0].indices) // 3, "triangles to", out + ".glb")
