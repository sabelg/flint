"""Render a trial GLB under the same workshop lighting for blinded review."""
from std.sys import argv
from flint.assets.glb_native import parse_native_glb
from flint.platform.os import file_size, read_stream, write_file_durable
from flint.render.model_review import render_model_material_preview


def main() raises:
    var args = argv()
    if len(args) != 3:
        raise Error("expected input.glb and output.png")
    var path = String(args[1])
    var size = file_size(path)
    if size <= 0 or size > 128 * 1024 * 1024:
        raise Error("invalid trial GLB size")
    var data = read_stream(path, size)
    var model = parse_native_glb(data)
    if not model.meshes or not model.nodes:
        raise Error("could not reopen the trial GLB")
    var pixels = render_model_material_preview(model)
    if not pixels or not write_file_durable(String(args[2]), pixels):
        raise Error("could not save trial PNG")
