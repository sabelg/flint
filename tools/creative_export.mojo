"""Export a reconstructed model with its Flint material as a self-contained GLB."""
from std.sys import argv
from std.math import min, max
from flint.assets.flmat import load_flmat_bytes
from flint.assets.glb_native import load_native_glb
from flint.assets.glb_writer import write_native_glb
from flint.assets.image import decode_png
from flint.assets.model import NativeModel, NativeTexture
from flint.devtools.mcp_transport import sanitize_output_path
from flint.platform.os import (
    read_bytes,
    write_file_durable,
    real_path,
    rename_file,
)
from flint.render.model_review import render_model_material_preview


def add_map(mut model: NativeModel, root: String, rel: String) raises -> Int:
    if not rel:
        return -1
    var image = decode_png(read_bytes(sanitize_output_path(root, rel)), 4096)
    if not image.valid:
        raise Error("Could not read material PNG: " + rel)
    var texture = NativeTexture()
    texture.width = image.width
    texture.height = image.height
    texture.pixels = image.pixels.copy()
    model.textures.append(texture^)
    return len(model.textures) - 1


def byte_factor(x: Float32) -> UInt32:
    return UInt32(max(Float32(0), min(Float32(1), x)) * 255 + 0.5)


def main() raises:
    var args = argv()
    if len(args) != 5:
        raise Error(
            "Usage: --material-export PROJECT SOURCE.glb SURFACE.flmat OUTPUT.glb"
        )
    var root = real_path(String(args[1]))[1]
    var src = sanitize_output_path(root, String(args[2]))
    var material = sanitize_output_path(root, String(args[3]))
    var output = sanitize_output_path(root, String(args[4]))
    if output == src or not output.endswith(".glb"):
        raise Error("Choose a separate .glb output in the project")
    var model = load_native_glb(src)
    if not model.loaded():
        raise Error("Could not open source GLB")
    var mat = load_flmat_bytes(read_bytes(material))
    var base = add_map(model, root, mat.albedo_tex.rel_path)
    var normal = add_map(model, root, mat.normal_tex.rel_path)
    var orm = add_map(model, root, mat.orm_tex.rel_path)
    for i in range(len(model.meshes)):
        ref mesh = model.meshes[i]
        mesh.texture = base
        mesh.normal_orm_texture = normal
        mesh.orm_texture = orm
        mesh.occlusion_texture = orm
        mesh.material_name = mat.name
        mesh.roughness = mat.roughness
        mesh.metallic = mat.metallic
        mesh.base_color = (
            (byte_factor(mat.opacity) << 24)
            | (byte_factor(mat.base_color.x) << 16)
            | (byte_factor(mat.base_color.y) << 8)
            | byte_factor(mat.base_color.z)
        )
    var preview = output + ".png"
    if not write_native_glb(output + ".tmp", model) or not rename_file(
        output + ".tmp", output
    ):
        raise Error("Could not save textured GLB")
    var pixels = render_model_material_preview(model, 22)
    if not write_file_durable(preview, pixels):
        raise Error("Could not write material preview")
    print(output)
    print(preview)
