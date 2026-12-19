from std.sys import argv
from flint.assets.glb_native import load_native_glb

def main() raises:
    var model = load_native_glb(String(argv()[1]))
    if len(model.meshes) != 1 or len(model.textures) != 1:
        raise Error("expected one mesh and embedded texture")
    ref mesh = model.meshes[0]
    if mesh.texture != 0 or len(mesh.texcoords) != len(mesh.positions) // 3 * 2:
        raise Error("source texture failed to bind to the mesh UVs")
    print("vertices", len(mesh.positions)//3, "triangles", len(mesh.indices)//3, "UVs",len(mesh.texcoords)//2, "texture", model.textures[0].width, model.textures[0].height)
