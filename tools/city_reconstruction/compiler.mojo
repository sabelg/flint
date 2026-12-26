"""Native ENU projection and articulated building compiler used by flint city reconstruct."""
from std.sys import argv
from flint.assets.city_gis import wgs84_to_enu
from flint.assets.glb_writer import encode_native_glb
from flint.assets.json import parse_json
from flint.assets.glb_native import load_native_glb
from flint.assets.image import write_png
from flint.core.math import Vec3
from flint.render.simd_canvas import Camera3D, SimdCanvas, CLEAR_DEPTH
from flint.platform.os import read_bytes, write_file_durable
from flint.procedural.city_building import compile_city_program, vec


def main() raises:
    var args = argv()
    if len(args) < 3:
        raise Error("expected project or bake and input")
    var d = parse_json(read_bytes(args[2]))
    if not d.valid:
        raise Error("invalid JSON")
    if args[1] == "review" and len(args) == 5:
        var w = d.integer(d.object_get(d.root, "width"))
        var h = d.integer(d.object_get(d.root, "height"))
        if w < 1 or h < 1 or w > 4096 or h > 4096:
            raise Error("Invalid review dimensions")
        var cam = Camera3D(
            w,
            h,
            vec(d, d.object_get(d.root, "eye")),
            vec(d, d.object_get(d.root, "target")),
            Float32(d.number(d.object_get(d.root, "fov"))),
        )
        cam.ortho_height = Float32(
            d.number(d.object_get(d.root, "ortho_height"))
        )
        if cam.ortho_height > 0:
            cam.up = Vec3(0, 0, -1)
            cam.far_z = 10000
            cam.update_basis()
        var canvas = SimdCanvas(w, h)
        canvas.clear_gradient_simd(0xBDC9CD, 0xDCE0D7)
        var model = load_native_glb(args[3])
        model.update_cached_transforms()
        for n in range(len(model.nodes)):
            var meshes = model.nodes[n].mesh_indices.copy()
            if not meshes and model.nodes[n].mesh >= 0:
                meshes.append(model.nodes[n].mesh)
            for mi in meshes:
                ref mesh = model.meshes[mi]
                var pts = List[Vec3]()
                for k in range(0, len(mesh.positions), 3):
                    pts.append(
                        model.cached_transforms[n].transform_point(
                            Vec3(
                                mesh.positions[k],
                                mesh.positions[k + 1],
                                mesh.positions[k + 2],
                            )
                        )
                    )
                for j in range(0, len(mesh.indices), 3):
                    canvas.draw_tri_3d_lit(
                        cam,
                        pts[mesh.indices[j]],
                        pts[mesh.indices[j + 1]],
                        pts[mesh.indices[j + 2]],
                        mesh.base_color,
                    )
        var visible = 0
        for z in canvas.depth:
            if z > CLEAR_DEPTH:
                visible += 1
        if not write_png(args[4], canvas.pixels, w, h, False):
            raise Error("review write failed")
        print(visible)
        return
    if args[1] == "project":
        var origin = d.object_get(d.root, "origin")
        var pts = d.object_get(d.root, "points")
        var rows = List[String]()
        for i in range(d.array_size(pts)):
            var p = d.at(pts, i)
            var v = wgs84_to_enu(
                d.number(d.at(p, 1)),
                d.number(d.at(p, 0)),
                0,
                d.number(d.at(origin, 1)),
                d.number(d.at(origin, 0)),
            )
            rows.append("[" + String(v.x) + "," + String(v.z) + "]")
        print("[" + String(",").join(rows) + "]")
        return
    if args[1] != "bake" or len(args) != 4:
        raise Error("expected bake input output.glb")
    var model = compile_city_program(d)
    var blob = encode_native_glb(model)
    if not blob or not write_file_durable(args[3], blob):
        raise Error("GLB export failed")
