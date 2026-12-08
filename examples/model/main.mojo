"""Headless Flint model evaluator, GLB exporter and software preview."""
from std.math import isfinite
from std.sys import argv
from std.time import perf_counter_ns
from flint.render.model_review import render_model_contact_sheet, render_model_material_preview
from flint.assets.glb_native import parse_native_glb
from flint.assets.glb_writer import encode_native_glb
from flint.assets.image import encode_png
from flint.assets.model import NativeMesh, NativeModel
from flint.core.math import Vec3
from flint.platform.os import file_size, read_stream, write_file_durable
from flint.procedural.model_assembly import evaluate_model_assembly, is_model_assembly
from flint.procedural.model_recipe import parse_model_recipe
from flint.procedural.sdf import contour_sdf, compute_sdf_bounding_hull
from flint.render.simd_canvas import Camera3D, SimdCanvas


comptime USAGE = "flint model RECIPE|- [--out MODEL.glb] [--preview VIEW.png] [--sheet SHEET.png] [--finish FINISH.png] [--resolution 8..96] [--backfaces] [--turn DEGREES] [--timings]"


def _preview(mesh: NativeMesh, low: Vec3, high: Vec3) -> List[UInt8]:
    var canvas = SimdCanvas(640, 480)
    canvas.clear_gradient_simd(0x192735, 0x304454)
    var cam = Camera3D(640, 480, Vec3(1.25, 1.25, 1.7), Vec3())
    cam.ortho_height = 1.55
    var center = (low + high) * Float32(0.5)
    var span = high - low
    var scale = Float32(1.5) / span.length()
    var points = List[Vec3](capacity=mesh.vertex_count())
    for i in range(mesh.vertex_count()):
        var j = 3 * i
        points.append((Vec3(mesh.positions[j], mesh.positions[j + 1], mesh.positions[j + 2]) - center) * scale)
    for t in range(0, len(mesh.indices), 3):
        canvas.draw_tri_3d_lit(cam, points[mesh.indices[t]], points[mesh.indices[t + 1]],
                               points[mesh.indices[t + 2]], 0xFFC5D9DE)
    return encode_png(canvas.pixels, canvas.width, canvas.height)


def _json_vec(p: Vec3) -> String:
    return "[" + String(p.x) + "," + String(p.y) + "," + String(p.z) + "]"


def _save(path: String, mut pixels: List[UInt8]) raises:
    if not pixels or not write_file_durable(path, pixels):
        raise Error("could not write " + path)


def main() raises:
    var args = argv()
    if len(args) == 2 and (args[1] == "--help" or args[1] == "-h"):
        print(USAGE)
        print("Start with a solid shape or use 'assembly 1' for named parts and placements.")
        print("--sheet renders front, side, top and three-quarter clay views.")
        print("--backfaces highlights visible reversed winding on the clay sheet.")
        print("--turn rotates the finished asset about Y under the fixed lights.")
        print("--finish renders the exported GLB under fixed workshop lighting.")
        print("--preview renders a legacy shape in clay or an assembly with its materials.")
        return
    if len(args) < 2:
        raise Error(USAGE)
    var out = String("")
    var preview = String("")
    var sheet = String("")
    var finish = String("")
    var timings = False
    var backfaces = False
    var turn: Float32 = 0
    var res = 32
    var i = 2
    while i < len(args):
        var option = String(args[i])
        i += 1
        if option == "--timings":
            timings = True
            continue
        if option == "--backfaces":
            backfaces = True
            continue
        if i == len(args):
            raise Error(USAGE)
        var value = String(args[i])
        i += 1
        if option == "--out" and value.endswith(".glb"):
            out = value
        elif option == "--preview" and value.endswith(".png"):
            preview = value
        elif option == "--sheet" and value.endswith(".png"):
            sheet = value
        elif option == "--finish" and value.endswith(".png"):
            finish = value
        elif option == "--turn":
            turn = Float32(Float64(value))
            if not isfinite(turn) or abs(turn) > 36000:
                raise Error("turn must be finite and within 100 revolutions")
        elif option == "--resolution":
            res = Int(value)
            if res < 8 or res > 96:
                raise Error("resolution must be between 8 and 96")
        else:
            raise Error(USAGE)
    if (sheet and (sheet == preview or sheet == finish)) or (finish and finish == preview):
        raise Error("give each review image a distinct output path")
    if backfaces and not sheet:
        raise Error("--backfaces requires --sheet")
    var path = String(args[1])
    var source: String
    if path == "-":
        var bytes = read_stream("/dev/stdin", 1024 * 1024 + 1)
        if len(bytes) > 1024 * 1024:
            raise Error("stdin recipe exceeds 1 MiB")
        source = String(from_utf8=bytes)
    else:
        if file_size(path) > 1024 * 1024:
            raise Error("recipe exceeds 1 MiB")
        with open(path, "r") as f:
            source = f.read()
    var started = perf_counter_ns()
    var assembly = is_model_assembly(source)
    if turn != 0 and not finish and not (assembly and preview):
        raise Error("--turn requires a finish preview")
    var model = NativeModel()
    var report: String
    var low = Vec3()
    var high = Vec3()
    if assembly:
        var result = evaluate_model_assembly(source, res)
        swap(model, result.model)
        report = result.report
    else:
        var recipe = parse_model_recipe(source)
        var mesh = contour_sdf(recipe.graph, recipe.config(res))
        if mesh.triangle_count() == 0:
            raise Error("the sampled result is empty; check the recipe or increase resolution")
        var hull = compute_sdf_bounding_hull(mesh)
        low = hull.aabb_min
        high = hull.aabb_max
        report = ('{"vertices":' + String(mesh.vertex_count()) + ',"triangles":' + String(mesh.triangle_count())
                  + ',"bounds_min":' + _json_vec(low) + ',"bounds_max":' + _json_vec(high) + "}")
        model.meshes.append(mesh^)
    var evaluated = perf_counter_ns()
    var glb = List[UInt8]()
    var review = NativeModel()
    var reimport = sheet or finish or (assembly and preview)
    if out or reimport:
        glb = encode_native_glb(model)
        if not glb:
            raise Error("GLB export failed")
        if reimport:
            review = parse_native_glb(glb)
            if len(review.meshes) != len(model.meshes) or not review.nodes:
                raise Error("could not reimport the complete GLB for review")
    var encoded = perf_counter_ns()
    var clay_png = List[UInt8]()
    var finish_png = List[UInt8]()
    var legacy_png = List[UInt8]()
    if sheet:
        clay_png = render_model_contact_sheet(review, backfaces)
    if finish or (assembly and preview):
        finish_png = render_model_material_preview(review, turn)
    if preview and not assembly:
        legacy_png = _preview(model.meshes[0], low, high)
    var rendered = perf_counter_ns()
    if preview:
        if assembly:
            _save(preview, finish_png)
        else:
            _save(preview, legacy_png)
    if sheet:
        _save(sheet, clay_png)
    if finish:
        _save(finish, finish_png)
    if out:
        _save(out, glb)
    if timings:
        var written = perf_counter_ns()
        report = (String(report[byte=0:report.byte_length() - 1]) + ',"timings_ms":{"evaluate":'
                  + String(Float64(evaluated - started) / 1e6) + ',"encode_and_reimport":'
                  + String(Float64(encoded - evaluated) / 1e6) + ',"render":'
                  + String(Float64(rendered - encoded) / 1e6) + ',"write":'
                  + String(Float64(written - rendered) / 1e6) + '},"glb_bytes":' + String(len(glb)) + '}')
    print(report)
