"""Geometry kernels for flint acvd. The front end resolves scene attributes and named primitives."""
from std.sys import argv
from std.collections import Set
from std.math import isfinite
from flint.physics.bvh import Bvh8MeshCollider
from flint.assets.glb_writer import encode_native_glb
from flint.assets.model import NativeMesh
from flint.assets.retopo_bake import retopo_mesh, RetopoConfig
from flint.core.math import Vec2, Vec3
from flint.assets.glb_native import load_native_glb
from flint.assets.image import encode_png
from flint.render.model_review import render_part_views
from flint.procedural.panel_cage import panel_cage
from flint.render.flip import flip_error_map, flip_heat_image, flip_mean
from flint.procedural.surface_tolerance import coverage
from flint.platform.os import read_bytes, write_file_durable
from flint.procedural.label_surface import label_surfaces
from flint.procedural.scan_registration import _nearest, directed_surface_distance, register_surface
from flint.procedural.surface_remesh import TriangleSurface, cluster_surface


def load_surface(path: String) raises -> TriangleSurface:
    var raw = read_bytes(path)
    var text = String(unsafe_from_utf8=raw)
    var words = text.split()
    if len(words) < 4 or String(words[0]) != "OFF":
        raise Error("expected a triangular OFF mesh")
    var nv = Int(String(words[1]))
    var nf = Int(String(words[2]))
    if (
        nv < 3
        or nf < 1
        or nv > len(words) // 3
        or nf > len(words) // 4
        or len(words) != 4 + 3 * nv + 4 * nf
    ):
        raise Error("incomplete triangular OFF mesh")
    var mesh = TriangleSurface()
    var k = 4
    for _ in range(nv):
        var p = Vec3(
            Float32(Float64(String(words[k]))),
            Float32(Float64(String(words[k + 1]))),
            Float32(Float64(String(words[k + 2]))),
        )
        if not (isfinite(p.x) and isfinite(p.y) and isfinite(p.z)):
            raise Error("non-finite coordinate")
        mesh.points.append(p)
        k += 3
    for _ in range(nf):
        if String(words[k]) != "3":
            raise Error("triangles required")
        for j in range(1, 4):
            var index = Int(String(words[k + j]))
            if index < 0 or index >= nv:
                raise Error("triangle index outside vertex array")
            mesh.indices.append(index)
        k += 4
    return mesh^


def _write(path: String, value: String) raises:
    var data = List[UInt8]()
    for byte in value.as_bytes():
        data.append(byte)
    if not write_file_durable(path, data):
        raise Error("could not write geometry result")


def rgb(path: String, width: Int, height: Int) raises -> List[UInt32]:
    var raw = read_bytes(path)
    if len(raw) != width * height * 3:
        raise Error("expected packed RGB frame")
    var out = List[UInt32]()
    for i in range(0, len(raw), 3):
        out.append((UInt32(raw[i]) << 16) | (UInt32(raw[i + 1]) << 8) | UInt32(raw[i + 2]))
    return out^


def read_features(mut native: NativeMesh, mut cfg: RetopoConfig, path: String) raises:
    var contents = String(unsafe_from_utf8=read_bytes(path))
    var words = contents.split()
    var n = native.vertex_count()
    if len(words) != n * 6:
        raise Error("expected six feature fields per source vertex")
    for i in range(n):
        if String(words[6 * i]) == "1":
            cfg.fixed_vertices.append(i)
        for k in range(2):
            native.texcoords.append(Float32(Float64(String(words[6 * i + 1 + k]))))
        for k in range(3):
            native.normals.append(Float32(Float64(String(words[6 * i + 3 + k]))))


def main() raises:
    var args = argv()
    var cmd = String(args[1])
    var out = String(args[3])
    if cmd == "flip":
        var width = Int(args[5])
        var height = Int(args[6])
        var error = flip_error_map(
            rgb(args[2], width, height),
            rgb(args[4], width, height),
            width,
            height,
            Float32(Float64(args[7])),
        )
        var heat = flip_heat_image(error)
        var pixels = List[UInt8]()
        for p in heat:
            pixels.extend([UInt8((p >> 16) & 255), UInt8((p >> 8) & 255), UInt8(p & 255)])
        if not write_file_durable(String(args[8]), pixels):
            raise Error("could not save heatmap")
        _write(out, '{"mean":' + String(flip_mean(error)) + "}")
        return
    if cmd == "labels":
        var data = read_bytes(String(args[2]))
        var space = Vec3(
            Float32(Float64(args[7])), Float32(Float64(args[8])), Float32(Float64(args[9]))
        )
        var origin = Vec3(
            Float32(Float64(args[10])), Float32(Float64(args[11])), Float32(Float64(args[12]))
        )
        var model = label_surfaces(
            data,
            Int(args[4]),
            Int(args[5]),
            Int(args[6]),
            space,
            origin,
            len(args) > 13 and args[13] == "1",
        )
        var encoded = encode_native_glb(model)
        if not write_file_durable(out, encoded):
            raise Error("could not write label scene")
        return
    var mesh = load_surface(String(args[2]))
    if cmd == "panel-cage":
        var uvs = List[Vec2]()
        var raw = String(unsafe_from_utf8=read_bytes(String(args[5])))
        var words = raw.split()
        for i in range(0, len(words), 2):
            uvs.append(Vec2(Float32(Float64(String(words[i]))), Float32(Float64(String(words[i + 1])))))
        var cage = panel_cage(mesh, uvs, Float32(Float64(args[4])))
        var lines = List[String]()
        for p in cage.positions:
            lines.append("v " + String(p.x) + " " + String(p.y) + " " + String(p.z))
        if uvs:
            for uv in cage.uvs:
                lines.append("vt " + String(uv.x) + " " + String(uv.y))
        for face in range(cage.num_faces()):
            var line = String("f")
            for i in range(cage.face_offsets[face], cage.face_offsets[face + 1]):
                line += " " + String(cage.face_verts[i] + 1)
                if uvs:
                    line += "/" + String(cage.face_uvs[i] + 1)
            lines.append(line^)
        for i in range(len(cage.edge_sharpness)):
            lines.append(
                "t crease 2/1/0 " + String(cage.edge_v0[i]) + " " + String(cage.edge_v1[i]) + " 10"
            )
        _write(out, "\n".join(lines) + "\n")
    elif cmd == "auto-lod":
        auto_lod(mesh, out)
    elif cmd == "remesh":
        var pins = List[Int]()
        for i in range(7, len(args)):
            pins.append(Int(args[i]))
        var result = cluster_surface(
            mesh, Int(args[4]), Float32(Float64(args[5])), pins, args[6] == "1"
        )
        _write(
            out,
            '{"source":'
            + String(result.representatives)
            + ',"indices":'
            + String(result.indices)
            + "}",
        )
    elif cmd == "envelope":
        var other = load_surface(String(args[4]))
        var tol = Float32(Float64(args[5]))
        var depth = Int(args[6])
        var f = coverage(mesh, other, tol, depth)
        var b = coverage(other, mesh, tol, depth)
        _write(out, '{"forward":' + String(f) + ',"backward":' + String(b) + "}")
    elif cmd == "distance":
        var other = load_surface(String(args[4]))
        var forward = directed_surface_distance(mesh, other, Int(args[5]))
        var backward = directed_surface_distance(other, mesh, Int(args[5]))
        _write(
            out,
            '{"source_mean":'
            + String(forward[0])
            + ',"target_mean":'
            + String(backward[0])
            + ',"sampled_hausdorff":'
            + String(max(forward[1], backward[1]))
            + "}",
        )
    elif cmd == "align":
        var target = load_surface(String(args[4]))
        var pairs = List[Int]()
        for i in range(9, len(args)):
            var idx = Int(args[i])
            if idx < 0 or idx >= (len(mesh.points) if (i - 9) % 2 == 0 else len(target.points)):
                raise Error("landmark index outside mesh")
            pairs.append(idx)
        var fit = register_surface(
            mesh, target, Int(args[5]), args[6] == "1", args[7] == "1", Float32(Float64(args[8])), pairs
        )
        var q = fit.rotation
        var t = fit.translation
        var src_ids = List[Int32]()
        for i in mesh.indices:
            src_ids.append(Int32(i))
        var src_tree = Bvh8MeshCollider.build(mesh.points, src_ids)
        var reverse_inliers = 0
        var tol = Float32(Float64(args[8]))
        for p in target.points:
            var local = q.conjugate().rotate(p - t)
            if local.distance_to(_nearest(src_tree, local)) <= tol:
                reverse_inliers += 1
        var aligned = List[Float32]()
        for point in mesh.points:
            var v = q.rotate(point) + t
            aligned.append(v.x)
            aligned.append(v.y)
            aligned.append(v.z)
        var rotation: List[Float64] = [Float64(q.x), Float64(q.y), Float64(q.z), Float64(q.w)]
        var translation: List[Float64] = [Float64(t.x), Float64(t.y), Float64(t.z)]
        _write(
            out,
            '{"rotation":'
            + String(rotation)
            + ',"translation":'
            + String(translation)
            + ',"positions":'
            + String(aligned)
            + ',"distances":'
            + String(fit.distances)
            + ',"target_overlap":'
            + String(Float64(reverse_inliers) / Float64(len(target.points)))
            + ',"iterations":'
            + String(fit.iterations)
            + "}",
        )
    elif cmd == "qem":
        var native = NativeMesh()
        for p in mesh.points:
            native.positions.append(p.x)
            native.positions.append(p.y)
            native.positions.append(p.z)
        native.indices = mesh.indices.copy()
        var cfg = RetopoConfig(target_faces=Int(args[4]))
        if len(args) > 5:
            cfg.retain_endpoints = True
            read_features(native, cfg, String(args[5]))
        var result = retopo_mesh(native, cfg)
        _write(
            out,
            '{"source":'
            + String(result.source_vertices)
            + ',"positions":'
            + String(result.mesh.positions)
            + ',"indices":'
            + String(result.mesh.indices)
            + "}",
        )
    else:
        raise Error("unknown geometry operation")


def auto_lod(surface: TriangleSurface, result_path: String) raises:
    var args = argv()
    var model = load_native_glb(String(args[4]))
    if len(model.meshes) != 1:
        raise Error("camera review requires one readable primitive")
    ref mesh = model.meshes[0]
    if mesh.vertex_count() != len(surface.points) or mesh.indices != surface.indices:
        raise Error("camera geometry differs from the indexed source")
    var cfg = RetopoConfig()
    cfg.retain_endpoints = True
    # QEM consumes the authored endpoint features; the renderer keeps the GLB material.
    var geometry = mesh.copy()
    geometry.normals.clear()
    geometry.texcoords.clear()
    read_features(geometry, cfg, String(args[5]))
    if args[9] == "flat":
        mesh.normals.clear()
    var lo = surface.points[surface.indices[0]]
    var hi = lo
    var referenced = Set[Int]()
    for index in surface.indices:
        referenced.add(index)
        var p = surface.points[index]
        lo = Vec3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
        hi = Vec3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
    var extent = max(
        Float64(hi.x) - Float64(lo.x), Float64(hi.y) - Float64(lo.y), Float64(hi.z) - Float64(lo.z)
    )
    if extent <= 0:
        raise Error("cannot review a zero-size part")
    var center = hi * 0.5 + lo * 0.5
    var scale = 2 / extent
    var size = 160
    var reference = render_part_views(mesh, model.textures, surface.indices, center, scale, size)
    var tolerance = Float32(Float64(args[6]))
    var limit = Float32(Float64(args[7]))
    var best_faces = len(surface.indices) // 3
    var best_budget = 0
    var best_indices = List[Int]()
    var best_endpoints = List[Int]()
    var attempts = List[String]()
    for i in range(10, len(args)):
        cfg.target_faces = Int(args[i])
        var candidate = retopo_mesh(geometry, cfg)
        var count = len(candidate.mesh.indices) // 3
        var row = '{"budget":' + String(cfg.target_faces) + ',"triangles":' + String(count)
        var kept = Set[Int]()
        for idx in candidate.source_vertices:
            kept.add(idx)
        var valid = count > 0
        for p in cfg.fixed_vertices:
            if p in referenced and p not in kept:
                valid = False
        if not valid:
            attempts.append(row + ',"passed":false,"reason":"empty or lost pinned vertex"}')
            continue
        var remapped = List[Int]()
        for idx in candidate.mesh.indices:
            remapped.append(candidate.source_vertices[idx])
        var reduced = TriangleSurface()
        reduced.points = surface.points.copy()
        reduced.indices = remapped^
        var forward = coverage(surface, reduced, tolerance, 10)
        var backward = coverage(reduced, surface, tolerance, 10)
        var frames = render_part_views(mesh, model.textures, reduced.indices, center, scale, size)
        var worst: Float32 = -1
        var worst_view = 0
        var worst_heat = List[Float32]()
        var scores = List[Float32]()
        for v in range(6):
            var heat = flip_error_map(reference[v], frames[v], size, size, 67)
            var score = Float32(flip_mean(heat))
            if not isfinite(score):
                raise Error("nonfinite view score")
            scores.append(score)
            if score > worst:
                worst = score
                worst_view = v
                worst_heat = heat^
        var pixels = flip_heat_image(worst_heat)
        var name = "budget-" + String(cfg.target_faces) + ".png"
        var png = encode_png(pixels, size, size)
        if not write_file_durable(String(args[8]) + "/" + name, png):
            raise Error("could not save candidate heatmap")
        var passed = forward == 1 and backward == 1 and worst <= limit
        row += ',"envelope":[' + String(forward) + "," + String(backward) + "]"
        row += ',"view_means":' + String(scores) + ',"worst_view":' + String(worst_view)
        row += ',"worst_mean":' + String(worst) + ',"heatmap":"' + name + '"'
        attempts.append(row + ',"passed":' + ("true" if passed else "false") + "}")
        if passed and count < best_faces:
            best_faces = count
            best_budget = cfg.target_faces
            best_indices = candidate.mesh.indices.copy()
            best_endpoints = candidate.source_vertices.copy()
    _write(
        result_path,
        '{"triangles":'
        + String(best_faces)
        + ',"budget":'
        + String(best_budget)
        + ',"source":'
        + String(best_endpoints)
        + ',"indices":'
        + String(best_indices)
        + ',"candidates":['
        + ",".join(attempts)
        + "]}",
    )
