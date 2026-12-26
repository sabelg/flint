"""Check named trail obstacles against the authored walk, using the render job's placements."""
from std.sys import argv

from flint.assets.glb_native import load_native_glb
from flint.assets.json import parse_json
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.platform.os import read_bytes
from flint.render.unrender_fit import audit_walk_clearance
from build_overlook import path_x, worn_surface


def is_obstacle(name: String) -> Bool:
    return name.startswith("Trailhead left") or name.startswith("Trail stone ")


def main() raises:
    var job = parse_json(read_bytes(argv()[1]))
    var model = load_native_glb(job.text(job.object_get(job.root, "scene")))
    var edits = job.object_get(job.root, "placements")
    for i in range(job.array_size(edits)):
        var edit = job.at(edits, i)
        var name = job.text(job.object_get(edit, "node"))
        var pos = job.object_get(edit, "translation")
        for n in range(len(model.nodes)):
            if model.nodes[n].name == name:
                model.nodes[n].translation = Vec3(
                    Float32(job.number(job.at(pos, 0))), Float32(job.number(job.at(pos, 1))),
                    Float32(job.number(job.at(pos, 2))))
                break
    var targets = job.object_get(job.root, "bindings")
    for i in range(job.array_size(targets)):
        var name = job.text(job.object_get(job.at(targets, i), "node"))
        if is_obstacle(name):
            raise Error("The Alder trail check requires stationary trail rocks")
    var transforms = model.global_transforms()
    var rocks = List[NativeMesh]()
    var names = List[String]()
    for n in range(len(model.nodes)):
        ref node = model.nodes[n]
        if not is_obstacle(node.name) or node.mesh < 0:
            continue
        var mesh = model.meshes[node.mesh].copy()
        for v in range(mesh.vertex_count()):
            var i = v * 3
            var p = transforms[n].transform_point(Vec3(mesh.positions[i], mesh.positions[i+1], mesh.positions[i+2]))
            mesh.positions[i] = p.x
            mesh.positions[i+1] = p.y
            mesh.positions[i+2] = p.z
        rocks.append(mesh^)
        names.append(node.name.copy())
    if not len(rocks):
        raise Error("No named trail obstacles found in the selected scene")
    var points = List[Vec3]()
    for sample in range(22):
        var z = 18 - Float32(sample)*2
        var x = path_x(z)
        points.append(Vec3(x, worn_surface(x,z), z))
    var report = audit_walk_clearance(points, rocks, names)
    print(report.to_json())
    if not report.passed:
        raise Error("Rock inside the trail clearance")
