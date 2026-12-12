"""Native articulated city building compiler. Builds semantic meshes and glTF joint animation."""
from std.collections import Set
from flint.assets.json import JsonDocument
from flint.assets.model import (
    NativeAnimation,
    NativeChannel,
    NativeModel,
    NativeNode,
)
from flint.assets.retopo_bake import inspect_mesh_topology
from flint.core.math import Vec2, Vec3
from flint.core.transform import Quat
from flint.procedural.shapes import box
from flint.procedural.vector2d import extrude_profile_with_holes


def num(d: JsonDocument, arr: Int, i: Int) -> Float32:
    return Float32(d.number(d.at(arr, i)))


def vec(d: JsonDocument, arr: Int) -> Vec3:
    return Vec3(num(d, arr, 0), num(d, arr, 1), num(d, arr, 2))


def ring(d: JsonDocument, arr: Int) -> List[Vec2]:
    var points = List[Vec2]()
    for i in range(d.array_size(arr)):
        var p = d.at(arr, i)
        points.append(Vec2(num(d, p, 0), -num(d, p, 1)))
    return points^


def add_rotation(mut channel: NativeChannel, q: Quat):
    channel.values.extend([q.x, q.y, q.z, q.w])


def compile_city_program(d: JsonDocument) raises -> NativeModel:
    """Compile a version-one semantic parts program to metric Y-up nodes and joint tracks."""
    if not d.valid or d.array_size(d.object_get(d.root, "parts")) == 0:
        raise Error("Expected a nonempty city parts program")
    var model = NativeModel()
    var clip = NativeAnimation()
    clip.name = "Open"
    clip.duration = 1
    var parts = d.object_get(d.root, "parts")
    var colors = Dict[UInt32, Int]()
    var names = Set[String]()
    for i in range(d.array_size(parts)):
        var p = d.at(parts, i)
        var pivot = NativeNode()
        pivot.name = d.text(d.object_get(p, "id"))
        if not pivot.name or pivot.name in names:
            raise Error("City part names must be unique")
        names.add(pivot.name)
        for key in ["pivot", "offset", "size"]:
            var field = d.object_get(p, key)
            if d.array_size(field) != 3:
                raise Error("Invalid city transform: " + pivot.name)
            for k in range(3):
                var coord = d.at(field, k)
                if d.nodes[coord].kind != 2:
                    raise Error("Invalid city coordinate: " + pivot.name)
        pivot.translation = vec(d, d.object_get(p, "pivot"))
        var yaw = Float32(d.number(d.object_get(p, "yaw")))
        pivot.rotation = Quat.from_axis_angle(Vec3(0, 1, 0), yaw)
        var node = NativeNode()
        node.name = pivot.name + "/shape"
        node.translation = vec(d, d.object_get(p, "offset"))
        node.scale = vec(d, d.object_get(p, "size"))
        if min(node.scale.x, min(node.scale.y, node.scale.z)) <= 0:
            raise Error("Invalid city part size")
        var rings = d.object_get(p, "rings")
        var color = UInt32(d.number(d.object_get(p, "color")))
        var profile = d.object_get(p, "profile")
        if profile >= 0:
            if not d.array_size(profile):
                raise Error("Empty architectural profile")
            var outlines = List[List[Vec2]]()
            for contour in range(d.array_size(profile)):
                var pts = List[Vec2]()
                var loop = d.at(profile, contour)
                for v in range(d.array_size(loop)):
                    var pt = d.at(loop, v)
                    pts.append(Vec2(num(d, pt, 0), num(d, pt, 1)))
                outlines.append(pts^)
            var outer = outlines.pop(0)
            var shape = extrude_profile_with_holes(outer, outlines, 1)
            if (
                not shape.triangle_count()
                or not inspect_mesh_topology(shape).watertight
            ):
                raise Error("Invalid architectural profile: " + pivot.name)
            for n in range(2, len(shape.positions), 3):
                shape.positions[n] -= 0.5
            shape.base_color = color
            node.mesh = len(model.meshes)
            model.meshes.append(shape^)
        elif rings >= 0:
            var holes = List[List[Vec2]]()
            for j in range(1, d.array_size(rings)):
                holes.append(ring(d, d.at(rings, j)))
            var slab = extrude_profile_with_holes(
                ring(d, d.at(rings, 0)), holes, 1
            )
            if (
                not slab.triangle_count()
                or not inspect_mesh_topology(slab).watertight
            ):
                raise Error("Invalid floor triangulation: " + pivot.name)
            for j in range(0, len(slab.positions), 3):
                var old = slab.positions[j + 1]
                slab.positions[j + 1] = slab.positions[j + 2]
                slab.positions[j + 2] = -old
            for j in range(0, len(slab.normals), 3):
                var old = slab.normals[j + 1]
                slab.normals[j + 1] = slab.normals[j + 2]
                slab.normals[j + 2] = -old
            slab.base_color = color
            node.mesh = len(model.meshes)
            model.meshes.append(slab^)
        else:
            if color not in colors:
                var cube = box()
                cube.base_color = color
                colors[color] = len(model.meshes)
                model.meshes.append(cube^)
            node.mesh = colors[color]
        var idx = len(model.nodes)
        var motion = d.text(d.object_get(p, "joint"))
        if motion == "revolute" or motion == "prismatic":
            var c = NativeChannel()
            c.times = [0.0, 1.0]
            c.node = idx
            var upper = Float32(d.number(d.object_get(p, "limit")))
            if motion == "revolute":
                c.path = 1
                add_rotation(c, pivot.rotation)
                add_rotation(
                    c, Quat.from_axis_angle(Vec3(0, 1, 0), yaw + upper)
                )
            else:
                c.path = 0
                var t = pivot.translation
                c.values = [t.x, t.y, t.z, t.x, t.y + upper, t.z]
            clip.channels.append(c^)
        pivot.children.append(idx + 1)
        model.roots.append(idx)
        model.nodes.append(pivot^)
        model.nodes.append(node^)
    if clip.channels:
        model.animations.append(clip^)
    return model^
