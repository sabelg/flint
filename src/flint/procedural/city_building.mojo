"""Native articulated city building compiler. Builds semantic meshes and glTF joint animation."""
from std.collections import Dict, List, Set
from flint.assets.json import JsonDocument
from flint.assets.model import (
    NativeAnimation,
    NativeChannel,
    NativeMesh,
    NativeModel,
    NativeNode,
)
from flint.assets.retopo_bake import inspect_mesh_topology
from flint.core.math import Vec2, Vec3
from flint.core.transform import Quat
from flint.procedural.grammar_wfc import BuildingStyle, ScopeBox
from flint.procedural.shapes import box, merge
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


def compile_city_program_to_mesh(d: JsonDocument) raises -> NativeMesh:
    """Compiles a semantic city building program and bakes its articulated `NativeModel` nodes
    into a single world-space `NativeMesh` for unified `WorldRecipeGraph` / `Stage3D` rendering."""
    var model = compile_city_program(d)
    var baked_parts = List[NativeMesh]()
    for ri in range(len(model.roots)):
        var pivot_idx = model.roots[ri]
        if pivot_idx < 0 or pivot_idx >= len(model.nodes):
            continue
        ref pivot = model.nodes[pivot_idx]
        for ci in range(len(pivot.children)):
            var child_idx = pivot.children[ci]
            if child_idx < 0 or child_idx >= len(model.nodes):
                continue
            ref child = model.nodes[child_idx]
            if child.mesh < 0 or child.mesh >= len(model.meshes):
                continue
            var m = model.meshes[child.mesh].copy()
            var vc = m.vertex_count()
            for vi in range(vc):
                var lx = m.positions[vi * 3] * child.scale.x + child.translation.x
                var ly = m.positions[vi * 3 + 1] * child.scale.y + child.translation.y
                var lz = m.positions[vi * 3 + 2] * child.scale.z + child.translation.z
                var wp = pivot.translation + pivot.rotation.rotate(Vec3(lx, ly, lz))
                m.positions[vi * 3] = wp.x
                m.positions[vi * 3 + 1] = wp.y
                m.positions[vi * 3 + 2] = wp.z
            if len(m.normals) == vc * 3:
                for vi in range(vc):
                    var wn = pivot.rotation.rotate(
                        Vec3(m.normals[vi * 3], m.normals[vi * 3 + 1], m.normals[vi * 3 + 2])
                    ).normalized()
                    m.normals[vi * 3] = wn.x
                    m.normals[vi * 3 + 1] = wn.y
                    m.normals[vi * 3 + 2] = wn.z
            baked_parts.append(m^)
    if len(baked_parts) == 0:
        return NativeMesh()
    var merged = merge(baked_parts)
    merged.ensure_bounds()
    return merged^


def cga_building_to_city_program_json(
    scope: ScopeBox,
    style: BuildingStyle = BuildingStyle(),
    name: String = "cga_bldg",
) -> String:
    """Bridges a CGA `ScopeBox` + `BuildingStyle` into a version-one articulated city building
    JSON program (floor slabs, perimeter shell, roof cap & revolute entry door)."""
    var w = max(Float32(4.0), scope.size.x)
    var d = max(Float32(4.0), scope.size.z)
    var stories = max(1, min(12, style.stories))
    var sh = max(Float32(2.6), style.story_height)
    var ox = Float64(scope.origin.x)
    var oy = Float64(scope.origin.y)
    var oz = Float64(scope.origin.z)
    var yaw = Float64(scope.yaw_rad)
    var s = String('{"parts":[')
    var first = True
    for st in range(stories):
        if not first:
            s += ","
        first = False
        var sy_pos = oy + Float64(st) * Float64(sh)
        s += (
            '{"id":"' + name + '_slab_' + String(st) + '",'
            + '"pivot":[' + String(ox) + ',' + String(sy_pos) + ',' + String(oz) + '],'
            + '"yaw":' + String(yaw) + ','
            + '"offset":[0,0.12,0],'
            + '"size":[' + String(Float64(w)) + ',0.24,' + String(Float64(d)) + '],'
            + '"color":4291479748}'
        )
        s += (
            ',{"id":"' + name + '_core_' + String(st) + '",'
            + '"pivot":[' + String(ox) + ',' + String(sy_pos) + ',' + String(oz) + '],'
            + '"yaw":' + String(yaw) + ','
            + '"offset":[0,' + String(Float64(sh) * 0.5) + ',0],'
            + '"size":[' + String(Float64(w * Float32(0.96))) + ',' + String(Float64(sh - Float32(0.24))) + ',' + String(Float64(d * Float32(0.96))) + '],'
            + '"color":4290624440}'
        )
    # Articulated revolute entry door on front face
    s += (
        ',{"id":"' + name + '_entry_door",'
        + '"pivot":[' + String(ox) + ',' + String(oy) + ',' + String(oz + Float64(d) * 0.5) + '],'
        + '"yaw":' + String(yaw) + ','
        + '"offset":[0.55,1.1,0.06],'
        + '"size":[1.1,2.2,0.1],'
        + '"color":4285683784,'
        + '"joint":"revolute","limit":1.57}'
    )
    s += "]}"
    return s^
