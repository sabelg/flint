"""Prisma Studio v1 documents, material slots, local meshes, arrays and pose sampling."""
from std.math import cos, sin, isfinite, abs
from flint.core.math import Vec2, Vec3, Quat
from flint.core.json import JsonDocument, parse_json
from flint.core.json_write import json_text, json_quote
from flint.prisma.portrait import bust, groom, Reference
from flint.prisma.nectar import nectar
from flint.prisma.lab_models import coins, ruby
from flint.prisma.models import trefoil, atelier, fluted, strawberry, raspberry
from flint.prisma.geometry import (
    Solid,
    box,
    lathe,
    cylinder,
    sphere,
    torus,
    extrude,
    sweep,
    drilled_plate,
    require,
    unit,
    mul,
    PI,
)
from flint.prisma.boolean import combine_solids
from flint.procedural.brep import (
    Vec3d,
    BRepFace,
    BRepSolid,
    triangulate_brep_face,
)

comptime PRESETS = """{
  "chrome": {"color":[0.74,0.78,0.82],"metal":1,"rough":0.095},
  "brushedAluminum": {"color":[0.88,0.90,0.92],"metal":1,"rough":0.38,"anisotropy":0.83},
  "polishedBrass": {"color":[0.83,0.46,0.144],"metal":0.97,"rough":0.18},
  "stainlessSteel": {"color":[0.49,0.53,0.57],"metal":0.92,"rough":0.25},
  "walnut": {"color":[0.205,0.061,0.021],"metal":0,"rough":0.27,"grain":1},
  "porcelain": {"color":[0.90,0.82,0.70],"metal":0,"rough":0.14},
  "opticalGlass": {"color":[0.96,0.99,1],"metal":0,"rough":0,"ior":1.515},
  "rubber": {"color":[0.009,0.011,0.012],"metal":0,"rough":0.58},
  "lacquer": {"color":[0.014,0.093,0.075],"metal":0.18,"rough":0.36,"coat":1}
}
"""


def document(data: List[UInt8]) raises -> JsonDocument:
    require(len(data) > 0 and len(data) <= 1048576, "Expected 1..1048576 JSON bytes")
    var d = parse_json(data)
    require(d.valid and d.root >= 0, "Invalid JSON")
    for node in d.nodes:
        if node.kind == 5:
            var seen = Dict[String, Int]()
            for k in node.keys:
                require(k not in seen, "Duplicate JSON key " + k)
                seen[k] = 1
    return d^


def fields(d: JsonDocument, i: Int, allowed: String) raises:
    require(i >= 0 and d.nodes[i].kind == 5, "Expected object")
    var keys = " " + allowed + " "
    for k in d.nodes[i].keys:
        require(
            k.byte_length() > 0
            and k.find(" ").or_else(-1) < 0
            and keys.find(" " + k + " ").or_else(-1) >= 0,
            "Unexpected field " + k,
        )


def ident(s: String) raises -> String:
    require(s.byte_length() > 0 and s.byte_length() <= 64, "Expected 1..64 name characters")
    var i = 0
    for b in s.as_bytes():
        require(
            (b >= 65 and b <= 90)
            or (b >= 97 and b <= 122)
            or (i > 0 and ((b >= 48 and b <= 57) or b == 45 or b == 95)),
            "Invalid name " + s,
        )
        i += 1
    return s


def num(d: JsonDocument, i: Int, low: Float32 = -5000, high: Float32 = 5000) raises -> Float32:
    require(i >= 0 and d.nodes[i].kind == 2, "Expected number")
    var x = Float32(d.number(i))
    require(isfinite(x) and x >= low and x <= high, "Number outside valid range")
    return x


def opt(
    d: JsonDocument, i: Int, k: String, default: Float32 = 0, low: Float32 = 0, high: Float32 = 5000
) raises -> Float32:
    var j = d.object_get(i, k)
    if j == -1:
        return default
    return num(d, j, low, high)


def count(d: JsonDocument, i: Int, k: String, default: Int = -1, high: Int = 256) raises -> Int:
    var j = d.object_get(i, k)
    if j < 0 and default >= 0:
        return default
    var v = d.integer(j, -1)
    require(v >= 1 and v <= high and d.number_text(j) == String(v), "Invalid integer " + k)
    return v


def flag(d: JsonDocument, i: Int, k: String) raises -> Bool:
    var j = d.object_get(i, k)
    require(j < 0 or d.nodes[j].kind == 1, "Expected boolean " + k)
    return d.boolean(j)


def vec(d: JsonDocument, i: Int, lo: Float32 = -5000, hi: Float32 = 5000) raises -> Vec3:
    require(d.array_size(i) == 3, "Expected XYZ vector")
    return Vec3(num(d, d.at(i, 0), lo, hi), num(d, d.at(i, 1), lo, hi), num(d, d.at(i, 2), lo, hi))


def vector(d: JsonDocument, i: Int, k: String, default: Vec3 = Vec3()) raises -> Vec3:
    var j = d.object_get(i, k)
    if j < 0:
        return default
    return vec(d, j)


def rotation(v: Vec3) -> Quat:
    var a = v * (PI / 360)
    return (
        Quat(0, 0, sin(a.z), cos(a.z)) * Quat(0, sin(a.y), 0, cos(a.y)) * Quat(sin(a.x), 0, 0, cos(a.x))
    ).normalized()


@fieldwise_init
struct Ink(Copyable, ImplicitlyCopyable, Movable):
    var color: Vec3
    var metal: Float32
    var rough: Float32
    var ior: Float32
    var grain: Float32
    var coat: Float32
    var anisotropy: Float32


def ink(d: JsonDocument, i: Int, presets: JsonDocument) raises -> Ink:
    fields(d, i, "preset color metal rough ior grain coat anisotropy")
    var p = d.object_get(i, "preset")
    var slot = presets.object_get(presets.root, d.text(p))
    require(p < 0 or slot >= 0, "Unknown preset")
    var c = d.object_get(i, "color")
    var color = vec(d, c, 0, 1) if c >= 0 else vec(presets, presets.object_get(slot, "color"), 0, 1)
    var metal = opt(d, i, "metal", opt(presets, slot, "metal", -1), 0, 1)
    var rough = opt(d, i, "rough", opt(presets, slot, "rough", -1), 0, 1)
    var ior = opt(d, i, "ior", opt(presets, slot, "ior", 1), 1, 2.5)
    var grain = opt(d, i, "grain", opt(presets, slot, "grain"), 0, 1)
    var coat = opt(d, i, "coat", opt(presets, slot, "coat"), 0, 1)
    var aniso = opt(d, i, "anisotropy", opt(presets, slot, "anisotropy"), 0, 1)
    require(metal >= 0 and rough >= 0, "Missing metal/rough")
    require(
        ior == 1 or (ior >= 1.001 and metal + grain + rough + coat + aniso == 0), "Invalid glass parameters"
    )
    return Ink(color, metal, rough, ior, grain, coat, aniso)


# Use centimetres inside BSP. The fixed 1e-5 weld grid then corresponds to
# 0.0001 mm, above the roundoff of typical float32 product coordinates.
comptime BSP_SCALE = Float32(0.1)


def to_brep(s: Solid) raises -> BRepSolid:
    require(len(s.indices) <= 98304, "Boolean input exceeds 32768 triangles")
    var b = BRepSolid()
    for p in s.points:
        _ = b.add_vertex(p * BSP_SCALE)
    for j in range(0, len(s.indices), 3):
        var a = s.points[s.indices[j]]
        var n = unit((s.points[s.indices[j + 1]] - a).cross(s.points[s.indices[j + 2]] - a))
        var f = BRepFace(j // 3, n)
        f.outer = [s.indices[j], s.indices[j + 1], s.indices[j + 2]]
        b.faces.append(f^)
    return b^


def operand(d: JsonDocument, i: Int, mut budget: Int, depth: Int) raises -> BRepSolid:
    var pos = vector(d, i, "pos")
    var rot = vector(d, i, "rot")
    var q = rotation(rot)
    if d.text(d.object_get(i, "shape")) != "boolean":
        var mesh = shape(d, i, budget, depth)
        mesh.transform(pos, q)
        return to_brep(mesh)
    budget -= 1
    require(depth <= 8 and budget >= 0, "Boolean nesting limit")
    fields(d, i, "shape pos rot op left right")
    var b = combine(d, i, budget, depth)
    if rot.dot(rot) > 0 or pos.dot(pos) > 0:
        for j in range(len(b.vertices)):
            var v = q.rotate(b.vertices[j]) + pos * BSP_SCALE
            b.vertices[j] = v
            b.vertices_f64[j] = Vec3d.from_vec3(v)
    return b^


def combine(d: JsonDocument, i: Int, mut budget: Int, depth: Int) raises -> BRepSolid:
    var aa = operand(d, d.object_get(i, "left"), budget, depth + 1)
    var bb = operand(d, d.object_get(i, "right"), budget, depth + 1)
    var op = d.text(d.object_get(i, "op"))
    require(op == "union" or op == "intersection" or op == "difference", "Invalid boolean operation")
    var result = combine_solids(aa, bb, op)
    require(len(result.faces) > 0 and len(result.faces) <= 32768, "Empty or oversized boolean")
    return result^


def flatten(result: BRepSolid) raises -> Solid:
    # BSP cells are convex. A centre fan retains every stitched boundary
    # edge including collinear cuts left by the other operand.
    var s = Solid()
    for f in result.faces:
        var n = len(f.outer)
        var center = Vec3()
        var k = len(s.points)
        for j in f.outer:
            var p = result.vertices[j] * (1 / BSP_SCALE)
            center = center + p
            s.vertex(p, f.normal)
        if n == 3:
            s.face(k, k + 1, k + 2)
        else:
            s.vertex(center * (1 / Float32(n)), f.normal)
            for j in range(n):
                s.face(k + n, k + j, k + (j + 1) % n)
        require(len(s.indices) <= 98304, "Boolean triangle limit")
    require(len(s.indices) > 0, "Empty boolean")
    return s^


def shape(d: JsonDocument, i: Int, mut budget: Int, depth: Int = 0) raises -> Solid:
    budget -= 1
    require(depth <= 8 and budget >= 0, "Boolean nesting limit")
    var kind = d.text(d.object_get(i, "shape"))
    var common = String("shape pos rot")
    if depth == 0:
        common += " parent material repeat motion mirror"
    if kind == "boolean":
        fields(d, i, common + " op left right")
        return flatten(combine(d, i, budget, depth))
    if kind == "triangle":
        fields(d, i, common + " path")
        var vertices = d.object_get(i, "path")
        require(d.array_size(vertices) == 3, "Expected three triangle vertices")
        var a = vec(d, d.at(vertices, 0))
        var b = vec(d, d.at(vertices, 1))
        var c = vec(d, d.at(vertices, 2))
        var n = (b - a).cross(c - a)
        require(n.length_squared() > 1e-16, "Degenerate triangle")
        var mesh = Solid()
        mesh.vertex(a, unit(n))
        mesh.vertex(b, unit(n))
        mesh.vertex(c, unit(n))
        mesh.face(0, 1, 2)
        return mesh^
    if kind == "box":
        fields(d, i, common + " size corner bevel sides")
        return box(
            vec(d, d.object_get(i, "size"), 0.01),
            opt(d, i, "corner"),
            opt(d, i, "bevel"),
            count(d, i, "sides", 6, 64),
        )
    var height = opt(d, i, "height", -1, 0.01)
    var r = opt(d, i, "radius", -1, 0.01)
    if kind == "coins" or kind == "ruby" or kind == "ruby_styles":
        fields(d, i, common)
        if kind == "coins":
            return coins()
        return ruby(kind == "ruby_styles")
    if kind == "nectar" or kind == "styles" or kind == "down":
        fields(d, i, common)
        return nectar(kind)
    if kind == "portrait":
        fields(d, i, common)
        return bust()
    if kind == "fibers":
        fields(d, i, common + " steps")
        return groom(Reference(1, 1, [Vec3()]), count(d, i, "steps", 1500, 6000))
    if kind == "trefoil":
        fields(d, i, common + " radius steps sides")
        return trefoil(r, count(d, i, "steps", 256, 512), count(d, i, "sides", 48))
    if kind == "fluted":
        fields(d, i, common + " radius height bevel sides")
        return fluted(r, height, opt(d, i, "bevel"), count(d, i, "sides", 0))
    if kind == "bottle" or kind == "cavity" or kind == "meniscus" or kind == "lens":
        fields(d, i, common)
        return atelier(kind)
    if kind == "raspberry":
        fields(d, i, common)
        return raspberry()
    if kind == "strawberry" or kind == "pips" or kind == "crown":
        fields(d, i, common)
        return strawberry(kind)
    if kind == "cylinder":
        fields(d, i, common + " radius height bevel sides")
        return cylinder(r, height, opt(d, i, "bevel"), count(d, i, "sides", 48))
    if kind == "sphere":
        fields(d, i, common + " radius sides")
        return sphere(r, count(d, i, "sides", 32))
    if kind == "torus":
        fields(d, i, common + " radius tube sides steps")
        return torus(
            r, num(d, d.object_get(i, "tube"), 0.01), count(d, i, "sides", 48), count(d, i, "steps", 12)
        )
    if kind == "plate":
        fields(d, i, common + " columns rows pitch height radius sides")
        return drilled_plate(
            count(d, i, "columns"),
            count(d, i, "rows"),
            num(d, d.object_get(i, "pitch"), 0.01),
            height,
            r,
            count(d, i, "sides", 16),
        )
    var path = d.object_get(i, "path" if kind == "sweep" else "outline" if kind == "extrude" else "profile")
    var n = d.array_size(path)
    require(n >= 2 and n <= 256, "Invalid shape or path " + kind)
    var pts = List[Vec3]()
    var profile = List[Vec2]()
    for j in range(n):
        var point = d.at(path, j)
        if kind == "sweep":
            pts.append(vec(d, point))
        else:
            require(d.array_size(point) == 2)
            var x = num(d, d.at(point, 0))
            var y = num(d, d.at(point, 1))
            profile.append(Vec2(x, y))
            pts.append(Vec3(x, 0, y))
    if kind == "lathe":
        fields(d, i, common + " profile sides closed smooth")
        return lathe(profile, count(d, i, "sides", 48), flag(d, i, "closed"), flag(d, i, "smooth"))
    if kind == "sweep":
        fields(d, i, common + " path radius sides")
        return sweep(pts, r, count(d, i, "sides", 16))
    require(kind == "extrude", "Unknown primitive " + kind)
    fields(d, i, common + " outline height")
    return extrude(pts, height)


@fieldwise_init
struct Key(Copyable, ImplicitlyCopyable, Movable):
    var time: Float32
    var p: Vec3
    var q: Quat


@fieldwise_init
struct Part(Copyable, Movable):
    var name: String
    var parent: String
    var mesh: Int
    var material: Int
    var local: Key
    var world: Key
    var track: List[Key]


def sample(keys: List[Key], t: Float32) -> Key:
    for i in range(1, len(keys)):
        var a = keys[i - 1]
        var b = keys[i]
        if t <= b.time:
            var u = (t - a.time) / (b.time - a.time)
            return Key(t, a.p + (b.p - a.p) * u, a.q.slerp(b.q, u))
    return keys[len(keys) - 1]


def mesh_key(d: JsonDocument, i: Int) -> String:
    var key = String()
    for k in [
        "shape",
        "size",
        "corner",
        "bevel",
        "sides",
        "radius",
        "height",
        "tube",
        "steps",
        "columns",
        "rows",
        "pitch",
        "profile",
        "closed",
        "smooth",
        "path",
        "outline",
        "op",
        "left",
        "right",
    ]:
        var v = d.object_get(i, k)
        if v >= 0:
            key += k + "=" + json_text(d, v) + ";"
    return key^


struct Scene(Movable):
    var materials: List[Ink]
    var names: List[String]
    var meshes: List[Solid]
    var parts: List[Part]
    var lookup: Dict[String, Int]
    var eye: Vec3
    var target: Vec3
    var background: Vec3
    var fov: Float32
    var light: Float32
    var holes: Int
    var triangles: Int
    var vertices: Int
    var solids: Int
    var time: Float32

    def __init__(out self, d: JsonDocument, time: Float32 = 0) raises:
        var root = d.root
        fields(d, root, "version materials parts camera background light")
        _ = count(d, root, "version", -1, 1)
        require(time >= 0 and time <= 3600, "Invalid time")
        var camera = d.object_get(root, "camera")
        fields(d, camera, "eye target fov")
        self.eye = vec(d, d.object_get(camera, "eye"))
        self.target = vec(d, d.object_get(camera, "target"))
        var delta = self.eye - self.target
        require(delta.x * delta.x + delta.z * delta.z > 0.0001, "Vertical camera")
        self.fov = num(d, d.object_get(camera, "fov"), 1, 150)
        self.light = opt(d, root, "light", 0, -360, 360)
        var bg = d.object_get(root, "background")
        self.background = vec(d, bg, 0, 1) if bg >= 0 else Vec3(0.15, 0.16, 0.17)
        self.materials = []
        self.names = []
        self.meshes = []
        self.parts = []
        self.lookup = {}
        self.holes = 0
        self.triangles = 0
        self.vertices = 0
        self.solids = 0
        self.time = time
        var presets = document(List[UInt8](String(PRESETS).as_bytes()))
        var palette = d.object_get(root, "materials")
        require(
            palette >= 0 and d.nodes[palette].kind == 5 and 1 <= len(d.nodes[palette].keys) <= 256,
            "Invalid materials",
        )
        var slots = Dict[String, Int]()
        for k in d.nodes[palette].keys:
            slots[ident(k)] = len(self.names)
            self.names.append(k)
            self.materials.append(ink(d, d.object_get(palette, k), presets))
        var nodes = d.object_get(root, "parts")
        require(
            nodes >= 0 and d.nodes[nodes].kind == 5 and 1 <= len(d.nodes[nodes].keys) <= 2048,
            "Invalid parts",
        )
        var cache = Dict[String, Int]()
        for j in range(len(d.nodes[nodes].keys)):
            var name = ident(d.nodes[nodes].keys[j])
            self.expand(d, d.nodes[nodes].children[j], name, slots, cache)
        require(self.solids > 0, "No solids")
        self.pose(time)

    def expand(
        mut self,
        d: JsonDocument,
        i: Int,
        name: String,
        slots: Dict[String, Int],
        mut cache: Dict[String, Int],
    ) raises:
        var parent = String()
        if d.object_get(i, "parent") >= 0:
            parent = ident(d.text(d.object_get(i, "parent")))
        var p = vector(d, i, "pos")
        var q = rotation(vector(d, i, "rot"))
        var motion = d.object_get(i, "motion")
        var rep = d.object_get(i, "repeat")
        var mirror = d.object_get(i, "mirror")
        var axis = d.text(mirror)
        var keys = List[Key]()
        if motion >= 0:
            require(
                rep < 0 and mirror < 0 and d.object_get(i, "pos") < 0 and d.object_get(i, "rot") < 0,
                "Conflicting motion",
            )
            require(2 <= d.array_size(motion) <= 128, "Invalid motion")
            var last: Float64 = -1
            for j in range(d.array_size(motion)):
                var frame = d.at(motion, j)
                fields(d, frame, "time pos rot")
                var t = d.object_get(frame, "time")
                var dt = num(d, t, 0, 3600)
                require((j == 0 and dt == 0) or (j > 0 and d.number(t) - last >= 0.001), "Bad motion times")
                last = d.number(t)
                keys.append(
                    Key(
                        dt, vec(d, d.object_get(frame, "pos")), rotation(vec(d, d.object_get(frame, "rot")))
                    )
                )
        var copies = 1
        if rep >= 0:
            fields(d, rep, "count step spin")
            copies = count(d, rep, "count")
            require(
                copies >= 2 and (d.object_get(rep, "step") >= 0 or d.object_get(rep, "spin") >= 0),
                "Invalid repeat",
            )
        var step = vector(d, rep, "step")
        var spin = vector(d, rep, "spin")
        var index = -1
        var slot = -1
        var holes = 0
        var mirrored = -1
        if d.object_get(i, "shape") >= 0:
            var mat = ident(d.text(d.object_get(i, "material")))
            require(mat in slots, "Missing material " + mat)
            slot = slots[mat]
            var key = mesh_key(d, i)
            if key not in cache:
                var budget = 63
                var mesh = shape(d, i, budget)
                cache[key] = len(self.meshes)
                self.meshes.append(mesh^)
            else:
                # Reject extra fields even on a geometry cache hit.
                fields(
                    d,
                    i,
                    "shape size corner bevel sides radius height tube steps columns rows pitch profile closed smooth path outline op left right material pos rot motion parent repeat mirror",
                )
            index = cache[key]
            if d.text(d.object_get(i, "shape")) == "plate":
                holes = count(d, i, "columns") * count(d, i, "rows")
            if mirror >= 0:
                require(axis == "x" or axis == "y" or axis == "z", "Invalid mirror")
                var mk = axis + key
                if mk not in cache:
                    var m = self.meshes[index].copy()
                    m.reflect(
                        Vec3(
                            Float32(-1 if axis == "x" else 1),
                            Float32(-1 if axis == "y" else 1),
                            Float32(-1 if axis == "z" else 1),
                        )
                    )
                    cache[mk] = len(self.meshes)
                    self.meshes.append(m^)
                mirrored = cache[mk]
        else:
            fields(d, i, "parent pos rot motion")
        for j in range(copies):
            var turn = rotation(spin * Float32(j))
            var pos = turn.rotate(p) + step * Float32(j)
            var rot = turn * q
            var label = name if copies == 1 else name + "[" + String(j) + "]"
            for side in range(1 + Int(mirror >= 0)):
                var mesh = index if side == 0 else mirrored
                var key = Key(0, pos, rot)
                if side == 1:
                    label += "[mirror]"
                    key.p = mul(
                        pos,
                        Vec3(
                            Float32(-1 if axis == "x" else 1),
                            Float32(-1 if axis == "y" else 1),
                            Float32(-1 if axis == "z" else 1),
                        ),
                    )
                    key.q = Quat(
                        rot.x if axis == "x" else -rot.x,
                        rot.y if axis == "y" else -rot.y,
                        rot.z if axis == "z" else -rot.z,
                        rot.w,
                    )
                require(len(self.parts) < 2048, "Expanded part limit")
                if mesh >= 0:
                    self.vertices += len(self.meshes[mesh].points)
                    self.triangles += len(self.meshes[mesh].indices) // 3
                    require(
                        self.vertices <= 1500000 and self.triangles <= 1000000, "Scene mesh budget exceeded"
                    )
                    self.holes += holes
                    self.solids += 1
                self.lookup[label] = len(self.parts)
                self.parts.append(Part(label, parent, mesh, slot, key, key, keys.copy()))

    def pose(mut self, t: Float32) raises:
        require(t >= 0 and t <= 3600, "Invalid time")
        self.time = t
        for i in range(len(self.parts)):
            if self.parts[i].track:
                var frame = sample(self.parts[i].track, t)
                self.parts[i].local = frame
        for i in range(len(self.parts)):
            var w = self.parts[i].local
            var j = i
            var steps = 0
            while self.parts[j].parent != "":
                var name = self.parts[j].parent
                steps += 1
                require(steps <= 64 and name in self.lookup, "Missing or cyclic parent " + name)
                j = self.lookup[name]
                var a = self.parts[j].local
                w.p = a.p + a.q.rotate(w.p)
                w.q = a.q * w.q
            self.parts[i].world = w
