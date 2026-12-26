"""Named, bounded Flint geometry definitions and instanced assemblies."""
from std.collections import Dict
from std.math import isfinite
from flint.assets.image import linear_to_srgb_u8
from flint.assets.json_write import json_quote
from flint.assets.model import NativeMesh, NativeModel, NativeNode, NativeTexture, bake_mesh_instance
from flint.core.math import Quat, Vec2, Vec3
from flint.procedural.model_dial import apply_dial_print
from flint.procedural.model_probe import check_model_bore, mesh_point
from flint.procedural.model_profile import _integer, _point, build_profile_mesh
from flint.procedural.model_recipe import ModelRecipe, parse_model_recipe, serialize_recipe_params
from flint.procedural.part_mating import (
    AssemblyFitReport,
    FIT_CLEARANCE,
    FIT_FLUSH,
    FIT_SOCKET,
    MateDirective,
    MatingContract,
    MatingResult,
    ParamSocket,
    check_assembly_mating,
    check_part_mating,
    solve_se3_socket_alignment,
    transform_mesh_se3,
)
from flint.procedural.scalar_expr import _number, eval_scalar_expr
from flint.procedural.sdf import contour_sdf


def _tokens(line: String) -> List[String]:
    var comment = line.find("#").or_else(-1)
    var end = comment if comment >= 0 else line.byte_length()
    var words = List[String]()
    for word in String(line[byte=0:end]).split():
        words.append(String(word))
    return words^


def is_model_assembly(source: String) -> Bool:
    for raw in source.split("\n"):
        var words = _tokens(String(raw))
        if words:
            return words[0] == "assembly"
    return False


def _name(s: String) raises -> String:
    if s.byte_length() < 1 or s.byte_length() > 64:
        raise Error("expected an identifier of 1..64 ASCII letters, digits, underscores or hyphens")
    for b in s.as_bytes():
        if not (
            (b >= 65 and b <= 90) or (b >= 97 and b <= 122) or (b >= 48 and b <= 57) or b == 95 or b == 45
        ):
            raise Error("invalid identifier " + s)
    return s


def _vec_json(v: Vec3) -> String:
    return "[" + String(v.x) + "," + String(v.y) + "," + String(v.z) + "]"


@fieldwise_init
struct _Material(Copyable, Movable):
    var name: String
    var color: UInt32
    var metal: Float32
    var rough: Float32


def _factor(word: String) raises -> Float32:
    var n = _number(word)
    if n < 0 or n > 1:
        raise Error("material values must be in [0,1]")
    return n


struct _Part(Movable):
    var name: String
    var line: Int
    var material: _Material
    var resolution: Int
    var pivot: Vec3
    var recipe: ModelRecipe
    var generator: String
    var generator_words: List[String]
    var generator_line: Int
    var mesh: NativeMesh
    var probes: List[Vec2]
    var probe_lines: List[Int]
    var uv_scale: Vec2
    var uv_offset: Vec2
    var cache_input: String
    var dial: Bool

    def __init__(out self, res: Int):
        self.name = ""
        self.line = 0
        self.material = _Material("default", 0xFFFFFFFF, 0, 0.55)
        self.resolution = res
        self.pivot = Vec3()
        self.recipe = ModelRecipe()
        self.generator = String("")
        self.generator_words = List[String]()
        self.generator_line = 0
        self.mesh = NativeMesh()
        self.probes = List[Vec2]()
        self.probe_lines = List[Int]()
        self.uv_scale = Vec2(1, 1)
        self.uv_offset = Vec2()
        self.cache_input = ""
        self.dial = False


struct ModelAssembly(Movable):
    var model: NativeModel
    var low: Vec3
    var high: Vec3
    var report: String
    var cache_hits: Int
    var part_names: List[String]
    var params: Dict[String, Float32]
    var mating_results: List[MatingResult]
    var mating_passed: Bool

    def __init__(out self):
        self.model = NativeModel()
        self.low = Vec3()
        self.high = Vec3()
        self.report = ""
        self.cache_hits = 0
        self.part_names = List[String]()
        self.params = Dict[String, Float32]()
        self.mating_results = List[MatingResult]()
        self.mating_passed = True


def _euler(degrees: Vec3) raises -> Quat:
    if max(abs(degrees.x), max(abs(degrees.y), abs(degrees.z))) > 36000:
        raise Error("rotation exceeds 100 turns")
    var rad = Float32(0.017453292519943295)
    var x = Quat.from_axis_angle(Vec3(1, 0, 0), rad * degrees.x)
    var y = Quat.from_axis_angle(Vec3(0, 1, 0), rad * degrees.y)
    var z = Quat.from_axis_angle(Vec3(0, 0, 1), rad * degrees.z)
    return (z * y * x).normalized()


@fieldwise_init
struct _CachedPart(Copyable, Movable):
    var mesh: NativeMesh
    var texture: NativeTexture
    var report: String
    var warning: String


struct ModelPartCache(Movable):
    """Bound the working set across previews. Keys include generator inputs and finish."""
    var entries: Dict[String, _CachedPart]
    var vertices: Int

    def __init__(out self):
        self.entries = Dict[String, _CachedPart]()
        self.vertices = 0


struct _Builder(Movable):
    var result: ModelAssembly
    var part: _Part
    var materials: Dict[String, _Material]
    var parts: Dict[String, Int]
    var nodes: Dict[String, Int]
    var pending: List[_Part]
    var uses: List[Int]
    var warnings: List[String]
    var depths: List[Int]
    var info: List[String]
    var parents: List[Int]
    var cells: Int
    var unique_tris: Int
    var unique_verts: Int
    var placed_tris: Int
    var placed_verts: Int
    var resolution: Int
    var limit: Int
    var params: Dict[String, Float32]
    var sockets: Dict[String, ParamSocket]
    var mates: List[MateDirective]

    def __init__(out self, resolution: Int, limit: Int):
        self.result = ModelAssembly()
        self.part = _Part(resolution)
        self.materials = Dict[String, _Material]()
        self.parts = Dict[String, Int]()
        self.nodes = Dict[String, Int]()
        self.pending = List[_Part]()
        self.uses = List[Int]()
        self.warnings = List[String]()
        self.depths = List[Int]()
        self.info = List[String]()
        self.parents = List[Int]()
        self.cells = 0
        self.unique_tris = 0
        self.unique_verts = 0
        self.placed_tris = 0
        self.placed_verts = 0
        self.resolution = resolution
        self.limit = limit
        self.params = Dict[String, Float32]()
        self.sockets = Dict[String, ParamSocket]()
        self.mates = List[MateDirective]()

    def param_def(mut self, w: List[String], raw_line: String) raises:
        if len(w) < 4 or w[2] != "=":
            raise Error("param NAME = EXPR")
        var name = _name(w[1])
        var eq = raw_line.find("=").or_else(-1)
        var comment = raw_line.find("#").or_else(-1)
        var end = comment if (comment >= 0 and comment > eq) else raw_line.byte_length()
        var expr = String(raw_line[byte=eq + 1:end])
        var val = eval_scalar_expr(expr, self.params)
        self.params[name] = val

    def _eval_num(self, word: String) raises -> Float32:
        if word in self.params:
            return self.params[word]
        return eval_scalar_expr(word, self.params)

    def socket_def(mut self, w: List[String]) raises:
        if len(w) != 9 and len(w) != 12:
            raise Error("socket PART NAME OX OY OZ NX NY NZ [TX TY TZ]")
        var part_name = _name(w[1])
        var sock_name = _name(w[2])
        var origin = Vec3(self._eval_num(w[3]), self._eval_num(w[4]), self._eval_num(w[5]))
        var normal = Vec3(self._eval_num(w[6]), self._eval_num(w[7]), self._eval_num(w[8]))
        var tangent = Vec3(0.0, 0.0, 0.0)
        if len(w) == 12:
            tangent = Vec3(self._eval_num(w[9]), self._eval_num(w[10]), self._eval_num(w[11]))
        self.sockets[part_name + "." + sock_name] = ParamSocket(sock_name, origin, normal, tangent)

    def mate_def(mut self, w: List[String]) raises:
        if len(w) < 6 or len(w) > 7:
            raise Error("mate NODE_A SOCK_A NODE_B SOCK_B flush|clearance|socket [OFFSET_OR_PARAM]")
        var node_a = _name(w[1])
        var sock_a = _name(w[2])
        var node_b = _name(w[3])
        var sock_b = _name(w[4])
        var mode: Int
        if w[5] == "flush":
            mode = FIT_FLUSH
        elif w[5] == "clearance":
            mode = FIT_CLEARANCE
        elif w[5] == "socket":
            mode = FIT_SOCKET
        else:
            raise Error("unknown mate mode " + w[5] + " (expected flush|clearance|socket)")
        var pkey = String("")
        var off = Float32(0.0)
        if len(w) == 7:
            if w[6] in self.params:
                pkey = w[6]
                off = self.params[w[6]]
            else:
                off = self._eval_num(w[6])
        self.mates.append(MateDirective(node_a, sock_a, node_b, sock_b, mode, pkey, off))

    def material(mut self, w: List[String]) raises:
        if len(w) != 7:
            raise Error("material NAME R G B METALLIC ROUGHNESS")
        var name = _name(w[1])
        if name in self.materials or name == "default" or len(self.materials) >= 64:
            raise Error("material name is duplicate, reserved or exceeds 64 definitions")
        var r = UInt32(linear_to_srgb_u8(_factor(w[2])))
        var g = UInt32(linear_to_srgb_u8(_factor(w[3])))
        var b = UInt32(linear_to_srgb_u8(_factor(w[4])))
        var color = UInt32(0xFF000000) | (r << 16) | (g << 8) | b
        self.materials[name] = _Material(name, color, _factor(w[5]), _factor(w[6]))

    def begin_part(mut self, w: List[String], line: Int) raises:
        if len(w) < 2:
            raise Error("part requires a name")
        var name = _name(w[1])
        if name in self.parts or len(self.parts) >= 64:
            raise Error("duplicate part name or more than 64 definitions")
        self.part = _Part(self.resolution)
        self.part.recipe.params = self.params.copy()
        self.part.name = name
        self.part.line = line
        self.part.cache_input = " ".join(w)
        var seen = Dict[String, Bool]()
        var i = 2
        while i < len(w):
            if w[i] in seen:
                raise Error("duplicate part option " + w[i])
            seen[w[i]] = True
            if w[i] == "material" and i + 1 < len(w) and w[i + 1] in self.materials:
                self.part.material = self.materials[w[i + 1]].copy()
                i += 2
            elif w[i] == "resolution" and i + 1 < len(w):
                self.part.resolution = _integer(w[i + 1], 8, 96)
                i += 2
            elif (w[i] == "uv_scale" or w[i] == "uv_offset") and i + 2 < len(w):
                var uv = Vec2(self._eval_num(w[i + 1]), self._eval_num(w[i + 2]))
                if w[i] == "uv_scale":
                    if uv.x <= 0 or uv.y <= 0:
                        raise Error("UV scale must be positive")
                    self.part.uv_scale = uv
                else:
                    self.part.uv_offset = uv
                i += 3
            elif w[i] == "pivot" and i + 3 < len(w):
                self.part.pivot = Vec3(
                    self._eval_num(w[i + 1]),
                    self._eval_num(w[i + 2]),
                    self._eval_num(w[i + 3]),
                )
                i += 4
            else:
                raise Error("unknown material, malformed resolution, pivot or part option")

    def body(mut self, w: List[String], line: Int) raises:
        ref p = self.part
        p.cache_input += "\n" + " ".join(w)
        if w[0] == "bore":
            if len(w) != 3 or len(p.probes) >= 16:
                raise Error("bore X Z (at most 16 probes per part)")
            p.probes.append(Vec2(_number(w[1]), _number(w[2])))
            p.probe_lines.append(line)
        elif w[0] == "dial_print":
            if len(w) != 1 or p.dial:
                raise Error("expected one dial_print directive")
            p.dial = True
        elif w[0] == "lathe" or w[0] == "extrude" or w[0] == "sweep":
            if p.generator or p.recipe.graph.root >= 0:
                raise Error("use a single mesh generator or a sequence of SDF shapes for each part")
            p.generator = w[0]
            p.generator_words = w.copy()
            p.generator_line = line
        else:
            if p.generator:
                raise Error("CSG inputs must be SDF shapes")
            p.recipe._append(w)

    def end_part(mut self) raises:
        ref p = self.part
        if not p.generator and p.recipe.graph.root < 0:
            raise Error("empty part " + p.name)
        if p.dial and p.generator != "extrude":
            raise Error("dial_print requires an extruded plate")
        if not p.generator:
            var n = min(p.resolution, self.limit)
            self.cells += n * n * n
            if self.cells > 8_000_000:
                raise Error("assembly exceeds 8 million grid cells")
        self.parts[p.name] = len(self.pending)
        self.result.part_names.append(p.name)
        self.uses.append(0)
        var saved = _Part(self.resolution)
        swap(saved, p)
        self.pending.append(saved^)

    def build_mesh(mut self, mut p: _Part) raises:
        var pitch = String("null")
        var res = String("null")
        var requested = String("null")
        if not p.generator:
            var n = min(p.resolution, self.limit)
            var cfg = p.recipe.config(n)
            p.mesh = contour_sdf(p.recipe.graph, cfg)
            var span = cfg.bounds_max - cfg.bounds_min
            # contour_sdf floors sampling spans at 1e-4 on each axis.
            pitch = _vec_json(
                Vec3(
                    max(Float32(1e-4), span.x) / Float32(n),
                    max(Float32(1e-4), span.y) / Float32(n),
                    max(Float32(1e-4), span.z) / Float32(n),
                )
            )
            if n < p.resolution:
                self.warnings.append(
                    json_quote(
                        "part "
                        + p.name
                        + ": requested resolution "
                        + String(p.resolution)
                        + " was capped at "
                        + String(n)
                    )
                )
            res = String(n)
            requested = String(p.resolution)
            p.generator = "sdf"
        else:
            try:
                p.mesh = build_profile_mesh(p.generator_words)
            except e:
                raise Error(p.generator + " line " + String(p.generator_line) + ": " + String(e))
        if not p.mesh.triangle_count():
            raise Error("empty sampled result")
        p.mesh.base_color = p.material.color
        p.mesh.name = p.name
        p.mesh.material_name = p.material.name
        p.mesh.roughness = p.material.rough
        p.mesh.metallic = p.material.metal
        if p.dial:
            apply_dial_print(self.result.model, p.mesh)
        if p.uv_scale.x != 1 or p.uv_scale.y != 1 or p.uv_offset.x != 0 or p.uv_offset.y != 0:
            for i in range(len(p.mesh.texcoords) // 2):
                var u = p.mesh.texcoords[2*i] * p.uv_scale.x + p.uv_offset.x
                var v = p.mesh.texcoords[2*i+1] * p.uv_scale.y + p.uv_offset.y
                if not isfinite(u) or not isfinite(v):
                    raise Error("UV transform overflows texture coordinates")
                p.mesh.texcoords[2*i] = u
                p.mesh.texcoords[2*i+1] = v
        var local_low = mesh_point(p.mesh, 0)
        var local_high = local_low
        for i in range(p.mesh.vertex_count()):
            var v = mesh_point(p.mesh, i)
            if not (isfinite(v.x) and isfinite(v.y) and isfinite(v.z)):
                raise Error("geometry contains a nonfinite position")
            local_low = Vec3(min(local_low.x, v.x), min(local_low.y, v.y), min(local_low.z, v.z))
            local_high = Vec3(max(local_high.x, v.x), max(local_high.y, v.y), max(local_high.z, v.z))
        var checks = List[String]()
        for i in range(len(p.probes)):
            try:
                check_model_bore(p.mesh, p.probes[i].x, p.probes[i].y, local_low, local_high)
            except e:
                raise Error("part " + p.name + ", bore line " + String(p.probe_lines[i]) + ": " + String(e))
            checks.append(
                '{"x":' + String(p.probes[i].x) + ',"z":' + String(p.probes[i].y) + ',"clear":true}'
            )
        if p.pivot.x != 0 or p.pivot.y != 0 or p.pivot.z != 0:
            for i in range(p.mesh.vertex_count()):
                p.mesh.positions[3 * i] -= p.pivot.x
                p.mesh.positions[3 * i + 1] -= p.pivot.y
                p.mesh.positions[3 * i + 2] -= p.pivot.z
            p.mesh.bounds_verts = 0
        var tris = p.mesh.triangle_count()
        var verts = p.mesh.vertex_count()
        self.info.append(
            '{"name":'
            + json_quote(p.name)
            + ',"generator":'
            + json_quote(p.generator)
            + ',"material":'
            + json_quote(p.material.name)
            + ',"pivot":'
            + _vec_json(p.pivot)
            + ',"requested_resolution":'
            + requested
            + ',"effective_resolution":'
            + res
            + ',"resolution":'
            + res
            + ',"cell_pitch":'
            + pitch
            + ',"bounds_min":'
            + _vec_json(local_low)
            + ',"bounds_max":'
            + _vec_json(local_high)
            + ',"vertices":'
            + String(verts)
            + ',"triangles":'
            + String(tris)
            + ',"bores":['
            + ",".join(checks)
            + "]}"
        )
        # Swap into a local before moving, so the part remains fully initialized.
        var mesh = NativeMesh()
        swap(mesh, p.mesh)
        self.result.model.meshes.append(mesh^)

    def place(mut self, name: String, part: Int, parent: Int, position: Vec3, rotation: Quat) raises:
        if name in self.nodes or len(self.nodes) >= 2048:
            raise Error("duplicate placement " + name + " or more than 2048 placements")
        var depth = self.depths[parent] + 1 if parent >= 0 else 1
        if depth > 64:
            raise Error("placement hierarchy exceeds depth 64")
        var node = NativeNode()
        node.name = name
        node.mesh = part
        node.mesh_indices.append(part)
        node.translation = position
        node.base_translation = position
        node.rotation = rotation
        node.base_rotation = rotation
        var ni = len(self.result.model.nodes)
        self.result.model.nodes.append(node^)
        if parent >= 0:
            self.result.model.nodes[parent].children.append(ni)
        else:
            self.result.model.roots.append(ni)
        self.depths.append(depth)
        self.nodes[name] = ni
        self.uses[part] += 1
        self.parents.append(parent)

    def label(mut self, words: List[String]) raises:
        if len(words) < 2 or words[1] not in self.nodes:
            raise Error("label requires an existing placement")
        var text = List[String]()
        for i in range(2, len(words)):
            text.append(words[i])
        self.result.model.nodes[self.nodes[words[1]]].display_name = " ".join(text)

    def placement(mut self, w: List[String]) raises:
        if len(w) < 3:
            raise Error("placement requires an instance name and a defined part")
        var name = _name(w[1])
        if w[2] not in self.parts:
            raise Error("unknown part " + w[2])
        var part = self.parts[w[2]]
        var count = 1
        var step = Vec3()
        var radius = Float32(0)
        var i = 3
        if w[0] == "linear":
            if len(w) < 7:
                raise Error("linear PREFIX PART COUNT DX DY DZ")
            count = _integer(w[3], 1, 2048)
            step = Vec3(self._eval_num(w[4]), self._eval_num(w[5]), self._eval_num(w[6]))
            i = 7
        elif w[0] == "radial":
            if len(w) < 5:
                raise Error("radial PREFIX PART COUNT RADIUS")
            count = _integer(w[3], 1, 2048)
            radius = self._eval_num(w[4])
            if radius <= 0:
                raise Error("radial pattern radius must be positive")
            i = 5
        var parent = -1
        var position = Vec3()
        var rotation = Quat()
        var seen = Dict[String, Bool]()
        while i < len(w):
            if w[i] in seen:
                raise Error("duplicate placement option " + w[i])
            seen[w[i]] = True
            if w[i] == "parent" and i + 1 < len(w):
                if w[i + 1] not in self.nodes:
                    raise Error("parent must be an earlier placement: " + w[i + 1])
                parent = self.nodes[w[i + 1]]
                i += 2
            elif w[i] == "at" and i + 3 < len(w):
                position = Vec3(self._eval_num(w[i + 1]), self._eval_num(w[i + 2]), self._eval_num(w[i + 3]))
                i += 4
            elif w[i] == "rotate" and i + 3 < len(w):
                rotation = _euler(Vec3(self._eval_num(w[i + 1]), self._eval_num(w[i + 2]), self._eval_num(w[i + 3])))
                i += 4
            else:
                raise Error("expected parent INSTANCE, at X Y Z or rotate X Y Z")
        if count + len(self.nodes) > 2048:
            raise Error("pattern exceeds assembly placement limit")
        for k in range(count):
            if w[0] == "place":
                self.place(name, part, parent, position, rotation)
            elif w[0] == "linear":
                self.place(name + "_" + String(k), part, parent, position + step * Float32(k), rotation)
            else:
                var spin = Quat.from_axis_angle(
                    Vec3(0, 1, 0), Float32(6.283185307179586) * Float32(k) / Float32(count)
                )
                self.place(
                    name + "_" + String(k),
                    part,
                    parent,
                    position + spin.rotate(Vec3(radius, 0, 0)),
                    spin * rotation,
                )

    def finish(mut self, mut cache: ModelPartCache, reuse: Bool) raises:
        if not self.nodes:
            raise Error("assembly has no placements")
        for i in range(len(self.uses)):
            if not self.uses[i]:
                raise Error(
                    "line " + String(self.pending[i].line) + ": unused part " + self.result.part_names[i]
                )
        # References, hierarchy depth, counts and the total sampling budget
        # have all been validated before any profile mesh or SDF is built.
        for i in range(len(self.pending)):
            var p = _Part(self.resolution)
            swap(p, self.pending[i])
            var key = (
                p.cache_input
                + "\n"
                + String(p.resolution)
                + "|"
                + String(self.limit)
                + "|"
                + String(p.material.color)
                + "|"
                + String(p.material.metal)
                + "|"
                + String(p.material.rough)
                + "|"
                + p.recipe.params_cache_key()
                + "|"
                + serialize_recipe_params(self.params)
            )
            if reuse and key in cache.entries:
                ref hit = cache.entries[key]
                var mesh = hit.mesh.copy()
                if mesh.texture >= 0:
                    mesh.texture = len(self.result.model.textures)
                    self.result.model.textures.append(hit.texture.copy())
                self.result.model.meshes.append(mesh^)
                self.info.append(hit.report)
                if hit.warning:
                    self.warnings.append(hit.warning)
                self.result.cache_hits += 1
            else:
                var warning_count = len(self.warnings)
                try:
                    self.build_mesh(p)
                except e:
                    raise Error("part " + p.name + " (line " + String(p.line) + "): " + String(e))
                ref mesh = self.result.model.meshes[i]
                if reuse and mesh.vertex_count() <= 65536:
                    if len(cache.entries) >= 64 or cache.vertices + mesh.vertex_count() > 131072:
                        cache.entries.clear()
                        cache.vertices = 0
                    var texture = NativeTexture()
                    if mesh.texture >= 0:
                        texture = self.result.model.textures[mesh.texture].copy()
                    var warning = self.warnings[warning_count].copy() if len(self.warnings) > warning_count else String("")
                    cache.entries[key] = _CachedPart(mesh.copy(), texture^, self.info[i].copy(), warning^)
                    cache.vertices += mesh.vertex_count()
            var verts = self.result.model.meshes[i].vertex_count()
            var tris = self.result.model.meshes[i].triangle_count()
            var instances = self.uses[i]
            self.unique_tris += tris
            self.unique_verts += verts
            if self.unique_tris > 2_000_000:
                raise Error("assembly exceeds 2 million unique triangles")
            self.placed_tris += tris * instances
            self.placed_verts += verts * instances
            if self.placed_tris > 8_000_000:
                raise Error("assembly exceeds 8 million placed triangles")
        # Solve SE(3) socket/mate directives across arbitrary parented hierarchies via `global_transforms()`
        self.result.params = self.params.copy()
        self.result.mating_results.clear()
        self.result.mating_passed = True
        var contracts = List[MatingContract]()
        var mated_node_indices = List[Int]()
        var mated_node_seen = Dict[Int, Bool]()
        for mi in range(len(self.mates)):
            ref md = self.mates[mi]
            if md.part_a not in self.nodes or md.part_b not in self.nodes:
                raise Error("mate references unknown placement node: " + md.part_a + " / " + md.part_b)
            var idx_a = self.nodes[md.part_a]
            var idx_b = self.nodes[md.part_b]
            var pname_a = self.result.part_names[self.result.model.nodes[idx_a].mesh]
            var pname_b = self.result.part_names[self.result.model.nodes[idx_b].mesh]
            var ka = pname_a + "." + md.socket_a
            var kb = pname_b + "." + md.socket_b
            if ka not in self.sockets or kb not in self.sockets:
                raise Error("mate references unknown socket: " + ka + " / " + kb)
            var sa_local = self.sockets[ka].copy()
            var sb_local = self.sockets[kb].copy()
            # Re-evaluate world-space transforms so chained & parented mates resolve accurately
            var cur_xforms = self.result.model.global_transforms()
            ref ga = cur_xforms[idx_a]
            var sa_world = ParamSocket(
                sa_local.name,
                ga.transform_point(sa_local.origin),
                ga.transform_vector(sa_local.normal).normalized(),
                ga.transform_vector(sa_local.tangent),
            )
            var off = md.default_offset
            if md.param_key.byte_length() > 0 and md.param_key in self.params:
                off = self.params[md.param_key]
            var rt = solve_se3_socket_alignment(sa_world, sb_local, md.mode, off)
            var world_rot_b = rt[0]
            var world_pos_b = rt[1]
            # Convert world SE(3) target back into node B's parent frame when node B is parented
            var pb = self.parents[idx_b]
            if pb >= 0:
                var chain = List[Int]()
                var cur_p = pb
                while cur_p >= 0:
                    chain.append(cur_p)
                    cur_p = self.parents[cur_p]
                var p_rot = Quat()
                var p_pos = Vec3()
                for ci in range(len(chain) - 1, -1, -1):
                    ref pn = self.result.model.nodes[chain[ci]]
                    p_pos = p_pos + p_rot.rotate(pn.translation)
                    p_rot = (p_rot * pn.rotation).normalized()
                var local_rot_b = (p_rot.conjugate() * world_rot_b).normalized()
                var local_pos_b = p_rot.conjugate().rotate(world_pos_b - p_pos)
                self.result.model.nodes[idx_b].rotation = local_rot_b
                self.result.model.nodes[idx_b].base_rotation = local_rot_b
                self.result.model.nodes[idx_b].translation = local_pos_b
                self.result.model.nodes[idx_b].base_translation = local_pos_b
            else:
                self.result.model.nodes[idx_b].rotation = world_rot_b
                self.result.model.nodes[idx_b].base_rotation = world_rot_b
                self.result.model.nodes[idx_b].translation = world_pos_b
                self.result.model.nodes[idx_b].base_translation = world_pos_b
            self.result.model.transforms_revision += 1
            contracts.append(
                MatingContract(
                    md.part_a,
                    md.part_b,
                    md.mode,
                    max(Float32(0.0), off - Float32(0.005)) if md.mode == FIT_CLEARANCE else Float32(0.0),
                    (off + Float32(0.005)) if md.mode == FIT_CLEARANCE else Float32(0.015),
                    max(Float32(0.0), off - Float32(0.01)) if md.mode == FIT_SOCKET else Float32(0.0),
                    (off + Float32(0.01)) if md.mode == FIT_SOCKET else Float32(0.005),
                )
            )
            if idx_a not in mated_node_seen:
                mated_node_seen[idx_a] = True
                mated_node_indices.append(idx_a)
            if idx_b not in mated_node_seen:
                mated_node_seen[idx_b] = True
                mated_node_indices.append(idx_b)
        var transforms = self.result.model.global_transforms()
        var fit_report = AssemblyFitReport()
        if len(contracts) > 0:
            var world_meshes = List[NativeMesh](capacity=len(mated_node_indices))
            var world_names = List[String](capacity=len(mated_node_indices))
            for wi in range(len(mated_node_indices)):
                var ni = mated_node_indices[wi]
                ref node = self.result.model.nodes[ni]
                world_meshes.append(bake_mesh_instance(self.result.model.meshes[node.mesh], transforms[ni]))
                world_names.append(node.name)
            fit_report = check_assembly_mating(
                world_meshes,
                world_names,
                contracts,
                require_watertight=False,
            )
            self.result.mating_passed = fit_report.passed
            self.result.mating_results = fit_report.mating_results.copy()
            for mri in range(len(fit_report.mating_results)):
                ref mr = fit_report.mating_results[mri]
                if not mr.passed:
                    self.warnings.append(json_quote("mate " + mr.part_a + "->" + mr.part_b + " failed: " + mr.reason))
        else:
            fit_report.parts_checked = len(self.result.model.nodes)
            fit_report.passed = True
        var first = True
        for i in range(len(transforms)):
            ref mesh = self.result.model.meshes[self.result.model.nodes[i].mesh]
            for j in range(mesh.vertex_count()):
                var v = transforms[i].transform_point(mesh_point(mesh, j))
                if not (isfinite(v.x) and isfinite(v.y) and isfinite(v.z)):
                    raise Error("placement transform overflows mesh coordinates")
                if first:
                    self.result.low = v
                    self.result.high = v
                    first = False
                else:
                    var lo = self.result.low
                    var hi = self.result.high
                    self.result.low = Vec3(min(lo.x, v.x), min(lo.y, v.y), min(lo.z, v.z))
                    self.result.high = Vec3(max(hi.x, v.x), max(hi.y, v.y), max(hi.z, v.z))
        if len(contracts) == 0:
            var ext = self.result.high - self.result.low
            fit_report.max_extent_m = max(ext.x, max(ext.y, ext.z))
        var placements = List[String]()
        for i in range(len(self.parents)):
            ref node = self.result.model.nodes[i]
            var parent = self.parents[i]
            var parent_name = json_quote(self.result.model.nodes[parent].name) if parent >= 0 else String(
                "null"
            )
            var display = node.display_name if node.display_name else node.name
            placements.append(
                '{"name":'
                + json_quote(node.name)
                + ',"display_name":'
                + json_quote(display)
                + ',"part":'
                + json_quote(self.result.part_names[node.mesh])
                + ',"parent":'
                + parent_name
                + "}"
            )
        self.result.report = (
            '{"schema_version":1,"vertices":'
            + String(self.placed_verts)
            + ',"triangles":'
            + String(self.placed_tris)
            + ',"bounds_min":'
            + _vec_json(self.result.low)
            + ',"bounds_max":'
            + _vec_json(self.result.high)
            + ',"unique_vertices":'
            + String(self.unique_verts)
            + ',"unique_triangles":'
            + String(self.unique_tris)
            + ',"mesh_count":'
            + String(len(self.parts))
            + ',"instance_count":'
            + String(len(self.nodes))
            + ',"mating":'
            + fit_report.to_json(compact=False)
            + ',"parts":['
            + ",".join(self.info)
            + '],"placements":['
            + ",".join(placements)
            + '],"warnings":['
            + ",".join(self.warnings)
            + "]}"
        )


def evaluate_model_assembly(
    source: String, resolution: Int = 32, max_resolution: Int = 96
) raises -> ModelAssembly:
    var cache = ModelPartCache()
    return evaluate_assembly_cached(source, resolution, max_resolution, cache, False)


def evaluate_assembly_cached(source: String, resolution: Int, max_resolution: Int, mut cache: ModelPartCache, reuse: Bool = True) raises -> ModelAssembly:
    if source.byte_length() > 1024 * 1024 or resolution < 8 or resolution > 96 or max_resolution < 8 or max_resolution > 96:
        raise Error("assembly exceeds source or resolution limits")
    var b = _Builder(resolution, max_resolution)
    var header = False
    var line = 0
    for raw in source.split("\n"):
        line += 1
        var words = _tokens(String(raw))
        if not words:
            continue
        try:
            if not header:
                if len(words) != 2 or words[0] != "assembly" or words[1] != "1":
                    raise Error("expected assembly 1")
                header = True
            elif b.part.name:
                if words[0] == "end" and len(words) == 1:
                    b.end_part()
                else:
                    b.body(words, line)
            elif words[0] == "label":
                b.label(words)
            elif words[0] == "param":
                b.param_def(words, String(raw))
            elif words[0] == "socket":
                b.socket_def(words)
            elif words[0] == "mate":
                b.mate_def(words)
            elif words[0] == "material":
                b.material(words)
            elif words[0] == "part":
                b.begin_part(words, line)
            elif words[0] == "place" or words[0] == "linear" or words[0] == "radial":
                b.placement(words)
            else:
                raise Error("expected a part, material, param, socket, mate or placement")
        except e:
            var context = " (part " + b.part.name + ")" if b.part.name else String("")
            raise Error("line " + String(line) + context + ": " + String(e))
    if b.part.name:
        raise Error("line " + String(b.part.line) + ": unclosed part " + b.part.name)
    b.finish(cache, reuse)
    var result = ModelAssembly()
    swap(result, b.result)
    return result^


def evaluate_model_source(
    source: String, resolution: Int = 32, max_resolution: Int = 96
) raises -> ModelAssembly:
    if is_model_assembly(source):
        return evaluate_model_assembly(source, resolution, max_resolution)
    if resolution < 8 or resolution > 96 or max_resolution < 8 or max_resolution > 96:
        raise Error("resolution exceeds the model evaluator range")
    var legacy = parse_model_recipe(source)
    var b = _Builder(resolution, max_resolution)
    b.part.name = "root"
    swap(b.part.recipe, legacy)
    b.end_part()
    b.place("root", 0, -1, Vec3(), Quat())
    var cache = ModelPartCache()
    b.finish(cache, False)
    var result = ModelAssembly()
    swap(result, b.result)
    return result^


def model_from_recipe_bytes(data: List[UInt8]) raises -> NativeModel:
    if len(data) > 1024 * 1024:
        raise Error("model recipe exceeds 1 MiB")
    var source = String(from_utf8=data.copy())
    var built = evaluate_model_source(source)
    var model = NativeModel()
    swap(model, built.model)
    return model^


def model_mesh_inputs(source: String) -> List[UInt8]:
    """Canonical inputs to static mesh slabs, including every part and finish definition."""
    var lines = List[String]()
    for raw in source.split("\n"):
        var words = _tokens(String(raw))
        if words and words[0] != "place" and words[0] != "linear" and words[0] != "radial" and words[0] != "label":
            lines.append(" ".join(words))
    var canonical = "\n".join(lines)
    var bytes = List[UInt8](capacity=canonical.byte_length())
    for b in canonical.as_bytes():
        bytes.append(b)
    return bytes^
