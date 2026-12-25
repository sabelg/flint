"""Line-oriented solid modeling recipes backed by Flint's SDF graph."""
from std.collections import Dict
from std.math import isfinite
from flint.core.math import Vec3
from flint.procedural.scalar_expr import _number, eval_scalar_expr
from flint.procedural.sdf import SdfDcConfig, SdfGraph


def serialize_recipe_params(params: Dict[String, Float32]) -> String:
    """Deterministically serializes `params` sorted by key for `ModelPartCache` lookup keys."""
    if len(params) == 0:
        return String("")
    var keys = List[String](capacity=len(params))
    for k in params.keys():
        keys.append(k)
    for i in range(1, len(keys)):
        var key = keys[i]
        var j = i - 1
        while j >= 0 and keys[j] > key:
            keys[j + 1] = keys[j]
            j -= 1
        keys[j + 1] = key
    var out = String("")
    for i in range(len(keys)):
        if i > 0:
            out += ";"
        var k = keys[i]
        var v = params.get(k)
        if v:
            out += k + "=" + String(v.value())
    return out^


struct ModelRecipe(Movable):
    var graph: SdfGraph
    var low: Vec3
    var high: Vec3
    var params: Dict[String, Float32]

    def __init__(out self):
        self.graph = SdfGraph()
        self.low = Vec3()
        self.high = Vec3()
        self.params = Dict[String, Float32]()

    def params_cache_key(self) -> String:
        """Returns a canonical sorted key=value string of `self.params` for cache-key disambiguation."""
        return serialize_recipe_params(self.params)

    def _eval_num(self, word: String) raises -> Float32:
        if word in self.params:
            return self.params[word]
        return eval_scalar_expr(word, self.params)

    def set_param(mut self, name: String, expr: String) raises:
        var val = eval_scalar_expr(expr, self.params)
        self.params[name] = val

    def config(self, resolution: Int) raises -> SdfDcConfig:
        # Leave an exterior sample layer around the solid on each axis.
        var pad = (self.high - self.low) * (Float32(1.0) / Float32(resolution))
        if (not isfinite((self.high - self.low).length_squared())
            or self.low.x - pad.x >= self.low.x or self.high.x + pad.x <= self.high.x
            or self.low.y - pad.y >= self.low.y or self.high.y + pad.y <= self.high.y
            or self.low.z - pad.z >= self.low.z or self.high.z + pad.z <= self.high.z):
            raise Error("model bounds exceed mesher precision; resize or move the shapes closer to the origin")
        return SdfDcConfig.default(self.low - pad, self.high + pad, resolution)

    def _append(mut self, words: List[String]) raises:
        var root = self.graph.root
        var start = 0
        var op = String("")
        if root >= 0:
            if self.graph.node_count() >= 125:
                raise Error("a recipe supports up to 63 shapes")
            op = words[0]
            if op != "add" and op != "cut" and op != "intersect":
                raise Error("expected add, cut or intersect before the next shape")
            start = 1
        if start >= len(words):
            raise Error("expected a shape")
        ref shape = words[start]
        var count: Int
        if shape == "box":
            count = 3
        elif shape == "round_box":
            count = 4
        elif shape == "sphere":
            count = 1
        elif shape == "cylinder" or shape == "torus":
            count = 2
        else:
            raise Error("unknown shape '" + shape + "'")
        var end = start + 1 + count
        var center = Vec3()
        if len(words) != end:
            if len(words) != end + 4 or words[end] != "at":
                raise Error(shape + " expects " + String(count) + " dimensions and optional 'at X Y Z'")
            center = Vec3(
                self._eval_num(words[end + 1]),
                self._eval_num(words[end + 2]),
                self._eval_num(words[end + 3]),
            )
        var dims = List[Float32]()
        for i in range(start + 1, end):
            var value = self._eval_num(words[i])
            if value <= 0:
                raise Error("dimensions must be positive")
            dims.append(value)

        var half: Vec3
        var node: Int
        if shape == "box" or shape == "round_box":
            half = Vec3(dims[0], dims[1], dims[2]) * Float32(0.5)
            if shape == "round_box":
                if dims[3] > min(half.x, min(half.y, half.z)):
                    raise Error("corner radius exceeds half the shortest side")
                node = self.graph.round_box(half, dims[3], center)
            else:
                node = self.graph.box(half, center)
        elif shape == "sphere":
            half = Vec3(dims[0], dims[0], dims[0])
            node = self.graph.sphere(dims[0], center)
        elif shape == "cylinder":
            half = Vec3(dims[0], dims[1] * Float32(0.5), dims[0])
            node = self.graph.cylinder(dims[0], half.y, center)
        else:
            var outer = dims[0] + dims[1]
            half = Vec3(outer, dims[1], outer)
            node = self.graph.torus(dims[0], dims[1], center)

        if min(half.x, min(half.y, half.z)) < Float32(1e-5) or not isfinite(half.length_squared()):
            raise Error("shape dimensions exceed the SDF primitive range")
        var lo = center - half
        var hi = center + half
        if lo.x >= hi.x or lo.y >= hi.y or lo.z >= hi.z:
            raise Error("shape is too small for its position")
        if root < 0:
            self.low = lo
            self.high = hi
        elif op == "add":
            _ = self.graph.union(root, node)
            self.low = Vec3(min(self.low.x, lo.x), min(self.low.y, lo.y), min(self.low.z, lo.z))
            self.high = Vec3(max(self.high.x, hi.x), max(self.high.y, hi.y), max(self.high.z, hi.z))
        elif op == "cut":
            _ = self.graph.subtract(root, node)
        else:
            _ = self.graph.intersect(root, node)
            var overlap_lo = Vec3(max(self.low.x, lo.x), max(self.low.y, lo.y), max(self.low.z, lo.z))
            var overlap_hi = Vec3(min(self.high.x, hi.x), min(self.high.y, hi.y), min(self.high.z, hi.z))
            if overlap_lo.x < overlap_hi.x and overlap_lo.y < overlap_hi.y and overlap_lo.z < overlap_hi.z:
                self.low = overlap_lo
                self.high = overlap_hi


def parse_model_recipe(source: String) raises -> ModelRecipe:
    var recipe = ModelRecipe()
    var line_no = 0
    for raw in source.split("\n"):
        line_no += 1
        var line = String(raw)
        var comment = line.find("#").or_else(-1)
        if comment >= 0:
            line = String(raw[byte=0:comment])
        var words = List[String]()
        for word in line.split():
            words.append(String(word))
        if len(words) > 0:
            try:
                if words[0] == "param":
                    if len(words) < 4 or words[2] != "=":
                        raise Error("param NAME = EXPR")
                    var eq = line.find("=").or_else(-1)
                    var expr = String(line[byte=eq + 1:line.byte_length()])
                    recipe.set_param(words[1], expr)
                else:
                    recipe._append(words)
            except e:
                raise Error("line " + String(line_no) + ": " + String(e))
    if recipe.graph.root < 0:
        raise Error("recipe contains no shapes")
    return recipe^
