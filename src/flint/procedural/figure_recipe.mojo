"""Characters from tables: rows of cross-sections, typed hair strands, clothing shells, joints and clips.

A figure recipe is plain text. Every line is a block header or a row of the block above it.
Units are metres and degrees, +Y is up, the figure faces +Z and its left side is +X.

    figure NAME
    param HEAD = 1.08
    color skin #c98f72 rough=0.6
    joint head neck 0 1.52 0
    body Torso color=skin joints=hips,spine,chest
      ring Y HALF_WIDTH [FRONT] [BACK] [Z] [SQUARE] [X] [FOLD]
    limb Arm.L color=skin joints=upperarm.L,forearm.L,hand.L mirror
      ring S HALF_WIDTH [FRONT] [BACK] [SQUARE]
    shell Coat color=wool joints=hips,spine,chest over=Torso gap=0.01 thick=0.006 from=12 to=348 folds=9
      ring Y HALF_WIDTH [FRONT] [BACK] [Z] [SQUARE] [X] [FOLD]
    hair Bob color=hair at=head size=0.09,0.12,0.10 fill=3
      strand ANGLE,HEIGHT,LIFT ANGLE,HEIGHT,LIFT ...
    ball Eye color=white at=head pos=0.03,0.07,0.08 size=0.014 mirror
    tube Strap color=leather joint=chest
      point X Y Z RADIUS [FLAT]
    clip Idle 4
      key TIME JOINT RX RY RZ

`bump` and `paint` rows sculpt and colour a body, limb or ball. The full guide is in
`.agents/skills/flint-figure/SKILL.md`.
"""
from std.collections import Dict
from std.math import cos, exp, floor, isfinite, pi, pow, sin, sqrt
from flint.assets.image import srgb_u8_to_linear
from flint.assets.model import NativeAnimation, NativeChannel, NativeMesh, NativeModel, NativeNode, NativeSkin
from flint.assets.retopo_bake import inspect_mesh_topology
from flint.core.math import Mat4, Quat, Vec3
from flint.procedural.scalar_expr import eval_scalar_expr

comptime _DEG = Float32(pi / 180.0)
comptime _TAU = Float32(2.0 * pi)
comptime _MAX_VERTICES = 2_000_000


# ============================================================================
# 1. Parsed recipe
# ============================================================================

struct FigureRow(Copyable, Movable):
    """One row inside a block, with its source line for error messages."""
    var kind: String
    var words: List[String]
    var line: Int

    def __init__(out self, kind: String, line: Int):
        self.kind = kind
        self.words = List[String]()
        self.line = line


struct FigureBlock(Copyable, Movable):
    """A block header such as `body Torso color=skin` and the rows below it."""
    var kind: String
    var name: String
    var options: Dict[String, String]
    var rows: List[FigureRow]
    var line: Int

    def __init__(out self, kind: String, name: String, line: Int):
        self.kind = kind
        self.name = name
        self.options = Dict[String, String]()
        self.rows = List[FigureRow]()
        self.line = line

    def text(self, key: String, fallback: String = "") -> String:
        """Returns an option as text."""
        return self.options.get(key).or_else(fallback)

    def has(self, key: String) -> Bool:
        """Reports whether an option was written."""
        return key in self.options


struct FigureColor(Copyable, Movable):
    """A named surface finish."""
    var argb: UInt32
    var rough: Float32
    var metal: Float32
    var glow: Float32

    def __init__(out self, argb: UInt32 = 0xFFB4B4B4, rough: Float32 = 0.7, metal: Float32 = 0, glow: Float32 = 0):
        self.argb = argb
        self.rough = rough
        self.metal = metal
        self.glow = glow

    def linear(self) -> Vec3:
        """Returns the colour in linear light."""
        return Vec3(srgb_u8_to_linear(Int((self.argb >> 16) & 255)),
                    srgb_u8_to_linear(Int((self.argb >> 8) & 255)),
                    srgb_u8_to_linear(Int(self.argb & 255)))


struct FigureJoint(Copyable, Movable):
    """A joint in bind space. Every joint is bound without rotation."""
    var name: String
    var parent: Int
    var position: Vec3

    def __init__(out self, name: String, parent: Int, position: Vec3):
        self.name = name
        self.parent = parent
        self.position = position


struct FigureReport(Copyable, Movable):
    """What was built, and everything that looks wrong."""
    var name: String
    var parts: Int
    var vertices: Int
    var triangles: Int
    var joints: Int
    var clips: Int
    var low: Vec3
    var high: Vec3
    var problems: List[String]
    var notes: List[String]

    def __init__(out self):
        self.name = "Figure"
        self.parts = 0
        self.vertices = 0
        self.triangles = 0
        self.joints = 0
        self.clips = 0
        self.low = Vec3()
        self.high = Vec3()
        self.problems = List[String]()
        self.notes = List[String]()

    def ok(self) -> Bool:
        """True when no problem was found."""
        return len(self.problems) == 0

    def to_json(self) -> String:
        """Writes the report as one JSON object."""
        var out = '{"name":"' + _json(self.name) + '","ok":' + ("true" if self.ok() else "false")
        out += ',"parts":' + String(self.parts) + ',"vertices":' + String(self.vertices)
        out += ',"triangles":' + String(self.triangles) + ',"joints":' + String(self.joints)
        out += ',"clips":' + String(self.clips) + ',"height":' + String(self.high.y - self.low.y)
        out += ',"low":' + _json_vec(self.low) + ',"high":' + _json_vec(self.high)
        out += ',"problems":' + _json_list(self.problems) + ',"notes":' + _json_list(self.notes) + "}"
        return out^


def _json(value: String) -> String:
    var clean = value.replace("\\", "\\\\").replace('"', '\\"')
    return clean.replace("\n", " ").replace("\t", " ").replace("\r", " ")


def _json_vec(v: Vec3) -> String:
    return "[" + String(v.x) + "," + String(v.y) + "," + String(v.z) + "]"


def _json_list(values: List[String]) -> String:
    var out = String("[")
    for i in range(len(values)):
        if i > 0:
            out += ","
        out += '"' + _json(values[i]) + '"'
    return out + "]"


struct FigureRecipe(Copyable, Movable):
    """A parsed recipe, ready for `build_figure`."""
    var name: String
    var params: Dict[String, Float32]
    var colors: Dict[String, FigureColor]
    var joints: List[FigureJoint]
    var blocks: List[FigureBlock]

    def __init__(out self):
        self.name = "Figure"
        self.params = Dict[String, Float32]()
        self.colors = Dict[String, FigureColor]()
        self.joints = List[FigureJoint]()
        self.blocks = List[FigureBlock]()

    def number(self, word: String) raises -> Float32:
        """Evaluates a number, a parameter or an expression without spaces."""
        var value = self.params.get(word)
        if value:
            return value.value()
        var result = eval_scalar_expr(word, self.params)
        if not isfinite(result):
            raise Error("'" + word + "' is not a finite number")
        return result

    def vector(self, word: String) raises -> Vec3:
        """Reads `x,y,z`, or one number for all three."""
        var parts = _split(word, ",")
        if len(parts) == 1:
            var v = self.number(parts[0])
            return Vec3(v, v, v)
        if len(parts) != 3:
            raise Error("'" + word + "' needs one number or three separated by commas")
        return Vec3(self.number(parts[0]), self.number(parts[1]), self.number(parts[2]))

    def joint_index(self, name: String) raises -> Int:
        """Finds a joint by name."""
        for i in range(len(self.joints)):
            if self.joints[i].name == name:
                return i
        raise Error("there is no joint named '" + name + "'")

    def color(self, name: String) raises -> FigureColor:
        """Finds a named colour or reads a #RRGGBB value."""
        var found = self.colors.get(name)
        if found:
            return found.value().copy()
        if name.startswith("#"):
            return FigureColor(_hex_color(name))
        raise Error("there is no color named '" + name + "'")


def _split(text: String, by: String) -> List[String]:
    var out = List[String]()
    for part in text.split(by):
        out.append(String(part))
    return out^


def _hex_color(word: String) raises -> UInt32:
    var bytes = word.as_bytes()
    if len(bytes) != 7 or bytes[0] != 35:
        raise Error("'" + word + "' is not a #RRGGBB color")
    var value: UInt32 = 0
    for i in range(1, 7):
        var c = Int(bytes[i])
        var digit = -1
        if c >= 48 and c <= 57:
            digit = c - 48
        elif c >= 65 and c <= 70:
            digit = c - 55
        elif c >= 97 and c <= 102:
            digit = c - 87
        if digit < 0:
            raise Error("'" + word + "' is not a #RRGGBB color")
        value = value * 16 + UInt32(digit)
    return value | 0xFF000000


def _other_side(name: String) -> String:
    """Swaps a trailing `.L` for `.R`."""
    if name.endswith(".L"):
        return String(name[byte=0:name.byte_length() - 2]) + ".R"
    return name


def _strip_comment(raw: String) -> String:
    """Drops a comment. A # that starts a colour, such as #aabbcc, is kept."""
    var bytes = raw.as_bytes()
    for i in range(len(bytes)):
        if bytes[i] != 35:
            continue
        var before_ok = i == 0 or bytes[i - 1] == 32 or bytes[i - 1] == 9
        var hex_digits = 0
        var j = i + 1
        while j < len(bytes) and ((bytes[j] >= 48 and bytes[j] <= 57) or (bytes[j] >= 65 and bytes[j] <= 70)
                                  or (bytes[j] >= 97 and bytes[j] <= 102)):
            hex_digits += 1
            j += 1
        var ends = j >= len(bytes) or bytes[j] == 32 or bytes[j] == 9 or bytes[j] == 13
        if hex_digits == 6 and ends and i > 0:
            continue
        if before_ok:
            return String(raw[byte=0:i])
    return raw


def _allowed_rows(kind: String) -> String:
    if kind == "body" or kind == "limb":
        return " ring bump bumps paint paints "
    if kind == "shell":
        return " ring "
    if kind == "hair":
        return " strand gap "
    if kind == "ball":
        return " bump bumps paint paints "
    if kind == "tube":
        return " point "
    if kind == "clip":
        return " key move "
    return ""


def _allowed_options(kind: String) -> String:
    var common = " color joint joints at pos turn scale mirror sway blend "
    if kind == "body" or kind == "limb":
        return common + "sides smooth cap "
    if kind == "shell":
        return common + "sides smooth thick from to folds over gap "
    if kind == "hair":
        return common + "size fill width thick taper jitter steps "
    if kind == "ball":
        return common + "size sides "
    if kind == "tube":
        return common + "sides smooth cap closed up "
    return ""


def parse_figure_recipe(source: String) raises -> FigureRecipe:
    """Parses a recipe. Errors name the line and what was expected."""
    var recipe = FigureRecipe()
    var line_no = 0
    for raw in source.split("\n"):
        line_no += 1
        var line = _strip_comment(String(raw))
        var words = List[String]()
        for word in line.split():
            words.append(String(word))
        if len(words) == 0:
            continue
        try:
            _parse_line(recipe, words, line, line_no)
        except e:
            raise Error("line " + String(line_no) + ": " + String(e))
    if len(recipe.joints) == 0:
        raise Error("the recipe has no joints; add at least `joint root - 0 0 0`")
    if len(recipe.blocks) == 0:
        raise Error("the recipe has no parts")
    return recipe^


def _parse_line(mut recipe: FigureRecipe, words: List[String], line: String, line_no: Int) raises:
    ref head = words[0]
    if head == "figure":
        if len(words) < 2:
            raise Error("figure NAME")
        recipe.name = words[1]
        return
    if head == "param":
        if len(words) < 4 or words[2] != "=":
            raise Error("param NAME = EXPRESSION")
        var eq = line.find("=").or_else(0)
        recipe.params[words[1]] = eval_scalar_expr(String(line[byte=eq + 1:line.byte_length()]), recipe.params)
        return
    if head == "color":
        if len(words) < 3:
            raise Error("color NAME #RRGGBB [rough=] [metal=] [glow=]")
        var color = FigureColor(_hex_color(words[2]))
        for i in range(3, len(words)):
            var pair = _split(words[i], "=")
            if len(pair) != 2:
                raise Error("'" + words[i] + "' should look like rough=0.5")
            var value = recipe.number(pair[1])
            if pair[0] == "rough":
                color.rough = max(Float32(0.02), min(Float32(1), value))
            elif pair[0] == "metal":
                color.metal = max(Float32(0), min(Float32(1), value))
            elif pair[0] == "glow":
                color.glow = max(Float32(0), value)
            else:
                raise Error("a color takes rough, metal and glow, not '" + pair[0] + "'")
        recipe.colors[words[1]] = color^
        return
    if head == "joint":
        if len(words) != 6:
            raise Error("joint NAME PARENT X Y Z (use - for no parent)")
        var position = Vec3(recipe.number(words[3]), recipe.number(words[4]), recipe.number(words[5]))
        _add_joint(recipe, words[1], words[2], position)
        if words[1].endswith(".L"):
            _add_joint(recipe, _other_side(words[1]), _other_side(words[2]), Vec3(-position.x, position.y, position.z))
        return
    if _allowed_rows(head) != "":
        if len(words) < 2 or "=" in words[1]:
            raise Error(head + " needs a name")
        var block = FigureBlock(head, words[1], line_no)
        if head == "clip":
            if len(words) != 3:
                raise Error("clip NAME SECONDS")
            block.options["seconds"] = words[2]
            recipe.blocks.append(block^)
            return
        var allowed = _allowed_options(head)
        for i in range(2, len(words)):
            var eq = words[i].find("=").or_else(-1)
            var key = words[i] if eq < 0 else String(words[i][byte=0:eq])
            var value = String("1") if eq < 0 else String(words[i][byte=eq + 1:words[i].byte_length()])
            if (" " + key + " ") not in allowed:
                raise Error(head + " has no option '" + key + "'; it takes" + allowed)
            block.options[key] = value
        recipe.blocks.append(block^)
        return
    if len(recipe.blocks) == 0:
        raise Error("'" + head + "' is not a block name")
    ref last = recipe.blocks[len(recipe.blocks) - 1]
    var rows = _allowed_rows(last.kind)
    if (" " + head + " ") not in rows:
        raise Error("'" + head + "' is not a block, and a " + last.kind + " takes only" + rows)
    var row = FigureRow(head, line_no)
    for i in range(1, len(words)):
        row.words.append(words[i])
    last.rows.append(row^)


def _add_joint(mut recipe: FigureRecipe, name: String, parent: String, position: Vec3) raises:
    for joint in recipe.joints:
        if joint.name == name:
            raise Error("joint '" + name + "' is defined twice")
    var index = -1 if parent == "-" else recipe.joint_index(parent)
    if index < 0 and len(recipe.joints) > 0:
        raise Error("only the first joint can have no parent")
    recipe.joints.append(FigureJoint(name, index, position))


# ============================================================================
# 2. Cross-sections
# ============================================================================

struct _Ring(Copyable, ImplicitlyCopyable, Movable):
    """An oriented cross-section. Angle 0 points along `front`, 90 along `side`."""
    var center: Vec3
    var side: Vec3
    var front: Vec3
    var width: Float32
    var ahead: Float32
    var behind: Float32
    var square: Float32
    var fold: Float32
    var chain: Float32

    def __init__(out self):
        self.center = Vec3()
        self.side = Vec3(1, 0, 0)
        self.front = Vec3(0, 0, 1)
        self.width = 0
        self.ahead = 0
        self.behind = 0
        self.square = 2
        self.fold = 0
        self.chain = 0

    def radial(self, angle: Float32) -> Vec3:
        """The offset from the centre to the outline at `angle` radians."""
        var c = cos(angle)
        var s = sin(angle)
        var r = Float32(1)
        if abs(self.square - 2) > 0.001:
            r = pow(pow(abs(c), self.square) + pow(abs(s), self.square), Float32(-1) / self.square)
        return self.side * (self.width * s * r) + self.front * ((self.ahead if c >= 0 else self.behind) * c * r)

    def inside(self, x: Float32, z: Float32) -> Float32:
        """The outline's implicit value for an offset from the centre: below 1 is inside."""
        var a = abs(x) / max(self.width, Float32(1e-5))
        var b = abs(z) / max(self.ahead if z >= 0 else self.behind, Float32(1e-5))
        return pow(pow(a, self.square) + pow(b, self.square), Float32(1) / self.square)


def _smooth(low: Float32, high: Float32, value: Float32) -> Float32:
    if high <= low:
        return Float32(0) if value < low else Float32(1)
    var t = max(Float32(0), min(Float32(1), (value - low) / (high - low)))
    return t * t * (3 - 2 * t)


def _monotone_columns(rows: List[List[Float32]], steps: Int, along: List[Float32]) -> List[List[Float32]]:
    """Interpolates table columns through every row without overshooting (monotone cubic)."""
    var n = len(rows)
    var columns = len(rows[0])
    var slopes = List[List[Float32]]()
    for c in range(columns):
        var d = List[Float32](length=n, fill=0)
        var secant = List[Float32](length=max(1, n - 1), fill=0)
        for i in range(n - 1):
            secant[i] = (rows[i + 1][c] - rows[i][c]) / max(along[i + 1] - along[i], Float32(1e-6))
        if n == 2:
            d[0] = secant[0]
            d[1] = secant[0]
        else:
            for i in range(1, n - 1):
                if secant[i - 1] * secant[i] > 0:
                    var h0 = along[i] - along[i - 1]
                    var h1 = along[i + 1] - along[i]
                    var w0 = 2 * h1 + h0
                    var w1 = h1 + 2 * h0
                    d[i] = (w0 + w1) / (w0 / secant[i - 1] + w1 / secant[i])
            d[0] = _end_slope(along[1] - along[0], along[2] - along[1], secant[0], secant[1])
            d[n - 1] = _end_slope(along[n - 1] - along[n - 2], along[n - 2] - along[n - 3], secant[n - 2], secant[n - 3])
        slopes.append(d^)
    var out = List[List[Float32]]()
    for i in range(n - 1):
        var h = along[i + 1] - along[i]
        for k in range(steps):
            var t = Float32(k) / Float32(steps)
            var t2 = t * t
            var t3 = t2 * t
            var row = List[Float32](capacity=columns)
            for c in range(columns):
                row.append(rows[i][c] * (2 * t3 - 3 * t2 + 1) + slopes[c][i] * h * (t3 - 2 * t2 + t)
                           + rows[i + 1][c] * (3 * t2 - 2 * t3) + slopes[c][i + 1] * h * (t3 - t2))
            out.append(row^)
    out.append(rows[n - 1].copy())
    return out^


def _end_slope(h0: Float32, h1: Float32, s0: Float32, s1: Float32) -> Float32:
    var d = ((2 * h0 + h1) * s0 - h0 * s1) / max(h0 + h1, Float32(1e-6))
    if d * s0 <= 0:
        return 0
    if s0 * s1 <= 0 and abs(d) > 3 * abs(s0):
        return 3 * s0
    return d


def _curve(points: List[Vec3], s: Float32) -> Vec3:
    """A Catmull-Rom path through `points`, straight beyond both ends. `s` counts points."""
    var n = len(points)
    if n == 1:
        return points[0]
    if s <= 0:
        return points[0] + (points[1] - points[0]) * s
    if s >= Float32(n - 1):
        return points[n - 1] + (points[n - 1] - points[n - 2]) * (s - Float32(n - 1))
    var i = Int(floor(s))
    var t = s - Float32(i)
    var b = points[i]
    var c = points[i + 1]
    var a = points[i - 1] if i > 0 else b * 2 - c
    var d = points[i + 2] if i + 2 < n else c * 2 - b
    return (b * 2 + (c - a) * t + (a * 2 - b * 5 + c * 4 - d) * (t * t) + (b * 3 - a - c * 3 + d) * (t * t * t)) * 0.5


# ============================================================================
# 3. Mesh assembly
# ============================================================================

struct _Part(Movable):
    """A mesh in progress. `chain` is each vertex's place along the joint chain."""
    var points: List[Vec3]
    var normals: List[Vec3]
    var tints: List[Vec3]
    var chain: List[Float32]
    var triangles: List[Int]
    var painted: Bool

    def __init__(out self):
        self.points = List[Vec3]()
        self.normals = List[Vec3]()
        self.tints = List[Vec3]()
        self.chain = List[Float32]()
        self.triangles = List[Int]()
        self.painted = False

    def add(mut self, point: Vec3, chain: Float32) -> Int:
        self.points.append(point)
        self.chain.append(chain)
        self.tints.append(Vec3(1, 1, 1))
        return len(self.points) - 1

    def tri(mut self, a: Int, b: Int, c: Int):
        self.triangles.append(a)
        self.triangles.append(b)
        self.triangles.append(c)

    def quad(mut self, a: Int, b: Int, c: Int, d: Int):
        """A quad `a b c d` counted anticlockwise from outside, split on its shorter diagonal."""
        if (self.points[a] - self.points[c]).length_squared() <= (self.points[b] - self.points[d]).length_squared():
            self.tri(a, b, c)
            self.tri(a, c, d)
        else:
            self.tri(a, b, d)
            self.tri(b, c, d)

    def update_normals(mut self):
        self.normals = List[Vec3](length=len(self.points), fill=Vec3())
        for t in range(0, len(self.triangles), 3):
            var a = self.triangles[t]
            var b = self.triangles[t + 1]
            var c = self.triangles[t + 2]
            var face = (self.points[b] - self.points[a]).cross(self.points[c] - self.points[a])
            self.normals[a] = self.normals[a] + face
            self.normals[b] = self.normals[b] + face
            self.normals[c] = self.normals[c] + face
        for i in range(len(self.normals)):
            var n = self.normals[i]
            var size = sqrt(Float64(n.x) * Float64(n.x) + Float64(n.y) * Float64(n.y) + Float64(n.z) * Float64(n.z))
            self.normals[i] = n * Float32(1.0 / size) if size > 1e-18 else Vec3(0, 1, 0)


def _loft(mut part: _Part, rings: List[_Ring], sides: Int, closed: Bool = False):
    """Joins closed cross-sections, with a fan over each end unless the path is closed."""
    var base = len(part.points)
    for ring in rings:
        for k in range(sides):
            var angle = _TAU * Float32(k) / Float32(sides)
            _ = part.add(ring.center + ring.radial(angle), ring.chain)
    var count = len(rings)
    for r in range(count if closed else count - 1):
        var row = base + r * sides
        var next = base + ((r + 1) % count) * sides
        for k in range(sides):
            var k1 = (k + 1) % sides
            part.quad(row + k, row + k1, next + k1, next + k)
    if closed:
        return
    var low = part.add(rings[0].center, rings[0].chain)
    var high = part.add(rings[count - 1].center, rings[count - 1].chain)
    var top = base + (count - 1) * sides
    for k in range(sides):
        var k1 = (k + 1) % sides
        part.tri(low, base + k1, base + k)
        part.tri(high, top + k, top + k1)


def _round_ends(rings: List[_Ring], amount: Float32) -> List[_Ring]:
    """Adds a domed end to both sides of an open loft."""
    if amount <= 0 or len(rings) < 2:
        return rings.copy()
    var out = List[_Ring]()
    comptime STEPS = 5
    var first = rings[0]
    var down = (first.center - rings[1].center).normalized()
    var reach = amount * min(first.width, (first.ahead + first.behind) * 0.5)
    for k in range(STEPS):
        var a = Float32(pi / 2) * Float32(STEPS - k) / Float32(STEPS) * 0.97
        out.append(_scaled(first, cos(a), down * (reach * sin(a))))
    for ring in rings:
        out.append(ring)
    var last = rings[len(rings) - 1]
    var up = (last.center - rings[len(rings) - 2].center).normalized()
    reach = amount * min(last.width, (last.ahead + last.behind) * 0.5)
    for k in range(1, STEPS + 1):
        var a = Float32(pi / 2) * Float32(k) / Float32(STEPS) * 0.97
        out.append(_scaled(last, cos(a), up * (reach * sin(a))))
    return out^


def _scaled(ring: _Ring, scale: Float32, offset: Vec3) -> _Ring:
    var out = ring
    out.width *= scale
    out.ahead *= scale
    out.behind *= scale
    out.center = ring.center + offset
    return out


# ============================================================================
# 4. Building
# ============================================================================

struct _Builder(Movable):
    var recipe: FigureRecipe
    var model: NativeModel
    var report: FigureReport
    var outlines: Dict[String, List[_Ring]]
    var used: List[Bool]

    def __init__(out self, var recipe: FigureRecipe):
        self.used = List[Bool](length=len(recipe.joints), fill=False)
        self.recipe = recipe^
        self.model = NativeModel()
        self.report = FigureReport()
        self.outlines = Dict[String, List[_Ring]]()

    def option(self, block: FigureBlock, key: String, fallback: Float32) raises -> Float32:
        return self.recipe.number(block.text(key)) if block.has(key) else fallback

    def count(self, block: FigureBlock, key: String, fallback: Int, low: Int, high: Int) raises -> Int:
        var value = Int(self.option(block, key, Float32(fallback)) + 0.5)
        if value < low or value > high:
            raise Error(key + " must be between " + String(low) + " and " + String(high))
        return value

    def chain(self, block: FigureBlock) raises -> List[Int]:
        """The joints a block follows. The default is the root."""
        var out = List[Int]()
        var names = block.text("joints", block.text("joint", block.text("at")))
        if names == "":
            out.append(0)
            return out^
        for name in _split(names, ","):
            out.append(self.recipe.joint_index(name))
        return out^

    def numbers(self, row: FigureRow, low: Int, high: Int, usage: String) raises -> List[Float32]:
        if len(row.words) < low or len(row.words) > high:
            raise Error(usage)
        var out = List[Float32]()
        for word in row.words:
            out.append(self.recipe.number(word))
        return out^

    # -- tables ---------------------------------------------------------------

    def body_rings(self, block: FigureBlock, steps: Int) raises -> List[_Ring]:
        """Rows are horizontal slices: height, half width, front, back, z, squareness, x, fold."""
        var table = List[List[Float32]]()
        for row in block.rows:
            if row.kind != "ring":
                continue
            var r: List[Float32]
            try:
                r = self.numbers(row, 2, 8, "ring Y HALF_WIDTH [FRONT] [BACK] [Z] [SQUARE] [X] [FOLD]")
                if len(r) < 3:
                    r.append(r[1])
                if len(r) < 4:
                    r.append(r[2])
                if len(r) < 5:
                    r.append(0)
                if len(r) < 6:
                    r.append(2)
                if len(r) < 7:
                    r.append(0)
                if len(r) < 8:
                    r.append(0)
                if min(r[1], min(r[2], r[3])) <= 0:
                    raise Error("widths and depths must be above zero")
                if r[5] < 1.2 or r[5] > 12:
                    raise Error("squareness runs from 1.2 to 12; 2 is an ellipse")
                if len(table) > 0 and r[0] <= table[len(table) - 1][0]:
                    raise Error("rows run upward, so each Y must be above the one before")
            except e:
                raise Error("line " + String(row.line) + ": " + String(e))
            table.append(r^)
        if len(table) < 2:
            raise Error(block.kind + " " + block.name + " needs at least two ring rows")
        var along: List[Float32] = [0]
        for i in range(1, len(table)):
            var dy = table[i][0] - table[i - 1][0]
            var dw = max(abs(table[i][1] - table[i - 1][1]), abs(table[i][2] - table[i - 1][2]))
            along.append(along[i - 1] + sqrt(dy * dy + dw * dw))
        var out = List[_Ring]()
        for r in _monotone_columns(table, steps, along):
            var ring = _Ring()
            ring.center = Vec3(r[6], r[0], r[4])
            ring.width = r[1]
            ring.ahead = r[2]
            ring.behind = r[3]
            ring.square = r[5]
            ring.fold = r[7]
            out.append(ring)
        return out^

    def limb_rings(self, block: FigureBlock, steps: Int, path: List[Vec3]) raises -> List[_Ring]:
        """Rows sit along the joints: 0 is the first joint, 1 the second, 1.5 halfway to the third."""
        var table = List[List[Float32]]()
        var along = List[Float32]()
        for row in block.rows:
            if row.kind != "ring":
                continue
            var r: List[Float32]
            try:
                r = self.numbers(row, 2, 5, "ring S HALF_WIDTH [FRONT] [BACK] [SQUARE]")
                if len(r) < 3:
                    r.append(r[1])
                if len(r) < 4:
                    r.append(r[2])
                if len(r) < 5:
                    r.append(2)
                if min(r[1], min(r[2], r[3])) <= 0:
                    raise Error("widths and depths must be above zero")
                if r[4] < 1.2 or r[4] > 12:
                    raise Error("squareness runs from 1.2 to 12; 2 is an ellipse")
                if len(table) > 0 and r[0] <= table[len(table) - 1][0]:
                    raise Error("rows run along the limb, so each S must be above the one before")
            except e:
                raise Error("line " + String(row.line) + ": " + String(e))
            along.append(r[0])
            table.append(r^)
        if len(table) < 2:
            raise Error("limb " + block.name + " needs at least two ring rows")
        var out = List[_Ring]()
        for r in _monotone_columns(table, steps, along):
            var ring = _Ring()
            ring.center = _curve(path, r[0])
            ring.width = r[1]
            ring.ahead = r[2]
            ring.behind = r[3]
            ring.square = r[4]
            ring.chain = r[0]
            out.append(ring)
        _orient(out, Vec3(0, 0, 1), False)
        return out^

    # -- detail ---------------------------------------------------------------

    def sculpt(self, mut part: _Part, block: FigureBlock, base: Vec3) raises:
        """Applies `bump` and `paint` rows. The plural forms also act on the other side of x = 0."""
        for row in block.rows:
            if row.kind != "bump" and row.kind != "bumps":
                continue
            try:
                if len(row.words) != 5 and len(row.words) != 6:
                    raise Error(row.kind + " X Y Z RADIUS AMOUNT [DX,DY,DZ]")
                var at = Vec3(self.recipe.number(row.words[0]), self.recipe.number(row.words[1]), self.recipe.number(row.words[2]))
                var radius = self.recipe.vector(row.words[3])
                var amount = self.recipe.number(row.words[4])
                if min(radius.x, min(radius.y, radius.z)) <= 0:
                    raise Error("a radius must be above zero")
                var push = Vec3()
                if len(row.words) == 6:
                    push = self.recipe.vector(row.words[5]).normalized()
                part.update_normals()
                for i in range(len(part.points)):
                    var p = part.points[i]
                    var total = Vec3()
                    for side in range(2 if row.kind == "bumps" else 1):
                        var sign = Float32(1) if side == 0 else Float32(-1)
                        var d = Vec3((p.x - at.x * sign) / radius.x, (p.y - at.y) / radius.y, (p.z - at.z) / radius.z)
                        var weight = exp(-2 * d.length_squared())
                        if weight < 0.0005:
                            continue
                        var along = part.normals[i] if push.length_squared() == 0 else Vec3(push.x * sign, push.y, push.z)
                        total = total + along * (amount * weight)
                    part.points[i] = p + total
            except e:
                raise Error("line " + String(row.line) + ": " + String(e))
        for row in block.rows:
            if row.kind != "paint" and row.kind != "paints":
                continue
            try:
                if len(row.words) != 5 and len(row.words) != 6:
                    raise Error(row.kind + " X Y Z RADIUS COLOR [HARDNESS]")
                var at = Vec3(self.recipe.number(row.words[0]), self.recipe.number(row.words[1]), self.recipe.number(row.words[2]))
                var radius = self.recipe.vector(row.words[3])
                if min(radius.x, min(radius.y, radius.z)) <= 0:
                    raise Error("a radius must be above zero")
                var color = self.recipe.color(row.words[4]).linear()
                var hard = self.recipe.number(row.words[5]) if len(row.words) == 6 else Float32(0.5)
                if not part.painted:
                    part.painted = True
                    for i in range(len(part.tints)):
                        part.tints[i] = base
                for i in range(len(part.points)):
                    var p = part.points[i]
                    for side in range(2 if row.kind == "paints" else 1):
                        var sign = Float32(1) if side == 0 else Float32(-1)
                        var d = Vec3((p.x - at.x * sign) / radius.x, (p.y - at.y) / radius.y, (p.z - at.z) / radius.z).length()
                        var weight = 1 - _smooth(max(Float32(0), min(Float32(0.98), hard)), 1, d)
                        part.tints[i] = part.tints[i] + (color - part.tints[i]) * weight
            except e:
                raise Error("line " + String(row.line) + ": " + String(e))

    # -- finishing ------------------------------------------------------------

    def place(self, mut part: _Part, block: FigureBlock) raises:
        """Applies scale, turn, and the joint and offset the part is written around."""
        var scale = self.option(block, "scale", 1)
        if scale <= 0:
            raise Error("scale must be above zero")
        var origin = Vec3()
        if block.has("at"):
            origin = self.recipe.joints[self.recipe.joint_index(block.text("at"))].position
        var offset = self.recipe.vector(block.text("pos")) if block.has("pos") else Vec3()
        var turn = _euler(self.recipe.vector(block.text("turn"))) if block.has("turn") else Quat()
        for i in range(len(part.points)):
            part.points[i] = origin + (offset + turn.rotate(part.points[i])) * scale

    def finish(mut self, mut part: _Part, block: FigureBlock, chain: List[Int], by_height: Bool) raises:
        """Weights the part, stores it, and stores its mirror image when asked."""
        self.place(part, block)
        part.update_normals()
        self.store(part, block, block.name, chain, by_height, False)
        if block.has("mirror"):
            var other = List[Int]()
            for joint in chain:
                other.append(self.recipe.joint_index(_other_side(self.recipe.joints[joint].name)))
            var name = _other_side(block.name)
            self.store(part, block, name if name != block.name else block.name + ".R", other, by_height, True)

    def store(mut self, part: _Part, block: FigureBlock, name: String, chain: List[Int], by_height: Bool, flip: Bool) raises:
        for mesh in self.model.meshes:
            if mesh.name == name:
                raise Error("line " + String(block.line) + ": two parts are named '" + name + "'")
        var color = self.recipe.color(block.text("color")) if block.has("color") else FigureColor()
        var blend = self.option(block, "blend", 0.22)
        var sway = -1
        var sway_other = -1
        if block.has("sway"):
            sway = self.recipe.joint_index(block.text("sway") + ".L")
            sway_other = self.recipe.joint_index(block.text("sway") + ".R")
        var mesh = NativeMesh()
        mesh.name = name
        mesh.material_name = block.text("color", "plain") + ("-painted" if part.painted else "")
        mesh.skin = 0
        mesh.base_color = 0xFFFFFFFF if part.painted else color.argb
        mesh.roughness = color.rough
        mesh.metallic = color.metal
        if color.glow > 0:
            mesh.emissive_color = color.linear()
            mesh.emissive_strength = color.glow
        var tinted = part.painted
        for tint in part.tints:
            if tint.x != 1 or tint.y != 1 or tint.z != 1:
                tinted = True
                break
        for i in range(len(part.points)):
            var p = part.points[i]
            var n = part.normals[i]
            if flip:
                p.x = -p.x
                n.x = -n.x
            if not (isfinite(p.x) and isfinite(p.y) and isfinite(p.z)):
                raise Error("line " + String(block.line) + ": " + name + " has a point that is not finite")
            mesh.positions.append(p.x)
            mesh.positions.append(p.y)
            mesh.positions.append(p.z)
            mesh.normals.append(n.x)
            mesh.normals.append(n.y)
            mesh.normals.append(n.z)
            if tinted:
                mesh.colors.append(_unit_byte(part.tints[i].x))
                mesh.colors.append(_unit_byte(part.tints[i].y))
                mesh.colors.append(_unit_byte(part.tints[i].z))
                mesh.colors.append(255)
            self.weigh(mesh, p, part.chain[i], chain, by_height, blend, sway, sway_other)
        for t in range(0, len(part.triangles), 3):
            mesh.indices.append(part.triangles[t])
            mesh.indices.append(part.triangles[t + 2] if flip else part.triangles[t + 1])
            mesh.indices.append(part.triangles[t + 1] if flip else part.triangles[t + 2])
        self.report.vertices += mesh.vertex_count()
        self.report.triangles += len(mesh.indices) // 3
        if self.report.vertices > _MAX_VERTICES:
            raise Error("the figure is above " + String(_MAX_VERTICES) + " vertices; lower sides, smooth or fill")
        var topology = inspect_mesh_topology(mesh)
        if not topology.watertight:
            self.report.problems.append(name + " is not closed: " + String(topology.boundary_edges) + " open and "
                                        + String(topology.non_manifold_edges) + " shared edges")
        self.model.meshes.append(mesh^)

    def weigh(mut self, mut mesh: NativeMesh, p: Vec3, along: Float32, chain: List[Int], by_height: Bool,
              blend: Float32, sway: Int, sway_other: Int):
        """Two joints share a vertex near a bend. `sway` hands the part below the first joint to the legs."""
        var s = along
        var last = len(chain) - 1
        if by_height and last > 0:
            s = 0
            for i in range(last):
                var a = self.recipe.joints[chain[i]].position.y
                var b = self.recipe.joints[chain[i + 1]].position.y
                if p.y >= b:
                    s = Float32(i + 1)
                elif p.y > a:
                    s = Float32(i) + (p.y - a) / max(b - a, Float32(1e-5))
                    break
        var lower = chain[0]
        var upper = chain[0]
        var share = Float32(0)
        for i in range(1, last + 1):
            var w = _smooth(Float32(i) - blend, Float32(i) + blend, s)
            if w > 0:
                lower = chain[i - 1]
                upper = chain[i]
                share = w
        var ids: List[Int] = [lower, upper, 0, 0]
        var weights: List[Float32] = [1 - share, share, 0, 0]
        if sway >= 0:
            var hip = self.recipe.joints[chain[0]].position.y
            var leg = self.recipe.joints[sway].position
            var amount = 0.62 * _smooth(0, 0.34, hip - p.y)
            var left = _smooth(-abs(leg.x), abs(leg.x), p.x)
            weights[0] *= 1 - amount
            weights[1] *= 1 - amount
            ids[2] = sway
            ids[3] = sway_other
            weights[2] = amount * left
            weights[3] = amount * (1 - left)
        var total = Float32(0)
        for k in range(4):
            if weights[k] < 0.001:
                weights[k] = 0
            total += weights[k]
        for k in range(4):
            var w = weights[k] / total
            if w > 0:
                self.used[ids[k]] = True
            mesh.joints.append(UInt16(ids[k]) if w > 0 else UInt16(0))
            mesh.weights.append(w)

    # -- blocks ---------------------------------------------------------------

    def body(mut self, block: FigureBlock) raises:
        var rings = self.body_rings(block, self.count(block, "smooth", 5, 1, 40))
        self.outlines[block.name] = rings.copy()
        var part = _Part()
        _loft(part, _round_ends(rings, self.option(block, "cap", 0.35)), self.count(block, "sides", 48, 3, 512))
        self.sculpt(part, block, self.base(block))
        self.finish(part, block, self.chain(block), True)

    def limb(mut self, block: FigureBlock) raises:
        if not block.has("joints"):
            raise Error("limb " + block.name + " needs joints=first,second,...")
        var chain = self.chain(block)
        var path = List[Vec3]()
        for joint in chain:
            path.append(self.recipe.joints[joint].position)
        if len(path) < 2:
            raise Error("limb " + block.name + " needs at least two joints")
        if block.has("at"):
            raise Error("a limb follows its joints, so it takes no at=")
        var rings = self.limb_rings(block, self.count(block, "smooth", 6, 1, 40), path)
        var part = _Part()
        _loft(part, _round_ends(rings, self.option(block, "cap", 0.6)), self.count(block, "sides", 28, 3, 512))
        self.sculpt(part, block, self.base(block))
        self.finish(part, block, chain, False)

    def shell(mut self, block: FigureBlock) raises:
        """A walled garment. `from` and `to` leave an opening; `over` keeps it outside a body."""
        var rings = self.body_rings(block, self.count(block, "smooth", 5, 1, 40))
        var sides = self.count(block, "sides", 72, 6, 512)
        var thick = self.option(block, "thick", 0.006)
        var start = self.option(block, "from", 0)
        var stop = self.option(block, "to", 360)
        var folds = self.option(block, "folds", 0)
        var gap = self.option(block, "gap", 0.006)
        if thick <= 0:
            raise Error("thick must be above zero")
        if stop <= start or stop - start > 360:
            raise Error("to must be above from, and at most 360 degrees away")
        var whole = stop - start > 359.5
        var under = List[_Ring]()
        if block.has("over"):
            var found = self.outlines.get(block.text("over"))
            if not found:
                raise Error("over=" + block.text("over") + " must name a body written above this shell")
            under = found.value().copy()
        var across = sides if whole else sides + 1
        var part = _Part()
        var pushed = 0
        for layer in range(2):
            for ring in rings:
                for k in range(across):
                    var angle = (start + (stop - start) * Float32(k) / Float32(sides)) * _DEG
                    var offset = ring.radial(angle)
                    var outward = offset.normalized()
                    if folds > 0 and ring.fold != 0:
                        var wave = cos(folds * angle + 0.8 * sin(3 * angle)) + 0.35 * cos(2 * folds * angle + 1.3)
                        offset = offset + outward * (ring.fold * wave)
                    var p = ring.center + offset
                    if len(under) > 0:
                        var moved = _keep_outside(p, under, gap)
                        if (moved - p).length_squared() > 1e-10:
                            pushed += 1
                            p = moved
                    if layer == 1:
                        p = p + outward * thick
                    _ = part.add(p, ring.chain)
        var count = len(rings)
        var outer = count * across
        for r in range(count - 1):
            for k in range(sides):
                var k1 = (k + 1) % across
                var a = r * across + k
                var b = r * across + k1
                part.quad(outer + a, outer + b, outer + b + across, outer + a + across)
                part.quad(b, a, a + across, b + across)
        var top = (count - 1) * across
        for k in range(sides):
            var k1 = (k + 1) % across
            part.quad(k, k1, outer + k1, outer + k)
            part.quad(outer + top + k, outer + top + k1, top + k1, top + k)
        if not whole:
            for r in range(count - 1):
                var a = r * across
                part.quad(a, outer + a, outer + a + across, a + across)
                var b = a + sides
                part.quad(outer + b, b, b + across, outer + b + across)
        if pushed > 0:
            self.report.notes.append(block.name + ": moved " + String(pushed // 2) + " points to stay outside " + block.text("over"))
        self.finish(part, block, self.chain(block), True)

    def hair(mut self, block: FigureBlock) raises:
        """Neighbouring strands are filled with locks. A `gap` row starts a new group."""
        if not block.has("size"):
            raise Error("hair " + block.name + " needs size=X,Y,Z, the skull's half sizes")
        var skull = self.recipe.vector(block.text("size"))
        var fill = self.count(block, "fill", 3, 0, 40)
        var steps = self.count(block, "steps", 18, 4, 96)
        var width = self.option(block, "width", 0)
        var thick = self.option(block, "thick", 0.006)
        var taper = max(Float32(0.02), min(Float32(1), self.option(block, "taper", 0.6)))
        var jitter = max(Float32(0), min(Float32(1), self.option(block, "jitter", 0.3)))
        if min(skull.x, min(skull.y, skull.z)) <= 0 or thick <= 0:
            raise Error("size and thick must be above zero")
        var groups = List[List[List[Vec3]]]()
        groups.append(List[List[Vec3]]())
        for row in block.rows:
            if row.kind == "gap":
                groups.append(List[List[Vec3]]())
                continue
            try:
                if len(row.words) < 2:
                    raise Error("strand needs at least two ANGLE,HEIGHT,LIFT points")
                var points = List[Vec3]()
                for word in row.words:
                    points.append(self.recipe.vector(word))
                groups[len(groups) - 1].append(points^)
            except e:
                raise Error("line " + String(row.line) + ": " + String(e))
        var part = _Part()
        var lock = 0
        for group in groups:
            for i in range(len(group)):
                var fills = fill + 1 if i + 1 < len(group) else 1
                for f in range(fills):
                    var t = Float32(f) / Float32(fill + 1)
                    var other = i + 1 if i + 1 < len(group) else (i - 1 if i > 0 else i)
                    var spacing = Float32(0)
                    var path = List[Vec3]()
                    var shrink = 1 - 0.10 * jitter * _noise(lock * 3 + 1)
                    var raise_by = thick * 0.9 * jitter * (_noise(lock * 3 + 2) - 0.5)
                    for k in range(steps):
                        var s = Float32(k) / Float32(steps - 1) * shrink
                        var a = _curve(group[i], s * Float32(len(group[i]) - 1))
                        var b = _curve(group[other], s * Float32(len(group[other]) - 1))
                        var polar = a + (b - a) * (t if i + 1 < len(group) else Float32(0))
                        polar.z += raise_by
                        path.append(_on_skull(polar, skull))
                        spacing = max(spacing, (_on_skull(a, skull) - _on_skull(b, skull)).length() / Float32(fill + 1))
                    var half = width * 0.5 if width > 0 else max(spacing * 0.82, thick)
                    self.lock(part, path, skull, half, thick, taper, 0.86 + 0.14 * _noise(lock * 3))
                    lock += 1
        if lock == 0:
            raise Error("hair " + block.name + " has no strands")
        self.finish(part, block, self.chain(block), len(self.chain(block)) > 1)

    def lock(self, mut part: _Part, path: List[Vec3], skull: Vec3, half: Float32, thick: Float32, taper: Float32, shade: Float32):
        var rings = List[_Ring]()
        var n = len(path)
        for k in range(n):
            var t = Float32(k) / Float32(n - 1)
            var axis = (path[min(n - 1, k + 1)] - path[max(0, k - 1)]).normalized()
            var out = _skull_normal(path[k], skull)
            var ring = _Ring()
            ring.front = (out - axis * out.dot(axis)).normalized()
            if ring.front.length_squared() < 0.5:
                ring.front = Vec3(0, 0, 1) if k == 0 else rings[k - 1].front
            ring.side = axis.cross(ring.front)
            var body = (0.55 + 0.45 * _smooth(0, 0.18, t)) * (1 - 0.94 * _smooth(1 - taper, 1, t))
            ring.center = path[k]
            ring.width = half * body
            ring.ahead = thick * body
            ring.behind = thick * 0.45 * body
            rings.append(ring)
        var first = len(part.points)
        _loft(part, rings, 10)
        for i in range(first, len(part.tints)):
            part.tints[i] = Vec3(shade, shade, shade)

    def ball(mut self, block: FigureBlock) raises:
        if not block.has("size"):
            raise Error("ball " + block.name + " needs size=R or size=X,Y,Z")
        var size = self.recipe.vector(block.text("size"))
        if min(size.x, min(size.y, size.z)) <= 0:
            raise Error("size must be above zero")
        var sides = self.count(block, "sides", 32, 6, 512)
        # The poles face front and back, so an iris painted at the front has even detail.
        var rings = List[_Ring]()
        var rows = max(4, sides // 2)
        for r in range(1, rows):
            var a = Float32(pi) * Float32(r) / Float32(rows)
            var ring = _Ring()
            ring.center = Vec3(0, 0, -size.z * cos(a))
            ring.front = Vec3(0, 1, 0)
            ring.side = Vec3(-1, 0, 0)
            ring.width = size.x * sin(a)
            ring.ahead = size.y * sin(a)
            ring.behind = ring.ahead
            rings.append(ring)
        var part = _Part()
        _loft(part, rings, sides)
        part.points[len(part.points) - 2] = Vec3(0, 0, -size.z)
        part.points[len(part.points) - 1] = Vec3(0, 0, size.z)
        self.sculpt(part, block, self.base(block))
        self.finish(part, block, self.chain(block), len(self.chain(block)) > 1)

    def tube(mut self, block: FigureBlock) raises:
        var points = List[Vec3]()
        var table = List[List[Float32]]()
        var along = List[Float32]()
        for row in block.rows:
            try:
                var r = self.numbers(row, 4, 5, "point X Y Z RADIUS [FLAT]")
                if len(r) < 5:
                    r.append(r[3])
                if min(r[3], r[4]) <= 0:
                    raise Error("a radius must be above zero")
                points.append(Vec3(r[0], r[1], r[2]))
                table.append([r[3], r[4]])
                along.append(Float32(len(along)))
            except e:
                raise Error("line " + String(row.line) + ": " + String(e))
        var closed = block.has("closed")
        if len(points) < (3 if closed else 2):
            raise Error("tube " + block.name + " needs more points")
        var steps = self.count(block, "smooth", 6, 1, 64)
        if closed:
            # Repeat the first points so the curve and the radii meet smoothly.
            var n = len(points)
            for i in range(2):
                points.append(points[i])
                table.append(table[i].copy())
                along.append(Float32(len(along)))
            points.insert(0, points[n - 1])
            table.insert(0, table[n - 1].copy())
            along.append(Float32(len(along)))
        var rows = _monotone_columns(table, steps, along)
        var rings = List[_Ring]()
        var begin = steps if closed else 0
        var end = len(rows) - steps - 1 if closed else len(rows)
        for i in range(begin, end):
            var ring = _Ring()
            ring.center = _curve(points, Float32(i) / Float32(steps))
            ring.width = rows[i][0]
            ring.ahead = rows[i][1]
            ring.behind = rows[i][1]
            rings.append(ring)
        _orient(rings, self.recipe.vector(block.text("up")) if block.has("up") else Vec3(0, 0, 1), closed)
        var part = _Part()
        var sides = self.count(block, "sides", 14, 3, 256)
        if closed:
            _loft(part, rings, sides, True)
        else:
            _loft(part, _round_ends(rings, self.option(block, "cap", 0.8)), sides)
        self.finish(part, block, self.chain(block), len(self.chain(block)) > 1)

    def base(self, block: FigureBlock) raises -> Vec3:
        return self.recipe.color(block.text("color")).linear() if block.has("color") else FigureColor().linear()

    def clip(mut self, block: FigureBlock) raises:
        var animation = NativeAnimation()
        animation.name = block.name
        animation.duration = self.recipe.number(block.text("seconds"))
        if animation.duration <= 0:
            raise Error("clip " + block.name + " needs a length above zero")
        for row in block.rows:
            try:
                if len(row.words) != 5:
                    raise Error(row.kind + " TIME JOINT X Y Z")
                var time = self.recipe.number(row.words[0])
                var joint = self.recipe.joint_index(row.words[1])
                var value = Vec3(self.recipe.number(row.words[2]), self.recipe.number(row.words[3]), self.recipe.number(row.words[4]))
                if time < 0 or time > animation.duration:
                    raise Error("the time is outside the clip")
                var path = 1 if row.kind == "key" else 0
                var found = -1
                for c in range(len(animation.channels)):
                    if animation.channels[c].node == joint and animation.channels[c].path == path:
                        found = c
                if found < 0:
                    var channel = NativeChannel()
                    channel.node = joint
                    channel.path = path
                    animation.channels.append(channel^)
                    found = len(animation.channels) - 1
                ref track = animation.channels[found]
                if len(track.times) > 0 and time <= track.times[len(track.times) - 1]:
                    raise Error("keys for one joint must run forward in time")
                track.times.append(time)
                if path == 1:
                    var q = _euler(value)
                    var n = len(track.values)
                    if n >= 4 and q.x * track.values[n - 4] + q.y * track.values[n - 3] + q.z * track.values[n - 2] + q.w * track.values[n - 1] < 0:
                        q = Quat(-q.x, -q.y, -q.z, -q.w)
                    track.values.append(q.x)
                    track.values.append(q.y)
                    track.values.append(q.z)
                    track.values.append(q.w)
                else:
                    var rest = self.model.nodes[joint].base_translation + value
                    track.values.append(rest.x)
                    track.values.append(rest.y)
                    track.values.append(rest.z)
            except e:
                raise Error("line " + String(row.line) + ": " + String(e))
        if len(animation.channels) == 0:
            raise Error("clip " + block.name + " has no keys")
        self.model.animations.append(animation^)

    def skeleton(mut self):
        var skin = NativeSkin()
        skin.name = self.recipe.name
        for i in range(len(self.recipe.joints)):
            var node = NativeNode()
            node.name = self.recipe.joints[i].name
            var p = self.recipe.joints[i].position
            var parent = self.recipe.joints[i].parent
            node.translation = p
            if parent >= 0:
                node.translation = p - self.recipe.joints[parent].position
                self.model.nodes[parent].children.append(i)
            node.base_translation = node.translation
            self.model.nodes.append(node^)
            skin.joints.append(i)
            var inverse = Mat4()
            inverse.set(0, 3, -p.x)
            inverse.set(1, 3, -p.y)
            inverse.set(2, 3, -p.z)
            for k in range(16):
                skin.inverse_bind.append(inverse.values[k])
        self.model.roots.append(0)
        self.model.skins.append(skin^)

    def run(mut self) raises:
        self.skeleton()
        var blocks = self.recipe.blocks.copy()
        for block in blocks:
            try:
                if block.kind == "body":
                    self.body(block)
                elif block.kind == "limb":
                    self.limb(block)
                elif block.kind == "shell":
                    self.shell(block)
                elif block.kind == "hair":
                    self.hair(block)
                elif block.kind == "ball":
                    self.ball(block)
                elif block.kind == "tube":
                    self.tube(block)
                else:
                    self.clip(block)
            except e:
                var text = String(e)
                raise Error(text if text.startswith("line ") else "line " + String(block.line) + ": " + text)
        if len(self.model.meshes) == 0:
            raise Error("the recipe has no parts")
        var node = NativeNode()
        node.name = self.recipe.name
        node.skin = 0
        node.mesh = 0
        for i in range(len(self.model.meshes)):
            node.mesh_indices.append(i)
        self.model.roots.append(len(self.model.nodes))
        self.model.nodes.append(node^)
        self.model.compute_bounds()
        self.check()

    def check(mut self) raises:
        """Collects measurements and the mistakes that are easy to miss in a picture."""
        var lows = List[Vec3]()
        var highs = List[Vec3]()
        for mesh in self.model.meshes:
            var low = Vec3(1e9, 1e9, 1e9)
            var high = Vec3(-1e9, -1e9, -1e9)
            for i in range(0, len(mesh.positions), 3):
                low = Vec3(min(low.x, mesh.positions[i]), min(low.y, mesh.positions[i + 1]), min(low.z, mesh.positions[i + 2]))
                high = Vec3(max(high.x, mesh.positions[i]), max(high.y, mesh.positions[i + 1]), max(high.z, mesh.positions[i + 2]))
            lows.append(low)
            highs.append(high)
        self.report.low = lows[0]
        self.report.high = highs[0]
        for i in range(len(lows)):
            self.report.low = Vec3(min(self.report.low.x, lows[i].x), min(self.report.low.y, lows[i].y), min(self.report.low.z, lows[i].z))
            self.report.high = Vec3(max(self.report.high.x, highs[i].x), max(self.report.high.y, highs[i].y), max(self.report.high.z, highs[i].z))
            var touches = len(lows) == 1
            for j in range(len(lows)):
                if j != i and max(lows[i].x - highs[j].x, lows[j].x - highs[i].x) < 0.004 and max(lows[i].y - highs[j].y, lows[j].y - highs[i].y) < 0.004 and max(lows[i].z - highs[j].z, lows[j].z - highs[i].z) < 0.004:
                    touches = True
                    break
            if not touches:
                self.report.problems.append(self.model.meshes[i].name + " floats: it does not reach any other part")
        if abs(self.report.low.y) > 0.01:
            self.report.notes.append("the lowest point is at y = " + String(self.report.low.y) + ", not on the ground")
        for i in range(len(self.used)):
            if not self.used[i]:
                self.report.notes.append("joint " + self.recipe.joints[i].name + " moves no vertices")
        self.report.name = self.recipe.name
        self.report.parts = len(self.model.meshes)
        self.report.joints = len(self.recipe.joints)
        self.report.clips = len(self.model.animations)


def _unit_byte(value: Float32) -> UInt8:
    return UInt8(max(Float32(0), min(Float32(255), value * 255 + 0.5)))


def _noise(seed: Int) -> Float32:
    """A repeatable value from 0 to 1."""
    var h = UInt32(seed) * 747796405 + 2891336453
    h = ((h >> ((h >> 28) + 4)) ^ h) * 277803737
    return Float32(((h >> 22) ^ h) & 0xFFFF) / 65535


def _euler(degrees: Vec3) -> Quat:
    """Turns about the fixed X axis, then Y, then Z."""
    var x = Quat.from_axis_angle(Vec3(1, 0, 0), degrees.x * _DEG)
    var y = Quat.from_axis_angle(Vec3(0, 1, 0), degrees.y * _DEG)
    var z = Quat.from_axis_angle(Vec3(0, 0, 1), degrees.z * _DEG)
    return (z * (y * x)).normalized()


def _orient(mut rings: List[_Ring], ahead: Vec3, closed: Bool):
    """Carries one front direction along the path so that rings do not twist."""
    var n = len(rings)
    var front = ahead
    for i in range(n):
        var before = rings[(i + n - 1) % n].center if closed else rings[max(0, i - 1)].center
        var after = rings[(i + 1) % n].center if closed else rings[min(n - 1, i + 1)].center
        var axis = (after - before).normalized()
        var flat = front - axis * front.dot(axis)
        if flat.length() < 0.25:
            var spare = Vec3(0, 1, 0) if abs(axis.y) < 0.8 else Vec3(0, 0, 1)
            flat = spare - axis * spare.dot(axis)
        front = flat.normalized()
        rings[i].front = front
        rings[i].side = axis.cross(front)


def _keep_outside(p: Vec3, under: List[_Ring], gap: Float32) -> Vec3:
    """Moves a point sideways until it clears the body's outline at the same height."""
    var last = len(under) - 1
    if p.y < under[0].center.y or p.y > under[last].center.y:
        return p
    var i = 0
    while i < last - 1 and under[i + 1].center.y < p.y:
        i += 1
    var a = under[i]
    var b = under[i + 1]
    var t = max(Float32(0), min(Float32(1), (p.y - a.center.y) / max(b.center.y - a.center.y, Float32(1e-6))))
    var ring = _Ring()
    ring.center = a.center + (b.center - a.center) * t
    ring.width = a.width + (b.width - a.width) * t + gap
    ring.ahead = a.ahead + (b.ahead - a.ahead) * t + gap
    ring.behind = a.behind + (b.behind - a.behind) * t + gap
    ring.square = a.square + (b.square - a.square) * t
    var x = p.x - ring.center.x
    var z = p.z - ring.center.z
    var value = ring.inside(x, z)
    if value >= 1 or value < 1e-4:
        return p
    return Vec3(ring.center.x + x / value, p.y, ring.center.z + z / value)


def _on_skull(polar: Vec3, skull: Vec3) -> Vec3:
    """Angle, height and lift to a point. Below the skull's middle, strands hang straight down."""
    var angle = polar.x * _DEG
    var h = max(Float32(-10), min(Float32(1), polar.y / skull.y))
    var r = sqrt(max(Float32(0), 1 - h * h)) if h > 0 else Float32(1)
    var on = Vec3(skull.x * r * sin(angle), polar.y if h < 1 else skull.y, skull.z * r * cos(angle))
    var normal = Vec3(on.x / (skull.x * skull.x), max(on.y, Float32(0)) / (skull.y * skull.y), on.z / (skull.z * skull.z)).normalized()
    return on + normal * polar.z


def _skull_normal(p: Vec3, skull: Vec3) -> Vec3:
    return Vec3(p.x / (skull.x * skull.x), max(p.y, Float32(0)) / (skull.y * skull.y), p.z / (skull.z * skull.z)).normalized()


struct Figure(Movable):
    """A rigged model and the report on it."""
    var model: NativeModel
    var report: FigureReport

    def __init__(out self, var model: NativeModel, var report: FigureReport):
        self.model = model^
        self.report = report^


def build_figure(recipe: FigureRecipe) raises -> Figure:
    """Builds every part, the skeleton, the skin weights and the clips."""
    var builder = _Builder(recipe.copy())
    builder.run()
    return Figure(builder.model.copy(), builder.report.copy())


def build_figure_source(source: String) raises -> Figure:
    """Parses and builds a recipe."""
    return build_figure(parse_figure_recipe(source))
