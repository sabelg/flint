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
    sheet Sail color=red joint=kite thick=0.004
      rib AX AY AZ BX BY BZ [BOW]
    face Grin
      turn brow.L 0 0 6
      size mouthGrin 1
    clip Idle 4 smooth
      key TIME JOINT RX RY RZ
      face TIME Grin
      spring tail1,tail2,tail3 stiff=3 wind=0,0,-4

`bump` and `paint` rows sculpt and colour a body, limb or ball. The full guide is in
`.agents/skills/flint-figure/SKILL.md`.
"""
from std.collections import Dict
from std.math import cos, exp, floor, isfinite, pi, pow, sin, sqrt
from flint.anim.skinning import quat_from_matrix
from flint.anim.spring_bones import DirectSpringChain
from flint.assets.image import srgb_u8_to_linear
from flint.assets.model import NativeAnimation, NativeChannel, NativeMesh, NativeModel, NativeNode, NativeSkin
from flint.assets.retopo_bake import inspect_mesh_topology
from flint.core.math import Mat4, Quat, Vec3
from flint.procedural.scalar_expr import eval_scalar_expr

comptime _DEG = Float32(pi / 180.0)
comptime _TAU = Float32(2.0 * pi)
comptime _MAX_VERTICES = 2_000_000
comptime HIDDEN = Float32(0.001)
comptime _BAKE_RATE = Float32(24)
comptime _SNAP = Float32(1.0 / 12.0)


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
    var hidden: Bool

    def __init__(out self, name: String, parent: Int, position: Vec3, hidden: Bool = False):
        self.name = name
        self.parent = parent
        self.position = position
        self.hidden = hidden


struct FigureCollider(Copyable, Movable):
    """A capsule between two joints that hair and cloth cannot enter."""
    var first: Int
    var second: Int
    var radius: Float32

    def __init__(out self, first: Int, second: Int, radius: Float32):
        self.first = first
        self.second = second
        self.radius = radius


struct FigureReport(Copyable, Movable):
    """What was built, and everything that looks wrong."""
    var name: String
    var parts: Int
    var vertices: Int
    var triangles: Int
    var joints: Int
    var clips: Int
    var clip_names: List[String]
    var shots: List[String]
    var shot_clips: List[String]
    var shot_rows: List[List[List[Float32]]]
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
        self.clip_names = List[String]()
        self.shots = List[String]()
        self.shot_clips = List[String]()
        self.shot_rows = List[List[List[Float32]]]()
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
        out += ',"clip_names":' + _json_list(self.clip_names) + ',"shots":['
        for i in range(len(self.shots)):
            out += ("," if i > 0 else "") + self.shots[i]
        out += "]"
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
    var colliders: List[FigureCollider]

    def __init__(out self):
        self.name = "Figure"
        self.params = Dict[String, Float32]()
        self.colors = Dict[String, FigureColor]()
        self.joints = List[FigureJoint]()
        self.blocks = List[FigureBlock]()
        self.colliders = List[FigureCollider]()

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
    if kind == "sheet":
        return " rib paint paints "
    if kind == "face":
        return " turn move size "
    if kind == "clip":
        return " key move size face wave spring aim ground plant shot "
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
    if kind == "sheet":
        return common + "sides smooth thick "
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
        var hidden = len(words) == 7 and words[6] == "hidden"
        if len(words) != 6 and not hidden:
            raise Error("joint NAME PARENT X Y Z [hidden] (use - for no parent)")
        var position = Vec3(recipe.number(words[3]), recipe.number(words[4]), recipe.number(words[5]))
        _add_joint(recipe, words[1], words[2], position, hidden)
        if words[1].endswith(".L"):
            _add_joint(recipe, _other_side(words[1]), _other_side(words[2]), Vec3(-position.x, position.y, position.z), hidden)
        return
    if head == "collide":
        if len(words) != 4:
            raise Error("collide JOINT JOINT RADIUS")
        var radius = recipe.number(words[3])
        if radius <= 0:
            raise Error("a collider's radius must be above zero")
        recipe.colliders.append(FigureCollider(recipe.joint_index(words[1]), recipe.joint_index(words[2]), radius))
        if words[1].endswith(".L") or words[2].endswith(".L"):
            recipe.colliders.append(FigureCollider(recipe.joint_index(_other_side(words[1])), recipe.joint_index(_other_side(words[2])), radius))
        return
    # `face NAME` opens a block, while `face TIME NAME` inside a clip is one of its rows.
    var face_row = head == "face" and len(words) == 3 and len(recipe.blocks) > 0 and recipe.blocks[len(recipe.blocks) - 1].kind == "clip"
    if _allowed_rows(head) != "" and not face_row:
        if len(words) < 2 or "=" in words[1]:
            raise Error(head + " needs a name")
        var block = FigureBlock(head, words[1], line_no)
        if head == "clip":
            if len(words) != 3 and not (len(words) == 4 and words[3] == "smooth"):
                raise Error("clip NAME SECONDS [smooth]")
            block.options["seconds"] = words[2]
            if len(words) == 4:
                block.options["smooth"] = "1"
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


def _add_joint(mut recipe: FigureRecipe, name: String, parent: String, position: Vec3, hidden: Bool) raises:
    for joint in recipe.joints:
        if joint.name == name:
            raise Error("joint '" + name + "' is defined twice")
    var index = -1 if parent == "-" else recipe.joint_index(parent)
    if index < 0 and len(recipe.joints) > 0:
        raise Error("only the first joint can have no parent")
    recipe.joints.append(FigureJoint(name, index, position, hidden))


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

struct _Track(Copyable, Movable):
    """Values for one joint: turns in degrees (path 1), offsets (path 0) or sizes (path 2)."""
    var joint: Int
    var path: Int
    var times: List[Float32]
    var values: List[Vec3]

    def __init__(out self, joint: Int, path: Int):
        self.joint = joint
        self.path = path
        self.times = List[Float32]()
        self.values = List[Vec3]()

    def add(mut self, time: Float32, value: Vec3) raises:
        if len(self.times) > 0 and time <= self.times[len(self.times) - 1]:
            raise Error("keys for one joint must run forward in time")
        self.times.append(time)
        self.values.append(value)

    def sample(self, time: Float32) -> Vec3:
        """Reads the track through every key, easing in and out without overshoot."""
        var n = len(self.times)
        if n == 1 or time <= self.times[0]:
            return self.values[0]
        if time >= self.times[n - 1]:
            return self.values[n - 1]
        var i = 0
        while self.times[i + 1] < time:
            i += 1
        var h = self.times[i + 1] - self.times[i]
        var t = (time - self.times[i]) / h
        var a = self.values[i]
        var b = self.values[i + 1]
        var m0 = self.slope(i)
        var m1 = self.slope(i + 1)
        var t2 = t * t
        var t3 = t2 * t
        return a * (2 * t3 - 3 * t2 + 1) + m0 * (h * (t3 - 2 * t2 + t)) + b * (3 * t2 - 2 * t3) + m1 * (h * (t3 - t2))

    def slope(self, i: Int) -> Vec3:
        if i == 0 or i == len(self.times) - 1:
            return Vec3()
        var h0 = self.times[i] - self.times[i - 1]
        var h1 = self.times[i + 1] - self.times[i]
        var a = (self.values[i] - self.values[i - 1]) * (1 / h0)
        var b = (self.values[i + 1] - self.values[i]) * (1 / h1)
        return Vec3(_between(a.x, b.x, h0, h1), _between(a.y, b.y, h0, h1), _between(a.z, b.z, h0, h1))


def _between(a: Float32, b: Float32, h0: Float32, h1: Float32) -> Float32:
    """A key's slope: level at a turning point, otherwise a mean that cannot overshoot."""
    if a * b <= 0:
        return 0
    var w0 = 2 * h1 + h0
    var w1 = h1 + 2 * h0
    return (w0 + w1) / (w0 / a + w1 / b)


struct _Face(Copyable, Movable):
    """A named set of joint values. Joints that other faces use return to rest."""
    var name: String
    var tracks: List[_Track]

    def __init__(out self, name: String):
        self.name = name
        self.tracks = List[_Track]()


struct _Hold(Copyable, Movable):
    """A stretch of a clip in which parts rest on the ground, or one part stays where it was."""
    var start: Float32
    var stop: Float32
    var parts: List[Int]
    var plant: Bool

    def __init__(out self, start: Float32, stop: Float32, var parts: List[Int], plant: Bool):
        self.start = start
        self.stop = stop
        self.parts = parts^
        self.plant = plant


struct _Builder(Movable):
    var recipe: FigureRecipe
    var model: NativeModel
    var report: FigureReport
    var outlines: Dict[String, List[_Ring]]
    var used: List[Bool]
    var faces: List[_Face]

    def __init__(out self, var recipe: FigureRecipe):
        self.used = List[Bool](length=len(recipe.joints), fill=False)
        self.recipe = recipe^
        self.model = NativeModel()
        self.report = FigureReport()
        self.outlines = Dict[String, List[_Ring]]()
        self.faces = List[_Face]()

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
            var w = _smooth(Float32(i) - blend, Float32(i) + blend, s) if blend >= 0 else max(Float32(0), min(Float32(1), s * Float32(last) - Float32(i - 1)))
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
        for i in range(len(rings)):
            rings[i].chain = Float32(i) / Float32(max(1, len(rings) - 1))
        # A strap up the body follows its joints by height. A chain that runs down or forward, such as ankle to
        # toe, has no useful height, so there each ring follows the nearest bone.
        var bones = self.chain(block)
        var rising = True
        for i in range(1, len(bones)):
            rising = rising and self.recipe.joints[bones[i]].position.y > self.recipe.joints[bones[i - 1]].position.y
        if not rising:
            for i in range(len(rings)):
                rings[i].chain = self.along_bones(bones, rings[i].center)
        _orient(rings, self.recipe.vector(block.text("up")) if block.has("up") else Vec3(0, 0, 1), closed)
        var part = _Part()
        var sides = self.count(block, "sides", 14, 3, 256)
        if closed:
            _loft(part, rings, sides, True)
        else:
            _loft(part, _round_ends(rings, self.option(block, "cap", 0.8)), sides)
        self.finish(part, block, bones, len(bones) > 1 and rising)

    def along_bones(self, chain: List[Int], p: Vec3) -> Float32:
        """Where a point lies along a chain of joints: 0 at the first, 1 at the second. The ends reach past the chain."""
        var best = Float32(1e30)
        var out = Float32(0)
        var last = len(chain) - 1
        for i in range(last):
            var a = self.recipe.joints[chain[i]].position
            var bone = self.recipe.joints[chain[i + 1]].position - a
            var t = (p - a).dot(bone) / max(bone.dot(bone), Float32(1e-9))
            t = t if i == 0 else max(t, Float32(0))
            t = t if i == last - 1 else min(t, Float32(1))
            var gap = (p - a - bone * t).length()
            if gap < best:
                best = gap
                out = Float32(i) + t
        return out

    def base(self, block: FigureBlock) raises -> Vec3:
        return self.recipe.color(block.text("color")).linear() if block.has("color") else FigureColor().linear()

    def sheet(mut self, block: FigureBlock) raises:
        """Cloth stretched between two edges. Each rib runs from edge A to edge B; BOW bends its middle outward."""
        var table = List[List[Float32]]()
        var along: List[Float32] = [0]
        for row in block.rows:
            if row.kind != "rib":
                continue
            try:
                var r = self.numbers(row, 6, 7, "rib AX AY AZ BX BY BZ [BOW]")
                if len(r) < 7:
                    r.append(0)
                if len(table) > 0:
                    ref last = table[len(table) - 1]
                    var a = Vec3(r[0] - last[0], r[1] - last[1], r[2] - last[2]).length()
                    var b = Vec3(r[3] - last[3], r[4] - last[4], r[5] - last[5]).length()
                    if a + b < 1e-6:
                        raise Error("this rib repeats the one before")
                    along.append(along[len(along) - 1] + (a + b) * 0.5)
                table.append(r^)
            except e:
                raise Error("line " + String(row.line) + ": " + String(e))
        if len(table) < 2:
            raise Error("sheet " + block.name + " needs at least two rib rows")
        var thick = self.option(block, "thick", 0.004)
        if thick <= 0:
            raise Error("thick must be above zero")
        var sides = self.count(block, "sides", 16, 1, 256)
        var rows = _monotone_columns(table, self.count(block, "smooth", 6, 1, 64), along)
        var across = sides + 1
        var middle = List[Vec3]()
        for r in rows:
            for k in range(across):
                var t = Float32(k) / Float32(sides)
                middle.append(Vec3(r[0] + (r[3] - r[0]) * t, r[1] + (r[4] - r[1]) * t, r[2] + (r[5] - r[2]) * t))
        # Bow along the flat sheet's own normal, then give it two faces.
        var count = len(rows)
        var flat = _grid_normals(middle, count, across)
        for i in range(count):
            for k in range(across):
                var t = Float32(k) / Float32(sides)
                middle[i * across + k] = middle[i * across + k] + flat[i * across + k] * (rows[i][6] * 4 * t * (1 - t))
        var normals = _grid_normals(middle, count, across)
        var part = _Part()
        for side in range(2):
            for i in range(len(middle)):
                _ = part.add(middle[i] + normals[i] * (thick * (Float32(-0.5) if side == 0 else Float32(0.5))),
                             Float32(i // across) / Float32(max(1, count - 1)))
        var top = count * across
        for r in range(count - 1):
            for k in range(sides):
                var a = r * across + k
                part.quad(top + a, top + a + 1, top + a + across + 1, top + a + across)
                part.quad(a + 1, a, a + across, a + across + 1)
        var last = (count - 1) * across
        for k in range(sides):
            part.quad(k, k + 1, top + k + 1, top + k)
            part.quad(top + last + k, top + last + k + 1, last + k + 1, last + k)
        for r in range(count - 1):
            var a = r * across
            part.quad(a, top + a, top + a + across, a + across)
            var b = a + sides
            part.quad(top + b, b, b + across, top + b + across)
        self.sculpt(part, block, self.base(block))
        self.finish(part, block, self.chain(block), len(self.chain(block)) > 1)

    # -- motion ---------------------------------------------------------------

    def vec(self, row: FigureRow, first: Int) raises -> Vec3:
        return Vec3(self.recipe.number(row.words[first]), self.recipe.number(row.words[first + 1]), self.recipe.number(row.words[first + 2]))

    def rest(self, joint: Int, path: Int) -> Vec3:
        """The value a joint has when nothing moves it."""
        if path != 2:
            return Vec3()
        return Vec3(HIDDEN, HIDDEN, HIDDEN) if self.recipe.joints[joint].hidden else Vec3(1, 1, 1)

    def size_value(self, word: String) raises -> Vec3:
        var v = self.recipe.vector(word)
        if min(v.x, min(v.y, v.z)) < 0:
            raise Error("a size cannot be below zero")
        return Vec3(max(v.x, HIDDEN), max(v.y, HIDDEN), max(v.z, HIDDEN))

    def face(mut self, block: FigureBlock) raises:
        for known in self.faces:
            if known.name == block.name:
                raise Error("two faces are named '" + block.name + "'")
        var face = _Face(block.name)
        for row in block.rows:
            try:
                var path = 1 if row.kind == "turn" else (0 if row.kind == "move" else 2)
                if len(row.words) != (2 if path == 2 else 4):
                    raise Error("a face takes turn JOINT RX RY RZ, move JOINT X Y Z and size JOINT S")
                var track = _Track(self.recipe.joint_index(row.words[0]), path)
                track.add(0, self.size_value(row.words[1]) if path == 2 else self.vec(row, 1))
                face.tracks.append(track^)
            except e:
                raise Error("line " + String(row.line) + ": " + String(e))
        self.faces.append(face^)

    def face_value(self, name: String, joint: Int, path: Int) raises -> Vec3:
        for face in self.faces:
            if face.name != name:
                continue
            for track in face.tracks:
                if track.joint == joint and track.path == path:
                    return track.values[0]
            return self.rest(joint, path)
        raise Error("there is no face named '" + name + "'")

    def face_channels(self) -> List[Tuple[Int, Int]]:
        """Every joint and kind of value that any face changes."""
        var out = List[Tuple[Int, Int]]()
        for face in self.faces:
            for track in face.tracks:
                var found = False
                for known in out:
                    if known[0] == track.joint and known[1] == track.path:
                        found = True
                if not found:
                    out.append((track.joint, track.path))
        return out^

    def export_faces(mut self) raises:
        """Each face is also a short clip, so that a game or viewer can show it alone."""
        var channels = self.face_channels()
        var faces = self.faces.copy()
        for face in faces:
            var tracks = List[_Track]()
            for channel in channels:
                var track = _Track(channel[0], channel[1])
                var value = self.face_value(face.name, channel[0], channel[1])
                track.add(0, value)
                track.add(1, value)
                tracks.append(track^)
            self.model.animations.append(self.bake("Face " + face.name, 1, tracks, False))

    def bake(self, name: String, seconds: Float32, tracks: List[_Track], smooth: Bool) -> NativeAnimation:
        var animation = NativeAnimation()
        animation.name = name
        animation.duration = seconds
        for track in tracks:
            var channel = NativeChannel()
            channel.node = track.joint
            channel.path = track.path
            var times = track.times.copy()
            if smooth and len(times) > 1:
                times = _even_times(seconds)
            for time in times:
                var value = track.sample(time)
                channel.times.append(time)
                if track.path == 1:
                    var q = _euler(value)
                    var n = len(channel.values)
                    if n >= 4 and q.x * channel.values[n - 4] + q.y * channel.values[n - 3] + q.z * channel.values[n - 2] + q.w * channel.values[n - 1] < 0:
                        q = Quat(-q.x, -q.y, -q.z, -q.w)
                    channel.values.append(q.x)
                    channel.values.append(q.y)
                    channel.values.append(q.z)
                    channel.values.append(q.w)
                else:
                    var v = self.model.nodes[track.joint].base_translation + value if track.path == 0 else value
                    channel.values.append(v.x)
                    channel.values.append(v.y)
                    channel.values.append(v.z)
            animation.channels.append(channel^)
        return animation^

    def clip(mut self, block: FigureBlock) raises:
        var seconds = self.recipe.number(block.text("seconds"))
        if seconds <= 0 or seconds > 120:
            raise Error("clip " + block.name + " needs a length above zero and up to 120 seconds")
        var tracks = List[_Track]()
        var waved = List[Int]()
        var holds = List[_Hold]()
        var springs = List[FigureRow]()
        var aims = List[FigureRow]()
        var face_times = List[Float32]()
        var face_names = List[String]()
        var shots = String("")
        var shot_rows = List[List[Float32]]()
        var last_shot = Float32(-1)
        for row in block.rows:
            try:
                if row.kind == "spring":
                    springs.append(row.copy())
                    continue
                if row.kind == "aim":
                    aims.append(row.copy())
                    continue
                if row.kind == "wave":
                    self.wave(row, seconds, tracks, waved)
                    continue
                if len(row.words) == 0:
                    raise Error(row.kind + " needs a time")
                var time = self.recipe.number(row.words[0])
                if time < 0 or time > seconds + 1e-4:
                    raise Error("the time is outside the clip")
                if row.kind == "face":
                    if len(row.words) != 2:
                        raise Error("face TIME NAME")
                    if len(face_times) > 0 and time < face_times[len(face_times) - 1] + _SNAP:
                        raise Error("faces need a twelfth of a second between them")
                    if len(face_times) == 0 and time > 0:
                        raise Error("the first face starts at time 0")
                    if len(self.faces) > 0:
                        _ = self.face_value(row.words[1], 0, 1)
                    else:
                        raise Error("there is no face named '" + row.words[1] + "'")
                    face_times.append(time)
                    face_names.append(row.words[1])
                    continue
                if row.kind == "ground" or row.kind == "plant":
                    if len(row.words) != 3:
                        raise Error(row.kind + " START STOP PART")
                    var stop = self.recipe.number(row.words[1])
                    if stop <= time or stop > seconds + 1e-4 or (len(holds) > 0 and time < holds[len(holds) - 1].stop - 1e-4):
                        raise Error("holds must run forward, without overlap, inside the clip")
                    var parts = List[Int]()
                    for name in _split(row.words[2], ","):
                        parts.append(self.part_index(name))
                    holds.append(_Hold(time, stop, parts^, row.kind == "plant"))
                    continue
                if row.kind == "shot":
                    var r = self.numbers(row, 5, 7, "shot TIME YAW PITCH HEIGHT SPAN [X] [Z]")
                    if time < last_shot:
                        raise Error("shots must run forward in time; two at one time make a cut")
                    last_shot = time
                    while len(r) < 7:
                        r.append(0)
                    if r[4] <= 0:
                        raise Error("a shot's span must be above zero")
                    shots += "," if shots != "" else ""
                    shots += "["
                    for i in range(7):
                        shots += ("," if i > 0 else "") + String(r[i])
                    shots += "]"
                    shot_rows.append(r^)
                    continue
                var path = 1 if row.kind == "key" else (0 if row.kind == "move" else 2)
                if len(row.words) != (3 if path == 2 else 5):
                    raise Error("size TIME JOINT S" if path == 2 else row.kind + " TIME JOINT X Y Z")
                var joint = self.recipe.joint_index(row.words[1])
                if joint in waved and path == 1:
                    raise Error("a wave already turns " + row.words[1])
                var at = _find_track(tracks, joint, path)
                tracks[at].add(time, self.size_value(row.words[2]) if path == 2 else self.vec(row, 2))
            except e:
                raise Error("line " + String(row.line) + ": " + String(e))
        if len(face_times) > 0:
            for channel in self.face_channels():
                for track in tracks:
                    if track.joint == channel[0] and track.path == channel[1]:
                        raise Error("clip " + block.name + " moves " + self.recipe.joints[channel[0]].name + " by hand and with faces")
                var track = _Track(channel[0], channel[1])
                for i in range(len(face_times)):
                    if i > 0:
                        track.add(face_times[i], self.face_value(face_names[i - 1], channel[0], channel[1]))
                    track.add(face_times[i] + (_SNAP * 0.98 if i > 0 else Float32(0)), self.face_value(face_names[i], channel[0], channel[1]))
                tracks.append(track^)
        if len(tracks) == 0:
            raise Error("clip " + block.name + " has no keys")
        var smooth = block.has("smooth")
        self.model.animations.append(self.bake(block.name, seconds, tracks, smooth))
        if len(holds) > 0:
            self.hold(len(self.model.animations) - 1, seconds, holds)
        for row in springs:
            try:
                self.spring(len(self.model.animations) - 1, seconds, row, not smooth)
            except e:
                raise Error("line " + String(row.line) + ": " + String(e))
        for row in aims:
            try:
                self.aim(len(self.model.animations) - 1, seconds, row)
            except e:
                raise Error("line " + String(row.line) + ": " + String(e))
        if shots != "":
            self.report.shots.append('{"clip":"' + _json(block.name) + '","seconds":' + String(seconds) + ',"rows":[' + shots + "]}")
            self.report.shot_clips.append(block.name)
            self.report.shot_rows.append(shot_rows^)

    def wave(self, row: FigureRow, seconds: Float32, mut tracks: List[_Track], mut waved: List[Int]) raises:
        """A ripple along a chain: each joint repeats the one before a little later and wider."""
        if len(row.words) < 3 or len(row.words) > 5:
            raise Error("wave JOINT,JOINT,... RX,RY,RZ CYCLES [LAG] [BASE_X,BASE_Y,BASE_Z]")
        var swing = self.recipe.vector(row.words[1])
        var cycles = self.recipe.number(row.words[2])
        var lag = self.recipe.number(row.words[3]) if len(row.words) > 3 else Float32(0.14)
        var base = self.recipe.vector(row.words[4]) if len(row.words) > 4 else Vec3()
        var names = _split(row.words[0], ",")
        for i in range(len(names)):
            var joint = self.recipe.joint_index(names[i])
            if joint in waved:
                raise Error("two waves turn " + names[i])
            waved.append(joint)
            var at = _find_track(tracks, joint, 1)
            if len(tracks[at].times) > 0:
                raise Error("a key already turns " + names[i])
            var reach = (Float32(i) + 1) / Float32(len(names))
            for time in _even_times(seconds):
                var phase = _TAU * (cycles * time / seconds - lag * Float32(i))
                var flutter = sin(phase) + 0.22 * sin(2 * phase + 1.1)
                tracks[at].add(time, base * (Float32(1) if i == 0 else Float32(0.35)) + swing * (flutter * (0.45 + 0.55 * reach)))

    def spring(mut self, index: Int, seconds: Float32, row: FigureRow, loops: Bool) raises:
        """Simulates hair, ribbons or cloth tails along a chain with Flint's spring solver and keeps the result as keys."""
        if len(row.words) < 1:
            raise Error("spring JOINT,JOINT,... [stiff=] [drag=] [gravity=] [radius=] [wind=X,Y,Z]")
        var stiff = Float32(4)
        var drag = Float32(0.06)
        var gravity = Float32(-9.8)
        var radius = Float32(0.02)
        var wind = Vec3()
        for i in range(1, len(row.words)):
            var pair = _split(row.words[i], "=")
            if len(pair) != 2:
                raise Error("'" + row.words[i] + "' should look like stiff=4")
            if pair[0] == "stiff":
                stiff = self.recipe.number(pair[1])
            elif pair[0] == "drag":
                drag = self.recipe.number(pair[1])
            elif pair[0] == "gravity":
                gravity = self.recipe.number(pair[1])
            elif pair[0] == "radius":
                radius = self.recipe.number(pair[1])
            elif pair[0] == "wind":
                wind = self.recipe.vector(pair[1])
            else:
                raise Error("a spring takes stiff, drag, gravity, radius and wind, not '" + pair[0] + "'")
        var joints = List[Int]()
        for name in _split(row.words[0], ","):
            joints.append(self.recipe.joint_index(name))
        var n = len(joints)
        var parent = self.recipe.joints[joints[0]].parent
        if n < 2 or parent < 0:
            raise Error("a spring needs two or more joints, and the first must have a parent")
        var offsets = List[Vec3]()
        for i in range(n):
            if i > 0 and self.recipe.joints[joints[i]].parent != joints[i - 1]:
                raise Error("each joint in a spring must be the child of the one before")
            for channel in self.model.animations[index].channels:
                if channel.node == joints[i] and channel.path == 1:
                    raise Error("the clip already turns " + self.recipe.joints[joints[i]].name)
            if i > 0:
                offsets.append(self.recipe.joints[joints[i]].position - self.recipe.joints[joints[i - 1]].position)
        offsets.append(offsets[n - 2])
        var nodes = self.model.nodes.copy()
        var times = _even_times(seconds)
        # Read where the chain hangs from, and where the body is, at every key.
        var roots = List[Vec3]()
        var turns = List[Quat]()
        var bodies = List[List[Vec3]]()
        for time in times:
            self.model.sample_clip(index, time)
            var world = self.model.global_transforms()
            roots.append(world[joints[0]].transform_point(Vec3()))
            turns.append(_turn_of(world[parent]))
            var ends = List[Vec3]()
            for collider in self.recipe.colliders:
                ends.append(world[collider.first].transform_point(Vec3()))
                ends.append(world[collider.second].transform_point(Vec3()))
            bodies.append(ends^)
        self.model.nodes = nodes^
        self.model.active_animation = -1
        self.model.transforms_revision += 1
        var chain = DirectSpringChain(offsets, stiffness=stiff, drag=drag, gravity=gravity, link_radius=radius)
        for collider in self.recipe.colliders:
            chain.add_capsule_collider(Vec3(), Vec3(), collider.radius)
        chain.reset(roots[0], turns[0])
        var channels = List[NativeChannel]()
        for joint in joints:
            var channel = NativeChannel()
            channel.node = joint
            channel.path = 1
            channels.append(channel^)
        comptime STEPS = 5
        # Let it settle first. A looping clip then runs until its laps repeat.
        for _ in range(240):
            _set_bodies(chain, roots[0], turns[0], bodies[0], bodies[0], 0)
            chain.step(1.0 / 120.0, roots[0], turns[0], wind)
        # Gusts keep their usual pace, but a loop needs a whole number of them.
        var slow = Float32(9)
        var quick = Float32(23)
        if loops:
            slow = _TAU * max(Float32(1), Float32(Int(slow * seconds / _TAU + 0.5))) / seconds
            quick = _TAU * max(Float32(1), Float32(Int(quick * seconds / _TAU + 0.5))) / seconds
        var laps = 6 if loops else 1
        var last = List[Quat]()
        var before = List[Quat]()
        for lap in range(laps):
            for f in range(len(times)):
                if f > 0:
                    for k in range(1, STEPS + 1):
                        var t = Float32(k) / STEPS
                        var root = roots[f - 1] + (roots[f] - roots[f - 1]) * t
                        var turn = turns[f - 1].slerp(turns[f], t)
                        _set_bodies(chain, root, turn, bodies[f - 1], bodies[f], t)
                        var now = times[f - 1] + (times[f] - times[f - 1]) * t
                        var gust = 1 + 0.35 * sin(slow * now) + 0.2 * sin(quick * now)
                        chain.step((times[f] - times[f - 1]) / STEPS, root, turn, wind * gust)
                if lap < laps - 2:
                    continue
                var above = turns[f]
                for i in range(n):
                    var now = chain.world_link_rot(i)
                    var q = above.inverse().multiply(now).normalized()
                    above = now
                    if lap == laps - 1:
                        last.append(q)
                    else:
                        before.append(q)
        # The last lap starts where the one before it ended. Fading from the last into the one before
        # therefore brings the clip back to exactly its first pose.
        for f in range(len(times)):
            var part = Float32(f) / Float32(max(1, len(times) - 1))
            var fade = part * part * (3 - 2 * part)
            for i in range(n):
                var q = last[f * n + i]
                if loops:
                    q = q.slerp(before[f * n + i], fade).normalized()
                var have = len(channels[i].values)
                if have >= 4 and q.x * channels[i].values[have - 4] + q.y * channels[i].values[have - 3] + q.z * channels[i].values[have - 2] + q.w * channels[i].values[have - 1] < 0:
                    q = Quat(-q.x, -q.y, -q.z, -q.w)
                channels[i].times.append(times[f])
                channels[i].values.append(q.x)
                channels[i].values.append(q.y)
                channels[i].values.append(q.z)
                channels[i].values.append(q.w)
        for channel in channels:
            for v in channel.values:
                if not isfinite(v):
                    raise Error("the spring became unstable; lower stiff or raise drag")
            self.model.animations[index].channels.append(channel.copy())

    def aim(mut self, index: Int, seconds: Float32, row: FigureRow) raises:
        """Turns and stretches a joint so that whatever reached the target at rest still reaches it: a kite line, a rope, a bowstring."""
        if len(row.words) != 2:
            raise Error("aim JOINT TARGET")
        var joint = self.recipe.joint_index(row.words[0])
        var target = self.recipe.joint_index(row.words[1])
        var reach = self.recipe.joints[target].position - self.recipe.joints[joint].position
        if reach.length() < 1e-4:
            raise Error("an aimed joint and its target need some distance between them")
        var above = target
        while above >= 0:
            if above == joint:
                raise Error("the target of an aim cannot hang from the aimed joint")
            above = self.recipe.joints[above].parent
        for channel in self.model.animations[index].channels:
            if channel.node == joint:
                raise Error("the clip already moves " + row.words[0])
        var nodes = self.model.nodes.copy()
        var turn = NativeChannel()
        turn.node = joint
        turn.path = 1
        var size = NativeChannel()
        size.node = joint
        size.path = 2
        for time in _even_times(seconds):
            self.model.sample_clip(index, time)
            self.model.transforms_revision += 1
            var world = self.model.global_transforms()
            var parent = self.recipe.joints[joint].parent
            var hang = Quat() if parent < 0 else _turn_of(world[parent])
            var now = world[target].transform_point(Vec3()) - world[joint].transform_point(Vec3())
            var q = hang.inverse().multiply(_between(reach.normalized(), now.normalized())).normalized()
            var n = len(turn.values)
            if n >= 4 and q.x * turn.values[n - 4] + q.y * turn.values[n - 3] + q.z * turn.values[n - 2] + q.w * turn.values[n - 1] < 0:
                q = Quat(-q.x, -q.y, -q.z, -q.w)
            turn.times.append(time)
            turn.values.append(q.x)
            turn.values.append(q.y)
            turn.values.append(q.z)
            turn.values.append(q.w)
            size.times.append(time)
            for _ in range(3):
                size.values.append(max(HIDDEN, now.length() / reach.length()))
        self.model.nodes = nodes^
        self.model.active_animation = -1
        self.model.transforms_revision += 1
        self.model.animations[index].channels.append(turn^)
        self.model.animations[index].channels.append(size^)

    def part_index(self, name: String) raises -> Int:
        for i in range(len(self.model.meshes)):
            if self.model.meshes[i].name == name:
                return i
        raise Error("there is no part named '" + name + "'")

    def measure(mut self, parts: List[Int]) -> Tuple[Vec3, Float32]:
        """The middle and the lowest point of some parts in the current pose."""
        var world = self.model.global_transforms()
        var sum = Vec3()
        var count = 0
        var low = Float32(1e9)
        for part in parts:
            ref mesh = self.model.meshes[part]
            for i in range(mesh.vertex_count()):
                var p = Vec3(mesh.positions[3 * i], mesh.positions[3 * i + 1], mesh.positions[3 * i + 2])
                var moved = Vec3()
                for k in range(4):
                    var w = mesh.weights[4 * i + k]
                    if w > 0:
                        var joint = Int(mesh.joints[4 * i + k])
                        moved = moved + world[joint].transform_point(p - self.recipe.joints[joint].position) * w
                sum = sum + moved
                count += 1
                low = min(low, moved.y)
        return (sum * (1 / Float32(max(1, count))), low)

    def hold(mut self, index: Int, seconds: Float32, holds: List[_Hold]) raises:
        """Moves the whole figure so that held parts stay on the ground, and planted parts do not slide."""
        var nodes = self.model.nodes.copy()
        var channel = NativeChannel()
        channel.node = 0
        channel.path = 0
        var slide = Vec3()
        var lift = Float32(0)
        var anchor = Vec3()
        var active = -1
        for time in _even_times(seconds):
            self.model.sample_clip(index, time)
            self.model.transforms_revision += 1
            var root = self.model.nodes[0].translation
            var now = -1
            for i in range(len(holds)):
                if time >= holds[i].start - 1e-4 and time <= holds[i].stop + 1e-4:
                    now = i
            if now >= 0:
                var found = self.measure(holds[now].parts)
                if now != active:
                    anchor = found[0] + slide
                if holds[now].plant:
                    slide = Vec3(anchor.x - found[0].x, 0, anchor.z - found[0].z)
                lift = -found[1]
            else:
                lift *= 0.72
            active = now
            channel.times.append(time)
            channel.values.append(root.x + slide.x)
            channel.values.append(root.y + lift)
            channel.values.append(root.z + slide.z)
        self.model.nodes = nodes^
        self.model.active_animation = -1
        self.model.transforms_revision += 1
        ref animation = self.model.animations[index]
        for i in range(len(animation.channels)):
            if animation.channels[i].node == 0 and animation.channels[i].path == 0:
                animation.channels[i] = channel^
                return
        animation.channels.append(channel^)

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
            if self.recipe.joints[i].hidden:
                node.scale = Vec3(HIDDEN, HIDDEN, HIDDEN)
                node.base_scale = node.scale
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
                elif block.kind == "sheet":
                    self.sheet(block)
            except e:
                raise Error(_at_line(String(e), block.line))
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
        # Motion comes last: planted feet are measured on the finished meshes.
        for block in blocks:
            try:
                if block.kind == "face":
                    self.face(block)
            except e:
                raise Error(_at_line(String(e), block.line))
        for block in blocks:
            try:
                if block.kind == "clip":
                    self.clip(block)
            except e:
                raise Error(_at_line(String(e), block.line))
        self.export_faces()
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
        for animation in self.model.animations:
            self.report.clip_names.append(animation.name)


def _at_line(message: String, line: Int) -> String:
    return message if message.startswith("line ") else "line " + String(line) + ": " + message


def _unit_byte(value: Float32) -> UInt8:
    return UInt8(max(Float32(0), min(Float32(255), value * 255 + 0.5)))


def _turn_of(m: Mat4) -> Quat:
    """The rotation in a matrix that also scales evenly."""
    var clean = Mat4()
    for c in range(3):
        var axis = Vec3(m.at(0, c), m.at(1, c), m.at(2, c)).normalized()
        clean.set(0, c, axis.x)
        clean.set(1, c, axis.y)
        clean.set(2, c, axis.z)
    return quat_from_matrix(clean).normalized()


def _between(a: Vec3, b: Vec3) -> Quat:
    """The shortest turn from one direction to another."""
    var side = a.cross(b)
    var w = 1 + a.dot(b)
    if w < 1e-5:
        side = a.cross(Vec3(1, 0, 0)) if abs(a.x) < 0.8 else a.cross(Vec3(0, 1, 0))
        w = 0
    return Quat(side.x, side.y, side.z, w).normalized()


def _set_bodies(mut chain: DirectSpringChain, root: Vec3, turn: Quat, a: List[Vec3], b: List[Vec3], t: Float32):
    """Places the body's capsules, which the solver keeps relative to the chain's root."""
    var back = turn.inverse()
    for i in range(len(chain.capsule_colliders)):
        chain.capsule_colliders[i].local_a = back.rotate(a[2 * i] + (b[2 * i] - a[2 * i]) * t - root)
        chain.capsule_colliders[i].local_b = back.rotate(a[2 * i + 1] + (b[2 * i + 1] - a[2 * i + 1]) * t - root)


def _find_track(mut tracks: List[_Track], joint: Int, path: Int) -> Int:
    """The track for a joint, added if it is new."""
    for i in range(len(tracks)):
        if tracks[i].joint == joint and tracks[i].path == path:
            return i
    tracks.append(_Track(joint, path))
    return len(tracks) - 1


def _even_times(seconds: Float32) -> List[Float32]:
    var steps = max(1, Int(seconds * _BAKE_RATE + 0.5))
    var out = List[Float32]()
    for i in range(steps + 1):
        out.append(seconds * Float32(i) / Float32(steps))
    return out^


def _grid_normals(points: List[Vec3], rows: Int, across: Int) -> List[Vec3]:
    """Normals of a grid. Where an edge shrinks to a point, the nearest full row is used."""
    var out = List[Vec3]()
    for r in range(rows):
        for k in range(across):
            var u = points[r * across + min(across - 1, k + 1)] - points[r * across + max(0, k - 1)]
            var v = points[min(rows - 1, r + 1) * across + k] - points[max(0, r - 1) * across + k]
            out.append(u.cross(v).normalized())
    for i in range(len(out)):
        if out[i].length_squared() < 0.5:
            var row = i // across
            var near = min(rows - 1, row + 1) if row < rows // 2 else max(0, row - 1)
            out[i] = out[near * across + i % across]
        if out[i].length_squared() < 0.5:
            out[i] = Vec3(0, 0, 1)
    return out^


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

    def shots(self, clip: String) -> List[List[Float32]]:
        """The camera rows written in a clip, or none."""
        for i in range(len(self.report.shot_clips)):
            if self.report.shot_clips[i] == clip:
                return self.report.shot_rows[i].copy()
        return List[List[Float32]]()


def build_figure(recipe: FigureRecipe) raises -> Figure:
    """Builds every part, the skeleton, the skin weights and the clips."""
    var builder = _Builder(recipe.copy())
    builder.run()
    return Figure(builder.model.copy(), builder.report.copy())


def build_figure_source(source: String) raises -> Figure:
    """Parses and builds a recipe."""
    return build_figure(parse_figure_recipe(source))
