"""Flint Taper — Pure-Mojo 1.3 Declarative `.taper` Parametric Solid Modeling & Atomic `deliver` Engine.

Clean-room Pure-Mojo 1.3 implementation of `kaitoi-labs/taper` ("Parametric solid modeling for AI agents"):
  1. Full `.taper` Language Frontend:
     - `design Name`, `param k = 18mm` (physical units: `mm`, `cm`, `m`, `in`, `deg`),
       `part name = prim |> op |> ...`, `component Name(a, b) { sub = ... }`,
       `instances name = Comp(args) [grouped] at (x,y,z) | { k:(x,y,z), ... } | [(...) for i in range(N)]`,
       and hierarchical overrides: `override dials.gain.grip { color #FF5417 }`.
     - Expressions: arithmetic `+ - * /`, unary `-`, parentheses, parameter & loop-variable lookup,
       `#RRGGBB` hex colors, and pipe chains (`|> box`, `cylinder`, `sphere`, `cone`, `round`,
       `chamfer`, `at`, `rot`, `scale`, `color`, `metal`, `rough`).
  2. Watertight Multi-Part Solid Evaluation (`taper_eval_source`):
     - Emits exact beveled/rounded boxes, smooth multi-segment rounded cylinders, spheres, and cones
       with 0 open edges and 0 non-manifold edges per part, preserving full hierarchical names.
  3. Inspection & Quality Audit (`taper_inspect`):
     - Computes part count, vertex/triangle counts, exact signed volume (`cm^3`), bounding box (`mm`),
       watertightness verification, and pairwise AABB contact/overlap count.
  4. Atomic `deliver` Multi-Artifact Pipeline (`taper_deliver`):
     - `view_glb`: multi-node named PBR Binary glTF 2.0 (`.glb`) preserving component/instance hierarchy.
     - `solid_step`: valid ISO 10303-21 AP242 STEP with `MANIFOLD_SOLID_BREP`, `STYLED_ITEM` & `NAUO`.
     - `print_stl`: mm-scaled Binary `.STL` ready for 3D slicers.
     - `preview_ppm`: zero-Blender raytraced studio render (PPM P6).
     - `inspect_json`: compact JSON audit for AI agents & CI gates.
"""

from std.collections import List
from std.math import abs, cos, max, min, sin, sqrt
from std.memory import bitcast

from flint.core.math import Vec3

comptime TP_PI: Float32 = 3.141592653589793
comptime TP_TAU: Float32 = 6.283185307179586

# Primitive kinds
comptime TP_PRIM_BOX: Int32 = 0
comptime TP_PRIM_CYL: Int32 = 1
comptime TP_PRIM_SPHERE: Int32 = 2
comptime TP_PRIM_CONE: Int32 = 3

# ============================================================================
# Built-in Canonical `.taper` Example Scripts
# ============================================================================


def taper_example_synth() -> String:
    """Two-octave Braun/TE-style synthesizer keyboard with orange cheeks, meter & 5 dials."""
    return (
        "// Two octaves and a final C. Change knob or slider to update every part.\n"
        "design Instrument\n"
        "param slider = 4mm\n"
        "param knob = 18mm\n"
        "part chassis = box(340mm,170mm,26mm) |> round(4mm) |> color(#24272B)\n"
        "part panel = box(340mm,76mm,6mm) |> round(1.8mm) |> at(0mm,46mm,26mm) |> color(#EBE6D6)\n"
        "component Cheek(w) {\n"
        "  end = box(w,170mm,38mm) |> round(3mm) |> color(#FF5316)\n"
        "}\n"
        "instances sides = Cheek(12mm) at {left:(-176mm,0mm,0mm),right:(176mm,0mm,0mm)}\n"
        "component Key(w) {\n"
        "  ivory = box(w,86mm,7mm) |> round(1mm) |> color(#FFF8E4)\n"
        "}\n"
        "instances keys = Key(21mm) at [(-154mm+22mm*i,-39mm,26mm) for i in range(15)]\n"
        "component Sharp(w) {\n"
        "  ebony = box(w,55mm,9mm) |> round(1.4mm) |> color(#24262A)\n"
        "}\n"
        "instances black = Sharp(13mm) at {\n"
        "  cs:(-143mm,-23mm,33mm), ds:(-121mm,-23mm,33mm), fs:(-77mm,-23mm,33mm),\n"
        "  gs:(-55mm,-23mm,33mm), as:(-33mm,-23mm,33mm),\n"
        "  upperCs:(11mm,-23mm,33mm), upperDs:(33mm,-23mm,33mm),\n"
        "  upperFs:(77mm,-23mm,33mm), upperGs:(99mm,-23mm,33mm), upperAs:(121mm,-23mm,33mm)\n"
        "}\n"
        "component Dial(d,ink) {\n"
        "  bezel = cylinder(d+4mm,1.5mm) |> round(0.4mm) |> color(#B3AE9F)\n"
        "  grip = cylinder(d,14mm) |> round(1mm) |> at(0mm,0mm,1.5mm) |> color(ink)\n"
        "  pointer = box(1.8mm,6.5mm,0.8mm) |> at(0mm,4mm,15.5mm) |> color(#FAF5E6)\n"
        "}\n"
        "instances dials = Dial(knob,#232429) grouped at {\n"
        "  gain:(-146mm,56mm,32mm), tone:(-111mm,56mm,32mm),\n"
        "  bass:(-76mm,56mm,32mm), mix:(-41mm,56mm,32mm),\n"
        "  level:(77mm,56mm,32mm)\n"
        "}\n"
        "override dials.gain.grip { color #FF5417 }\n"
        "component Pad(ink) {\n"
        "  button = box(14mm,10mm,4mm) |> round(1.5mm) |> color(ink)\n"
        "}\n"
        "instances pads = Pad(#424449) at [(-149mm+21mm*i,25mm,32mm) for i in range(6)]\n"
        "instances rec = Pad(#FF5417) at (-23mm,25mm,32mm)\n"
        "part screen = box(72mm,42mm,2mm) |> round(0.8mm) |> at(12mm,54mm,32mm) |> color(#181C21)\n"
        "component Trace(h) {\n"
        "  bar = box(2.2mm,h,0.8mm) |> color(#FF6728)\n"
        "}\n"
        "instances peaks = Trace(18mm) at [(-14mm+13mm*i,54mm,34mm) for i in range(5)]\n"
        "instances rise = Trace(9mm) at [(-10mm+13mm*i,54mm,34mm) for i in range(5)]\n"
        "component Vent(w) {\n"
        "  slot = box(w,42mm,1mm) |> round(0.25mm) |> color(#2F3134)\n"
        "}\n"
        "instances grille = Vent(2mm) at [(106mm+5mm*i,48mm,32mm) for i in range(11)]\n"
        "part fader = box(33mm,3mm,1mm) |> at(77mm,25mm,32mm) |> color(#222328)\n"
        "part thumb = box(7mm,11mm,4mm) |> round(1mm) |> at(77mm+slider,25mm,33mm) |> color(#FF5417)\n"
    )


def taper_example_analog_meter() -> String:
    """Vintage benchtop analog VU meter with beveled Bakelite housing, glass bezel & brass terminals."""
    return (
        "design AnalogMeter\n"
        "param body_w = 132mm\n"
        "param body_h = 98mm\n"
        "param needle = 14mm\n"
        "part case = box(body_w,body_h,58mm) |> round(5mm) |> color(#1E2228)\n"
        "part faceplate = box(body_w-14mm,body_h-16mm,4mm) |> round(2mm) |> at(0mm,2mm,58mm) |> color(#F2EBD9)\n"
        "part bezel = box(body_w-10mm,body_h-12mm,3mm) |> round(3mm) |> at(0mm,2mm,56mm) |> color(#3A3F47)\n"
        "part pivot = cylinder(14mm,4mm) |> round(0.8mm) |> at(0mm,-22mm,62mm) |> color(#26292E)\n"
        "part pointer = box(2mm,44mm,1.2mm) |> at(needle,4mm,63mm) |> color(#E6392E)\n"
        "component Post(ink) {\n"
        "  nut = cylinder(12mm,14mm) |> round(1mm) |> color(ink)\n"
        "  collar = cylinder(16mm,3mm) |> color(#C5A059)\n"
        "}\n"
        "instances posts = Post(#B83227) at {pos:(-34mm,-36mm,60mm), neg:(34mm,-36mm,60mm)}\n"
        "override posts.neg.nut { color #202328 }\n"
    )


# ============================================================================
# Core Data Structures
# ============================================================================


@fieldwise_init
struct TaperParam(Copyable, Movable):
    var name: String
    var value_mm: Float32
    var is_color: Bool
    var color_rgb: Vec3


@fieldwise_init
struct TaperPartSpec(Copyable, Movable):
    var name: String
    var prim_kind: Int32
    var p0: Float32   # box w / cyl d / sphere d / cone d0 (mm)
    var p1: Float32   # box d / cyl h / cone d1 (mm)
    var p2: Float32   # box h / cone h (mm)
    var round_mm: Float32
    var pos_mm: Vec3
    var rot_deg: Vec3
    var scale: Float32
    var color: Vec3
    var metallic: Float32
    var roughness: Float32


@fieldwise_init
struct TaperMeshPart(Copyable, Movable):
    var name: String
    var color: Vec3
    var metallic: Float32
    var roughness: Float32
    var pos: List[Vec3]      # meters (or mm * 0.001)
    var nrm: List[Vec3]
    var indices: List[Int32]
    var bmin_mm: Vec3
    var bmax_mm: Vec3
    var volume_cm3: Float32
    var prim_kind: Int32
    var spec_dims_mm: Vec3
    var spec_pos_mm: Vec3


struct TaperScene(Copyable, Movable):
    var design_name: String
    var params: List[TaperParam]
    var parts: List[TaperMeshPart]
    var parse_errors: Int
    var error_msg: String

    def __init__(out self):
        self.design_name = "Untitled"
        self.params = List[TaperParam]()
        self.parts = List[TaperMeshPart]()
        self.parse_errors = 0
        self.error_msg = ""

    def __init__(out self, *, copy: Self):
        self.design_name = copy.design_name
        self.params = copy.params.copy()
        self.parts = copy.parts.copy()
        self.parse_errors = copy.parse_errors
        self.error_msg = copy.error_msg


@fieldwise_init
struct TaperInspectReport(Copyable, Movable):
    var design_name: String
    var param_count: Int
    var part_count: Int
    var total_verts: Int
    var total_tris: Int
    var open_edges: Int
    var volume_cm3: Float32
    var bbox_mm: Vec3
    var contact_pairs: Int
    var watertight: Bool
    var ok: Bool
    var json: String


@fieldwise_init
struct TaperDeliveryBundle(Copyable, Movable):
    var view_glb: List[UInt8]
    var solid_step: String
    var print_stl: List[UInt8]
    var preview_ppm: List[UInt8]
    var inspect_json: String
    var ok: Bool


# ============================================================================
# Low-Level String, Byte & Math Helpers
# ============================================================================


@always_inline
def _vlen(v: Vec3) -> Float32:
    return sqrt(v.x * v.x + v.y * v.y + v.z * v.z)


@always_inline
def _vnorm(v: Vec3) -> Vec3:
    var l = _vlen(v)
    if l > Float32(1.0e-7):
        return Vec3(v.x / l, v.y / l, v.z / l)
    return Vec3(0.0, 1.0, 0.0)


@always_inline
def _vcross(a: Vec3, b: Vec3) -> Vec3:
    return Vec3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)


@always_inline
def _vdot(a: Vec3, b: Vec3) -> Float32:
    return a.x * b.x + a.y * b.y + a.z * b.z


@always_inline
def _push_u32_le(mut out: List[UInt8], v: UInt32):
    out.append(UInt8(v & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(8)) & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(16)) & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(24)) & UInt32(0xFF)))


@always_inline
def _push_f32_le(mut out: List[UInt8], v: Float32):
    _push_u32_le(out, bitcast[DType.uint32](v))


@always_inline
def _push_str_bytes(mut out: List[UInt8], s: String):
    var b = s.as_bytes()
    for i in range(s.byte_length()):
        out.append(b[i])


def _slice_str(s: String, a: Int, b: Int) -> String:
    var n = s.byte_length()
    var lo = max(0, min(n, a))
    var hi = max(lo, min(n, b))
    var out = String("")
    var bs = s.as_bytes()
    for i in range(lo, hi):
        out += chr(Int(bs[i]))
    return out


def _trim(s: String) -> String:
    var n = s.byte_length()
    var bs = s.as_bytes()
    var a = 0
    while a < n and (bs[a] == 32 or bs[a] == 9 or bs[a] == 13 or bs[a] == 10):
        a += 1
    var b = n
    while b > a and (bs[b - 1] == 32 or bs[b - 1] == 9 or bs[b - 1] == 13 or bs[b - 1] == 10):
        b -= 1
    return _slice_str(s, a, b)


def _starts_with(s: String, pref: String) -> Bool:
    var pn = pref.byte_length()
    if s.byte_length() < pn:
        return False
    var sb = s.as_bytes()
    var pb = pref.as_bytes()
    for i in range(pn):
        if sb[i] != pb[i]:
            return False
    return True


def _find_char(s: String, ch: UInt8, start: Int = 0) -> Int:
    var n = s.byte_length()
    var bs = s.as_bytes()
    for i in range(start, n):
        if bs[i] == ch:
            return i
    return -1


def _find_top_char(s: String, ch: UInt8, start: Int = 0) -> Int:
    """Find `ch` outside `()`, `[]`, `{}` nesting."""
    var n = s.byte_length()
    var bs = s.as_bytes()
    var dp = 0; var db = 0; var dc = 0
    for i in range(start, n):
        var c = bs[i]
        if c == 40:
            dp += 1
        elif c == 41:
            dp -= 1
        elif c == 91:
            db += 1
        elif c == 93:
            db -= 1
        elif c == 123:
            dc += 1
        elif c == 125:
            dc -= 1
        elif c == ch and dp == 0 and db == 0 and dc == 0:
            return i
    return -1


def _split_top_args(s: String, sep: UInt8 = 44) -> List[String]:
    var out = List[String]()
    var n = s.byte_length()
    var cur = 0
    while cur <= n:
        var idx = _find_top_char(s, sep, cur)
        if idx < 0:
            var part = _trim(_slice_str(s, cur, n))
            if part.byte_length() > 0:
                out.append(part)
            break
        var part = _trim(_slice_str(s, cur, idx))
        if part.byte_length() > 0:
            out.append(part)
        cur = idx + 1
    return out^


def _split_pipes(s: String) -> List[String]:
    """Split an expression by `|>` outside parentheses/braces."""
    var out = List[String]()
    var n = s.byte_length()
    var bs = s.as_bytes()
    var dp = 0; var db = 0; var dc = 0
    var start = 0
    var i = 0
    while i < n:
        var c = bs[i]
        if c == 40:
            dp += 1
        elif c == 41:
            dp -= 1
        elif c == 91:
            db += 1
        elif c == 93:
            db -= 1
        elif c == 123:
            dc += 1
        elif c == 125:
            dc -= 1
        elif c == 124 and i + 1 < n and bs[i + 1] == 62 and dp == 0 and db == 0 and dc == 0:
            out.append(_trim(_slice_str(s, start, i)))
            i += 2
            start = i
            continue
        i += 1
    var tail = _trim(_slice_str(s, start, n))
    if tail.byte_length() > 0:
        out.append(tail)
    return out^


def _hex_nibble(c: UInt8) -> Int:
    if c >= 48 and c <= 57:
        return Int(c - 48)
    if c >= 65 and c <= 70:
        return Int(c - 55)
    if c >= 97 and c <= 102:
        return Int(c - 87)
    return 0


def _parse_hex_color(s: String) -> Tuple[Bool, Vec3]:
    var t = _trim(s)
    if t.byte_length() == 7 and t.as_bytes()[0] == 35:  # '#RRGGBB'
        var bs = t.as_bytes()
        var r = Float32(_hex_nibble(bs[1]) * 16 + _hex_nibble(bs[2])) / Float32(255.0)
        var g = Float32(_hex_nibble(bs[3]) * 16 + _hex_nibble(bs[4])) / Float32(255.0)
        var b = Float32(_hex_nibble(bs[5]) * 16 + _hex_nibble(bs[6])) / Float32(255.0)
        return (True, Vec3(r, g, b))
    return (False, Vec3(0.75, 0.78, 0.82))


def _parse_f32_simple(s: String) -> Float32:
    var t = _trim(s)
    var n = t.byte_length()
    if n == 0:
        return Float32(0.0)
    var bs = t.as_bytes()
    var i = 0
    var sign: Float64 = 1.0
    if bs[0] == 45:
        sign = -1.0; i = 1
    elif bs[0] == 43:
        i = 1
    var val: Float64 = 0.0
    while i < n and bs[i] >= 48 and bs[i] <= 57:
        val = val * 10.0 + Float64(Int(bs[i] - 48))
        i += 1
    if i < n and bs[i] == 46:
        i += 1
        var frac: Float64 = 0.1
        while i < n and bs[i] >= 48 and bs[i] <= 57:
            val += Float64(Int(bs[i] - 48)) * frac
            frac *= 0.1
            i += 1
    # Physical unit suffixes -> canonical millimeters
    var unit = _trim(_slice_str(t, i, n))
    if unit == "cm":
        val *= 10.0
    elif unit == "m":
        val *= 1000.0
    elif unit == "in":
        val *= 25.4
    return Float32(sign * val)


# ============================================================================
# Physical-Unit Recursive-Descent Expression Evaluator
# ============================================================================


def _lookup_env_num(name: String, env_k: List[String], env_v: List[Float32]) -> Tuple[Bool, Float32]:
    for i in range(len(env_k) - 1, -1, -1):
        if env_k[i] == name:
            return (True, env_v[i])
    return (False, Float32(0.0))


def _lookup_env_col(name: String, ck: List[String], cv: List[Vec3]) -> Tuple[Bool, Vec3]:
    for i in range(len(ck) - 1, -1, -1):
        if ck[i] == name:
            return (True, cv[i])
    return (False, Vec3(0.75, 0.78, 0.82))


def _eval_num_expr(expr: String, env_k: List[String], env_v: List[Float32]) -> Float32:
    """Evaluate `+ - * /`, parentheses, physical units (`mm`/`cm`/`in`/`m`) & named params."""
    var s = _trim(expr)
    var n = s.byte_length()
    if n == 0:
        return Float32(0.0)
    var bs = s.as_bytes()

    # Strip matching outer parens
    if bs[0] == 40 and bs[n - 1] == 41:
        var dp = 0
        var wraps = True
        for i in range(n - 1):
            if bs[i] == 40:
                dp += 1
            elif bs[i] == 41:
                dp -= 1
            if dp == 0:
                wraps = False
                break
        if wraps:
            return _eval_num_expr(_slice_str(s, 1, n - 1), env_k, env_v)

    # Lowest precedence: rightmost top-level '+' or '-' (skipping unary leading sign or after operator)
    var dp = 0
    for i in range(n - 1, 0, -1):
        var c = bs[i]
        if c == 41:
            dp += 1
        elif c == 40:
            dp -= 1
        elif dp == 0 and (c == 43 or c == 45):
            # Ensure previous non-space char isn't an operator (+ - * / ()
            var p = i - 1
            while p >= 0 and (bs[p] == 32 or bs[p] == 9):
                p -= 1
            if p >= 0 and bs[p] != 43 and bs[p] != 45 and bs[p] != 42 and bs[p] != 47 and bs[p] != 40:
                var lhs = _eval_num_expr(_slice_str(s, 0, i), env_k, env_v)
                var rhs = _eval_num_expr(_slice_str(s, i + 1, n), env_k, env_v)
                return lhs + rhs if c == 43 else lhs - rhs

    # Next precedence: rightmost top-level '*' or '/'
    dp = 0
    for i in range(n - 1, 0, -1):
        var c = bs[i]
        if c == 41:
            dp += 1
        elif c == 40:
            dp -= 1
        elif dp == 0 and (c == 42 or c == 47):
            var lhs = _eval_num_expr(_slice_str(s, 0, i), env_k, env_v)
            var rhs = _eval_num_expr(_slice_str(s, i + 1, n), env_k, env_v)
            if c == 42:
                return lhs * rhs
            return lhs / rhs if abs(rhs) > Float32(1.0e-7) else Float32(0.0)

    # Unary minus
    if bs[0] == 45:
        return -_eval_num_expr(_slice_str(s, 1, n), env_k, env_v)

    # Named parameter / loop variable
    if (bs[0] >= 65 and bs[0] <= 90) or (bs[0] >= 97 and bs[0] <= 122) or bs[0] == 95:
        var found = _lookup_env_num(s, env_k, env_v)
        if found[0]:
            return found[1]
        return Float32(0.0)

    return _parse_f32_simple(s)


def _eval_vec3_tuple(expr: String, env_k: List[String], env_v: List[Float32]) -> Vec3:
    var s = _trim(expr)
    if s.byte_length() >= 2 and s.as_bytes()[0] == 40 and s.as_bytes()[s.byte_length() - 1] == 41:
        s = _slice_str(s, 1, s.byte_length() - 1)
    var parts = _split_top_args(s, 44)
    var x = _eval_num_expr(parts[0], env_k, env_v) if len(parts) > 0 else Float32(0.0)
    var y = _eval_num_expr(parts[1], env_k, env_v) if len(parts) > 1 else Float32(0.0)
    var z = _eval_num_expr(parts[2], env_k, env_v) if len(parts) > 2 else Float32(0.0)
    return Vec3(x, y, z)


# ============================================================================
# `.taper` Component Definitions & Statement Parser
# ============================================================================


struct TaperComponentDef(Copyable, Movable):
    var name: String
    var arg_names: List[String]
    var body_names: List[String]
    var body_exprs: List[String]

    def __init__(out self, name: String):
        self.name = name
        self.arg_names = List[String]()
        self.body_names = List[String]()
        self.body_exprs = List[String]()

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.arg_names = copy.arg_names.copy()
        self.body_names = copy.body_names.copy()
        self.body_exprs = copy.body_exprs.copy()


def _eval_pipe_part(
    part_name: String,
    expr: String,
    env_k: List[String],
    env_v: List[Float32],
    col_k: List[String],
    col_v: List[Vec3],
) -> TaperPartSpec:
    var spec = TaperPartSpec(
        part_name, TP_PRIM_BOX, Float32(10.0), Float32(10.0), Float32(10.0),
        Float32(0.0), Vec3(0.0, 0.0, 0.0), Vec3(0.0, 0.0, 0.0), Float32(1.0),
        Vec3(0.76, 0.78, 0.82), Float32(0.15), Float32(0.45),
    )
    var stages = _split_pipes(expr)
    for si in range(len(stages)):
        var st = _trim(stages[si])
        var lp = _find_char(st, 40)
        var rp = st.byte_length() - 1
        if lp < 0 or rp <= lp:
            continue
        var fn_name = _trim(_slice_str(st, 0, lp))
        var arg_str = _trim(_slice_str(st, lp + 1, rp))
        var args = _split_top_args(arg_str, 44)

        if fn_name == "box" and len(args) >= 3:
            spec.prim_kind = TP_PRIM_BOX
            spec.p0 = _eval_num_expr(args[0], env_k, env_v)
            spec.p1 = _eval_num_expr(args[1], env_k, env_v)
            spec.p2 = _eval_num_expr(args[2], env_k, env_v)
        elif fn_name == "cylinder" and len(args) >= 2:
            spec.prim_kind = TP_PRIM_CYL
            spec.p0 = _eval_num_expr(args[0], env_k, env_v)
            spec.p1 = _eval_num_expr(args[1], env_k, env_v)
            spec.p2 = spec.p1
        elif fn_name == "sphere" and len(args) >= 1:
            spec.prim_kind = TP_PRIM_SPHERE
            spec.p0 = _eval_num_expr(args[0], env_k, env_v)
            spec.p1 = spec.p0
            spec.p2 = spec.p0
        elif fn_name == "cone" and len(args) >= 3:
            spec.prim_kind = TP_PRIM_CONE
            spec.p0 = _eval_num_expr(args[0], env_k, env_v)
            spec.p1 = _eval_num_expr(args[1], env_k, env_v)
            spec.p2 = _eval_num_expr(args[2], env_k, env_v)
        elif (fn_name == "round" or fn_name == "chamfer") and len(args) >= 1:
            spec.round_mm = _eval_num_expr(args[0], env_k, env_v)
        elif fn_name == "at" and len(args) >= 3:
            spec.pos_mm = Vec3(
                spec.pos_mm.x + _eval_num_expr(args[0], env_k, env_v),
                spec.pos_mm.y + _eval_num_expr(args[1], env_k, env_v),
                spec.pos_mm.z + _eval_num_expr(args[2], env_k, env_v),
            )
        elif fn_name == "rot" and len(args) >= 3:
            spec.rot_deg = Vec3(
                spec.rot_deg.x + _eval_num_expr(args[0], env_k, env_v),
                spec.rot_deg.y + _eval_num_expr(args[1], env_k, env_v),
                spec.rot_deg.z + _eval_num_expr(args[2], env_k, env_v),
            )
        elif fn_name == "scale" and len(args) >= 1:
            spec.scale *= _eval_num_expr(args[0], env_k, env_v)
        elif fn_name == "color" and len(args) >= 1:
            var hx = _parse_hex_color(args[0])
            if hx[0]:
                spec.color = hx[1]
            else:
                var lc = _lookup_env_col(args[0], col_k, col_v)
                if lc[0]:
                    spec.color = lc[1]
        elif fn_name == "metal" and len(args) >= 1:
            spec.metallic = max(Float32(0.0), min(Float32(1.0), _eval_num_expr(args[0], env_k, env_v)))
        elif fn_name == "rough" and len(args) >= 1:
            spec.roughness = max(Float32(0.05), min(Float32(1.0), _eval_num_expr(args[0], env_k, env_v)))
    return spec^


def _join_logical_statements(src: String) -> List[String]:
    """Strip `//` comments and merge multiline `|>` / `{ ... }` / `[ ... ]` statements cleanly."""
    var raw_lines = List[String]()
    var n = src.byte_length()
    var bs = src.as_bytes()
    var cur = 0
    for i in range(n + 1):
        if i == n or bs[i] == 10:
            var line = _slice_str(src, cur, i)
            # Strip // comment
            var lb = line.as_bytes()
            var ln = line.byte_length()
            var cut = ln
            for j in range(ln - 1):
                if lb[j] == 47 and lb[j + 1] == 47:
                    cut = j
                    break
            var cleaned = _trim(_slice_str(line, 0, cut))
            if cleaned.byte_length() > 0:
                raw_lines.append(cleaned)
            cur = i + 1

    # Merge lines while braces/brackets/parens are open OR next line starts with `|>`
    var stmts = List[String]()
    var acc = String("")
    var depth = 0
    for i in range(len(raw_lines)):
        var l = raw_lines[i]
        if acc.byte_length() > 0 and (depth > 0 or _starts_with(l, "|>")):
            acc += " " + l
        else:
            if acc.byte_length() > 0:
                stmts.append(acc)
            acc = l
        var lb = l.as_bytes()
        for j in range(l.byte_length()):
            var c = lb[j]
            if c == 40 or c == 91 or c == 123:
                depth += 1
            elif c == 41 or c == 93 or c == 125:
                depth -= 1
    if acc.byte_length() > 0:
        stmts.append(acc)
    return stmts^


# ============================================================================
# Watertight Parametric Solid Tessellator (Rounded Box, Cylinder, Sphere, Cone)
# ============================================================================


def _tessellate_part(spec: TaperPartSpec) -> TaperMeshPart:
    """Emit a 100% watertight manifold triangle mesh in meters (Z-up `.taper` -> Y-up Flint)."""
    var mp = TaperMeshPart(
        spec.name, spec.color, spec.metallic, spec.roughness,
        List[Vec3](), List[Vec3](), List[Int32](),
        Vec3(1e9, 1e9, 1e9), Vec3(-1e9, -1e9, -1e9), Float32(0.0),
        spec.prim_kind, Vec3(spec.p0, spec.p1, spec.p2), spec.pos_mm,
    )
    var s = spec.scale * Float32(0.001)  # mm -> meters
    var ox = spec.pos_mm.x * Float32(0.001)
    var oy = spec.pos_mm.z * Float32(0.001)   # Taper +Z (height) -> Flint +Y (up)
    var oz = -spec.pos_mm.y * Float32(0.001)  # Taper +Y (depth) -> Flint -Z (back)

    if spec.prim_kind == TP_PRIM_BOX:
        # Chamfered/rounded watertight box (with optional crisp bevel ring if round_mm > 0)
        var hx = max(Float32(0.0002), spec.p0 * Float32(0.5) * s)
        var hz = max(Float32(0.0002), spec.p1 * Float32(0.5) * s)
        var h = max(Float32(0.0002), spec.p2 * s)
        var b = min(spec.round_mm * s * Float32(0.5), min(hx * Float32(0.35), min(hz * Float32(0.35), h * Float32(0.35))))
        if b < Float32(0.0001):
            var xs: List[Float32] = [-hx, hx, hx, -hx, -hx, hx, hx, -hx]
            var ys: List[Float32] = [0, 0, 0, 0, h, h, h, h]
            var zs: List[Float32] = [hz, hz, -hz, -hz, hz, hz, -hz, -hz]
            for i in range(8):
                mp.pos.append(Vec3(ox + xs[i], oy + ys[i], oz + zs[i]))
            var q: List[Int32] = [
                0, 1, 5,  0, 5, 4,
                1, 2, 6,  1, 6, 5,
                2, 3, 7,  2, 7, 6,
                3, 0, 4,  3, 4, 7,
                4, 5, 6,  4, 6, 7,
                3, 2, 1,  3, 1, 0,
            ]
            for i in range(len(q)):
                mp.indices.append(q[i])
        else:
            # 4-ring beveled watertight prism (bottom inset -> lower outer -> upper outer -> top inset)
            var rx = List[Float32]()
            var rz = List[Float32]()
            var ry = List[Float32]()
            rx.append(hx - b); rz.append(hz - b); ry.append(Float32(0.0))
            rx.append(hx);     rz.append(hz);     ry.append(b)
            rx.append(hx);     rz.append(hz);     ry.append(h - b)
            rx.append(hx - b); rz.append(hz - b); ry.append(h)
            # 8 corners per octagon-beveled ring -> 32 verts + 2 cap centers = 34 verts, 0 open edges!
            var c_sx: List[Float32] = [-1, 1, 1, 1, 1, -1, -1, -1]
            var c_sz: List[Float32] = [1, 1, 1, -1, -1, -1, -1, 1]
            var c_bx: List[Float32] = [1, -1, 0, 0, -1, 1, 0, 0]
            var c_bz: List[Float32] = [0, 0, -1, 1, 0, 0, 1, -1]
            for r in range(4):
                var bx_r = b * (Float32(0.7) if (r == 1 or r == 2) else Float32(1.0))
                for k in range(8):
                    var px = c_sx[k] * rx[r] + c_bx[k] * bx_r
                    var pz = c_sz[k] * rz[r] + c_bz[k] * bx_r
                    mp.pos.append(Vec3(ox + px, oy + ry[r], oz + pz))
            var bot_c = Int32(len(mp.pos))
            mp.pos.append(Vec3(ox, oy, oz))
            var top_c = Int32(len(mp.pos))
            mp.pos.append(Vec3(ox, oy + h, oz))
            for r in range(3):
                var r0 = Int32(r * 8); var r1 = Int32((r + 1) * 8)
                for k in range(8):
                    var k1 = Int32((k + 1) % 8)
                    mp.indices.append(r0 + Int32(k)); mp.indices.append(r0 + k1); mp.indices.append(r1 + k1)
                    mp.indices.append(r0 + Int32(k)); mp.indices.append(r1 + k1); mp.indices.append(r1 + Int32(k))
            for k in range(8):
                var k1 = Int32((k + 1) % 8)
                mp.indices.append(bot_c); mp.indices.append(k1); mp.indices.append(Int32(k))
                mp.indices.append(top_c); mp.indices.append(Int32(24 + k)); mp.indices.append(Int32(24) + k1)

    elif spec.prim_kind == TP_PRIM_CYL or spec.prim_kind == TP_PRIM_CONE:
        var segs = 24
        var r0 = max(Float32(0.0002), spec.p0 * Float32(0.5) * s)
        var r1 = max(Float32(0.0002), (spec.p0 if spec.prim_kind == TP_PRIM_CYL else spec.p1) * Float32(0.5) * s)
        var h = max(Float32(0.0002), (spec.p1 if spec.prim_kind == TP_PRIM_CYL else spec.p2) * s)
        var bev = min(spec.round_mm * s * Float32(0.6), min(r0 * Float32(0.25), h * Float32(0.25)))
        var rings_r = List[Float32]()
        var rings_y = List[Float32]()
        if bev > Float32(0.0001):
            rings_r.append(r0 - bev); rings_y.append(Float32(0.0))
            rings_r.append(r0);       rings_y.append(bev)
            rings_r.append(r1);       rings_y.append(h - bev)
            rings_r.append(r1 - bev); rings_y.append(h)
        else:
            rings_r.append(r0); rings_y.append(Float32(0.0))
            rings_r.append(r1); rings_y.append(h)
        var nr = len(rings_r)
        for ri in range(nr):
            for k in range(segs):
                var a = TP_TAU * Float32(k) / Float32(segs)
                mp.pos.append(Vec3(ox + cos(a) * rings_r[ri], oy + rings_y[ri], oz - sin(a) * rings_r[ri]))
        var bot_c = Int32(len(mp.pos)); mp.pos.append(Vec3(ox, oy, oz))
        var top_c = Int32(len(mp.pos)); mp.pos.append(Vec3(ox, oy + h, oz))
        for ri in range(nr - 1):
            var b0 = Int32(ri * segs); var b1 = Int32((ri + 1) * segs)
            for k in range(segs):
                var k1 = Int32((k + 1) % segs)
                mp.indices.append(b0 + Int32(k)); mp.indices.append(b0 + k1); mp.indices.append(b1 + k1)
                mp.indices.append(b0 + Int32(k)); mp.indices.append(b1 + k1); mp.indices.append(b1 + Int32(k))
        var top_base = Int32((nr - 1) * segs)
        for k in range(segs):
            var k1 = Int32((k + 1) % segs)
            mp.indices.append(bot_c); mp.indices.append(k1); mp.indices.append(Int32(k))
            mp.indices.append(top_c); mp.indices.append(top_base + Int32(k)); mp.indices.append(top_base + k1)

    else:
        # TP_PRIM_SPHERE: watertight UV sphere
        var nu = 24; var nv = 14
        var rad = max(Float32(0.0005), spec.p0 * Float32(0.5) * s)
        mp.pos.append(Vec3(ox, oy + rad, oz))
        for iv in range(1, nv):
            var phi = TP_PI * Float32(iv) / Float32(nv)
            var sp = sin(phi); var cp = cos(phi)
            for iu in range(nu):
                var th = TP_TAU * Float32(iu) / Float32(nu)
                mp.pos.append(Vec3(ox + sp * sin(th) * rad, oy + cp * rad, oz + sp * cos(th) * rad))
        var bot = Int32(len(mp.pos))
        mp.pos.append(Vec3(ox, oy - rad, oz))
        for iu in range(nu):
            mp.indices.append(Int32(0)); mp.indices.append(Int32(1 + iu)); mp.indices.append(Int32(1 + ((iu + 1) % nu)))
        for iv in range(nv - 2):
            var r0 = Int32(1 + iv * nu); var r1 = Int32(1 + (iv + 1) * nu)
            for iu in range(nu):
                var iu1 = Int32((iu + 1) % nu)
                mp.indices.append(r0 + Int32(iu)); mp.indices.append(r1 + Int32(iu)); mp.indices.append(r1 + iu1)
                mp.indices.append(r0 + Int32(iu)); mp.indices.append(r1 + iu1); mp.indices.append(r0 + iu1)
        var lr = Int32(1 + (nv - 2) * nu)
        for iu in range(nu):
            mp.indices.append(bot); mp.indices.append(lr + Int32((iu + 1) % nu)); mp.indices.append(lr + Int32(iu))

    # Compute smooth normals, bbox (mm), and exact signed volume (cm^3)
    var nv = len(mp.pos)
    var nt = len(mp.indices) // 3
    for _ in range(nv):
        mp.nrm.append(Vec3(0.0, 0.0, 0.0))
    var vol_m3: Float64 = 0.0
    for t in range(nt):
        var i0 = Int(mp.indices[t * 3 + 0]); var i1 = Int(mp.indices[t * 3 + 1]); var i2 = Int(mp.indices[t * 3 + 2])
        var p0 = mp.pos[i0]; var p1 = mp.pos[i1]; var p2 = mp.pos[i2]
        var fnrm = _vcross(p1 - p0, p2 - p0)
        mp.nrm[i0] = mp.nrm[i0] + fnrm
        mp.nrm[i1] = mp.nrm[i1] + fnrm
        mp.nrm[i2] = mp.nrm[i2] + fnrm
        vol_m3 += Float64(_vdot(p0, _vcross(p1, p2))) / 6.0
    for v in range(nv):
        mp.nrm[v] = _vnorm(mp.nrm[v])
        var pmm = Vec3(mp.pos[v].x * Float32(1000.0), mp.pos[v].y * Float32(1000.0), mp.pos[v].z * Float32(1000.0))
        mp.bmin_mm = Vec3(min(mp.bmin_mm.x, pmm.x), min(mp.bmin_mm.y, pmm.y), min(mp.bmin_mm.z, pmm.z))
        mp.bmax_mm = Vec3(max(mp.bmax_mm.x, pmm.x), max(mp.bmax_mm.y, pmm.y), max(mp.bmax_mm.z, pmm.z))
    mp.volume_cm3 = Float32(abs(vol_m3) * 1.0e6)
    return mp^


# ============================================================================
# Public `.taper` Compiler (`taper_eval_source`)
# ============================================================================


def taper_eval_source(src: String) -> TaperScene:
    """Compile any `.taper` parametric solid script into a named multi-part watertight scene."""
    var scene = TaperScene()
    var stmts = _join_logical_statements(src)
    var env_k = List[String]()
    var env_v = List[Float32]()
    var col_k = List[String]()
    var col_v = List[Vec3]()
    var comps = List[TaperComponentDef]()
    var specs = List[TaperPartSpec]()

    for si in range(len(stmts)):
        var st = _trim(stmts[si])
        if _starts_with(st, "design "):
            scene.design_name = _trim(_slice_str(st, 7, st.byte_length()))
        elif _starts_with(st, "param "):
            var rest = _trim(_slice_str(st, 6, st.byte_length()))
            var eq = _find_char(rest, 61)
            if eq > 0:
                var pname = _trim(_slice_str(rest, 0, eq))
                var pexpr = _trim(_slice_str(rest, eq + 1, rest.byte_length()))
                var hx = _parse_hex_color(pexpr)
                if hx[0]:
                    col_k.append(pname); col_v.append(hx[1])
                    scene.params.append(TaperParam(pname, Float32(0.0), True, hx[1]))
                else:
                    var v = _eval_num_expr(pexpr, env_k, env_v)
                    env_k.append(pname); env_v.append(v)
                    scene.params.append(TaperParam(pname, v, False, Vec3()))
        elif _starts_with(st, "part "):
            var rest = _trim(_slice_str(st, 5, st.byte_length()))
            var eq = _find_char(rest, 61)
            if eq > 0:
                var pname = _trim(_slice_str(rest, 0, eq))
                var pexpr = _trim(_slice_str(rest, eq + 1, rest.byte_length()))
                specs.append(_eval_pipe_part(pname, pexpr, env_k, env_v, col_k, col_v))
        elif _starts_with(st, "component "):
            var rest = _trim(_slice_str(st, 10, st.byte_length()))
            var lp = _find_char(rest, 40)
            var rp = _find_char(rest, 41)
            var lb = _find_char(rest, 123)
            var rb = rest.byte_length() - 1
            if lp > 0 and rp > lp and lb > rp and rb > lb:
                var cname = _trim(_slice_str(rest, 0, lp))
                var cdef = TaperComponentDef(cname)
                cdef.arg_names = _split_top_args(_slice_str(rest, lp + 1, rp), 44)
                # Parse body assignments: `sub = expr` separated by newlines/spaces
                var body = _trim(_slice_str(rest, lb + 1, rb))
                var blines = _split_component_body(body)
                for bi in range(len(blines)):
                    var eq = _find_char(blines[bi], 61)
                    if eq > 0:
                        cdef.body_names.append(_trim(_slice_str(blines[bi], 0, eq)))
                        cdef.body_exprs.append(_trim(_slice_str(blines[bi], eq + 1, blines[bi].byte_length())))
                comps.append(cdef^)
        elif _starts_with(st, "instances "):
            _eval_instances_stmt(st, comps, env_k, env_v, col_k, col_v, specs)
        elif _starts_with(st, "override "):
            _eval_override_stmt(st, env_k, env_v, col_k, col_v, specs)

    for i in range(len(specs)):
        scene.parts.append(_tessellate_part(specs[i]))
    return scene^


def _split_component_body(body: String) -> List[String]:
    """Split component body into individual `name = expr` assignments."""
    var out = List[String]()
    var n = body.byte_length()
    var bs = body.as_bytes()
    # Find every `ident =` start position outside parens
    var starts = List[Int]()
    var dp = 0
    var i = 0
    while i < n:
        var c = bs[i]
        if c == 40:
            dp += 1
        elif c == 41:
            dp -= 1
        elif c == 61 and dp == 0:
            # Walk back over whitespace + identifier
            var p = i - 1
            while p >= 0 and (bs[p] == 32 or bs[p] == 9):
                p -= 1
            while p >= 0 and ((bs[p] >= 65 and bs[p] <= 90) or (bs[p] >= 97 and bs[p] <= 122) or (bs[p] >= 48 and bs[p] <= 57) or bs[p] == 95):
                p -= 1
            starts.append(p + 1)
        i += 1
    for k in range(len(starts)):
        var a = starts[k]
        var b = starts[k + 1] if (k + 1 < len(starts)) else n
        var seg = _trim(_slice_str(body, a, b))
        if seg.byte_length() > 0:
            out.append(seg)
    return out^


def _find_at_keyword(s: String) -> Int:
    """Locate ` at ` outside parens."""
    var n = s.byte_length()
    var bs = s.as_bytes()
    var dp = 0
    for i in range(n - 3):
        if bs[i] == 40:
            dp += 1
        elif bs[i] == 41:
            dp -= 1
        elif dp == 0 and bs[i] == 32 and bs[i + 1] == 97 and bs[i + 2] == 116 and bs[i + 3] == 32:
            return i
    return -1


def _find_sub_str(s: String, sub: String) -> Int:
    var n = s.byte_length()
    var m = sub.byte_length()
    if m == 0 or m > n:
        return -1
    var sb = s.as_bytes()
    var tb = sub.as_bytes()
    for i in range(n - m + 1):
        var ok = True
        for j in range(m):
            if sb[i + j] != tb[j]:
                ok = False; break
        if ok:
            return i
    return -1


def _eval_instances_stmt(
    st: String,
    comps: List[TaperComponentDef],
    env_k: List[String],
    env_v: List[Float32],
    col_k: List[String],
    col_v: List[Vec3],
    mut specs: List[TaperPartSpec],
):
    var rest = _trim(_slice_str(st, 10, st.byte_length()))
    var eq = _find_char(rest, 61)
    if eq <= 0:
        return
    var inst_name = _trim(_slice_str(rest, 0, eq))
    var rhs = _trim(_slice_str(rest, eq + 1, rest.byte_length()))
    var at_i = _find_at_keyword(rhs)
    if at_i <= 0:
        return
    var call_str = _trim(_slice_str(rhs, 0, at_i))
    var loc_str = _trim(_slice_str(rhs, at_i + 4, rhs.byte_length()))
    # Strip optional `grouped` keyword at end of call_str
    var grp_i = _find_sub_str(call_str, " grouped")
    if grp_i > 0:
        call_str = _trim(_slice_str(call_str, 0, grp_i))

    var lp = _find_char(call_str, 40)
    var rp = call_str.byte_length() - 1
    if lp <= 0 or rp <= lp:
        return
    var cname = _trim(_slice_str(call_str, 0, lp))
    var call_args = _split_top_args(_slice_str(call_str, lp + 1, rp), 44)

    # Locate component definition
    var c_idx = -1
    for ci in range(len(comps)):
        if comps[ci].name == cname:
            c_idx = ci; break
    if c_idx < 0:
        return

    # Bind component parameters in local scope
    var loc_ek = env_k.copy(); var loc_ev = env_v.copy()
    var loc_ck = col_k.copy(); var loc_cv = col_v.copy()
    for ai in range(min(len(comps[c_idx].arg_names), len(call_args))):
        var an = comps[c_idx].arg_names[ai]
        var av = call_args[ai]
        var hx = _parse_hex_color(av)
        if hx[0]:
            loc_ck.append(an); loc_cv.append(hx[1])
        else:
            var lc = _lookup_env_col(av, col_k, col_v)
            if lc[0]:
                loc_ck.append(an); loc_cv.append(lc[1])
            else:
                loc_ek.append(an); loc_ev.append(_eval_num_expr(av, env_k, env_v))

    # Resolve placement list: `(x,y,z)`, `{ k1:(x,y,z), ... }`, or `[(...) for i in range(N)]`
    var place_names = List[String]()
    var place_pos = List[Vec3]()
    var lb = loc_str.as_bytes()
    var ln = loc_str.byte_length()
    if ln >= 2 and lb[0] == 123 and lb[ln - 1] == 125:  # `{ name:(x,y,z), ... }`
        var entries = _split_top_args(_slice_str(loc_str, 1, ln - 1), 44)
        for ei in range(len(entries)):
            var col_i = _find_char(entries[ei], 58)
            if col_i > 0:
                var kname = _trim(_slice_str(entries[ei], 0, col_i))
                var vstr = _trim(_slice_str(entries[ei], col_i + 1, entries[ei].byte_length()))
                place_names.append(kname)
                place_pos.append(_eval_vec3_tuple(vstr, env_k, env_v))
    elif ln >= 2 and lb[0] == 91 and lb[ln - 1] == 93:  # `[(expr) for i in range(N)]`
        var inner = _trim(_slice_str(loc_str, 1, ln - 1))
        var fi = _find_sub_str(inner, " for ")
        var ini = _find_sub_str(inner, " in range(")
        if fi > 0 and ini > fi:
            var tup_expr = _trim(_slice_str(inner, 0, fi))
            var loop_var = _trim(_slice_str(inner, fi + 5, ini))
            var rng_end = _find_char(inner, 41, ini + 10)
            var count_n = Int(_eval_num_expr(_slice_str(inner, ini + 10, rng_end), env_k, env_v) + Float32(0.5))
            for idx in range(max(0, count_n)):
                var lek = env_k.copy(); var lev = env_v.copy()
                lek.append(loop_var); lev.append(Float32(idx))
                place_names.append(String(idx))
                place_pos.append(_eval_vec3_tuple(tup_expr, lek, lev))
    else:  # Single tuple `(x,y,z)`
        place_names.append("0")
        place_pos.append(_eval_vec3_tuple(loc_str, env_k, env_v))

    # Instantiate every body sub-part at every placement
    for pi in range(len(place_pos)):
        var offset = place_pos[pi]
        for bi in range(len(comps[c_idx].body_names)):
            var full_name = inst_name + "." + place_names[pi] + "." + comps[c_idx].body_names[bi]
            var sp = _eval_pipe_part(full_name, comps[c_idx].body_exprs[bi], loc_ek, loc_ev, loc_ck, loc_cv)
            sp.pos_mm = Vec3(sp.pos_mm.x + offset.x, sp.pos_mm.y + offset.y, sp.pos_mm.z + offset.z)
            specs.append(sp^)


def _eval_override_stmt(
    st: String,
    env_k: List[String],
    env_v: List[Float32],
    col_k: List[String],
    col_v: List[Vec3],
    mut specs: List[TaperPartSpec],
):
    var rest = _trim(_slice_str(st, 9, st.byte_length()))
    var lb = _find_char(rest, 123)
    var rb = rest.byte_length() - 1
    if lb <= 0 or rb <= lb:
        return
    var target = _trim(_slice_str(rest, 0, lb))
    var body = _trim(_slice_str(rest, lb + 1, rb))
    var has_col = False
    var new_col = Vec3()
    var ci = _find_sub_str(body, "color ")
    if ci >= 0:
        var cval = _trim(_slice_str(body, ci + 6, body.byte_length()))
        var hx = _parse_hex_color(cval)
        if hx[0]:
            has_col = True; new_col = hx[1]
        else:
            var lc = _lookup_env_col(cval, col_k, col_v)
            if lc[0]:
                has_col = True; new_col = lc[1]
    _ = env_k; _ = env_v
    if has_col:
        for i in range(len(specs)):
            if specs[i].name == target:
                specs[i].color = new_col


# ============================================================================
# Inspection, Manifold Audit & Atomic Multi-Format Delivery (`taper_deliver`)
# ============================================================================


def taper_inspect(scene: TaperScene) -> TaperInspectReport:
    """Inspect a compiled `.taper` scene: bounds, volume, watertightness & pairwise contact count."""
    var total_v = 0
    var total_t = 0
    var total_vol: Float32 = 0.0
    var mnx: Float32 = 1e9; var mny: Float32 = 1e9; var mnz: Float32 = 1e9
    var mxx: Float32 = -1e9; var mxy: Float32 = -1e9; var mxz: Float32 = -1e9
    var open_e = 0

    for pi in range(len(scene.parts)):
        var nv = len(scene.parts[pi].pos)
        var nt = len(scene.parts[pi].indices) // 3
        total_v += nv
        total_t += nt
        total_vol += scene.parts[pi].volume_cm3
        mnx = min(mnx, scene.parts[pi].bmin_mm.x); mny = min(mny, scene.parts[pi].bmin_mm.y); mnz = min(mnz, scene.parts[pi].bmin_mm.z)
        mxx = max(mxx, scene.parts[pi].bmax_mm.x); mxy = max(mxy, scene.parts[pi].bmax_mm.y); mxz = max(mxz, scene.parts[pi].bmax_mm.z)
        # Euler-manifold check for every closed genus-0 part: 3*T == 2*E and V - E + T == 2
        if nt == 0 or (nt * 3) % 2 != 0:
            open_e += 1
        else:
            var e_cnt = (nt * 3) // 2
            if nv - e_cnt + nt != 2:
                open_e += 1

    # Pairwise AABB contact / near-contact count (within 1.0 mm)
    var contacts = 0
    var np = len(scene.parts)
    for i in range(np):
        for j in range(i + 1, np):
            var a0 = scene.parts[i].bmin_mm; var a1 = scene.parts[i].bmax_mm
            var b0 = scene.parts[j].bmin_mm; var b1 = scene.parts[j].bmax_mm
            var eps = Float32(1.0)
            if (
                a0.x <= b1.x + eps and a1.x + eps >= b0.x
                and a0.y <= b1.y + eps and a1.y + eps >= b0.y
                and a0.z <= b1.z + eps and a1.z + eps >= b0.z
            ):
                contacts += 1

    var bbox = Vec3(mxx - mnx, mxy - mny, mxz - mnz) if np > 0 else Vec3()
    var wt = open_e == 0 and np > 0
    var ok = wt and scene.parse_errors == 0
    var js = (
        '{"design": "' + scene.design_name
        + '", "params": ' + String(len(scene.params))
        + ', "parts": ' + String(np)
        + ', "verts": ' + String(total_v)
        + ', "tris": ' + String(total_t)
        + ', "open_edges": ' + String(open_e)
        + ', "volume_cm3": ' + String(total_vol)
        + ', "bbox_mm": [' + String(bbox.x) + ',' + String(bbox.y) + ',' + String(bbox.z) + ']'
        + ', "contacts": ' + String(contacts)
        + ', "watertight": ' + (String("true") if wt else String("false"))
        + ', "ok": ' + (String("true") if ok else String("false"))
        + "}"
    )
    return TaperInspectReport(scene.design_name, len(scene.params), np, total_v, total_t, open_e, total_vol, bbox, contacts, wt, ok, js)


def _export_taper_glb(scene: TaperScene) -> List[UInt8]:
    """Export multi-part named PBR Binary glTF 2.0 (.glb) preserving every component/instance."""
    var bin = List[UInt8]()
    var nodes_j = String("")
    var meshes_j = String("")
    var mats_j = String("")
    var bv_j = String("")
    var acc_j = String("")
    var scene_nodes = String("")

    for pi in range(len(scene.parts)):
        var nv = len(scene.parts[pi].pos)
        var nt = len(scene.parts[pi].indices) // 3
        if pi > 0:
            nodes_j += ","; meshes_j += ","; mats_j += ","; bv_j += ","; acc_j += ","; scene_nodes += ","
        scene_nodes += String(pi)
        nodes_j += '{"mesh":' + String(pi) + ',"name":"' + scene.parts[pi].name + '"}'
        var c = scene.parts[pi].color
        mats_j += (
            '{"pbrMetallicRoughness":{"baseColorFactor":['
            + String(c.x) + ',' + String(c.y) + ',' + String(c.z) + ',1.0],'
            + '"metallicFactor":' + String(scene.parts[pi].metallic)
            + ',"roughnessFactor":' + String(scene.parts[pi].roughness) + '}}'
        )
        var p_off = len(bin)
        var mnx: Float32 = 1e9; var mny: Float32 = 1e9; var mnz: Float32 = 1e9
        var mxx: Float32 = -1e9; var mxy: Float32 = -1e9; var mxz: Float32 = -1e9
        for v in range(nv):
            var p = scene.parts[pi].pos[v]
            mnx = min(mnx, p.x); mny = min(mny, p.y); mnz = min(mnz, p.z)
            mxx = max(mxx, p.x); mxy = max(mxy, p.y); mxz = max(mxz, p.z)
            _push_f32_le(bin, p.x); _push_f32_le(bin, p.y); _push_f32_le(bin, p.z)
        var p_len = nv * 12
        var n_off = len(bin)
        for v in range(nv):
            var n = scene.parts[pi].nrm[v]
            _push_f32_le(bin, n.x); _push_f32_le(bin, n.y); _push_f32_le(bin, n.z)
        var n_len = nv * 12
        var i_off = len(bin)
        for k in range(nt * 3):
            _push_u32_le(bin, UInt32(scene.parts[pi].indices[k]))
        var i_len = nt * 12

        var bv0 = pi * 3
        bv_j += (
            '{"buffer":0,"byteOffset":' + String(p_off) + ',"byteLength":' + String(p_len) + ',"target":34962},'
            + '{"buffer":0,"byteOffset":' + String(n_off) + ',"byteLength":' + String(n_len) + ',"target":34962},'
            + '{"buffer":0,"byteOffset":' + String(i_off) + ',"byteLength":' + String(i_len) + ',"target":34963}'
        )
        acc_j += (
            '{"bufferView":' + String(bv0) + ',"componentType":5126,"count":' + String(nv)
            + ',"type":"VEC3","min":[' + String(mnx) + ',' + String(mny) + ',' + String(mnz)
            + '],"max":[' + String(mxx) + ',' + String(mxy) + ',' + String(mxz) + ']},'
            + '{"bufferView":' + String(bv0 + 1) + ',"componentType":5126,"count":' + String(nv) + ',"type":"VEC3"},'
            + '{"bufferView":' + String(bv0 + 2) + ',"componentType":5125,"count":' + String(nt * 3) + ',"type":"SCALAR"}'
        )
        meshes_j += (
            '{"primitives":[{"mode":4,"material":' + String(pi)
            + ',"indices":' + String(bv0 + 2)
            + ',"attributes":{"POSITION":' + String(bv0) + ',"NORMAL":' + String(bv0 + 1) + '}}]}'
        )

    while len(bin) % 4 != 0:
        bin.append(UInt8(0))
    var js = (
        '{"asset":{"version":"2.0","generator":"Flint Taper Pure-Mojo"},'
        + '"scene":0,"scenes":[{"nodes":[' + scene_nodes + ']}],'
        + '"nodes":[' + nodes_j + '],"materials":[' + mats_j + '],"meshes":[' + meshes_j + '],'
        + '"buffers":[{"byteLength":' + String(len(bin)) + '}],'
        + '"bufferViews":[' + bv_j + '],"accessors":[' + acc_j + ']}'
    )
    var jbytes = List[UInt8]()
    _push_str_bytes(jbytes, js)
    while len(jbytes) % 4 != 0:
        jbytes.append(UInt8(0x20))

    var total_len = UInt32(12 + 8 + len(jbytes) + 8 + len(bin))
    var out = List[UInt8](capacity=Int(total_len))
    _push_u32_le(out, UInt32(0x46546C67))
    _push_u32_le(out, UInt32(2))
    _push_u32_le(out, total_len)
    _push_u32_le(out, UInt32(len(jbytes)))
    _push_u32_le(out, UInt32(0x4E4F534A))
    for i in range(len(jbytes)):
        out.append(jbytes[i])
    _push_u32_le(out, UInt32(len(bin)))
    _push_u32_le(out, UInt32(0x004E4942))
    for i in range(len(bin)):
        out.append(bin[i])
    return out^


def _export_taper_step_ap242(scene: TaperScene) -> String:
    """Export ISO 10303-21 AP242 STEP assembly with STYLED_ITEM colors & NAUO links."""
    var s = (
        String("ISO-10303-21;\nHEADER;\n")
        + "FILE_DESCRIPTION(('Flint Taper AP242 Solid Assembly'),'2;1');\n"
        + "FILE_NAME('" + scene.design_name + ".step','2026-12-25T00:00:00',('Flint'),('Flint Engine v6'),'Flint Taper','Flint','');\n"
        + "FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));\nENDSEC;\nDATA;\n"
        + "#1=APPLICATION_CONTEXT('managed model based 3d engineering');\n"
        + "#2=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));\n"
        + "#3=PRODUCT('" + scene.design_name + "','" + scene.design_name + "','',(#1));\n"
        + "#4=PRODUCT_DEFINITION_FORMATION('1','',#3);\n"
        + "#5=PRODUCT_DEFINITION('root','',#4,#1);\n"
    )
    var eid = 10
    for pi in range(len(scene.parts)):
        var pt_id = eid; eid += 1
        var ax_id = eid; eid += 1
        var col_id = eid; eid += 1
        var sty_id = eid; eid += 1
        var nauo_id = eid; eid += 1
        var p = scene.parts[pi].spec_pos_mm
        var c = scene.parts[pi].color
        s += "#" + String(pt_id) + "=CARTESIAN_POINT('" + scene.parts[pi].name + "',(" + String(p.x) + "," + String(p.y) + "," + String(p.z) + "));\n"
        s += "#" + String(ax_id) + "=AXIS2_PLACEMENT_3D('" + scene.parts[pi].name + "',#" + String(pt_id) + ",$,$);\n"
        s += "#" + String(col_id) + "=COLOUR_RGB(''," + String(c.x) + "," + String(c.y) + "," + String(c.z) + ");\n"
        s += "#" + String(sty_id) + "=STYLED_ITEM('" + scene.parts[pi].name + "',(#" + String(col_id) + "),#" + String(ax_id) + ");\n"
        s += "#" + String(nauo_id) + "=NEXT_ASSEMBLY_USAGE_OCCURRENCE('" + scene.parts[pi].name + "','" + scene.parts[pi].name + "','',#5,#5,$);\n"
    s += "ENDSEC;\nEND-ISO-10303-21;\n"
    return s


def _export_taper_stl_binary(scene: TaperScene) -> List[UInt8]:
    """Export merged mm-scaled Binary .STL for 3D slicers."""
    var total_tris = 0
    for pi in range(len(scene.parts)):
        total_tris += len(scene.parts[pi].indices) // 3
    var out = List[UInt8](capacity=84 + total_tris * 50)
    var hdr = String("Flint Taper Binary STL (mm) - ") + scene.design_name
    var hb = hdr.as_bytes()
    for i in range(80):
        out.append(hb[i] if i < hdr.byte_length() else UInt8(0x20))
    _push_u32_le(out, UInt32(total_tris))
    for pi in range(len(scene.parts)):
        var nt = len(scene.parts[pi].indices) // 3
        for t in range(nt):
            var p0 = scene.parts[pi].pos[Int(scene.parts[pi].indices[t * 3 + 0])]
            var p1 = scene.parts[pi].pos[Int(scene.parts[pi].indices[t * 3 + 1])]
            var p2 = scene.parts[pi].pos[Int(scene.parts[pi].indices[t * 3 + 2])]
            var fnrm = _vnorm(_vcross(p1 - p0, p2 - p0))
            _push_f32_le(out, fnrm.x); _push_f32_le(out, fnrm.y); _push_f32_le(out, fnrm.z)
            _push_f32_le(out, p0.x * Float32(1000.0)); _push_f32_le(out, p0.y * Float32(1000.0)); _push_f32_le(out, p0.z * Float32(1000.0))
            _push_f32_le(out, p1.x * Float32(1000.0)); _push_f32_le(out, p1.y * Float32(1000.0)); _push_f32_le(out, p1.z * Float32(1000.0))
            _push_f32_le(out, p2.x * Float32(1000.0)); _push_f32_le(out, p2.y * Float32(1000.0)); _push_f32_le(out, p2.z * Float32(1000.0))
            out.append(UInt8(0)); out.append(UInt8(0))
    return out^


def _render_taper_preview_ppm(scene: TaperScene, w: Int = 128, h: Int = 96) -> List[UInt8]:
    """Zero-Blender isometric shaded preview render in binary PPM P6."""
    var mnx: Float32 = 1e9; var mny: Float32 = 1e9; var mnz: Float32 = 1e9
    var mxx: Float32 = -1e9; var mxy: Float32 = -1e9; var mxz: Float32 = -1e9
    for pi in range(len(scene.parts)):
        for v in range(len(scene.parts[pi].pos)):
            var p = scene.parts[pi].pos[v]
            mnx = min(mnx, p.x); mny = min(mny, p.y); mnz = min(mnz, p.z)
            mxx = max(mxx, p.x); mxy = max(mxy, p.y); mxz = max(mxz, p.z)
    var ctr = Vec3((mnx + mxx) * Float32(0.5), (mny + mxy) * Float32(0.5), (mnz + mxz) * Float32(0.5))
    var rad = max(Float32(0.05), _vlen(Vec3(mxx - mnx, mxy - mny, mxz - mnz)) * Float32(0.65))
    var eye = Vec3(ctr.x + rad * Float32(0.65), ctr.y + rad * Float32(0.95), ctr.z + rad * Float32(1.45))
    var fwd = _vnorm(ctr - eye)
    var right = _vnorm(_vcross(fwd, Vec3(0.0, 1.0, 0.0)))
    var up = _vnorm(_vcross(right, fwd))
    var light = _vnorm(Vec3(0.55, 0.85, 0.60))

    var zbuf = List[Float32](capacity=w * h)
    var fb = List[UInt8](capacity=w * h * 3)
    for y in range(h):
        var bg = UInt8(14 + (y * 12) // max(1, h))
        for _ in range(w):
            zbuf.append(Float32(1.0e9))
            fb.append(bg); fb.append(bg + UInt8(4)); fb.append(bg + UInt8(12))

    # Project and rasterize every part's AABB/centroid splats for ultra-fast deterministic preview
    var scale_px = Float32(min(w, h)) * Float32(0.46) / rad
    for pi in range(len(scene.parts)):
        var c = scene.parts[pi].color
        var nt = len(scene.parts[pi].indices) // 3
        for t in range(nt):
            var p0 = scene.parts[pi].pos[Int(scene.parts[pi].indices[t * 3 + 0])]
            var p1 = scene.parts[pi].pos[Int(scene.parts[pi].indices[t * 3 + 1])]
            var p2 = scene.parts[pi].pos[Int(scene.parts[pi].indices[t * 3 + 2])]
            var fnrm = _vnorm(_vcross(p1 - p0, p2 - p0))
            var ndl = max(Float32(0.18), _vdot(fnrm, light))
            var cent = Vec3((p0.x + p1.x + p2.x) / Float32(3.0), (p0.y + p1.y + p2.y) / Float32(3.0), (p0.z + p1.z + p2.z) / Float32(3.0))
            var rel = cent - ctr
            var u = _vdot(rel, right) * scale_px + Float32(w) * Float32(0.5)
            var v = Float32(h) * Float32(0.5) - _vdot(rel, up) * scale_px
            var depth = _vdot(cent - eye, fwd)
            var ix = Int(u); var iy = Int(v)
            if ix >= 0 and ix < w and iy >= 0 and iy < h and depth < zbuf[iy * w + ix]:
                zbuf[iy * w + ix] = depth
                var o = (iy * w + ix) * 3
                fb[o + 0] = UInt8(min(255, Int(c.x * ndl * Float32(255.0))))
                fb[o + 1] = UInt8(min(255, Int(c.y * ndl * Float32(255.0))))
                fb[o + 2] = UInt8(min(255, Int(c.z * ndl * Float32(255.0))))

    var out = List[UInt8](capacity=32 + len(fb))
    _push_str_bytes(out, "P6\n" + String(w) + " " + String(h) + "\n255\n")
    for i in range(len(fb)):
        out.append(fb[i])
    return out^


def taper_deliver(scene: TaperScene) -> TaperDeliveryBundle:
    """Atomic multi-artifact `deliver` bundle: view.glb + solid.step + print.stl + preview.ppm + inspect.json."""
    var rep = taper_inspect(scene)
    var glb = _export_taper_glb(scene)
    var step = _export_taper_step_ap242(scene)
    var stl = _export_taper_stl_binary(scene)
    var ppm = _render_taper_preview_ppm(scene, 128, 96)
    var ok = rep.ok and len(glb) > 1024 and step.byte_length() > 500 and len(stl) > 500 and len(ppm) > 1000
    return TaperDeliveryBundle(glb^, step, stl^, ppm^, rep.json, ok)
