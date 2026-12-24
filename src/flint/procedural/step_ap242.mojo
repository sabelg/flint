"""ISO 10303-21 Part-21 Streaming Lexer & STEP AP242 Trimmed NURBS + Styling + PMI (`flint.procedural.step_ap242`).

100% Pure Mojo 1.3 implementation:
  1. Streaming ISO 10303-21 Part-21 Lexer (`StepLexer`, `StepEntity`, `StepArgNode`):
     - Multi-line entities spanning arbitrary lines up to `;`.
     - `/* ... */` block comments anywhere (including inside argument lists & multi-line).
     - Escaped `'...'` string literals (`''` -> `'`).
     - Arbitrarily nested tuple/list arguments `((#1, #2), (0.0, 1.0))` & typed values `LENGTH_MEASURE(0.05)`.
     - Complex entities `#id = (TYPE_A(...) TYPE_B(...));`.
     - 15-significant-digit `Float64` formatting (`format_step_f64`) & exact parsing (`parse_step_f64`).
  2. AP242 Trimmed NURBS + Styling + PMI Round-Trip (`export_ap242_step`, `import_ap242_step`):
     - Schema: `AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF`.
     - Surfaces: `B_SPLINE_SURFACE_WITH_KNOTS`, complex `RATIONAL_B_SPLINE_SURFACE`, `PLANE`,
       `CYLINDRICAL_SURFACE`, `CONICAL_SURFACE`, `SPHERICAL_SURFACE`.
     - Trim topology: `PCURVE`, `DEFINITIONAL_REPRESENTATION`, `SURFACE_CURVE`, `SEAM_CURVE`,
       1-edge closed circular loops, 2-edge loops, `EDGE_CURVE`, `ORIENTED_EDGE`, `EDGE_LOOP`,
       `FACE_OUTER_BOUND`, `FACE_BOUND`, `ADVANCED_FACE`.
     - Styling: `STYLED_ITEM` -> `PRESENTATION_STYLE_ASSIGNMENT` -> `SURFACE_STYLE_USAGE` ->
       `SURFACE_SIDE_STYLE` -> `SURFACE_STYLE_FILL_AREA` -> `FILL_AREA_STYLE` ->
       `FILL_AREA_STYLE_COLOUR` -> `COLOUR_RGB`.
     - Semantic PMI: `DIMENSIONAL_SIZE`, `FLATNESS_TOLERANCE`, `POSITION_TOLERANCE`, `DATUM_FEATURE`.
"""

from std.collections import Dict, List
from std.math import abs, atan2, min, round, sqrt

from flint.procedural.brep import (
    SURFACE_CONE,
    SURFACE_CYLINDER,
    SURFACE_PLANE,
    SURFACE_SPHERE,
    SURFACE_TORUS,
    NurbsCurve,
    NurbsSurface,
    Vec3d,
)
from flint.procedural.brep_boolean_v6 import TrimmedBRepSolid
from flint.procedural.geom_kernel import (
    GEOM_TAU,
    AnalyticSurf3D,
    CoEdge,
    Frame3d,
    NurbsCurve2D,
    NurbsCurve3D,
    NurbsSurface3D,
    PCurve2D,
    TrimmedFace,
    UVLoop,
    Vec2d,
    Vec4d,
    vec3d_dist,
)

# StepArgNode kinds
comptime STEP_ARG_UNSET: Int = 0    # $
comptime STEP_ARG_DERIVED: Int = 1  # *
comptime STEP_ARG_REF: Int = 2      # #123
comptime STEP_ARG_INT: Int = 3
comptime STEP_ARG_FLOAT: Int = 4
comptime STEP_ARG_STRING: Int = 5
comptime STEP_ARG_ENUM: Int = 6     # .T., .F., .UNSPECIFIED.
comptime STEP_ARG_LIST: Int = 7     # (...)
comptime STEP_ARG_TYPED: Int = 8    # LENGTH_MEASURE(0.05)

# AP242 surface kinds
comptime AP242_SURF_PLANE: Int = 0
comptime AP242_SURF_CYLINDER: Int = 1
comptime AP242_SURF_NURBS: Int = 2
comptime AP242_SURF_CONE: Int = 3
comptime AP242_SURF_SPHERE: Int = 4
comptime AP242_SURF_TORUS: Int = 5

# AP242 3D edge curve kinds
comptime AP242_CURVE_LINE: Int = 0
comptime AP242_CURVE_CIRCLE: Int = 1
comptime AP242_CURVE_BSPLINE: Int = 2

# AP242 2D pcurve kinds
comptime AP242_PCURVE_LINE: Int = 0
comptime AP242_PCURVE_CIRCLE: Int = 1
comptime AP242_PCURVE_BSPLINE: Int = 2

# AP242 PMI kinds
comptime AP242_PMI_DIMENSIONAL_SIZE: Int = 0
comptime AP242_PMI_FLATNESS: Int = 1
comptime AP242_PMI_POSITION: Int = 2
comptime AP242_PMI_DATUM: Int = 3


# ============================================================================
# 15-Significant-Digit Float64 Formatting & Exact Parsing
# ============================================================================


def _pow10_f64(exp: Int) -> Float64:
    """Compute exact 10^exp for |exp| <= 300 via binary exponentiation."""
    if exp == 0:
        return 1.0
    var neg = exp < 0
    var e = -exp if neg else exp
    var res = 1.0
    var base = 10.0
    while e > 0:
        if (e & 1) != 0:
            res *= base
        base *= base
        e >>= 1
    if neg:
        return 1.0 / res
    return res


def format_step_f64(v: Float64) -> String:
    """Format `Float64` with 15 significant digits for ISO 10303-21 Part-21 output."""
    if v == 0.0:
        return "0.0"
    var neg = v < 0.0
    var a = -v if neg else v
    if a < 1.0e-300:
        return "0.0"

    # Determine base-10 exponent `exp10` such that 1.0 <= a * 10^(-exp10) < 10.0
    var exp10 = 0
    var m = a
    if m >= 10.0:
        if m >= 1.0e128:
            m *= 1.0e-128; exp10 += 128
        if m >= 1.0e64:
            m *= 1.0e-64; exp10 += 64
        if m >= 1.0e32:
            m *= 1.0e-32; exp10 += 32
        if m >= 1.0e16:
            m *= 1.0e-16; exp10 += 16
        if m >= 1.0e8:
            m *= 1.0e-8; exp10 += 8
        if m >= 1.0e4:
            m *= 1.0e-4; exp10 += 4
        if m >= 1.0e2:
            m *= 1.0e-2; exp10 += 2
        if m >= 10.0:
            m *= 0.1; exp10 += 1
    elif m < 1.0:
        if m < 1.0e-128:
            m *= 1.0e128; exp10 -= 128
        if m < 1.0e-64:
            m *= 1.0e64; exp10 -= 64
        if m < 1.0e-32:
            m *= 1.0e32; exp10 -= 32
        if m < 1.0e-16:
            m *= 1.0e16; exp10 -= 16
        if m < 1.0e-8:
            m *= 1.0e8; exp10 -= 8
        if m < 1.0e-4:
            m *= 1.0e4; exp10 -= 4
        if m < 1.0e-2:
            m *= 1.0e2; exp10 -= 2
        if m < 1.0:
            m *= 10.0; exp10 -= 1

    # Recompute mantissa cleanly from `a` to minimize rounding drift
    m = a * _pow10_f64(-exp10)
    while m >= 10.0:
        m *= 0.1
        exp10 += 1
    while m < 1.0:
        m *= 10.0
        exp10 -= 1

    var scaled = Int64(round(m * 1.0e14))
    if scaled >= Int64(1000000000000000):
        scaled //= Int64(10)
        exp10 += 1

    # Extract 15 digits
    var d_str = String(scaled)
    while d_str.byte_length() < 15:
        var padded = "0" + d_str
        d_str = padded^

    # Trim trailing zeros
    var sig_len = d_str.byte_length()
    while sig_len > 1 and d_str.as_bytes()[sig_len - 1] == UInt8(ord("0")):
        sig_len -= 1

    var prefix = "-" if neg else ""
    var sig = String(d_str[byte=0:sig_len])

    # Fixed decimal for moderate exponents, scientific notation otherwise
    if exp10 >= -4 and exp10 <= 9:
        if exp10 < 0:
            var res = prefix + "0."
            for _ in range(-exp10 - 1):
                res += "0"
            res += sig
            return res^
        else:
            var int_digits = exp10 + 1
            if int_digits >= sig_len:
                var res = prefix + sig
                for _ in range(int_digits - sig_len):
                    res += "0"
                res += ".0"
                return res^
            else:
                var whole = String(sig[byte=0:int_digits])
                var frac = String(sig[byte=int_digits:sig_len])
                return prefix + whole + "." + frac

    # Scientific notation: d0.d1...E+exp
    var lead = String(sig[byte=0:1])
    var frac = String(sig[byte=1:sig_len]) if sig_len > 1 else String("0")
    var e_sign = "+" if exp10 >= 0 else "-"
    var e_abs = exp10 if exp10 >= 0 else -exp10
    return prefix + lead + "." + frac + "E" + e_sign + String(e_abs)


def parse_step_f64(s: String) -> Float64:
    """Parse ISO 10303-21 integer/float/scientific numeric literal to `Float64`."""
    var n = s.byte_length()
    if n == 0:
        return 0.0
    var bytes = s.as_bytes()
    var i = 0
    while i < n and (bytes[i] == UInt8(ord(" ")) or bytes[i] == UInt8(ord("\t"))):
        i += 1
    var neg = False
    if i < n and (bytes[i] == UInt8(ord("-")) or bytes[i] == UInt8(ord("+"))):
        neg = bytes[i] == UInt8(ord("-"))
        i += 1

    var mantissa: Float64 = 0.0
    var frac_digits = 0
    var seen_dot = False
    var sig_count = 0
    while i < n:
        var b = bytes[i]
        if b >= UInt8(ord("0")) and b <= UInt8(ord("9")):
            var d = Float64(Int(b - UInt8(ord("0"))))
            if sig_count < 18:
                mantissa = mantissa * 10.0 + d
                if seen_dot:
                    frac_digits += 1
                if mantissa > 0.0 or seen_dot:
                    sig_count += 1
            else:
                if not seen_dot:
                    frac_digits -= 1
            i += 1
        elif b == UInt8(ord(".")) and not seen_dot:
            seen_dot = True
            i += 1
        else:
            break

    var exp_val = 0
    if i < n and (bytes[i] == UInt8(ord("E")) or bytes[i] == UInt8(ord("e"))):
        i += 1
        var e_neg = False
        if i < n and (bytes[i] == UInt8(ord("-")) or bytes[i] == UInt8(ord("+"))):
            e_neg = bytes[i] == UInt8(ord("-"))
            i += 1
        while i < n:
            var b = bytes[i]
            if b >= UInt8(ord("0")) and b <= UInt8(ord("9")):
                exp_val = exp_val * 10 + Int(b - UInt8(ord("0")))
                i += 1
            else:
                break
        if e_neg:
            exp_val = -exp_val

    var total_exp = exp_val - frac_digits
    var result = mantissa * _pow10_f64(total_exp)
    return -result if neg else result


def _parse_step_int(s: String) -> Int:
    var n = s.byte_length()
    if n == 0:
        return 0
    var bytes = s.as_bytes()
    var i = 0
    var neg = False
    if bytes[i] == UInt8(ord("-")) or bytes[i] == UInt8(ord("+")):
        neg = bytes[i] == UInt8(ord("-"))
        i += 1
    var acc = 0
    while i < n:
        var b = bytes[i]
        if b >= UInt8(ord("0")) and b <= UInt8(ord("9")):
            acc = acc * 10 + Int(b - UInt8(ord("0")))
        i += 1
    return -acc if neg else acc


def _escape_step_string(s: String) -> String:
    """Escape `'` as `''` for ISO 10303-21 Part-21 string literals."""
    var res = String("'")
    var bytes = s.as_bytes()
    for i in range(len(bytes)):
        if bytes[i] == UInt8(ord("'")):
            res += "''"
        else:
            res += String(s[byte=i:i + 1])
    res += "'"
    return res^


# ============================================================================
# 1. Streaming ISO 10303-21 Part-21 Lexer & AST (`StepLexer`, `StepEntity`)
# ============================================================================


struct StepArgNode(Copyable, Movable):
    """Flat-arena AST node for STEP entity arguments (supports arbitrarily nested tuples)."""
    var kind: Int
    var text: String
    var int_val: Int
    var float_val: Float64
    var children: List[Int]

    def __init__(out self, kind: Int = STEP_ARG_UNSET):
        self.kind = kind
        self.text = ""
        self.int_val = 0
        self.float_val = 0.0
        self.children = List[Int]()

    def __init__(out self, *, copy: Self):
        self.kind = copy.kind
        self.text = copy.text
        self.int_val = copy.int_val
        self.float_val = copy.float_val
        self.children = copy.children.copy()


struct StepSubEntity(Copyable, Movable):
    """Sub-component of a complex entity `#id = (TYPE_A(...) TYPE_B(...));`."""
    var type_name: String
    var arg_ids: List[Int]

    def __init__(out self, type_name: String = ""):
        self.type_name = type_name
        self.arg_ids = List[Int]()

    def __init__(out self, *, copy: Self):
        self.type_name = copy.type_name
        self.arg_ids = copy.arg_ids.copy()


struct StepEntity(Copyable, Movable):
    """Parsed ISO 10303-21 DATA entity (simple or complex) with flat argument node arena."""
    var id: Int
    var is_complex: Bool
    var type_name: String
    var arg_ids: List[Int]
    var sub_entities: List[StepSubEntity]
    var nodes: List[StepArgNode]

    def __init__(out self, id: Int = 0):
        self.id = id
        self.is_complex = False
        self.type_name = ""
        self.arg_ids = List[Int]()
        self.sub_entities = List[StepSubEntity]()
        self.nodes = List[StepArgNode]()

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.is_complex = copy.is_complex
        self.type_name = copy.type_name
        self.arg_ids = copy.arg_ids.copy()
        self.sub_entities = copy.sub_entities.copy()
        self.nodes = copy.nodes.copy()

    def has_sub_type(self, name: String) -> Bool:
        if not self.is_complex:
            return self.type_name == name
        for i in range(len(self.sub_entities)):
            if self.sub_entities[i].type_name == name:
                return True
        return False

    def find_sub_args(self, name: String) -> List[Int]:
        if not self.is_complex:
            if self.type_name == name:
                return self.arg_ids.copy()
            return List[Int]()
        for i in range(len(self.sub_entities)):
            if self.sub_entities[i].type_name == name:
                return self.sub_entities[i].arg_ids.copy()
        return List[Int]()

    def get_ref(self, node_id: Int) -> Int:
        if node_id < 0 or node_id >= len(self.nodes):
            return -1
        if self.nodes[node_id].kind == STEP_ARG_REF:
            return self.nodes[node_id].int_val
        return -1

    def get_int(self, node_id: Int) -> Int:
        if node_id < 0 or node_id >= len(self.nodes):
            return 0
        if self.nodes[node_id].kind == STEP_ARG_INT:
            return self.nodes[node_id].int_val
        if self.nodes[node_id].kind == STEP_ARG_FLOAT:
            return Int(round(self.nodes[node_id].float_val))
        return 0

    def get_float(self, node_id: Int) -> Float64:
        if node_id < 0 or node_id >= len(self.nodes):
            return 0.0
        var nd = self.nodes[node_id].kind
        if nd == STEP_ARG_FLOAT:
            return self.nodes[node_id].float_val
        if nd == STEP_ARG_INT:
            return Float64(self.nodes[node_id].int_val)
        if nd == STEP_ARG_TYPED and len(self.nodes[node_id].children) > 0:
            return self.get_float(self.nodes[node_id].children[0])
        return 0.0

    def get_str(self, node_id: Int) -> String:
        if node_id < 0 or node_id >= len(self.nodes):
            return ""
        return self.nodes[node_id].text

    def get_bool(self, node_id: Int) -> Bool:
        if node_id < 0 or node_id >= len(self.nodes):
            return False
        return self.nodes[node_id].text == "T" or self.nodes[node_id].text == ".T."


def _is_ws(b: UInt8) -> Bool:
    return b == UInt8(ord(" ")) or b == UInt8(ord("\t")) or b == UInt8(ord("\n")) or b == UInt8(ord("\r"))


def _is_ident_start(b: UInt8) -> Bool:
    return (
        (b >= UInt8(ord("A")) and b <= UInt8(ord("Z")))
        or (b >= UInt8(ord("a")) and b <= UInt8(ord("z")))
        or b == UInt8(ord("_"))
    )


def _is_ident_char(b: UInt8) -> Bool:
    return _is_ident_start(b) or (b >= UInt8(ord("0")) and b <= UInt8(ord("9")))


def _to_upper_ascii(s: String) -> String:
    var bytes = s.as_bytes()
    var res = String("")
    for i in range(len(bytes)):
        var b = bytes[i]
        if b >= UInt8(ord("a")) and b <= UInt8(ord("z")):
            res += chr(Int(b) - 32)
        else:
            res += String(s[byte=i:i + 1])
    return res^


struct StepLexer(Copyable, Movable):
    """Streaming ISO 10303-21 Part-21 Lexer handling comments, multi-line & complex entities."""
    var src: String
    var pos: Int
    var length: Int
    var schema_name: String

    def __init__(out self, src: String):
        self.src = src
        self.pos = 0
        self.length = src.byte_length()
        self.schema_name = ""

    def __init__(out self, *, copy: Self):
        self.src = copy.src
        self.pos = copy.pos
        self.length = copy.length
        self.schema_name = copy.schema_name

    def _skip_ws_and_comments(mut self):
        var bytes = self.src.as_bytes()
        while self.pos < self.length:
            var b = bytes[self.pos]
            if _is_ws(b):
                self.pos += 1
            elif (
                b == UInt8(ord("/"))
                and self.pos + 1 < self.length
                and bytes[self.pos + 1] == UInt8(ord("*"))
            ):
                self.pos += 2
                while self.pos + 1 < self.length:
                    if bytes[self.pos] == UInt8(ord("*")) and bytes[self.pos + 1] == UInt8(ord("/")):
                        self.pos += 2
                        break
                    self.pos += 1
                else:
                    self.pos = self.length
            else:
                break

    def _read_ident(mut self) -> String:
        var start = self.pos
        var bytes = self.src.as_bytes()
        while self.pos < self.length and _is_ident_char(bytes[self.pos]):
            self.pos += 1
        return _to_upper_ascii(String(self.src[byte=start:self.pos]))

    def _read_string(mut self) -> String:
        """Read `'...'` string literal, unescaping `''` -> `'`."""
        var bytes = self.src.as_bytes()
        if self.pos < self.length and bytes[self.pos] == UInt8(ord("'")):
            self.pos += 1
        var res = String("")
        while self.pos < self.length:
            if bytes[self.pos] == UInt8(ord("'")):
                if self.pos + 1 < self.length and bytes[self.pos + 1] == UInt8(ord("'")):
                    res += "'"
                    self.pos += 2
                else:
                    self.pos += 1
                    break
            else:
                var seg_start = self.pos
                while self.pos < self.length and bytes[self.pos] != UInt8(ord("'")):
                    self.pos += 1
                res += String(self.src[byte=seg_start:self.pos])
        return res^

    def _peek(self) -> UInt8:
        return self.src.as_bytes()[self.pos]

    def _parse_arg(mut self, mut ent: StepEntity) -> Int:
        self._skip_ws_and_comments()
        if self.pos >= self.length:
            var idx = len(ent.nodes)
            ent.nodes.append(StepArgNode(STEP_ARG_UNSET))
            return idx

        var b = self._peek()

        # List / nested tuple: (...)
        if b == UInt8(ord("(")):
            self.pos += 1
            var list_idx = len(ent.nodes)
            ent.nodes.append(StepArgNode(STEP_ARG_LIST))
            var kids = List[Int]()
            self._skip_ws_and_comments()
            if self.pos < self.length and self._peek() == UInt8(ord(")")):
                self.pos += 1
                ent.nodes[list_idx].children = kids^
                return list_idx
            while self.pos < self.length:
                var child_id = self._parse_arg(ent)
                kids.append(child_id)
                self._skip_ws_and_comments()
                if self.pos < self.length and self._peek() == UInt8(ord(",")):
                    self.pos += 1
                elif self.pos < self.length and self._peek() == UInt8(ord(")")):
                    self.pos += 1
                    break
                else:
                    break
            ent.nodes[list_idx].children = kids^
            return list_idx

        # Unset `$`
        if b == UInt8(ord("$")):
            self.pos += 1
            var idx = len(ent.nodes)
            ent.nodes.append(StepArgNode(STEP_ARG_UNSET))
            return idx

        # Derived `*`
        if b == UInt8(ord("*")):
            self.pos += 1
            var idx = len(ent.nodes)
            ent.nodes.append(StepArgNode(STEP_ARG_DERIVED))
            return idx

        # Entity reference `#123`
        if b == UInt8(ord("#")):
            self.pos += 1
            var start = self.pos
            while self.pos < self.length and self._peek() >= UInt8(ord("0")) and self._peek() <= UInt8(ord("9")):
                self.pos += 1
            var nd = StepArgNode(STEP_ARG_REF)
            nd.int_val = _parse_step_int(String(self.src[byte=start:self.pos]))
            var idx = len(ent.nodes)
            ent.nodes.append(nd^)
            return idx

        # String literal `'...'`
        if b == UInt8(ord("'")):
            var s = self._read_string()
            var nd = StepArgNode(STEP_ARG_STRING)
            nd.text = s
            var idx = len(ent.nodes)
            ent.nodes.append(nd^)
            return idx

        # Enum `.T.` / `.UNSPECIFIED.`
        if b == UInt8(ord(".")):
            self.pos += 1
            var start = self.pos
            while self.pos < self.length and self._peek() != UInt8(ord(".")):
                self.pos += 1
            var enum_txt = _to_upper_ascii(String(self.src[byte=start:self.pos]))
            if self.pos < self.length and self._peek() == UInt8(ord(".")):
                self.pos += 1
            var nd = StepArgNode(STEP_ARG_ENUM)
            nd.text = enum_txt
            var idx = len(ent.nodes)
            ent.nodes.append(nd^)
            return idx

        # Typed value: e.g. `LENGTH_MEASURE(0.05)`
        if _is_ident_start(b):
            var tname = self._read_ident()
            self._skip_ws_and_comments()
            var nd_idx = len(ent.nodes)
            var nd = StepArgNode(STEP_ARG_TYPED)
            nd.text = tname
            ent.nodes.append(nd^)
            if self.pos < self.length and self._peek() == UInt8(ord("(")):
                self.pos += 1
                var kids = List[Int]()
                self._skip_ws_and_comments()
                if self.pos < self.length and self._peek() == UInt8(ord(")")):
                    self.pos += 1
                else:
                    while self.pos < self.length:
                        kids.append(self._parse_arg(ent))
                        self._skip_ws_and_comments()
                        if self.pos < self.length and self._peek() == UInt8(ord(",")):
                            self.pos += 1
                        elif self.pos < self.length and self._peek() == UInt8(ord(")")):
                            self.pos += 1
                            break
                        else:
                            break
                ent.nodes[nd_idx].children = kids^
            return nd_idx

        # Numeric literal (int or float)
        var start = self.pos
        var is_float = False
        if b == UInt8(ord("-")) or b == UInt8(ord("+")):
            self.pos += 1
        while self.pos < self.length:
            var cb = self._peek()
            if cb >= UInt8(ord("0")) and cb <= UInt8(ord("9")):
                self.pos += 1
            elif cb == UInt8(ord(".")):
                is_float = True
                self.pos += 1
            elif cb == UInt8(ord("E")) or cb == UInt8(ord("e")):
                is_float = True
                self.pos += 1
                if self.pos < self.length and (self._peek() == UInt8(ord("+")) or self._peek() == UInt8(ord("-"))):
                    self.pos += 1
            else:
                break
        var tok = String(self.src[byte=start:self.pos])
        var idx = len(ent.nodes)
        if is_float:
            var nd = StepArgNode(STEP_ARG_FLOAT)
            nd.float_val = parse_step_f64(tok)
            nd.text = tok
            ent.nodes.append(nd^)
        else:
            var nd = StepArgNode(STEP_ARG_INT)
            nd.int_val = _parse_step_int(tok)
            nd.float_val = Float64(nd.int_val)
            nd.text = tok
            ent.nodes.append(nd^)
        return idx

    def _parse_arg_list(mut self, mut ent: StepEntity) -> List[Int]:
        var res = List[Int]()
        self._skip_ws_and_comments()
        if self.pos >= self.length or self._peek() != UInt8(ord("(")):
            return res^
        self.pos += 1
        self._skip_ws_and_comments()
        if self.pos < self.length and self._peek() == UInt8(ord(")")):
            self.pos += 1
            return res^
        while self.pos < self.length:
            res.append(self._parse_arg(ent))
            self._skip_ws_and_comments()
            if self.pos < self.length and self._peek() == UInt8(ord(",")):
                self.pos += 1
            elif self.pos < self.length and self._peek() == UInt8(ord(")")):
                self.pos += 1
                break
            else:
                break
        return res^

    def parse_all(mut self) -> List[StepEntity]:
        """Stream-parse HEADER schema & all DATA entities from ISO 10303-21 Part-21 text."""
        var entities = List[StepEntity]()
        var in_data = False

        while self.pos < self.length:
            self._skip_ws_and_comments()
            if self.pos >= self.length:
                break

            var b = self._peek()
            if not in_data:
                if _is_ident_start(b):
                    var kw = self._read_ident()
                    if kw == "FILE_SCHEMA":
                        var dummy = StepEntity(0)
                        var args = self._parse_arg_list(dummy)
                        if len(args) > 0:
                            var n0 = args[0]
                            if dummy.nodes[n0].kind == STEP_ARG_LIST and len(dummy.nodes[n0].children) > 0:
                                self.schema_name = dummy.get_str(dummy.nodes[n0].children[0])
                            elif dummy.nodes[n0].kind == STEP_ARG_STRING:
                                self.schema_name = dummy.get_str(n0)
                        self._skip_to_semicolon()
                    elif kw == "DATA":
                        self._skip_to_semicolon()
                        in_data = True
                    else:
                        self._skip_to_semicolon()
                else:
                    self.pos += 1
                continue

            # In DATA section
            if b == UInt8(ord("#")):
                self.pos += 1
                var id_start = self.pos
                while self.pos < self.length and self._peek() >= UInt8(ord("0")) and self._peek() <= UInt8(ord("9")):
                    self.pos += 1
                var eid = _parse_step_int(String(self.src[byte=id_start:self.pos]))
                self._skip_ws_and_comments()
                if self.pos < self.length and self._peek() == UInt8(ord("=")):
                    self.pos += 1
                self._skip_ws_and_comments()

                var ent = StepEntity(eid)
                if self.pos < self.length and self._peek() == UInt8(ord("(")):
                    # Complex entity: #id = (TYPE_A(...) TYPE_B(...));
                    ent.is_complex = True
                    self.pos += 1
                    while self.pos < self.length:
                        self._skip_ws_and_comments()
                        if self.pos >= self.length:
                            break
                        if self._peek() == UInt8(ord(")")):
                            self.pos += 1
                            break
                        if _is_ident_start(self._peek()):
                            var sub_name = self._read_ident()
                            var sub_args = self._parse_arg_list(ent)
                            var sub = StepSubEntity(sub_name)
                            sub.arg_ids = sub_args^
                            ent.sub_entities.append(sub^)
                        else:
                            self.pos += 1
                    if len(ent.sub_entities) > 0:
                        ent.type_name = ent.sub_entities[0].type_name
                elif self.pos < self.length and _is_ident_start(self._peek()):
                    ent.is_complex = False
                    ent.type_name = self._read_ident()
                    ent.arg_ids = self._parse_arg_list(ent)

                self._skip_to_semicolon()
                entities.append(ent^)
            elif _is_ident_start(b):
                var kw = self._read_ident()
                if kw == "ENDSEC":
                    in_data = False
                self._skip_to_semicolon()
            else:
                self.pos += 1

        return entities^

    def _skip_to_semicolon(mut self):
        while self.pos < self.length:
            self._skip_ws_and_comments()
            if self.pos >= self.length:
                break
            var b = self._peek()
            if b == UInt8(ord("'")):
                _ = self._read_string()
            elif b == UInt8(ord(";")):
                self.pos += 1
                return
            else:
                self.pos += 1


# ============================================================================
# 2. AP242 Trimmed NURBS + Styling + PMI Data Model
# ============================================================================


@fieldwise_init
struct Ap242Vec2d(Copyable, ImplicitlyCopyable, Movable):
    var u: Float64
    var v: Float64


struct Ap242PCurve(Copyable, Movable):
    """2D parameter-space trim curve (`PCURVE` + `DEFINITIONAL_REPRESENTATION`)."""
    var kind: Int  # AP242_PCURVE_LINE / CIRCLE / BSPLINE
    var p0: Ap242Vec2d
    var p1: Ap242Vec2d
    var radius: Float64
    var degree: Int
    var ctrl_pts: List[Ap242Vec2d]
    var weights: List[Float64]
    var knots: List[Float64]

    def __init__(out self, kind: Int = AP242_PCURVE_LINE):
        self.kind = kind
        self.p0 = Ap242Vec2d(0.0, 0.0)
        self.p1 = Ap242Vec2d(1.0, 0.0)
        self.radius = 0.0
        self.degree = 1
        self.ctrl_pts = List[Ap242Vec2d]()
        self.weights = List[Float64]()
        self.knots = List[Float64]()

    def __init__(out self, *, copy: Self):
        self.kind = copy.kind
        self.p0 = copy.p0
        self.p1 = copy.p1
        self.radius = copy.radius
        self.degree = copy.degree
        self.ctrl_pts = copy.ctrl_pts.copy()
        self.weights = copy.weights.copy()
        self.knots = copy.knots.copy()

    @staticmethod
    def line(u0: Float64, v0: Float64, u1: Float64, v1: Float64) -> Self:
        var pc = Self(AP242_PCURVE_LINE)
        pc.p0 = Ap242Vec2d(u0, v0)
        pc.p1 = Ap242Vec2d(u1, v1)
        return pc^

    @staticmethod
    def circle(cu: Float64, cv: Float64, r: Float64) -> Self:
        var pc = Self(AP242_PCURVE_CIRCLE)
        pc.p0 = Ap242Vec2d(cu, cv)
        pc.radius = r
        return pc^


struct Ap242Edge(Copyable, Movable):
    """3D trimmed B-Rep edge (`EDGE_CURVE`, optional `SURFACE_CURVE` / `SEAM_CURVE` + `PCURVE`s)."""
    var curve_kind: Int  # AP242_CURVE_LINE / CIRCLE / BSPLINE
    var start_pt: Vec3d
    var end_pt: Vec3d
    var center: Vec3d
    var axis: Vec3d
    var ref_dir: Vec3d
    var radius: Float64
    var bspline: NurbsCurve
    var same_sense: Bool
    var orientation: Bool
    var is_seam: Bool
    var pcurves: List[Ap242PCurve]

    def __init__(out self, curve_kind: Int = AP242_CURVE_LINE):
        self.curve_kind = curve_kind
        self.start_pt = Vec3d(0.0, 0.0, 0.0)
        self.end_pt = Vec3d(1.0, 0.0, 0.0)
        self.center = Vec3d(0.0, 0.0, 0.0)
        self.axis = Vec3d(0.0, 0.0, 1.0)
        self.ref_dir = Vec3d(1.0, 0.0, 0.0)
        self.radius = 0.0
        self.bspline = NurbsCurve(3)
        self.same_sense = True
        self.orientation = True
        self.is_seam = False
        self.pcurves = List[Ap242PCurve]()

    def __init__(out self, *, copy: Self):
        self.curve_kind = copy.curve_kind
        self.start_pt = copy.start_pt
        self.end_pt = copy.end_pt
        self.center = copy.center
        self.axis = copy.axis
        self.ref_dir = copy.ref_dir
        self.radius = copy.radius
        self.bspline = copy.bspline.copy()
        self.same_sense = copy.same_sense
        self.orientation = copy.orientation
        self.is_seam = copy.is_seam
        self.pcurves = copy.pcurves.copy()

    @staticmethod
    def line(a: Vec3d, b: Vec3d) -> Self:
        var e = Self(AP242_CURVE_LINE)
        e.start_pt = a
        e.end_pt = b
        return e^

    @staticmethod
    def closed_circle(center: Vec3d, axis: Vec3d, ref_dir: Vec3d, radius: Float64) -> Self:
        var e = Self(AP242_CURVE_CIRCLE)
        e.center = center
        e.axis = axis
        e.ref_dir = ref_dir
        e.radius = radius
        var v = Vec3d(center.x + ref_dir.x * radius, center.y + ref_dir.y * radius, center.z + ref_dir.z * radius)
        e.start_pt = v
        e.end_pt = v
        return e^

    @staticmethod
    def arc(a: Vec3d, b: Vec3d, center: Vec3d, axis: Vec3d, ref_dir: Vec3d, radius: Float64) -> Self:
        var e = Self(AP242_CURVE_CIRCLE)
        e.start_pt = a
        e.end_pt = b
        e.center = center
        e.axis = axis
        e.ref_dir = ref_dir
        e.radius = radius
        return e^


struct Ap242Loop(Copyable, Movable):
    """Trim loop (`FACE_OUTER_BOUND` or `FACE_BOUND` -> `EDGE_LOOP`), supporting 1-edge & 2-edge loops."""
    var is_outer: Bool
    var orientation: Bool
    var edges: List[Ap242Edge]

    def __init__(out self, is_outer: Bool = True, orientation: Bool = True):
        self.is_outer = is_outer
        self.orientation = orientation
        self.edges = List[Ap242Edge]()

    def __init__(out self, *, copy: Self):
        self.is_outer = copy.is_outer
        self.orientation = copy.orientation
        self.edges = copy.edges.copy()


@fieldwise_init
struct Ap242Color(Copyable, ImplicitlyCopyable, Movable):
    """RGB surface colour (`COLOUR_RGB`)."""
    var r: Float64
    var g: Float64
    var b: Float64
    var valid: Bool


struct Ap242Face(Copyable, Movable):
    """AP242 trimmed face with analytic or rational NURBS carrier, trim loops, and optional RGB style."""
    var name: String
    var surface_kind: Int  # AP242_SURF_PLANE / CYLINDER / NURBS / CONE / SPHERE / TORUS
    var origin: Vec3d
    var axis: Vec3d
    var ref_dir: Vec3d
    var radius: Float64
    var semi_angle: Float64
    var minor_radius: Float64
    var nurbs: NurbsSurface
    var same_sense: Bool
    var loops: List[Ap242Loop]
    var color: Ap242Color

    def __init__(out self, name: String = "face", surface_kind: Int = AP242_SURF_PLANE):
        self.name = name
        self.surface_kind = surface_kind
        self.origin = Vec3d(0.0, 0.0, 0.0)
        self.axis = Vec3d(0.0, 0.0, 1.0)
        self.ref_dir = Vec3d(1.0, 0.0, 0.0)
        self.radius = 0.0
        self.semi_angle = 0.0
        self.minor_radius = 0.0
        self.nurbs = NurbsSurface(3, 3)
        self.same_sense = True
        self.loops = List[Ap242Loop]()
        self.color = Ap242Color(0.0, 0.0, 0.0, False)

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.surface_kind = copy.surface_kind
        self.origin = copy.origin
        self.axis = copy.axis
        self.ref_dir = copy.ref_dir
        self.radius = copy.radius
        self.semi_angle = copy.semi_angle
        self.minor_radius = copy.minor_radius
        self.nurbs = copy.nurbs.copy()
        self.same_sense = copy.same_sense
        self.loops = copy.loops.copy()
        self.color = copy.color


struct Ap242Pmi(Copyable, Movable):
    """Semantic PMI annotation (`DIMENSIONAL_SIZE`, `FLATNESS_TOLERANCE`, `POSITION_TOLERANCE`, `DATUM_FEATURE`)."""
    var kind: Int
    var name: String
    var target_name: String
    var value: Float64
    var datum_label: String

    def __init__(
        out self,
        kind: Int = AP242_PMI_DIMENSIONAL_SIZE,
        name: String = "",
        target_name: String = "",
        value: Float64 = 0.0,
        datum_label: String = "",
    ):
        self.kind = kind
        self.name = name
        self.target_name = target_name
        self.value = value
        self.datum_label = datum_label

    def __init__(out self, *, copy: Self):
        self.kind = copy.kind
        self.name = copy.name
        self.target_name = copy.target_name
        self.value = copy.value
        self.datum_label = copy.datum_label


struct Ap242Model(Copyable, Movable):
    """Complete AP242 CAD part with trimmed NURBS/analytic faces, RGB styles, and semantic PMI."""
    var product_name: String
    var schema_name: String
    var is_closed_shell: Bool
    var faces: List[Ap242Face]
    var pmis: List[Ap242Pmi]

    def __init__(out self, product_name: String = "FlintAP242Part"):
        self.product_name = product_name
        self.schema_name = "AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF"
        self.is_closed_shell = False
        self.faces = List[Ap242Face]()
        self.pmis = List[Ap242Pmi]()

    def __init__(out self, *, copy: Self):
        self.product_name = copy.product_name
        self.schema_name = copy.schema_name
        self.is_closed_shell = copy.is_closed_shell
        self.faces = copy.faces.copy()
        self.pmis = copy.pmis.copy()


# ============================================================================
# 3. AP242 STEP Exporter (`export_ap242_step`)
# ============================================================================


def _compress_knots(knots: List[Float64]) -> Tuple[List[Int], List[Float64]]:
    var mults = List[Int]()
    var uniq = List[Float64]()
    if len(knots) == 0:
        return (mults^, uniq^)
    var cur = knots[0]
    var cnt = 1
    for i in range(1, len(knots)):
        if abs(knots[i] - cur) <= 1.0e-12:
            cnt += 1
        else:
            mults.append(cnt)
            uniq.append(cur)
            cur = knots[i]
            cnt = 1
    mults.append(cnt)
    uniq.append(cur)
    return (mults^, uniq^)


def _expand_knots(mults: List[Int], uniq: List[Float64]) -> List[Float64]:
    var out_k = List[Float64]()
    var n = min(len(mults), len(uniq))
    for i in range(n):
        for _ in range(mults[i]):
            out_k.append(uniq[i])
    return out_k^


def _is_rational_weights(weights: List[Float64]) -> Bool:
    for i in range(len(weights)):
        if abs(weights[i] - 1.0) > 1.0e-12:
            return True
    return False


struct _StepWriter(Copyable, Movable):
    var next_id: Int
    var lines: List[String]

    def __init__(out self):
        self.next_id = 1
        self.lines = List[String]()

    def __init__(out self, *, copy: Self):
        self.next_id = copy.next_id
        self.lines = copy.lines.copy()

    def emit(mut self, body: String) -> Int:
        var eid = self.next_id
        self.next_id += 1
        self.lines.append("#" + String(eid) + " = " + body + ";")
        return eid

    def pt3(mut self, p: Vec3d, name: String = "") -> Int:
        return self.emit(
            "CARTESIAN_POINT(" + _escape_step_string(name) + ",("
            + format_step_f64(p.x) + "," + format_step_f64(p.y) + "," + format_step_f64(p.z) + "))"
        )

    def pt2(mut self, p: Ap242Vec2d, name: String = "") -> Int:
        return self.emit(
            "CARTESIAN_POINT(" + _escape_step_string(name) + ",("
            + format_step_f64(p.u) + "," + format_step_f64(p.v) + "))"
        )

    def dir3(mut self, d: Vec3d, name: String = "") -> Int:
        var l = d.length()
        var nd = d * (1.0 / l) if l > 1.0e-15 else Vec3d(0.0, 0.0, 1.0)
        return self.emit(
            "DIRECTION(" + _escape_step_string(name) + ",("
            + format_step_f64(nd.x) + "," + format_step_f64(nd.y) + "," + format_step_f64(nd.z) + "))"
        )

    def dir2(mut self, u: Float64, v: Float64, name: String = "") -> Int:
        var l = sqrt(u * u + v * v)
        var nu = u / l if l > 1.0e-15 else 1.0
        var nv = v / l if l > 1.0e-15 else 0.0
        return self.emit(
            "DIRECTION(" + _escape_step_string(name) + ",("
            + format_step_f64(nu) + "," + format_step_f64(nv) + "))"
        )

    def axis2_3d(mut self, origin: Vec3d, axis: Vec3d, ref_dir: Vec3d, name: String = "") -> Int:
        var pid = self.pt3(origin)
        var aid = self.dir3(axis)
        var rid = self.dir3(ref_dir)
        return self.emit(
            "AXIS2_PLACEMENT_3D(" + _escape_step_string(name) + ",#" + String(pid)
            + ",#" + String(aid) + ",#" + String(rid) + ")"
        )

    def axis2_2d(mut self, origin: Ap242Vec2d, du: Float64, dv: Float64, name: String = "") -> Int:
        var pid = self.pt2(origin)
        var did = self.dir2(du, dv)
        return self.emit(
            "AXIS2_PLACEMENT_2D(" + _escape_step_string(name) + ",#" + String(pid) + ",#" + String(did) + ")"
        )


def _emit_pcurve(mut w: _StepWriter, pc: Ap242PCurve, surf_id: Int, ctx2d_id: Int) -> Int:
    var curve_id: Int
    if pc.kind == AP242_PCURVE_LINE:
        var p0_id = w.pt2(pc.p0)
        var du = pc.p1.u - pc.p0.u
        var dv = pc.p1.v - pc.p0.v
        var seg_len = sqrt(du * du + dv * dv)
        var d_id = w.dir2(du, dv)
        var v_id = w.emit("VECTOR('',#" + String(d_id) + "," + format_step_f64(seg_len) + ")")
        curve_id = w.emit("LINE('',#" + String(p0_id) + ",#" + String(v_id) + ")")
    elif pc.kind == AP242_PCURVE_CIRCLE:
        var ax_id = w.axis2_2d(pc.p0, 1.0, 0.0)
        curve_id = w.emit("CIRCLE('',#" + String(ax_id) + "," + format_step_f64(pc.radius) + ")")
    else:
        var cp_ids = List[Int]()
        for i in range(len(pc.ctrl_pts)):
            cp_ids.append(w.pt2(pc.ctrl_pts[i]))
        var cps = String("(")
        for i in range(len(cp_ids)):
            if i > 0:
                cps += ","
            cps += "#" + String(cp_ids[i])
        cps += ")"
        var mk = _compress_knots(pc.knots)
        var ms = String("(")
        for i in range(len(mk[0])):
            if i > 0:
                ms += ","
            ms += String(mk[0][i])
        ms += ")"
        var ks = String("(")
        for i in range(len(mk[1])):
            if i > 0:
                ks += ","
            ks += format_step_f64(mk[1][i])
        ks += ")"
        if _is_rational_weights(pc.weights):
            var ws = String("(")
            for i in range(len(pc.weights)):
                if i > 0:
                    ws += ","
                ws += format_step_f64(pc.weights[i])
            ws += ")"
            curve_id = w.emit(
                "(BOUNDED_CURVE()\n"
                + "  B_SPLINE_CURVE(" + String(pc.degree) + "," + cps + ",.UNSPECIFIED.,.F.,.F.)\n"
                + "  B_SPLINE_CURVE_WITH_KNOTS(" + ms + "," + ks + ",.UNSPECIFIED.)\n"
                + "  CURVE()\n"
                + "  GEOMETRIC_REPRESENTATION_ITEM()\n"
                + "  RATIONAL_B_SPLINE_CURVE(" + ws + ")\n"
                + "  REPRESENTATION_ITEM(''))"
            )
        else:
            curve_id = w.emit(
                "B_SPLINE_CURVE_WITH_KNOTS(''," + String(pc.degree) + "," + cps
                + ",.UNSPECIFIED.,.F.,.F.," + ms + "," + ks + ",.UNSPECIFIED.)"
            )

    var def_rep = w.emit("DEFINITIONAL_REPRESENTATION('',(#" + String(curve_id) + "),#" + String(ctx2d_id) + ")")
    return w.emit("PCURVE('',#" + String(surf_id) + ",#" + String(def_rep) + ")")


def _emit_3d_curve(mut w: _StepWriter, edge: Ap242Edge) -> Int:
    if edge.curve_kind == AP242_CURVE_LINE:
        var p0_id = w.pt3(edge.start_pt)
        var d = edge.end_pt - edge.start_pt
        var d_id = w.dir3(d)
        var v_id = w.emit("VECTOR('',#" + String(d_id) + "," + format_step_f64(d.length()) + ")")
        return w.emit("LINE('',#" + String(p0_id) + ",#" + String(v_id) + ")")
    elif edge.curve_kind == AP242_CURVE_CIRCLE:
        var ax_id = w.axis2_3d(edge.center, edge.axis, edge.ref_dir)
        return w.emit("CIRCLE('',#" + String(ax_id) + "," + format_step_f64(edge.radius) + ")")
    else:
        var nc = edge.bspline.copy()
        var cp_ids = List[Int]()
        for i in range(len(nc.control_points)):
            cp_ids.append(w.pt3(nc.control_points[i]))
        var cps = String("(")
        for i in range(len(cp_ids)):
            if i > 0:
                cps += ","
            cps += "#" + String(cp_ids[i])
        cps += ")"
        var mk = _compress_knots(nc.knots)
        var ms = String("(")
        for i in range(len(mk[0])):
            if i > 0:
                ms += ","
            ms += String(mk[0][i])
        ms += ")"
        var ks = String("(")
        for i in range(len(mk[1])):
            if i > 0:
                ks += ","
            ks += format_step_f64(mk[1][i])
        ks += ")"
        if _is_rational_weights(nc.weights):
            var ws = String("(")
            for i in range(len(nc.weights)):
                if i > 0:
                    ws += ","
                ws += format_step_f64(nc.weights[i])
            ws += ")"
            return w.emit(
                "(BOUNDED_CURVE()\n"
                + "  B_SPLINE_CURVE(" + String(nc.degree) + "," + cps + ",.UNSPECIFIED.,.F.,.F.)\n"
                + "  B_SPLINE_CURVE_WITH_KNOTS(" + ms + "," + ks + ",.UNSPECIFIED.)\n"
                + "  CURVE()\n"
                + "  GEOMETRIC_REPRESENTATION_ITEM()\n"
                + "  RATIONAL_B_SPLINE_CURVE(" + ws + ")\n"
                + "  REPRESENTATION_ITEM(''))"
            )
        return w.emit(
            "B_SPLINE_CURVE_WITH_KNOTS(''," + String(nc.degree) + "," + cps
            + ",.UNSPECIFIED.,.F.,.F.," + ms + "," + ks + ",.UNSPECIFIED.)"
        )


def _emit_surface(mut w: _StepWriter, face: Ap242Face) -> Int:
    if face.surface_kind == AP242_SURF_PLANE:
        var ax_id = w.axis2_3d(face.origin, face.axis, face.ref_dir)
        return w.emit("PLANE(" + _escape_step_string(face.name) + ",#" + String(ax_id) + ")")
    elif face.surface_kind == AP242_SURF_CYLINDER:
        var ax_id = w.axis2_3d(face.origin, face.axis, face.ref_dir)
        return w.emit(
            "CYLINDRICAL_SURFACE(" + _escape_step_string(face.name) + ",#" + String(ax_id)
            + "," + format_step_f64(face.radius) + ")"
        )
    elif face.surface_kind == AP242_SURF_CONE:
        var ax_id = w.axis2_3d(face.origin, face.axis, face.ref_dir)
        return w.emit(
            "CONICAL_SURFACE(" + _escape_step_string(face.name) + ",#" + String(ax_id)
            + "," + format_step_f64(face.radius) + "," + format_step_f64(face.semi_angle) + ")"
        )
    elif face.surface_kind == AP242_SURF_SPHERE:
        var ax_id = w.axis2_3d(face.origin, face.axis, face.ref_dir)
        return w.emit(
            "SPHERICAL_SURFACE(" + _escape_step_string(face.name) + ",#" + String(ax_id)
            + "," + format_step_f64(face.radius) + ")"
        )
    elif face.surface_kind == AP242_SURF_TORUS:
        var ax_id = w.axis2_3d(face.origin, face.axis, face.ref_dir)
        return w.emit(
            "TOROIDAL_SURFACE(" + _escape_step_string(face.name) + ",#" + String(ax_id)
            + "," + format_step_f64(face.radius) + "," + format_step_f64(face.minor_radius) + ")"
        )
    else:
        var ns = face.nurbs.copy()
        var rows_str = String("(")
        for i in range(ns.num_u):
            if i > 0:
                rows_str += ",\n  "
            rows_str += "("
            for j in range(ns.num_v):
                if j > 0:
                    rows_str += ","
                var pid = w.pt3(ns.control_points[i * ns.num_v + j])
                rows_str += "#" + String(pid)
            rows_str += ")"
        rows_str += ")"

        var mku = _compress_knots(ns.knots_u)
        var mkv = _compress_knots(ns.knots_v)
        var um_s = String("(")
        for i in range(len(mku[0])):
            if i > 0:
                um_s += ","
            um_s += String(mku[0][i])
        um_s += ")"
        var vm_s = String("(")
        for i in range(len(mkv[0])):
            if i > 0:
                vm_s += ","
            vm_s += String(mkv[0][i])
        vm_s += ")"
        var uk_s = String("(")
        for i in range(len(mku[1])):
            if i > 0:
                uk_s += ","
            uk_s += format_step_f64(mku[1][i])
        uk_s += ")"
        var vk_s = String("(")
        for i in range(len(mkv[1])):
            if i > 0:
                vk_s += ","
            vk_s += format_step_f64(mkv[1][i])
        vk_s += ")"

        if _is_rational_weights(ns.weights):
            var wt_str = String("(")
            for i in range(ns.num_u):
                if i > 0:
                    wt_str += ",\n  "
                wt_str += "("
                for j in range(ns.num_v):
                    if j > 0:
                        wt_str += ","
                    wt_str += format_step_f64(ns.weights[i * ns.num_v + j])
                wt_str += ")"
            wt_str += ")"
            return w.emit(
                "(BOUNDED_SURFACE()\n"
                + "  B_SPLINE_SURFACE(" + String(ns.degree_u) + "," + String(ns.degree_v) + ","
                + rows_str + ",.UNSPECIFIED.,.F.,.F.,.F.)\n"
                + "  B_SPLINE_SURFACE_WITH_KNOTS(" + um_s + "," + vm_s + "," + uk_s + "," + vk_s + ",.UNSPECIFIED.)\n"
                + "  GEOMETRIC_REPRESENTATION_ITEM()\n"
                + "  RATIONAL_B_SPLINE_SURFACE(" + wt_str + ")\n"
                + "  REPRESENTATION_ITEM(" + _escape_step_string(face.name) + ")\n"
                + "  SURFACE())"
            )
        else:
            return w.emit(
                "B_SPLINE_SURFACE_WITH_KNOTS(" + _escape_step_string(face.name) + ","
                + String(ns.degree_u) + "," + String(ns.degree_v) + ",\n  " + rows_str
                + ",.UNSPECIFIED.,.F.,.F.,.F.,\n  " + um_s + "," + vm_s + "," + uk_s + "," + vk_s + ",.UNSPECIFIED.)"
            )


def export_ap242_step(model: Ap242Model, include_comments: Bool = True) -> String:
    """Export an `Ap242Model` to an ISO 10303-21 AP242 STEP document with 15-digit Float64 precision."""
    var w = _StepWriter()

    # Standard AP242 product & geometric contexts
    var app_ctx = w.emit("APPLICATION_CONTEXT('managed model based 3d engineering')")
    _ = w.emit("APPLICATION_PROTOCOL_DEFINITION('international standard','ap242_managed_model_based_3d_engineering',2014,#" + String(app_ctx) + ")")
    var prod_ctx = w.emit("PRODUCT_CONTEXT('',#" + String(app_ctx) + ",'mechanical')")
    var prod = w.emit("PRODUCT(" + _escape_step_string(model.product_name) + "," + _escape_step_string(model.product_name) + ",'',(#" + String(prod_ctx) + "))")
    var pdf = w.emit("PRODUCT_DEFINITION_FORMATION('','',#" + String(prod) + ")")
    var pdc = w.emit("PRODUCT_DEFINITION_CONTEXT('part definition',#" + String(app_ctx) + ",'design')")
    var pd = w.emit("PRODUCT_DEFINITION('design','',#" + String(pdf) + ",#" + String(pdc) + ")")
    var pds = w.emit("PRODUCT_DEFINITION_SHAPE('','',#" + String(pd) + ")")

    var len_unit = w.emit("(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.))")
    var ang_unit = w.emit("(NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.))")
    var unc = w.emit("UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.0E-9),#" + String(len_unit) + ",'distance_accuracy_value','precision')")
    var ctx3d = w.emit(
        "(GEOMETRIC_REPRESENTATION_CONTEXT(3)\n"
        + "  GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#" + String(unc) + "))\n"
        + "  GLOBAL_UNIT_ASSIGNED_CONTEXT((#" + String(len_unit) + ",#" + String(ang_unit) + "))\n"
        + "  REPRESENTATION_CONTEXT('3D','3D'))"
    )
    var ctx2d = w.emit("(GEOMETRIC_REPRESENTATION_CONTEXT(2) PARAMETRIC_REPRESENTATION_CONTEXT() REPRESENTATION_CONTEXT('2D','2D'))")

    var face_ids = List[Int]()
    var face_name_to_aspect = Dict[String, Int]()
    var styled_ids = List[Int]()

    for fi in range(len(model.faces)):
        var face = model.faces[fi].copy()
        var surf_id = _emit_surface(w, face)
        var bound_ids = List[Int]()

        for li in range(len(face.loops)):
            var lp = face.loops[li].copy()
            var oe_ids = List[Int]()
            var n_edges = len(lp.edges)
            # Reuse vertices cleanly for 1-edge closed loops & multi-edge loops
            var v_ids = List[Int]()
            for ei in range(n_edges):
                var pt_id = w.pt3(lp.edges[ei].start_pt)
                v_ids.append(w.emit("VERTEX_POINT('',#" + String(pt_id) + ")"))

            for ei in range(n_edges):
                var e = lp.edges[ei].copy()
                var v_start = v_ids[ei]
                var v_end: Int
                if n_edges == 1:
                    # 1-edge closed circular loop: v_end == v_start!
                    v_end = v_start
                else:
                    var nxt = (ei + 1) % n_edges
                    var d_end = (e.end_pt - lp.edges[nxt].start_pt).length()
                    if d_end < 1.0e-7:
                        v_end = v_ids[nxt]
                    else:
                        var pt_end = w.pt3(e.end_pt)
                        v_end = w.emit("VERTEX_POINT('',#" + String(pt_end) + ")")

                var c3d_id = _emit_3d_curve(w, e)
                var geom_curve_id = c3d_id
                if len(e.pcurves) > 0:
                    var pc_ids = String("(")
                    for pi in range(len(e.pcurves)):
                        if pi > 0:
                            pc_ids += ","
                        var pc_id = _emit_pcurve(w, e.pcurves[pi], surf_id, ctx2d)
                        pc_ids += "#" + String(pc_id)
                    pc_ids += ")"
                    if e.is_seam:
                        geom_curve_id = w.emit("SEAM_CURVE('',#" + String(c3d_id) + "," + pc_ids + ",.PCURVE_S1.)")
                    else:
                        geom_curve_id = w.emit("SURFACE_CURVE('',#" + String(c3d_id) + "," + pc_ids + ",.PCURVE_S1.)")

                var ec_id = w.emit(
                    "EDGE_CURVE('',#" + String(v_start) + ",#" + String(v_end) + ",#"
                    + String(geom_curve_id) + "," + (".T." if e.same_sense else ".F.") + ")"
                )
                var oe_id = w.emit(
                    "ORIENTED_EDGE('',*,*,#" + String(ec_id) + "," + (".T." if e.orientation else ".F.") + ")"
                )
                oe_ids.append(oe_id)

            var oe_list = String("(")
            for k in range(len(oe_ids)):
                if k > 0:
                    oe_list += ","
                oe_list += "#" + String(oe_ids[k])
            oe_list += ")"
            var el_id = w.emit("EDGE_LOOP(''," + oe_list + ")")
            var b_type = "FACE_OUTER_BOUND" if lp.is_outer else "FACE_BOUND"
            var b_id = w.emit(b_type + "('',#" + String(el_id) + "," + (".T." if lp.orientation else ".F.") + ")")
            bound_ids.append(b_id)

        var b_list = String("(")
        for bi in range(len(bound_ids)):
            if bi > 0:
                b_list += ","
            b_list += "#" + String(bound_ids[bi])
        b_list += ")"
        var af_id = w.emit(
            "ADVANCED_FACE(" + _escape_step_string(face.name) + "," + b_list + ",#"
            + String(surf_id) + "," + (".T." if face.same_sense else ".F.") + ")"
        )
        face_ids.append(af_id)

        # Create SHAPE_ASPECT for PMI targeting
        var sa_id = w.emit("SHAPE_ASPECT(" + _escape_step_string(face.name) + ",'',#" + String(pds) + ",.T.)")
        face_name_to_aspect[face.name] = sa_id

        # Optional RGB styling (`STYLED_ITEM` -> `COLOUR_RGB`)
        if face.color.valid:
            var col_id = w.emit(
                "COLOUR_RGB(''," + format_step_f64(face.color.r) + ","
                + format_step_f64(face.color.g) + "," + format_step_f64(face.color.b) + ")"
            )
            var fasc_id = w.emit("FILL_AREA_STYLE_COLOUR('',#" + String(col_id) + ")")
            var fas_id = w.emit("FILL_AREA_STYLE('',(#" + String(fasc_id) + "))")
            var ssfa_id = w.emit("SURFACE_STYLE_FILL_AREA(#" + String(fas_id) + ")")
            var sss_id = w.emit("SURFACE_SIDE_STYLE('',(#" + String(ssfa_id) + "))")
            var ssu_id = w.emit("SURFACE_STYLE_USAGE(.BOTH.,#" + String(sss_id) + ")")
            var psa_id = w.emit("PRESENTATION_STYLE_ASSIGNMENT((#" + String(ssu_id) + "))")
            var si_id = w.emit("STYLED_ITEM('',(#" + String(psa_id) + "),#" + String(af_id) + ")")
            styled_ids.append(si_id)

    var f_list = String("(")
    for i in range(len(face_ids)):
        if i > 0:
            f_list += ","
        f_list += "#" + String(face_ids[i])
    f_list += ")"
    var body_item_id: Int
    if model.is_closed_shell and len(face_ids) > 0:
        var shell_id = w.emit("CLOSED_SHELL(''," + f_list + ")")
        body_item_id = w.emit(
            "MANIFOLD_SOLID_BREP(" + _escape_step_string(model.product_name) + ",#" + String(shell_id) + ")"
        )
    else:
        var shell_id = w.emit("OPEN_SHELL(''," + f_list + ")")
        body_item_id = w.emit(
            "SHELL_BASED_SURFACE_MODEL(" + _escape_step_string(model.product_name) + ",(#" + String(shell_id) + "))"
        )
    var rep_id = w.emit("ADVANCED_BREP_SHAPE_REPRESENTATION('',(#" + String(body_item_id) + "),#" + String(ctx3d) + ")")
    _ = w.emit("SHAPE_DEFINITION_REPRESENTATION(#" + String(pds) + ",#" + String(rep_id) + ")")

    if len(styled_ids) > 0:
        var s_list = String("(")
        for i in range(len(styled_ids)):
            if i > 0:
                s_list += ","
            s_list += "#" + String(styled_ids[i])
        s_list += ")"
        _ = w.emit("MECHANICAL_DESIGN_GEOMETRIC_PRESENTATION_REPRESENTATION(''," + s_list + ",#" + String(ctx3d) + ")")

    # Emit semantic PMI entities (`DATUM_FEATURE`, `DIMENSIONAL_SIZE`, `FLATNESS_TOLERANCE`, `POSITION_TOLERANCE`)
    var datum_label_to_id = Dict[String, Int]()
    for pi in range(len(model.pmis)):
        var pmi = model.pmis[pi].copy()
        if pmi.kind == AP242_PMI_DATUM:
            var df_id = w.emit(
                "DATUM_FEATURE(" + _escape_step_string(pmi.datum_label) + ","
                + _escape_step_string(pmi.target_name) + ",#" + String(pds) + ",.T.)"
            )
            datum_label_to_id[pmi.datum_label] = df_id

    for pi in range(len(model.pmis)):
        var pmi = model.pmis[pi].copy()
        var target_sa = face_name_to_aspect.get(pmi.target_name).or_else(0)
        if target_sa == 0:
            target_sa = w.emit("SHAPE_ASPECT(" + _escape_step_string(pmi.target_name) + ",'',#" + String(pds) + ",.T.)")
            face_name_to_aspect[pmi.target_name] = target_sa

        if pmi.kind == AP242_PMI_DIMENSIONAL_SIZE:
            var ds_id = w.emit("DIMENSIONAL_SIZE(#" + String(target_sa) + "," + _escape_step_string(pmi.name) + ")")
            var mri_id = w.emit("LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(" + format_step_f64(pmi.value) + "),#" + String(len_unit) + ")")
            var dcr_id = w.emit("DIMENSIONAL_CHARACTERISTIC_REPRESENTATION(#" + String(ds_id) + ",#" + String(mri_id) + ")")
            _ = dcr_id
        elif pmi.kind == AP242_PMI_FLATNESS:
            var lmw_id = w.emit("LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(" + format_step_f64(pmi.value) + "),#" + String(len_unit) + ")")
            _ = w.emit(
                "FLATNESS_TOLERANCE(" + _escape_step_string(pmi.name) + ",'',#"
                + String(lmw_id) + ",#" + String(target_sa) + ")"
            )
        elif pmi.kind == AP242_PMI_POSITION:
            var lmw_id = w.emit("LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(" + format_step_f64(pmi.value) + "),#" + String(len_unit) + ")")
            var datum_ref = datum_label_to_id.get(pmi.datum_label).or_else(0)
            var d_ref_str = "(#" + String(datum_ref) + ")" if datum_ref > 0 else "()"
            _ = w.emit(
                "(GEOMETRIC_TOLERANCE(" + _escape_step_string(pmi.name) + "," + _escape_step_string(pmi.datum_label)
                + ",#" + String(lmw_id) + ",#" + String(target_sa) + ")\n"
                + "  GEOMETRIC_TOLERANCE_WITH_DATUM_REFERENCE(" + d_ref_str + ")\n"
                + "  POSITION_TOLERANCE())"
            )

    var doc = String("ISO-10303-21;\nHEADER;\n")
    if include_comments:
        doc += "/* Flint Engine AP242 Trimmed NURBS + Styling + PMI Export\n"
        doc += "   Multi-line comment test & 15-significant-digit Float64 fidelity */\n"
    doc += "FILE_DESCRIPTION(('Flint AP242 Trimmed NURBS & PMI'),'2;1');\n"
    doc += "FILE_NAME(" + _escape_step_string(model.product_name + ".stp") + ",'2026-12-24T00:00:00',('Flint'),('Flint CAD'),'Flint 1.3','Flint','');\n"
    doc += "FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));\n"
    doc += "ENDSEC;\nDATA;\n"
    for i in range(len(w.lines)):
        doc += w.lines[i] + "\n"
    doc += "ENDSEC;\nEND-ISO-10303-21;\n"
    return doc^


# ============================================================================
# 4. AP242 STEP Importer (`import_ap242_step`)
# ============================================================================


def _lookup_entity(ent_list: List[StepEntity], id_map: Dict[Int, Int], eid: Int) -> Int:
    return id_map.get(eid).or_else(-1)


def _read_pt3(ent_list: List[StepEntity], id_map: Dict[Int, Int], eid: Int) -> Vec3d:
    var idx = _lookup_entity(ent_list, id_map, eid)
    if idx < 0:
        return Vec3d(0.0, 0.0, 0.0)
    var args = ent_list[idx].find_sub_args("CARTESIAN_POINT")
    if len(args) < 2:
        return Vec3d(0.0, 0.0, 0.0)
    var coords = ent_list[idx].nodes[args[1]].children.copy()
    var x = ent_list[idx].get_float(coords[0]) if len(coords) > 0 else 0.0
    var y = ent_list[idx].get_float(coords[1]) if len(coords) > 1 else 0.0
    var z = ent_list[idx].get_float(coords[2]) if len(coords) > 2 else 0.0
    return Vec3d(x, y, z)


def _read_pt2(ent_list: List[StepEntity], id_map: Dict[Int, Int], eid: Int) -> Ap242Vec2d:
    var idx = _lookup_entity(ent_list, id_map, eid)
    if idx < 0:
        return Ap242Vec2d(0.0, 0.0)
    var args = ent_list[idx].find_sub_args("CARTESIAN_POINT")
    if len(args) < 2:
        return Ap242Vec2d(0.0, 0.0)
    var coords = ent_list[idx].nodes[args[1]].children.copy()
    var u = ent_list[idx].get_float(coords[0]) if len(coords) > 0 else 0.0
    var v = ent_list[idx].get_float(coords[1]) if len(coords) > 1 else 0.0
    return Ap242Vec2d(u, v)


def _read_dir3(ent_list: List[StepEntity], id_map: Dict[Int, Int], eid: Int) -> Vec3d:
    var idx = _lookup_entity(ent_list, id_map, eid)
    if idx < 0:
        return Vec3d(0.0, 0.0, 1.0)
    var args = ent_list[idx].find_sub_args("DIRECTION")
    if len(args) < 2:
        return Vec3d(0.0, 0.0, 1.0)
    var coords = ent_list[idx].nodes[args[1]].children.copy()
    var x = ent_list[idx].get_float(coords[0]) if len(coords) > 0 else 0.0
    var y = ent_list[idx].get_float(coords[1]) if len(coords) > 1 else 0.0
    var z = ent_list[idx].get_float(coords[2]) if len(coords) > 2 else 1.0
    return Vec3d(x, y, z)


def _read_dir2(ent_list: List[StepEntity], id_map: Dict[Int, Int], eid: Int) -> Ap242Vec2d:
    var idx = _lookup_entity(ent_list, id_map, eid)
    if idx < 0:
        return Ap242Vec2d(1.0, 0.0)
    var args = ent_list[idx].find_sub_args("DIRECTION")
    if len(args) < 2:
        return Ap242Vec2d(1.0, 0.0)
    var coords = ent_list[idx].nodes[args[1]].children.copy()
    var u = ent_list[idx].get_float(coords[0]) if len(coords) > 0 else 1.0
    var v = ent_list[idx].get_float(coords[1]) if len(coords) > 1 else 0.0
    return Ap242Vec2d(u, v)


def _read_axis2_3d(
    ent_list: List[StepEntity], id_map: Dict[Int, Int], eid: Int
) -> Tuple[Vec3d, Vec3d, Vec3d]:
    var idx = _lookup_entity(ent_list, id_map, eid)
    if idx < 0:
        return (Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), Vec3d(1.0, 0.0, 0.0))
    var args = ent_list[idx].find_sub_args("AXIS2_PLACEMENT_3D")
    var orig = _read_pt3(ent_list, id_map, ent_list[idx].get_ref(args[1])) if len(args) > 1 else Vec3d(0.0, 0.0, 0.0)
    var axis = _read_dir3(ent_list, id_map, ent_list[idx].get_ref(args[2])) if len(args) > 2 else Vec3d(0.0, 0.0, 1.0)
    var rdir = _read_dir3(ent_list, id_map, ent_list[idx].get_ref(args[3])) if len(args) > 3 else Vec3d(1.0, 0.0, 0.0)
    return (orig, axis, rdir)


def _read_pcurve(ent_list: List[StepEntity], id_map: Dict[Int, Int], pc_eid: Int) -> Ap242PCurve:
    var pc = Ap242PCurve(AP242_PCURVE_LINE)
    var idx = _lookup_entity(ent_list, id_map, pc_eid)
    if idx < 0:
        return pc^
    var args = ent_list[idx].find_sub_args("PCURVE")
    if len(args) < 3:
        return pc^
    var rep_eid = ent_list[idx].get_ref(args[2])
    var rep_idx = _lookup_entity(ent_list, id_map, rep_eid)
    if rep_idx < 0:
        return pc^
    var rargs = ent_list[rep_idx].find_sub_args("DEFINITIONAL_REPRESENTATION")
    if len(rargs) < 2:
        return pc^
    var items = ent_list[rep_idx].nodes[rargs[1]].children.copy()
    if len(items) == 0:
        return pc^
    var c_eid = ent_list[rep_idx].get_ref(items[0])
    var c_idx = _lookup_entity(ent_list, id_map, c_eid)
    if c_idx < 0:
        return pc^

    if ent_list[c_idx].has_sub_type("LINE"):
        pc.kind = AP242_PCURVE_LINE
        var largs = ent_list[c_idx].find_sub_args("LINE")
        if len(largs) >= 3:
            pc.p0 = _read_pt2(ent_list, id_map, ent_list[c_idx].get_ref(largs[1]))
            var vec_idx = _lookup_entity(ent_list, id_map, ent_list[c_idx].get_ref(largs[2]))
            if vec_idx >= 0:
                var vargs = ent_list[vec_idx].find_sub_args("VECTOR")
                if len(vargs) >= 3:
                    var d2 = _read_dir2(ent_list, id_map, ent_list[vec_idx].get_ref(vargs[1]))
                    var mag = ent_list[vec_idx].get_float(vargs[2])
                    pc.p1 = Ap242Vec2d(pc.p0.u + d2.u * mag, pc.p0.v + d2.v * mag)
    elif ent_list[c_idx].has_sub_type("CIRCLE"):
        pc.kind = AP242_PCURVE_CIRCLE
        var cargs = ent_list[c_idx].find_sub_args("CIRCLE")
        if len(cargs) >= 3:
            var ax_idx = _lookup_entity(ent_list, id_map, ent_list[c_idx].get_ref(cargs[1]))
            if ax_idx >= 0:
                var aargs = ent_list[ax_idx].find_sub_args("AXIS2_PLACEMENT_2D")
                if len(aargs) >= 2:
                    pc.p0 = _read_pt2(ent_list, id_map, ent_list[ax_idx].get_ref(aargs[1]))
            pc.radius = ent_list[c_idx].get_float(cargs[2])
    elif ent_list[c_idx].has_sub_type("B_SPLINE_CURVE_WITH_KNOTS"):
        pc.kind = AP242_PCURVE_BSPLINE
        var mults = List[Int]()
        var uniq = List[Float64]()
        if ent_list[c_idx].is_complex:
            var bs = ent_list[c_idx].find_sub_args("B_SPLINE_CURVE")
            var bsk = ent_list[c_idx].find_sub_args("B_SPLINE_CURVE_WITH_KNOTS")
            if len(bs) >= 2:
                pc.degree = ent_list[c_idx].get_int(bs[0])
                var cp_nodes = ent_list[c_idx].nodes[bs[1]].children.copy()
                for k in range(len(cp_nodes)):
                    pc.ctrl_pts.append(_read_pt2(ent_list, id_map, ent_list[c_idx].get_ref(cp_nodes[k])))
            if len(bsk) >= 2:
                var m_nodes = ent_list[c_idx].nodes[bsk[0]].children.copy()
                var k_nodes = ent_list[c_idx].nodes[bsk[1]].children.copy()
                for k in range(len(m_nodes)):
                    mults.append(ent_list[c_idx].get_int(m_nodes[k]))
                for k in range(len(k_nodes)):
                    uniq.append(ent_list[c_idx].get_float(k_nodes[k]))
            var rat = ent_list[c_idx].find_sub_args("RATIONAL_B_SPLINE_CURVE")
            if len(rat) >= 1:
                var w_nodes = ent_list[c_idx].nodes[rat[0]].children.copy()
                for k in range(len(w_nodes)):
                    pc.weights.append(ent_list[c_idx].get_float(w_nodes[k]))
        else:
            var bsk = ent_list[c_idx].find_sub_args("B_SPLINE_CURVE_WITH_KNOTS")
            if len(bsk) >= 8:
                pc.degree = ent_list[c_idx].get_int(bsk[1])
                var cp_nodes = ent_list[c_idx].nodes[bsk[2]].children.copy()
                for k in range(len(cp_nodes)):
                    pc.ctrl_pts.append(_read_pt2(ent_list, id_map, ent_list[c_idx].get_ref(cp_nodes[k])))
                var m_nodes = ent_list[c_idx].nodes[bsk[6]].children.copy()
                var k_nodes = ent_list[c_idx].nodes[bsk[7]].children.copy()
                for k in range(len(m_nodes)):
                    mults.append(ent_list[c_idx].get_int(m_nodes[k]))
                for k in range(len(k_nodes)):
                    uniq.append(ent_list[c_idx].get_float(k_nodes[k]))
        pc.knots = _expand_knots(mults, uniq)
        if len(pc.weights) != len(pc.ctrl_pts):
            pc.weights = List[Float64](length=len(pc.ctrl_pts), fill=1.0)
    return pc^


def _read_3d_curve_into_edge(
    ent_list: List[StepEntity], id_map: Dict[Int, Int], geom_eid: Int, mut edge: Ap242Edge
):
    var idx = _lookup_entity(ent_list, id_map, geom_eid)
    if idx < 0:
        return
    if ent_list[idx].has_sub_type("SEAM_CURVE") or ent_list[idx].has_sub_type("SURFACE_CURVE"):
        var is_seam = ent_list[idx].has_sub_type("SEAM_CURVE")
        edge.is_seam = is_seam
        var sargs = ent_list[idx].find_sub_args("SEAM_CURVE" if is_seam else "SURFACE_CURVE")
        if len(sargs) >= 3:
            var c3d_eid = ent_list[idx].get_ref(sargs[1])
            var pc_nodes = ent_list[idx].nodes[sargs[2]].children.copy()
            for pi in range(len(pc_nodes)):
                var pc_eid = ent_list[idx].get_ref(pc_nodes[pi])
                edge.pcurves.append(_read_pcurve(ent_list, id_map, pc_eid))
            _read_3d_curve_into_edge(ent_list, id_map, c3d_eid, edge)
        return

    if ent_list[idx].has_sub_type("LINE"):
        edge.curve_kind = AP242_CURVE_LINE
    elif ent_list[idx].has_sub_type("CIRCLE"):
        edge.curve_kind = AP242_CURVE_CIRCLE
        var cargs = ent_list[idx].find_sub_args("CIRCLE")
        if len(cargs) >= 3:
            var ax = _read_axis2_3d(ent_list, id_map, ent_list[idx].get_ref(cargs[1]))
            edge.center = ax[0]
            edge.axis = ax[1]
            edge.ref_dir = ax[2]
            edge.radius = ent_list[idx].get_float(cargs[2])
    elif ent_list[idx].has_sub_type("B_SPLINE_CURVE_WITH_KNOTS"):
        edge.curve_kind = AP242_CURVE_BSPLINE
        var nc = NurbsCurve(3)
        var mults = List[Int]()
        var uniq = List[Float64]()
        if ent_list[idx].is_complex:
            var bs = ent_list[idx].find_sub_args("B_SPLINE_CURVE")
            var bsk = ent_list[idx].find_sub_args("B_SPLINE_CURVE_WITH_KNOTS")
            if len(bs) >= 2:
                nc.degree = ent_list[idx].get_int(bs[0])
                var cp_nodes = ent_list[idx].nodes[bs[1]].children.copy()
                for k in range(len(cp_nodes)):
                    nc.control_points.append(_read_pt3(ent_list, id_map, ent_list[idx].get_ref(cp_nodes[k])))
            if len(bsk) >= 2:
                var m_nodes = ent_list[idx].nodes[bsk[0]].children.copy()
                var k_nodes = ent_list[idx].nodes[bsk[1]].children.copy()
                for k in range(len(m_nodes)):
                    mults.append(ent_list[idx].get_int(m_nodes[k]))
                for k in range(len(k_nodes)):
                    uniq.append(ent_list[idx].get_float(k_nodes[k]))
            var rat = ent_list[idx].find_sub_args("RATIONAL_B_SPLINE_CURVE")
            if len(rat) >= 1:
                var w_nodes = ent_list[idx].nodes[rat[0]].children.copy()
                for k in range(len(w_nodes)):
                    nc.weights.append(ent_list[idx].get_float(w_nodes[k]))
        else:
            var bsk = ent_list[idx].find_sub_args("B_SPLINE_CURVE_WITH_KNOTS")
            if len(bsk) >= 8:
                nc.degree = ent_list[idx].get_int(bsk[1])
                var cp_nodes = ent_list[idx].nodes[bsk[2]].children.copy()
                for k in range(len(cp_nodes)):
                    nc.control_points.append(_read_pt3(ent_list, id_map, ent_list[idx].get_ref(cp_nodes[k])))
                var m_nodes = ent_list[idx].nodes[bsk[6]].children.copy()
                var k_nodes = ent_list[idx].nodes[bsk[7]].children.copy()
                for k in range(len(m_nodes)):
                    mults.append(ent_list[idx].get_int(m_nodes[k]))
                for k in range(len(k_nodes)):
                    uniq.append(ent_list[idx].get_float(k_nodes[k]))
        nc.knots = _expand_knots(mults, uniq)
        if len(nc.weights) != len(nc.control_points):
            nc.weights = List[Float64](length=len(nc.control_points), fill=1.0)
        edge.bspline = nc^


def _read_surface_into_face(
    ent_list: List[StepEntity], id_map: Dict[Int, Int], surf_eid: Int, mut face: Ap242Face
):
    var idx = _lookup_entity(ent_list, id_map, surf_eid)
    if idx < 0:
        return
    if ent_list[idx].has_sub_type("PLANE"):
        face.surface_kind = AP242_SURF_PLANE
        var pargs = ent_list[idx].find_sub_args("PLANE")
        if len(pargs) >= 2:
            var ax = _read_axis2_3d(ent_list, id_map, ent_list[idx].get_ref(pargs[1]))
            face.origin = ax[0]; face.axis = ax[1]; face.ref_dir = ax[2]
    elif ent_list[idx].has_sub_type("CYLINDRICAL_SURFACE"):
        face.surface_kind = AP242_SURF_CYLINDER
        var cargs = ent_list[idx].find_sub_args("CYLINDRICAL_SURFACE")
        if len(cargs) >= 3:
            var ax = _read_axis2_3d(ent_list, id_map, ent_list[idx].get_ref(cargs[1]))
            face.origin = ax[0]; face.axis = ax[1]; face.ref_dir = ax[2]
            face.radius = ent_list[idx].get_float(cargs[2])
    elif ent_list[idx].has_sub_type("CONICAL_SURFACE"):
        face.surface_kind = AP242_SURF_CONE
        var cargs = ent_list[idx].find_sub_args("CONICAL_SURFACE")
        if len(cargs) >= 4:
            var ax = _read_axis2_3d(ent_list, id_map, ent_list[idx].get_ref(cargs[1]))
            face.origin = ax[0]; face.axis = ax[1]; face.ref_dir = ax[2]
            face.radius = ent_list[idx].get_float(cargs[2])
            face.semi_angle = ent_list[idx].get_float(cargs[3])
    elif ent_list[idx].has_sub_type("SPHERICAL_SURFACE"):
        face.surface_kind = AP242_SURF_SPHERE
        var sargs = ent_list[idx].find_sub_args("SPHERICAL_SURFACE")
        if len(sargs) >= 3:
            var ax = _read_axis2_3d(ent_list, id_map, ent_list[idx].get_ref(sargs[1]))
            face.origin = ax[0]; face.axis = ax[1]; face.ref_dir = ax[2]
            face.radius = ent_list[idx].get_float(sargs[2])
    elif ent_list[idx].has_sub_type("TOROIDAL_SURFACE"):
        face.surface_kind = AP242_SURF_TORUS
        var targs = ent_list[idx].find_sub_args("TOROIDAL_SURFACE")
        if len(targs) >= 4:
            var ax = _read_axis2_3d(ent_list, id_map, ent_list[idx].get_ref(targs[1]))
            face.origin = ax[0]; face.axis = ax[1]; face.ref_dir = ax[2]
            face.radius = ent_list[idx].get_float(targs[2])
            face.minor_radius = ent_list[idx].get_float(targs[3])
    elif ent_list[idx].has_sub_type("B_SPLINE_SURFACE_WITH_KNOTS"):
        face.surface_kind = AP242_SURF_NURBS
        var ns = NurbsSurface(3, 3)
        var um = List[Int](); var vm = List[Int]()
        var uk = List[Float64](); var vk = List[Float64]()
        if ent_list[idx].is_complex:
            var bs = ent_list[idx].find_sub_args("B_SPLINE_SURFACE")
            var bsk = ent_list[idx].find_sub_args("B_SPLINE_SURFACE_WITH_KNOTS")
            if len(bs) >= 3:
                ns.degree_u = ent_list[idx].get_int(bs[0])
                ns.degree_v = ent_list[idx].get_int(bs[1])
                var row_nodes = ent_list[idx].nodes[bs[2]].children.copy()
                ns.num_u = len(row_nodes)
                for i in range(ns.num_u):
                    var col_nodes = ent_list[idx].nodes[row_nodes[i]].children.copy()
                    if i == 0:
                        ns.num_v = len(col_nodes)
                    for j in range(len(col_nodes)):
                        ns.control_points.append(_read_pt3(ent_list, id_map, ent_list[idx].get_ref(col_nodes[j])))
            if len(bsk) >= 4:
                var um_n = ent_list[idx].nodes[bsk[0]].children.copy()
                var vm_n = ent_list[idx].nodes[bsk[1]].children.copy()
                var uk_n = ent_list[idx].nodes[bsk[2]].children.copy()
                var vk_n = ent_list[idx].nodes[bsk[3]].children.copy()
                for i in range(len(um_n)): um.append(ent_list[idx].get_int(um_n[i]))
                for i in range(len(vm_n)): vm.append(ent_list[idx].get_int(vm_n[i]))
                for i in range(len(uk_n)): uk.append(ent_list[idx].get_float(uk_n[i]))
                for i in range(len(vk_n)): vk.append(ent_list[idx].get_float(vk_n[i]))
            var rat = ent_list[idx].find_sub_args("RATIONAL_B_SPLINE_SURFACE")
            if len(rat) >= 1:
                var w_rows = ent_list[idx].nodes[rat[0]].children.copy()
                for i in range(len(w_rows)):
                    var w_cols = ent_list[idx].nodes[w_rows[i]].children.copy()
                    for j in range(len(w_cols)):
                        ns.weights.append(ent_list[idx].get_float(w_cols[j]))
        else:
            var bsk = ent_list[idx].find_sub_args("B_SPLINE_SURFACE_WITH_KNOTS")
            if len(bsk) >= 12:
                ns.degree_u = ent_list[idx].get_int(bsk[1])
                ns.degree_v = ent_list[idx].get_int(bsk[2])
                var row_nodes = ent_list[idx].nodes[bsk[3]].children.copy()
                ns.num_u = len(row_nodes)
                for i in range(ns.num_u):
                    var col_nodes = ent_list[idx].nodes[row_nodes[i]].children.copy()
                    if i == 0:
                        ns.num_v = len(col_nodes)
                    for j in range(len(col_nodes)):
                        ns.control_points.append(_read_pt3(ent_list, id_map, ent_list[idx].get_ref(col_nodes[j])))
                var um_n = ent_list[idx].nodes[bsk[8]].children.copy()
                var vm_n = ent_list[idx].nodes[bsk[9]].children.copy()
                var uk_n = ent_list[idx].nodes[bsk[10]].children.copy()
                var vk_n = ent_list[idx].nodes[bsk[11]].children.copy()
                for i in range(len(um_n)): um.append(ent_list[idx].get_int(um_n[i]))
                for i in range(len(vm_n)): vm.append(ent_list[idx].get_int(vm_n[i]))
                for i in range(len(uk_n)): uk.append(ent_list[idx].get_float(uk_n[i]))
                for i in range(len(vk_n)): vk.append(ent_list[idx].get_float(vk_n[i]))

        ns.knots_u = _expand_knots(um, uk)
        ns.knots_v = _expand_knots(vm, vk)
        if len(ns.weights) != len(ns.control_points):
            ns.weights = List[Float64](length=len(ns.control_points), fill=1.0)
        face.nurbs = ns^


def _resolve_color_from_styled_item(
    ent_list: List[StepEntity], id_map: Dict[Int, Int], style_item_idx: Int
) -> Ap242Color:
    """Walk `STYLED_ITEM` -> ... -> `COLOUR_RGB`."""
    var sargs = ent_list[style_item_idx].find_sub_args("STYLED_ITEM")
    if len(sargs) < 3:
        return Ap242Color(0.0, 0.0, 0.0, False)
    # BFS over referenced style entities up to depth 8 to find COLOUR_RGB
    var frontier = List[Int]()
    var psa_nodes = ent_list[style_item_idx].nodes[sargs[1]].children.copy()
    for i in range(len(psa_nodes)):
        frontier.append(ent_list[style_item_idx].get_ref(psa_nodes[i]))

    for _ in range(8):
        var next_f = List[Int]()
        for fi in range(len(frontier)):
            var idx = _lookup_entity(ent_list, id_map, frontier[fi])
            if idx < 0:
                continue
            if ent_list[idx].has_sub_type("COLOUR_RGB"):
                var cargs = ent_list[idx].find_sub_args("COLOUR_RGB")
                if len(cargs) >= 4:
                    return Ap242Color(
                        ent_list[idx].get_float(cargs[1]),
                        ent_list[idx].get_float(cargs[2]),
                        ent_list[idx].get_float(cargs[3]),
                        True,
                    )
            for ni in range(len(ent_list[idx].nodes)):
                if ent_list[idx].nodes[ni].kind == STEP_ARG_REF:
                    next_f.append(ent_list[idx].nodes[ni].int_val)
        frontier = next_f^
        if len(frontier) == 0:
            break
    return Ap242Color(0.0, 0.0, 0.0, False)


def _read_length_measure(ent_list: List[StepEntity], id_map: Dict[Int, Int], lmw_eid: Int) -> Float64:
    var idx = _lookup_entity(ent_list, id_map, lmw_eid)
    if idx < 0:
        return 0.0
    var args = ent_list[idx].find_sub_args("LENGTH_MEASURE_WITH_UNIT")
    if len(args) >= 1:
        return ent_list[idx].get_float(args[0])
    return 0.0


def _read_shape_aspect_name(ent_list: List[StepEntity], id_map: Dict[Int, Int], sa_eid: Int) -> String:
    var idx = _lookup_entity(ent_list, id_map, sa_eid)
    if idx < 0:
        return ""
    var args = ent_list[idx].find_sub_args("SHAPE_ASPECT")
    if len(args) >= 1:
        return ent_list[idx].get_str(args[0])
    return ""


def import_ap242_step(step_text: String) -> Ap242Model:
    """Parse an ISO 10303-21 AP242 STEP document back into an `Ap242Model`."""
    var lex = StepLexer(step_text)
    var ent_list = lex.parse_all()
    var model = Ap242Model()
    if lex.schema_name.byte_length() > 0:
        model.schema_name = lex.schema_name

    var id_map = Dict[Int, Int]()
    for i in range(len(ent_list)):
        id_map[ent_list[i].id] = i
        if ent_list[i].has_sub_type("PRODUCT"):
            var pargs = ent_list[i].find_sub_args("PRODUCT")
            if len(pargs) >= 1:
                model.product_name = ent_list[i].get_str(pargs[0])
        elif ent_list[i].has_sub_type("CLOSED_SHELL") or ent_list[i].has_sub_type("MANIFOLD_SOLID_BREP"):
            model.is_closed_shell = True

    # Map ADVANCED_FACE entity id -> Ap242Color from STYLED_ITEM
    var face_color_map = Dict[Int, Ap242Color]()
    for i in range(len(ent_list)):
        if ent_list[i].has_sub_type("STYLED_ITEM"):
            var sargs = ent_list[i].find_sub_args("STYLED_ITEM")
            if len(sargs) >= 3:
                var item_eid = ent_list[i].get_ref(sargs[2])
                var col = _resolve_color_from_styled_item(ent_list, id_map, i)
                if col.valid:
                    face_color_map[item_eid] = col

    # Reconstruct all ADVANCED_FACE entities
    for i in range(len(ent_list)):
        if not ent_list[i].has_sub_type("ADVANCED_FACE"):
            continue
        var fargs = ent_list[i].find_sub_args("ADVANCED_FACE")
        if len(fargs) < 4:
            continue
        var face = Ap242Face(ent_list[i].get_str(fargs[0]), AP242_SURF_PLANE)
        face.same_sense = ent_list[i].get_bool(fargs[3])
        var surf_eid = ent_list[i].get_ref(fargs[2])
        _read_surface_into_face(ent_list, id_map, surf_eid, face)

        var col_opt = face_color_map.get(ent_list[i].id)
        if col_opt:
            face.color = col_opt.value()

        # Reconstruct trim loops
        var bound_nodes = ent_list[i].nodes[fargs[1]].children.copy()
        for bi in range(len(bound_nodes)):
            var b_eid = ent_list[i].get_ref(bound_nodes[bi])
            var b_idx = _lookup_entity(ent_list, id_map, b_eid)
            if b_idx < 0:
                continue
            var is_outer = ent_list[b_idx].has_sub_type("FACE_OUTER_BOUND")
            var bargs = ent_list[b_idx].find_sub_args("FACE_OUTER_BOUND" if is_outer else "FACE_BOUND")
            if len(bargs) < 3:
                continue
            var lp = Ap242Loop(is_outer, ent_list[b_idx].get_bool(bargs[2]))
            var el_eid = ent_list[b_idx].get_ref(bargs[1])
            var el_idx = _lookup_entity(ent_list, id_map, el_eid)
            if el_idx >= 0:
                var el_args = ent_list[el_idx].find_sub_args("EDGE_LOOP")
                if len(el_args) >= 2:
                    var oe_nodes = ent_list[el_idx].nodes[el_args[1]].children.copy()
                    for oi in range(len(oe_nodes)):
                        var oe_eid = ent_list[el_idx].get_ref(oe_nodes[oi])
                        var oe_idx = _lookup_entity(ent_list, id_map, oe_eid)
                        if oe_idx < 0:
                            continue
                        var oe_args = ent_list[oe_idx].find_sub_args("ORIENTED_EDGE")
                        if len(oe_args) < 5:
                            continue
                        var ec_eid = ent_list[oe_idx].get_ref(oe_args[3])
                        var ec_idx = _lookup_entity(ent_list, id_map, ec_eid)
                        if ec_idx < 0:
                            continue
                        var ec_args = ent_list[ec_idx].find_sub_args("EDGE_CURVE")
                        if len(ec_args) < 5:
                            continue
                        var edge = Ap242Edge(AP242_CURVE_LINE)
                        edge.orientation = ent_list[oe_idx].get_bool(oe_args[4])
                        edge.same_sense = ent_list[ec_idx].get_bool(ec_args[4])

                        var v0_idx = _lookup_entity(ent_list, id_map, ent_list[ec_idx].get_ref(ec_args[1]))
                        var v1_idx = _lookup_entity(ent_list, id_map, ent_list[ec_idx].get_ref(ec_args[2]))
                        if v0_idx >= 0:
                            var v0a = ent_list[v0_idx].find_sub_args("VERTEX_POINT")
                            if len(v0a) >= 2:
                                edge.start_pt = _read_pt3(ent_list, id_map, ent_list[v0_idx].get_ref(v0a[1]))
                        if v1_idx >= 0:
                            var v1a = ent_list[v1_idx].find_sub_args("VERTEX_POINT")
                            if len(v1a) >= 2:
                                edge.end_pt = _read_pt3(ent_list, id_map, ent_list[v1_idx].get_ref(v1a[1]))

                        _read_3d_curve_into_edge(ent_list, id_map, ent_list[ec_idx].get_ref(ec_args[3]), edge)
                        lp.edges.append(edge^)
            face.loops.append(lp^)
        model.faces.append(face^)

    # Map DIMENSIONAL_SIZE id -> value via DIMENSIONAL_CHARACTERISTIC_REPRESENTATION
    var dim_size_val = Dict[Int, Float64]()
    for i in range(len(ent_list)):
        if ent_list[i].has_sub_type("DIMENSIONAL_CHARACTERISTIC_REPRESENTATION"):
            var args = ent_list[i].find_sub_args("DIMENSIONAL_CHARACTERISTIC_REPRESENTATION")
            if len(args) >= 2:
                var ds_eid = ent_list[i].get_ref(args[0])
                var val = _read_length_measure(ent_list, id_map, ent_list[i].get_ref(args[1]))
                dim_size_val[ds_eid] = val

    # Parse semantic PMI entities
    for i in range(len(ent_list)):
        if ent_list[i].has_sub_type("DATUM_FEATURE"):
            var args = ent_list[i].find_sub_args("DATUM_FEATURE")
            if len(args) >= 2:
                model.pmis.append(
                    Ap242Pmi(
                        AP242_PMI_DATUM,
                        ent_list[i].get_str(args[0]),
                        ent_list[i].get_str(args[1]),
                        0.0,
                        ent_list[i].get_str(args[0]),
                    )
                )
        elif ent_list[i].has_sub_type("DIMENSIONAL_SIZE"):
            var args = ent_list[i].find_sub_args("DIMENSIONAL_SIZE")
            if len(args) >= 2:
                var target = _read_shape_aspect_name(ent_list, id_map, ent_list[i].get_ref(args[0]))
                var val = dim_size_val.get(ent_list[i].id).or_else(0.0)
                model.pmis.append(
                    Ap242Pmi(AP242_PMI_DIMENSIONAL_SIZE, ent_list[i].get_str(args[1]), target, val, "")
                )
        elif ent_list[i].has_sub_type("FLATNESS_TOLERANCE"):
            var args = ent_list[i].find_sub_args("FLATNESS_TOLERANCE")
            if len(args) >= 4:
                var val = _read_length_measure(ent_list, id_map, ent_list[i].get_ref(args[2]))
                var target = _read_shape_aspect_name(ent_list, id_map, ent_list[i].get_ref(args[3]))
                model.pmis.append(
                    Ap242Pmi(AP242_PMI_FLATNESS, ent_list[i].get_str(args[0]), target, val, "")
                )
        elif ent_list[i].has_sub_type("POSITION_TOLERANCE"):
            var gt_args = ent_list[i].find_sub_args("GEOMETRIC_TOLERANCE")
            if len(gt_args) < 4:
                gt_args = ent_list[i].find_sub_args("POSITION_TOLERANCE")
            if len(gt_args) >= 4:
                var val = _read_length_measure(ent_list, id_map, ent_list[i].get_ref(gt_args[2]))
                var target = _read_shape_aspect_name(ent_list, id_map, ent_list[i].get_ref(gt_args[3]))
                model.pmis.append(
                    Ap242Pmi(
                        AP242_PMI_POSITION,
                        ent_list[i].get_str(gt_args[0]),
                        target,
                        val,
                        ent_list[i].get_str(gt_args[1]),
                    )
                )

    return model^


# ============================================================================
# 5. `TrimmedBRepSolid` <-> `Ap242Model` Lossless Round-Trip Converters
# ============================================================================


def _nurbs_surf_3d_to_brep(s: NurbsSurface3D) -> NurbsSurface:
    var out_s = NurbsSurface(s.deg_u, s.deg_v)
    out_s.num_u = s.num_u
    out_s.num_v = s.num_v
    out_s.knots_u = s.knots_u.copy()
    out_s.knots_v = s.knots_v.copy()
    out_s.control_points = List[Vec3d](capacity=len(s.ctrl_pts))
    out_s.weights = List[Float64](capacity=len(s.ctrl_pts))
    for i in range(len(s.ctrl_pts)):
        var cp = s.ctrl_pts[i]
        out_s.control_points.append(cp.to_vec3d())
        out_s.weights.append(cp.w)
    return out_s^


def _brep_nurbs_surf_to_3d(s: NurbsSurface) -> NurbsSurface3D:
    var n = len(s.control_points)
    var cpts = List[Vec4d](capacity=n)
    for i in range(n):
        var w = s.weights[i] if i < len(s.weights) else 1.0
        cpts.append(Vec4d.from_point_weight(s.control_points[i], w))
    return NurbsSurface3D(
        s.degree_u, s.degree_v, s.knots_u, s.knots_v, s.num_u, s.num_v, cpts
    )


def _nurbs_curve_3d_to_brep(c: NurbsCurve3D) -> NurbsCurve:
    var out_c = NurbsCurve(c.degree)
    out_c.knots = c.knots.copy()
    out_c.control_points = List[Vec3d](capacity=len(c.ctrl_pts))
    out_c.weights = List[Float64](capacity=len(c.ctrl_pts))
    for i in range(len(c.ctrl_pts)):
        var cp = c.ctrl_pts[i]
        out_c.control_points.append(cp.to_vec3d())
        out_c.weights.append(cp.w)
    return out_c^


def _brep_nurbs_curve_to_3d(c: NurbsCurve) -> NurbsCurve3D:
    return NurbsCurve3D.from_points_weights(
        c.degree, c.knots, c.control_points, c.weights
    )


def _reverse_nurbs_curve_2d(c: NurbsCurve2D) -> NurbsCurve2D:
    """Return exact reversed 2D NURBS curve `c_rev(t) = c(t0 + t1 - t)`."""
    var n = len(c.ctrl_pts)
    var m = len(c.knots)
    if n == 0 or m == 0:
        return c.copy()
    var dom = c.domain()
    var sum_dom = dom.u + dom.v
    var rev_pts = List[Vec3d](capacity=n)
    for i in range(n):
        rev_pts.append(c.ctrl_pts[n - 1 - i])
    var rev_knots = List[Float64](capacity=m)
    for i in range(m):
        rev_knots.append(sum_dom - c.knots[m - 1 - i])
    return NurbsCurve2D(c.degree, rev_knots, rev_pts)


def _pcurve_2d_to_ap242(pc: PCurve2D) -> Ap242PCurve:
    var n = len(pc.curve.ctrl_pts)
    if n == 0:
        return Ap242PCurve.line(0.0, 0.0, 1.0, 0.0)
    if pc.curve.degree == 1 and n == 2:
        var p0 = pc.eval(pc.t0)
        var p1 = pc.eval(pc.t1)
        return Ap242PCurve.line(p0.u, p0.v, p1.u, p1.v)

    var out_pc = Ap242PCurve(AP242_PCURVE_BSPLINE)
    out_pc.degree = pc.curve.degree
    out_pc.knots = pc.curve.knots.copy()
    out_pc.ctrl_pts = List[Ap242Vec2d](capacity=n)
    out_pc.weights = List[Float64](capacity=n)
    for i in range(n):
        var cp = pc.curve.ctrl_pts[i]
        var w = cp.z if abs(cp.z) > 1.0e-15 else 1.0
        var inv_w = 1.0 / w
        out_pc.ctrl_pts.append(Ap242Vec2d(cp.x * inv_w, cp.y * inv_w))
        out_pc.weights.append(w)
    return out_pc^


def _ap242_pcurve_to_2d(pc: Ap242PCurve) -> PCurve2D:
    if pc.kind == AP242_PCURVE_LINE:
        return PCurve2D(
            NurbsCurve2D.make_line(
                Vec2d(pc.p0.u, pc.p0.v), Vec2d(pc.p1.u, pc.p1.v)
            ),
            0.0,
            1.0,
        )
    if pc.kind == AP242_PCURVE_CIRCLE:
        return PCurve2D(
            NurbsCurve2D.make_circle_arc(
                Vec2d(pc.p0.u, pc.p0.v), pc.radius, 0.0, GEOM_TAU
            ),
            0.0,
            1.0,
        )
    var n = len(pc.ctrl_pts)
    var pts = List[Vec2d](capacity=n)
    var wts = List[Float64](capacity=n)
    for i in range(n):
        pts.append(Vec2d(pc.ctrl_pts[i].u, pc.ctrl_pts[i].v))
        wts.append(pc.weights[i] if i < len(pc.weights) else 1.0)
    var nc2 = NurbsCurve2D.from_points_weights(pc.degree, pc.knots, pts, wts)
    var dom = nc2.domain()
    return PCurve2D(nc2, dom.u, dom.v)


def _coedge_to_ap242_edge(ce: CoEdge) -> Ap242Edge:
    var c3 = ce.curve_3d.copy()
    var dom = c3.domain() if len(c3.ctrl_pts) > 0 else Vec2d(0.0, 1.0)
    var p0 = c3.eval_point(dom.u) if len(c3.ctrl_pts) > 0 else Vec3d(0.0, 0.0, 0.0)
    var p1 = c3.eval_point(dom.v) if len(c3.ctrl_pts) > 0 else Vec3d(0.0, 0.0, 0.0)

    var e: Ap242Edge
    if c3.degree == 1 and len(c3.ctrl_pts) == 2:
        e = Ap242Edge.line(p0, p1)
    else:
        e = Ap242Edge(AP242_CURVE_BSPLINE)
        e.start_pt = p0
        e.end_pt = p1
        e.bspline = _nurbs_curve_3d_to_brep(c3)
    e.same_sense = True
    e.orientation = ce.same_sense
    e.pcurves.append(_pcurve_2d_to_ap242(ce.pcurve))
    return e^


def _ap242_edge_to_curve_3d(e: Ap242Edge) -> NurbsCurve3D:
    if e.curve_kind == AP242_CURVE_LINE:
        return NurbsCurve3D.make_line(e.start_pt, e.end_pt)
    if e.curve_kind == AP242_CURVE_CIRCLE:
        var fr = Frame3d.from_origin_xz(e.center, e.ref_dir, e.axis)
        var d_se = vec3d_dist(e.start_pt, e.end_pt)
        if d_se <= 1.0e-7:
            return NurbsCurve3D.make_circle_arc(fr, e.radius, 0.0, GEOM_TAU)
        var lp0 = fr.to_local_point(e.start_pt)
        var lp1 = fr.to_local_point(e.end_pt)
        var a0 = atan2(lp0.y, lp0.x)
        var a1 = atan2(lp1.y, lp1.x)
        if a1 <= a0 + 1.0e-9:
            a1 += GEOM_TAU
        return NurbsCurve3D.make_circle_arc(fr, e.radius, a0, a1)
    if len(e.bspline.control_points) >= 2:
        return _brep_nurbs_curve_to_3d(e.bspline)
    return NurbsCurve3D.make_line(e.start_pt, e.end_pt)


def _project_curve_3d_to_face_pcurve(face: TrimmedFace, c3: NurbsCurve3D) -> PCurve2D:
    """Fallback projection of a 3D edge curve onto a face when STEP omits explicit PCURVE."""
    var dom = c3.domain()
    if face.use_nurbs:
        return PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(1.0, 0.0)), 0.0, 1.0)
    var p0 = c3.eval_point(dom.u)
    var p1 = c3.eval_point(dom.v)
    var uv0 = face.analytic_surf.project(p0)
    var uv1 = face.analytic_surf.project(p1)
    if c3.degree == 1 and len(c3.ctrl_pts) == 2:
        return PCurve2D(NurbsCurve2D.make_line(uv0, uv1), 0.0, 1.0)
    # Sample polyline approximation for curved edges lacking explicit PCURVE
    var n_pts = 9
    var pts = List[Vec2d](capacity=n_pts)
    var knots = List[Float64](capacity=n_pts + 2)
    knots.append(0.0)
    knots.append(0.0)
    for k in range(n_pts):
        var f = Float64(k) / Float64(n_pts - 1)
        var t = dom.u + (dom.v - dom.u) * f
        pts.append(face.analytic_surf.project(c3.eval_point(t)))
        if k > 0 and k < n_pts - 1:
            knots.append(f)
    knots.append(1.0)
    knots.append(1.0)
    return PCurve2D(NurbsCurve2D.from_points(1, knots, pts), 0.0, 1.0)


def trimmed_brep_to_ap242(
    solid: TrimmedBRepSolid, product_name: String = "FlintTrimmedSolid"
) -> Ap242Model:
    """Convert a curved `TrimmedBRepSolid` into an ISO 10303-21 `Ap242Model` preserving all
    analytic surfaces (Plane, Cylinder, Cone, Sphere, Torus), NURBS surfaces, outer & inner UV loops."""
    var model = Ap242Model(product_name)

    # Detect closed manifold shell: >= 4 faces and every active non-degenerate edge used >= 2 times
    var edge_uses = List[Int](length=len(solid.edges), fill=0)
    for fi in range(len(solid.faces)):
        ref tf = solid.faces[fi]
        for ci in range(len(tf.outer_loop.coedges)):
            var eid = tf.outer_loop.coedges[ci].edge_id
            if eid >= 0 and eid < len(edge_uses):
                edge_uses[eid] += 1
        for hi in range(len(tf.inner_loops)):
            for ci in range(len(tf.inner_loops[hi].coedges)):
                var eid = tf.inner_loops[hi].coedges[ci].edge_id
                if eid >= 0 and eid < len(edge_uses):
                    edge_uses[eid] += 1

    var all_shared = len(solid.faces) >= 4
    if all_shared:
        for eid in range(len(solid.edges)):
            if edge_uses[eid] > 0 and not solid.edges[eid].is_degenerate:
                if edge_uses[eid] < 2:
                    all_shared = False
                    break
    model.is_closed_shell = all_shared

    for fi in range(len(solid.faces)):
        var tf = solid.faces[fi].copy()
        var fname = "face_" + String(fi)
        var af = Ap242Face(fname, AP242_SURF_PLANE)
        af.same_sense = tf.same_sense

        if tf.use_nurbs:
            af.surface_kind = AP242_SURF_NURBS
            af.nurbs = _nurbs_surf_3d_to_brep(tf.nurbs_surf)
        else:
            var s = tf.analytic_surf
            af.origin = s.frame.origin
            af.axis = s.frame.z_dir
            af.ref_dir = s.frame.x_dir
            if s.kind == SURFACE_PLANE:
                af.surface_kind = AP242_SURF_PLANE
            elif s.kind == SURFACE_CYLINDER:
                af.surface_kind = AP242_SURF_CYLINDER
                af.radius = s.radius
            elif s.kind == SURFACE_CONE:
                af.surface_kind = AP242_SURF_CONE
                af.radius = s.radius
                af.semi_angle = s.half_angle
            elif s.kind == SURFACE_SPHERE:
                af.surface_kind = AP242_SURF_SPHERE
                af.radius = s.radius
            elif s.kind == SURFACE_TORUS:
                af.surface_kind = AP242_SURF_TORUS
                af.radius = s.radius
                af.minor_radius = s.minor_radius
            else:
                af.surface_kind = AP242_SURF_PLANE

        # Outer UV loop
        var outer_lp = Ap242Loop(is_outer=True, orientation=True)
        for ci in range(len(tf.outer_loop.coedges)):
            outer_lp.edges.append(_coedge_to_ap242_edge(tf.outer_loop.coedges[ci]))
        af.loops.append(outer_lp^)

        # Inner hole UV loops
        for hi in range(len(tf.inner_loops)):
            var hole_lp = Ap242Loop(is_outer=False, orientation=True)
            for ci in range(len(tf.inner_loops[hi].coedges)):
                hole_lp.edges.append(
                    _coedge_to_ap242_edge(tf.inner_loops[hi].coedges[ci])
                )
            af.loops.append(hole_lp^)

        model.faces.append(af^)

    return model^


def _find_or_add_canonical_edge(
    mut solid: TrimmedBRepSolid,
    c3: NurbsCurve3D,
    mut pc: PCurve2D,
    orig_orientation: Bool,
) -> Tuple[Int, Bool]:
    """Weld shared 3D curves into canonical `solid.edges` so round-tripped solids tessellate watertight."""
    var dom = c3.domain()
    var p0 = c3.eval_point(dom.u)
    var p1 = c3.eval_point(dom.v)
    var pm = c3.eval_point(0.5 * (dom.u + dom.v))
    var is_deg = vec3d_dist(p0, p1) <= 1.0e-7 and vec3d_dist(p0, pm) <= 1.0e-7

    var v0 = solid.add_vertex(p0, 1.0e-5)
    var v1 = solid.add_vertex(p1, 1.0e-5)
    if is_deg:
        var eid = solid.add_edge(v0, v0, c3, True)
        return (eid, orig_orientation)

    var pq1 = c3.eval_point(dom.u + 0.25 * (dom.v - dom.u))
    var pq3 = c3.eval_point(dom.u + 0.75 * (dom.v - dom.u))

    for eid in range(len(solid.edges)):
        if solid.edges[eid].is_degenerate:
            continue
        var ev0 = solid.edges[eid].v0
        var ev1 = solid.edges[eid].v1
        if (ev0 == v0 and ev1 == v1) or (ev0 == v1 and ev1 == v0):
            var ex_t0 = solid.edges[eid].t0
            var ex_t1 = solid.edges[eid].t1
            var em = solid.edges[eid].curve_3d.eval_point(0.5 * (ex_t0 + ex_t1))
            if vec3d_dist(pm, em) > 5.0e-4:
                continue
            var eq1 = solid.edges[eid].curve_3d.eval_point(
                ex_t0 + 0.25 * (ex_t1 - ex_t0)
            )
            if ev0 == v0 and ev1 == v1 and vec3d_dist(pq1, eq1) <= 5.0e-4:
                return (eid, orig_orientation)
            if ev0 == v1 and ev1 == v0 and vec3d_dist(pq3, eq1) <= 5.0e-4:
                var rev_c2 = _reverse_nurbs_curve_2d(pc.curve)
                var rev_dom = rev_c2.domain()
                pc = PCurve2D(rev_c2, rev_dom.u, rev_dom.v)
                return (eid, not orig_orientation)

    var new_eid = solid.add_edge(v0, v1, c3, False)
    return (new_eid, orig_orientation)


def ap242_to_trimmed_brep(model: Ap242Model) -> TrimmedBRepSolid:
    """Convert an `Ap242Model` back into a canonical, watertight-tessellatable `TrimmedBRepSolid`."""
    var solid = TrimmedBRepSolid()

    for fi in range(len(model.faces)):
        var af = model.faces[fi].copy()
        var tf: TrimmedFace
        if af.surface_kind == AP242_SURF_NURBS:
            tf = TrimmedFace(_brep_nurbs_surf_to_3d(af.nurbs), af.same_sense)
        else:
            var fr = Frame3d.from_origin_xz(af.origin, af.ref_dir, af.axis)
            var sk = SURFACE_PLANE
            var r_maj = 0.0
            var r_min = 0.0
            var half_a = 0.0
            if af.surface_kind == AP242_SURF_CYLINDER:
                sk = SURFACE_CYLINDER
                r_maj = af.radius
            elif af.surface_kind == AP242_SURF_CONE:
                sk = SURFACE_CONE
                r_maj = af.radius
                half_a = af.semi_angle
            elif af.surface_kind == AP242_SURF_SPHERE:
                sk = SURFACE_SPHERE
                r_maj = af.radius
            elif af.surface_kind == AP242_SURF_TORUS:
                sk = SURFACE_TORUS
                r_maj = af.radius
                r_min = af.minor_radius
            var asurf = AnalyticSurf3D(sk, fr, r_maj, r_min, half_a)
            tf = TrimmedFace(asurf, af.same_sense)

        var has_outer = False
        for li in range(len(af.loops)):
            var lp = af.loops[li].copy()
            var uv_lp = UVLoop(lp.is_outer)
            for ei in range(len(lp.edges)):
                var e = lp.edges[ei].copy()
                var c3 = _ap242_edge_to_curve_3d(e)
                var pc = (
                    _ap242_pcurve_to_2d(e.pcurves[0])
                    if len(e.pcurves) > 0
                    else _project_curve_3d_to_face_pcurve(tf, c3)
                )
                var bound = _find_or_add_canonical_edge(
                    solid, c3, pc, e.orientation
                )
                var eid = bound[0]
                var ce_sense = bound[1]
                uv_lp.add_coedge(
                    CoEdge(eid, solid.edges[eid].curve_3d, pc, ce_sense)
                )
            if lp.is_outer and not has_outer:
                tf.set_outer_loop(uv_lp)
                has_outer = True
            else:
                tf.add_inner_loop(uv_lp)

        solid.faces.append(tf^)

    solid.recompute_aabbs()
    return solid^
