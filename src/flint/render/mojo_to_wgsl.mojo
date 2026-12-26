"""Flint Pure-Mojo to WGSL Optimizing Shader Compiler & Static Safety Validator (`flint.render.mojo_to_wgsl`).

Compiles human-authored Mojo 1.3 GPU shader source (`@vertex`, `@fragment`, `@compute`,
`struct`, `@uniform`, `@storage`, `@texture`, `@sampler`, `@workgroup`, `comptime`,
`comptime for`, `if`/`elif`/`else`, `for i in range(...)`, `while`, multi-line expressions,
`Vec2`/`Vec3`/`Vec4`/`Mat3`/`Mat4`/`Float16`/`AtomicU32`/`Texture2D`/`Sampler`, and GPU
intrinsics) directly into spec-compliant **WGSL** for WebGPU — with zero external C++/Rust
(`naga`/`tint`/`slang`) dependencies.

Includes a multi-pass `-O3` Pure-Mojo WGSL Optimizer (`opt_level = 3`, vs `-O0` baseline):
  1. **`comptime` Constant Folding, `comptime for` Unrolling & Dead-Branch Pruning**:
     evaluates `comptime` booleans and numeric scalars, folds constant arithmetic, unrolls
     `comptime for` loops, and strips unreachable `if`/`else` blocks completely.
  2. **Single-Expression Helper Inlining & Dead Helper Pruning** (`-O3`): inlines small
     single-`return` helper functions at call sites and eliminates dead non-entry helpers.
  3. **Loop-Invariant Code Motion (`LICM`) & CSE**: hoists loop-invariant uniform/trig
     expressions out of `for` loops and reuses hoisted values.
  4. **Hardware Strength Reduction, Tetrahedral Normals, DCE & SSA `let` Promotion**:
     rewrites `1.0 / sqrt(x) -> inverseSqrt(x)`, `pow(x, 2/3/4/0.5)`, `length(v) < r`,
     power-of-two float divisions, 6-tap -> 4-tap tetrahedral SDF normals, dead store DCE,
     and single-assignment `var -> let` promotion.
  5. **`std140`/`std430` Struct Layout Analyzer & `bind_group_json`**: computes exact WGSL
     field offsets/sizes/alignments, flags `std140` `@uniform` padding traps, auto-emits
     `@align(16)` where required, and emits WebGPU bind-group reflection JSON.
"""

from std.collections import List
from flint.render.shader_transpile import validate_wgsl_source


@fieldwise_init
struct WgslFieldLayout(Copyable, Movable):
    var name: String
    var wgsl_type: String
    var offset: Int
    var size: Int
    var align: Int


struct WgslStructLayout(Copyable, Movable):
    var name: String
    var fields: List[WgslFieldLayout]
    var size: Int
    var align: Int
    var stride: Int

    def __init__(out self):
        self.name = String("")
        self.fields = List[WgslFieldLayout]()
        self.size = 0
        self.align = 1
        self.stride = 0

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.fields = copy.fields.copy()
        self.size = copy.size
        self.align = copy.align
        self.stride = copy.stride


@fieldwise_init
struct _BindResource(Copyable, Movable):
    var group: String
    var binding: String
    var name: String
    var space: String
    var wgsl_type: String


struct MojoWgslCompileResult(Copyable, Movable):
    var wgsl: String
    var errors: List[String]
    var warnings: List[String]
    var entry_points: List[String]
    var structs_emitted: Int
    var uniforms_emitted: Int
    var storage_emitted: Int
    var lines_in: Int
    var lines_out: Int
    var opt_level: Int
    var licm_hoisted: Int
    var dead_branches_pruned: Int
    var strength_reductions: Int
    var tet_normals_rewritten: Int
    var inlined_calls: Int
    var unrolled_loops: Int
    var dead_fns_pruned: Int
    var layout_warnings: List[String]
    var bind_group_json: String
    var est_alu_unopt: Int
    var est_alu_opt: Int
    var est_alu_savings_pct: Float64
    var ok: Bool

    def __init__(out self):
        self.wgsl = String("")
        self.errors = List[String]()
        self.warnings = List[String]()
        self.entry_points = List[String]()
        self.structs_emitted = 0
        self.uniforms_emitted = 0
        self.storage_emitted = 0
        self.lines_in = 0
        self.lines_out = 0
        self.opt_level = 3
        self.licm_hoisted = 0
        self.dead_branches_pruned = 0
        self.strength_reductions = 0
        self.tet_normals_rewritten = 0
        self.inlined_calls = 0
        self.unrolled_loops = 0
        self.dead_fns_pruned = 0
        self.layout_warnings = List[String]()
        self.bind_group_json = String('{"bindings": []}')
        self.est_alu_unopt = 0
        self.est_alu_opt = 0
        self.est_alu_savings_pct = 0.0
        self.ok = False

    def __init__(out self, *, copy: Self):
        self.wgsl = copy.wgsl
        self.errors = copy.errors.copy()
        self.warnings = copy.warnings.copy()
        self.entry_points = copy.entry_points.copy()
        self.structs_emitted = copy.structs_emitted
        self.uniforms_emitted = copy.uniforms_emitted
        self.storage_emitted = copy.storage_emitted
        self.lines_in = copy.lines_in
        self.lines_out = copy.lines_out
        self.opt_level = copy.opt_level
        self.licm_hoisted = copy.licm_hoisted
        self.dead_branches_pruned = copy.dead_branches_pruned
        self.strength_reductions = copy.strength_reductions
        self.tet_normals_rewritten = copy.tet_normals_rewritten
        self.inlined_calls = copy.inlined_calls
        self.unrolled_loops = copy.unrolled_loops
        self.dead_fns_pruned = copy.dead_fns_pruned
        self.layout_warnings = copy.layout_warnings.copy()
        self.bind_group_json = copy.bind_group_json
        self.est_alu_unopt = copy.est_alu_unopt
        self.est_alu_opt = copy.est_alu_opt
        self.est_alu_savings_pct = copy.est_alu_savings_pct
        self.ok = copy.ok


# ============================================================================
# String / Token / AST Helpers (Pure Mojo 1.3 byte-safe)
# ============================================================================


def _split_lines(src: String) -> List[String]:
    var out = List[String]()
    var b = src.as_bytes()
    var n = len(b)
    var cur = String("")
    for i in range(n):
        var c = b[i]
        if c == UInt8(13):
            continue
        if c == UInt8(10):
            out.append(cur)
            cur = String("")
        else:
            cur += chr(Int(c))
    if cur.byte_length() > 0 or len(out) == 0:
        out.append(cur)
    return out^


def _count_indent(line: String) -> Int:
    var b = line.as_bytes()
    var k = 0
    while k < len(b) and (b[k] == UInt8(32) or b[k] == UInt8(9)):
        k += 1
    return k


def _strip(s: String) -> String:
    var b = s.as_bytes()
    var lo = 0
    var hi = len(b)
    while lo < hi and (b[lo] == UInt8(32) or b[lo] == UInt8(9) or b[lo] == UInt8(13)):
        lo += 1
    while hi > lo and (b[hi - 1] == UInt8(32) or b[hi - 1] == UInt8(9) or b[hi - 1] == UInt8(13)):
        hi -= 1
    var out = String("")
    for i in range(lo, hi):
        out += chr(Int(b[i]))
    return out


def _strip_comment(line: String) -> String:
    var b = line.as_bytes()
    var out = String("")
    for i in range(len(b)):
        if b[i] == UInt8(35):  # '#'
            break
        out += chr(Int(b[i]))
    return out


def _is_ident_char(ch: UInt8) -> Bool:
    return (
        (ch >= UInt8(48) and ch <= UInt8(57))
        or (ch >= UInt8(65) and ch <= UInt8(90))
        or (ch >= UInt8(97) and ch <= UInt8(122))
        or ch == UInt8(95)
    )


def _split_top_level(s: String, delim: UInt8) -> List[String]:
    var out = List[String]()
    var b = s.as_bytes()
    var depth = 0
    var cur = String("")
    for i in range(len(b)):
        var c = b[i]
        if c == UInt8(40) or c == UInt8(91) or c == UInt8(60):
            depth += 1
            cur += chr(Int(c))
        elif c == UInt8(41) or c == UInt8(93) or c == UInt8(62):
            if depth > 0:
                depth -= 1
            cur += chr(Int(c))
        elif c == delim and depth == 0:
            out.append(_strip(cur))
            cur = String("")
        else:
            cur += chr(Int(c))
    var tail = _strip(cur)
    if tail.byte_length() > 0:
        out.append(tail)
    return out^


def _find_matching_paren(s: String, lp: Int) -> Int:
    var b = s.as_bytes()
    var depth = 0
    for i in range(lp, len(b)):
        if b[i] == UInt8(40):
            depth += 1
        elif b[i] == UInt8(41):
            depth -= 1
            if depth == 0:
                return i
    return -1


def _slice_bytes(s: String, start: Int, end: Int) -> String:
    var b = s.as_bytes()
    var out = String("")
    var hi = min(end, len(b))
    for i in range(max(0, start), hi):
        out += chr(Int(b[i]))
    return out


def _find_from(s: String, sub: String, start: Int) -> Int:
    var sb = s.as_bytes()
    var nb = sub.as_bytes()
    var sn = len(sb)
    var nn = len(nb)
    if nn == 0:
        return start if start <= sn else -1
    var limit = sn - nn + 1
    var i = max(0, start)
    while i < limit:
        var ok = True
        for j in range(nn):
            if sb[i + j] != nb[j]:
                ok = False
                break
        if ok:
            return i
        i += 1
    return -1


def _join_multiline_statements(raw_lines: List[String]) -> Tuple[List[String], List[Int]]:
    """Join parenthesized (`(` or `[`) multi-line Mojo statements while preserving indentation."""
    var out_lines = List[String]()
    var out_lnos = List[Int]()
    var buf = String("")
    var start_lno = 0
    var depth = 0

    for i in range(len(raw_lines)):
        var cleaned = _strip_comment(raw_lines[i])
        var trimmed = _strip(cleaned)
        if depth == 0:
            if trimmed.byte_length() == 0:
                continue
            buf = cleaned
            start_lno = i + 1
        else:
            if trimmed.byte_length() > 0:
                var bb = buf.as_bytes()
                var tb = trimmed.as_bytes()
                var prev_c = bb[len(bb) - 1] if len(bb) > 0 else UInt8(0)
                var next_c = tb[0] if len(tb) > 0 else UInt8(0)
                var need_space = (
                    prev_c != UInt8(40)
                    and prev_c != UInt8(91)
                    and next_c != UInt8(41)
                    and next_c != UInt8(93)
                    and next_c != UInt8(44)
                )
                if need_space:
                    buf += " " + trimmed
                else:
                    buf += trimmed
        var cb = cleaned.as_bytes()
        for k in range(len(cb)):
            if cb[k] == UInt8(40) or cb[k] == UInt8(91):
                depth += 1
            elif cb[k] == UInt8(41) or cb[k] == UInt8(93):
                if depth > 0:
                    depth -= 1
        if depth == 0 and buf.byte_length() > 0:
            out_lines.append(buf)
            out_lnos.append(start_lno)
            buf = String("")

    if buf.byte_length() > 0:
        out_lines.append(buf)
        out_lnos.append(start_lno)
    return (out_lines^, out_lnos^)


def _map_mojo_type_with_ct(t_in: String, ct_num_names: List[String], ct_num_raw: List[String]) -> String:
    var t = _strip(t_in)
    if t == "Float32" or t == "f32" or t == "Float":
        return String("f32")
    if t == "Float16" or t == "f16":
        return String("f16")
    if t == "Int32" or t == "i32" or t == "Int":
        return String("i32")
    if t == "UInt32" or t == "u32":
        return String("u32")
    if t == "Bool" or t == "bool":
        return String("bool")
    if t == "AtomicU32" or t == "atomic_u32":
        return String("atomic<u32>")
    if t == "AtomicI32" or t == "atomic_i32":
        return String("atomic<i32>")
    if t == "Texture2D":
        return String("texture_2d<f32>")
    if t == "Texture2DU32":
        return String("texture_2d<u32>")
    if t == "TextureDepth2D":
        return String("texture_depth_2d")
    if t == "Sampler":
        return String("sampler")
    if t == "Vec2" or t == "SIMD[DType.float32, 2]":
        return String("vec2<f32>")
    if t == "Vec3" or t == "SIMD[DType.float32, 3]":
        return String("vec3<f32>")
    if t == "Vec4" or t == "SIMD[DType.float32, 4]":
        return String("vec4<f32>")
    if t == "IVec2":
        return String("vec2<i32>")
    if t == "IVec3":
        return String("vec3<i32>")
    if t == "IVec4":
        return String("vec4<i32>")
    if t == "UVec2":
        return String("vec2<u32>")
    if t == "UVec3":
        return String("vec3<u32>")
    if t == "UVec4":
        return String("vec4<u32>")
    if t == "Mat3":
        return String("mat3x3<f32>")
    if t == "Mat4":
        return String("mat4x4<f32>")
    if t.startswith("Array[") and t.endswith("]"):
        var inner = _slice_bytes(t, 6, t.byte_length() - 1)
        var parts = _split_top_level(inner, UInt8(44))
        if len(parts) == 2:
            var len_s = _strip(parts[1])
            for ci in range(len(ct_num_names)):
                if len_s == ct_num_names[ci]:
                    len_s = ct_num_raw[ci]
                    break
            return String("array<") + _map_mojo_type_with_ct(parts[0], ct_num_names, ct_num_raw) + ", " + len_s + ">"
        if len(parts) == 1:
            return String("array<") + _map_mojo_type_with_ct(parts[0], ct_num_names, ct_num_raw) + ">"
    return t


def _map_mojo_type(t_in: String) -> String:
    var empty_n = List[String]()
    var empty_v = List[String]()
    return _map_mojo_type_with_ct(t_in, empty_n, empty_v)


def _rewrite_expr_identifiers(expr: String) -> String:
    var b = expr.as_bytes()
    var n = len(b)
    var out = String("")
    var i = 0
    while i < n:
        var c = b[i]
        if _is_ident_char(c) and not (c >= UInt8(48) and c <= UInt8(57)):
            var tok = String("")
            while i < n and _is_ident_char(b[i]):
                tok += chr(Int(b[i]))
                i += 1
            if tok == "True":
                out += "true"
            elif tok == "False":
                out += "false"
            elif tok == "and":
                out += "&&"
            elif tok == "or":
                out += "||"
            elif tok == "not":
                out += "!"
            elif tok == "Float32":
                out += "f32"
            elif tok == "Float16":
                out += "f16"
            elif tok == "Int32":
                out += "i32"
            elif tok == "UInt32":
                out += "u32"
            elif tok == "AtomicU32":
                out += "atomic<u32>"
            elif tok == "Texture2D":
                out += "texture_2d<f32>"
            elif tok == "Sampler":
                out += "sampler"
            elif tok == "Vec2":
                out += "vec2<f32>"
            elif tok == "Vec3":
                out += "vec3<f32>"
            elif tok == "Vec4":
                out += "vec4<f32>"
            elif tok == "IVec2":
                out += "vec2<i32>"
            elif tok == "IVec3":
                out += "vec3<i32>"
            elif tok == "IVec4":
                out += "vec4<i32>"
            elif tok == "UVec2":
                out += "vec2<u32>"
            elif tok == "UVec3":
                out += "vec3<u32>"
            elif tok == "UVec4":
                out += "vec4<u32>"
            elif tok == "Mat3":
                out += "mat3x3<f32>"
            elif tok == "Mat4":
                out += "mat4x4<f32>"
            elif tok == "rsqrt":
                out += "inverseSqrt"
            elif tok == "lerp":
                out += "mix"
            elif tok == "workgroup_barrier":
                out += "workgroupBarrier"
            elif tok == "storage_barrier":
                out += "storageBarrier"
            elif tok == "atomic_add":
                out += "atomicAdd"
            elif tok == "atomic_sub":
                out += "atomicSub"
            elif tok == "atomic_min":
                out += "atomicMin"
            elif tok == "atomic_max":
                out += "atomicMax"
            elif tok == "atomic_load":
                out += "atomicLoad"
            elif tok == "atomic_store":
                out += "atomicStore"
            elif tok == "atomic_exchange":
                out += "atomicExchange"
            elif tok == "subgroup_add":
                out += "subgroupAdd"
            elif tok == "subgroup_shuffle":
                out += "subgroupShuffle"
            elif tok == "subgroup_min":
                out += "subgroupMin"
            elif tok == "subgroup_max":
                out += "subgroupMax"
            elif tok == "subgroup_broadcast":
                out += "subgroupBroadcast"
            elif tok == "texture_sample":
                out += "textureSample"
            elif tok == "texture_sample_level":
                out += "textureSampleLevel"
            elif tok == "texture_load":
                out += "textureLoad"
            elif tok == "texture_store":
                out += "textureStore"
            elif tok == "texture_dimensions":
                out += "textureDimensions"
            else:
                out += tok
        else:
            out += chr(Int(c))
            i += 1
    return out


def _contains_ident(s: String, target: String) -> Bool:
    var b = s.as_bytes()
    var n = len(b)
    var i = 0
    while i < n:
        if _is_ident_char(b[i]):
            var tok = String("")
            while i < n and _is_ident_char(b[i]):
                tok += chr(Int(b[i]))
                i += 1
            if tok == target:
                return True
        else:
            i += 1
    return False


def _indent_str(depth: Int) -> String:
    var s = String("")
    for _ in range(depth):
        s += "    "
    return s


def _parse_attr_and_type(raw: String) -> Tuple[String, String]:
    var at_pos = raw.find("@").or_else(-1)
    if at_pos < 0:
        return (String(""), _map_mojo_type(raw))
    return (_strip(_slice_bytes(raw, at_pos, raw.byte_length())), _map_mojo_type(_slice_bytes(raw, 0, at_pos)))


def _parse_binding_decorator(dec: String) -> Tuple[String, String, String]:
    var lp = dec.find("(").or_else(-1)
    var rp = dec.find(")").or_else(-1)
    if lp < 0 or rp <= lp:
        return (String("0"), String("0"), String("read"))
    var parts = _split_top_level(_slice_bytes(dec, lp + 1, rp), UInt8(44))
    var grp = parts[0] if len(parts) > 0 else String("0")
    var bnd = parts[1] if len(parts) > 1 else String("0")
    var acc = parts[2] if len(parts) > 2 else String("read")
    return (grp, bnd, acc)


def _format_fn_param(param: String) -> String:
    var colon = param.find(":").or_else(-1)
    if colon < 0:
        return param
    var at = _parse_attr_and_type(_slice_bytes(param, colon + 1, param.byte_length()))
    var prefix = (at[0] + " ") if at[0].byte_length() > 0 else String("")
    return prefix + _strip(_slice_bytes(param, 0, colon)) + ": " + at[1]


# ============================================================================
# Pillar 1: `comptime` Constant Folding & `comptime for` Unrolling
# ============================================================================


def _is_digit(c: UInt8) -> Bool:
    return c >= UInt8(48) and c <= UInt8(57)


def _try_parse_int(s: String) -> Tuple[Bool, Int]:
    var t = _strip(s)
    var b = t.as_bytes()
    var n = len(b)
    if n == 0:
        return (False, 0)
    var idx = 0
    var neg = False
    if b[0] == UInt8(45):
        neg = True
        idx = 1
    elif b[0] == UInt8(43):
        idx = 1
    if idx >= n:
        return (False, 0)
    var val = 0
    for i in range(idx, n):
        if not _is_digit(b[i]):
            return (False, 0)
        val = val * 10 + Int(b[i] - UInt8(48))
    return (True, -val if neg else val)


def _try_parse_float(s: String) -> Tuple[Bool, Float64]:
    var t = _strip(s)
    var b = t.as_bytes()
    var n = len(b)
    if n == 0:
        return (False, 0.0)
    var idx = 0
    var neg = False
    if b[0] == UInt8(45):
        neg = True
        idx = 1
    elif b[0] == UInt8(43):
        idx = 1
    if idx >= n:
        return (False, 0.0)
    var end = n
    if end > idx and b[end - 1] == UInt8(102):  # trailing 'f'
        end -= 1
    var saw_dot = False
    var saw_digit = False
    var int_part = Float64(0.0)
    var frac_part = Float64(0.0)
    var frac_scale = Float64(1.0)
    for i in range(idx, end):
        var c = b[i]
        if c == UInt8(46):
            if saw_dot:
                return (False, 0.0)
            saw_dot = True
        elif _is_digit(c):
            saw_digit = True
            var d = Float64(Int(c - UInt8(48)))
            if not saw_dot:
                int_part = int_part * 10.0 + d
            else:
                frac_scale *= 0.1
                frac_part += d * frac_scale
        else:
            return (False, 0.0)
    if not saw_digit:
        return (False, 0.0)
    var v = int_part + frac_part
    return (True, -v if neg else v)


def _format_f64_wgsl(v: Float64) -> String:
    var s = String(v)
    if s.find(".").or_else(-1) < 0 and s.find("e").or_else(-1) < 0 and s.find("E").or_else(-1) < 0:
        s += ".0"
    return s


def _substitute_idents_simultaneous(
    expr: String,
    names: List[String],
    repls: List[String],
    wrap_parens: Bool,
) -> String:
    """Simultaneously substitute identifier tokens (skipping member accesses after `.`)."""
    if len(names) == 0:
        return expr
    var b = expr.as_bytes()
    var n = len(b)
    var out = String("")
    var i = 0
    var prev_non_space = UInt8(0)
    while i < n:
        var c = b[i]
        if _is_ident_char(c) and not _is_digit(c):
            var tok = String("")
            while i < n and _is_ident_char(b[i]):
                tok += chr(Int(b[i]))
                i += 1
            var replaced = False
            if prev_non_space != UInt8(46):  # do not substitute `.field` / `.xyz` swizzles
                for k in range(len(names)):
                    if tok == names[k]:
                        if wrap_parens:
                            out += "(" + repls[k] + ")"
                        else:
                            out += repls[k]
                        replaced = True
                        break
            if not replaced:
                out += tok
            prev_non_space = UInt8(97)
        else:
            out += chr(Int(c))
            if c != UInt8(32) and c != UInt8(9):
                prev_non_space = c
            i += 1
    return out


def _fold_const_binary_pass(expr: String, high_prec: Bool) -> Tuple[String, Bool]:
    """Fold one precedence-safe constant binary operation (`*`/`/` if high_prec else `+`/`-`)."""
    var b = expr.as_bytes()
    var n = len(b)
    var i = 0
    while i < n:
        if _is_digit(b[i]):
            # Ensure start of numeric literal (not part of ident or after '.')
            if i > 0 and (_is_ident_char(b[i - 1]) or b[i - 1] == UInt8(46)):
                i += 1
                continue
            # Check preceding non-space character for precedence safety
            var p = i - 1
            while p >= 0 and (b[p] == UInt8(32) or b[p] == UInt8(9)):
                p -= 1
            var prev_c = b[p] if p >= 0 else UInt8(0)
            var prev_ok = (
                prev_c == UInt8(0)
                or prev_c == UInt8(40)  # '('
                or prev_c == UInt8(44)  # ','
                or prev_c == UInt8(61)  # '='
                or prev_c == UInt8(43)  # '+'
                or prev_c == UInt8(60)  # '<'
                or prev_c == UInt8(62)  # '>'
                or prev_c == UInt8(38)  # '&'
                or prev_c == UInt8(124)  # '|'
                or (high_prec and prev_c == UInt8(45))  # '-' ok before higher-prec `*`/`/`
            )
            # Scan first numeric literal A
            var a_start = i
            var j = i
            var a_dots = 0
            while j < n and (_is_digit(b[j]) or (b[j] == UInt8(46) and a_dots == 0)):
                if b[j] == UInt8(46):
                    a_dots += 1
                j += 1
            var a_end = j
            if a_end < n and _is_ident_char(b[a_end]):
                i = a_end
                continue
            if not prev_ok:
                i = a_end
                continue
            # Skip spaces to operator
            var op_i = a_end
            while op_i < n and (b[op_i] == UInt8(32) or b[op_i] == UInt8(9)):
                op_i += 1
            if op_i >= n:
                break
            var op = b[op_i]
            var op_match = (
                (high_prec and (op == UInt8(42) or op == UInt8(47)))
                or ((not high_prec) and (op == UInt8(43) or op == UInt8(45)))
            )
            if not op_match:
                i = a_end
                continue
            # Reject `//`, `*=`, `/=`, `+=`, `-=`, `->`
            if op_i + 1 < n and (b[op_i + 1] == UInt8(61) or (op == UInt8(47) and b[op_i + 1] == UInt8(47)) or (op == UInt8(45) and b[op_i + 1] == UInt8(62))):
                i = a_end
                continue
            # Skip spaces to second numeric literal B
            var b_start = op_i + 1
            while b_start < n and (b[b_start] == UInt8(32) or b[b_start] == UInt8(9)):
                b_start += 1
            if b_start >= n or not _is_digit(b[b_start]):
                i = a_end
                continue
            var k = b_start
            var b_dots = 0
            while k < n and (_is_digit(b[k]) or (b[k] == UInt8(46) and b_dots == 0)):
                if b[k] == UInt8(46):
                    b_dots += 1
                k += 1
            var b_end = k
            if b_end < n and (_is_ident_char(b[b_end]) or b[b_end] == UInt8(46)):
                i = a_end
                continue
            # Check following non-space character for precedence safety
            var q = b_end
            while q < n and (b[q] == UInt8(32) or b[q] == UInt8(9)):
                q += 1
            var next_c = b[q] if q < n else UInt8(0)
            if (not high_prec) and (next_c == UInt8(42) or next_c == UInt8(47)):
                i = a_end
                continue

            var a_str = _slice_bytes(expr, a_start, a_end)
            var b_str = _slice_bytes(expr, b_start, b_end)
            var is_float = (a_dots > 0) or (b_dots > 0)
            var folded = String("")
            var ok_fold = False
            if not is_float:
                var ia = _try_parse_int(a_str)
                var ib = _try_parse_int(b_str)
                if ia[0] and ib[0]:
                    if op == UInt8(43):
                        folded = String(ia[1] + ib[1]); ok_fold = True
                    elif op == UInt8(45):
                        folded = String(ia[1] - ib[1]); ok_fold = True
                    elif op == UInt8(42):
                        folded = String(ia[1] * ib[1]); ok_fold = True
                    elif op == UInt8(47) and ib[1] != 0:
                        folded = String(ia[1] // ib[1]); ok_fold = True
            else:
                var fa = _try_parse_float(a_str)
                var fb = _try_parse_float(b_str)
                if fa[0] and fb[0]:
                    if op == UInt8(43):
                        folded = _format_f64_wgsl(fa[1] + fb[1]); ok_fold = True
                    elif op == UInt8(45):
                        folded = _format_f64_wgsl(fa[1] - fb[1]); ok_fold = True
                    elif op == UInt8(42):
                        folded = _format_f64_wgsl(fa[1] * fb[1]); ok_fold = True
                    elif op == UInt8(47) and fb[1] != 0.0:
                        folded = _format_f64_wgsl(fa[1] / fb[1]); ok_fold = True
            if ok_fold:
                var next_s = _slice_bytes(expr, 0, a_start) + folded + _slice_bytes(expr, b_end, n)
                return (next_s, True)
            i = a_end
        else:
            i += 1
    return (expr, False)


def _fold_const_binary_exprs(expr: String) -> String:
    var s = expr
    for _ in range(12):
        var r1 = _fold_const_binary_pass(s, True)
        if r1[1]:
            s = r1[0]
            continue
        var r2 = _fold_const_binary_pass(s, False)
        if r2[1]:
            s = r2[0]
            continue
        break
    return s


def _apply_comptime_folding(expr: String, ct_num_names: List[String], ct_num_raw: List[String]) -> String:
    var s = _substitute_idents_simultaneous(expr, ct_num_names, ct_num_raw, False)
    return _fold_const_binary_exprs(s)


def _expand_comptime_for_loops(
    lines_in: List[String],
    lnos_in: List[Int],
    mut unrolled_loops: Int,
) -> Tuple[List[String], List[Int]]:
    """Expand `comptime for <var> in range(<N>):` (constant N <= 16, including comptime ints) before compilation."""
    var cur_lines = lines_in.copy()
    var cur_lnos = lnos_in.copy()

    for _ in range(4):
        var ct_int_names = List[String]()
        var ct_int_vals = List[String]()
        var out_lines = List[String]()
        var out_lnos = List[Int]()
        var did_unroll = False
        var n = len(cur_lines)
        var i = 0

        while i < n:
            var trimmed = _strip(cur_lines[i])
            var indent = _count_indent(cur_lines[i])

            # Track `comptime NAME[: Int] = INT_EXPR` for resolving loop bounds
            if trimmed.startswith("comptime ") and not trimmed.startswith("comptime for "):
                var rest = _slice_bytes(trimmed, 9, trimmed.byte_length())
                var eq = rest.find("=").or_else(-1)
                if eq > 0:
                    var lhs = _strip(_slice_bytes(rest, 0, eq))
                    var rhs = _strip(_slice_bytes(rest, eq + 1, rest.byte_length()))
                    var col = lhs.find(":").or_else(-1)
                    var cn = _strip(_slice_bytes(lhs, 0, col)) if col > 0 else lhs
                    var folded_rhs = _apply_comptime_folding(rhs, ct_int_names, ct_int_vals)
                    var pi = _try_parse_int(folded_rhs)
                    if pi[0]:
                        ct_int_names.append(cn)
                        ct_int_vals.append(String(pi[1]))

            if trimmed.startswith("comptime for ") and trimmed.endswith(":"):
                var in_pos = trimmed.find(" in range(").or_else(-1)
                var rp = trimmed.find("):").or_else(-1)
                if in_pos > 13 and rp > in_pos:
                    var ivar = _strip(_slice_bytes(trimmed, 13, in_pos))
                    var parts = _split_top_level(_slice_bytes(trimmed, in_pos + 10, rp), UInt8(44))
                    var start_i = 0
                    var end_i = -1
                    var valid_bounds = False
                    if len(parts) == 1:
                        var ef = _apply_comptime_folding(parts[0], ct_int_names, ct_int_vals)
                        var pe = _try_parse_int(ef)
                        if pe[0]:
                            end_i = pe[1]
                            valid_bounds = True
                    elif len(parts) >= 2:
                        var sf = _apply_comptime_folding(parts[0], ct_int_names, ct_int_vals)
                        var ef = _apply_comptime_folding(parts[1], ct_int_names, ct_int_vals)
                        var ps = _try_parse_int(sf)
                        var pe = _try_parse_int(ef)
                        if ps[0] and pe[0]:
                            start_i = ps[1]
                            end_i = pe[1]
                            valid_bounds = True

                    var trip = end_i - start_i
                    if valid_bounds and trip >= 0 and trip <= 16:
                        # Collect body lines strictly more indented than loop header
                        var body_lines = List[String]()
                        var body_lnos = List[Int]()
                        var j = i + 1
                        var min_body_indent = 100000
                        while j < n:
                            var bj_ind = _count_indent(cur_lines[j])
                            if bj_ind <= indent:
                                break
                            if bj_ind < min_body_indent:
                                min_body_indent = bj_ind
                            body_lines.append(cur_lines[j])
                            body_lnos.append(cur_lnos[j])
                            j += 1

                        # Collect local `var NAME` declared inside the unrolled body so each copy has unique names
                        var local_vars = List[String]()
                        for bi in range(len(body_lines)):
                            var bt = _strip(body_lines[bi])
                            if bt.startswith("var "):
                                var vrest = _slice_bytes(bt, 4, bt.byte_length())
                                var veq = vrest.find("=").or_else(-1)
                                var vcol = vrest.find(":").or_else(-1)
                                var cut = veq if (veq > 0 and (vcol < 0 or veq < vcol)) else vcol
                                var vn = _strip(_slice_bytes(vrest, 0, cut)) if cut > 0 else _strip(vrest)
                                if vn.byte_length() > 0:
                                    var seen = False
                                    for lvi in range(len(local_vars)):
                                        if local_vars[lvi] == vn:
                                            seen = True
                                            break
                                    if not seen:
                                        local_vars.append(vn)

                        var dedent = (min_body_indent - indent) if min_body_indent < 100000 else 0
                        for k in range(start_i, end_i):
                            var sub_names = List[String]()
                            var sub_repls = List[String]()
                            sub_names.append(ivar)
                            sub_repls.append(String(k))
                            for lvi in range(len(local_vars)):
                                sub_names.append(local_vars[lvi])
                                sub_repls.append(local_vars[lvi] + "_u" + String(k))
                            for bi in range(len(body_lines)):
                                var bl = body_lines[bi]
                                var rel_ind = max(0, _count_indent(bl) - dedent)
                                var pad = String("")
                                for _ in range(rel_ind):
                                    pad += " "
                                var rewritten = _substitute_idents_simultaneous(_strip(bl), sub_names, sub_repls, False)
                                out_lines.append(pad + rewritten)
                                out_lnos.append(body_lnos[bi])

                        unrolled_loops += 1
                        did_unroll = True
                        i = j
                        continue

            out_lines.append(cur_lines[i])
            out_lnos.append(cur_lnos[i])
            i += 1

        cur_lines = out_lines^
        cur_lnos = out_lnos^
        if not did_unroll:
            break

    return (cur_lines^, cur_lnos^)


# ============================================================================
# -O3 Strength Reduction & Hardware Intrinsic Optimization Pass
# ============================================================================


def _is_simple_pos_atom(s: String) -> Bool:
    """True if `s` is a simple identifier/member-access or positive numeric literal (safe to square)."""
    var t = _strip(s)
    var b = t.as_bytes()
    var n = len(b)
    if n == 0:
        return False
    # Positive numeric literal (digits, optional single '.', optional trailing 'f')
    if _is_digit(b[0]):
        var dots = 0
        for i in range(n):
            var c = b[i]
            if c == UInt8(46):
                dots += 1
                if dots > 1:
                    return False
            elif c == UInt8(102) and i == n - 1:
                continue
            elif not _is_digit(c):
                return False
        return True
    # Identifier or dotted member access (e.g., `r`, `u.radius`)
    if _is_ident_char(b[0]):
        for i in range(n):
            if not (_is_ident_char(b[i]) or b[i] == UInt8(46)):
                return False
        return True
    return False


def _replace_pow2_div(expr: String, denom: String, recip: String, mut reductions: Int) -> String:
    """Replace exact power-of-two float divisions `/ 2.0` -> `* 0.5`, `/ 4.0` -> `* 0.25`, `/ 8.0` -> `* 0.125`."""
    var s = expr
    var pat = String("/ ") + denom
    var pos = 0
    while True:
        var idx = _find_from(s, pat, pos)
        if idx < 0:
            break
        var sb = s.as_bytes()
        var after = idx + pat.byte_length()
        # Reject `//` comment and reject prefix of longer number like `/ 2.05` or `/ 2.0e3`
        var prev_slash = idx > 0 and sb[idx - 1] == UInt8(47)
        var next_bad = after < len(sb) and (_is_ident_char(sb[after]) or sb[after] == UInt8(46))
        if prev_slash or next_bad:
            pos = idx + 1
            continue
        s = _slice_bytes(s, 0, idx) + "* " + recip + _slice_bytes(s, after, s.byte_length())
        reductions += 1
        pos = idx + 2 + recip.byte_length()
    return s


def _optimize_expr_strength(expr: String, mut reductions: Int) -> String:
    """Apply GPU hardware strength reductions: `pow(x, 2/3/4/0.5)`, `1.0 / sqrt(x) -> inverseSqrt(x)`, `length(v) < r -> dot(v, v) < ((r) * (r))`, and `/ 2.0|/ 4.0|/ 8.0` reciprocals."""
    var s = expr

    # 1. `pow(ARG, 2.0|3.0|4.0|0.5)` -> FMUL chains or `sqrt(ARG)`
    var pow_pos = 0
    while True:
        var idx = _find_from(s, "pow(", pow_pos)
        if idx < 0:
            break
        var sb = s.as_bytes()
        if idx > 0 and _is_ident_char(sb[idx - 1]):
            pow_pos = idx + 4
            continue
        var lp = idx + 3
        var rp = _find_matching_paren(s, lp)
        if rp < 0:
            break
        var args = _split_top_level(_slice_bytes(s, lp + 1, rp), UInt8(44))
        if len(args) == 2:
            var a = args[0]
            var e = args[1]
            if e == "2.0" or e == "2.0f":
                s = _slice_bytes(s, 0, idx) + "((" + a + ") * (" + a + "))" + _slice_bytes(s, rp + 1, s.byte_length())
                reductions += 1
                pow_pos = idx
                continue
            elif e == "3.0" or e == "3.0f":
                s = _slice_bytes(s, 0, idx) + "((" + a + ") * (" + a + ") * (" + a + "))" + _slice_bytes(s, rp + 1, s.byte_length())
                reductions += 1
                pow_pos = idx
                continue
            elif e == "4.0" or e == "4.0f":
                s = _slice_bytes(s, 0, idx) + "(((" + a + ") * (" + a + ")) * ((" + a + ") * (" + a + ")))" + _slice_bytes(s, rp + 1, s.byte_length())
                reductions += 1
                pow_pos = idx
                continue
            elif e == "0.5" or e == "0.5f":
                s = _slice_bytes(s, 0, idx) + "sqrt(" + a + ")" + _slice_bytes(s, rp + 1, s.byte_length())
                reductions += 1
                pow_pos = idx
                continue
        pow_pos = lp + 1

    # 2. `1.0 / sqrt(ARG)` -> `inverseSqrt(ARG)` (1 GPU SFU instruction instead of sqrt + rcp!)
    while True:
        var idx = s.find("1.0 / sqrt(").or_else(-1)
        if idx < 0:
            break
        var lp = idx + 10
        var rp = _find_matching_paren(s, lp)
        if rp < 0:
            break
        var arg = _slice_bytes(s, lp + 1, rp)
        s = _slice_bytes(s, 0, idx) + "inverseSqrt(" + arg + ")" + _slice_bytes(s, rp + 1, s.byte_length())
        reductions += 1

    # 3. `length(v) < r` -> `dot(v, v) < ((r) * (r))` (sqrt-free squared-distance check!)
    var len_pos = 0
    while True:
        var idx = _find_from(s, "length(", len_pos)
        if idx < 0:
            break
        var sb = s.as_bytes()
        if idx > 0 and _is_ident_char(sb[idx - 1]):
            len_pos = idx + 7
            continue
        # Ensure nothing higher-precedence binds tighter on the left (`*`, `/`, `+`, `-`)
        var lchk = idx - 1
        while lchk >= 0 and (sb[lchk] == UInt8(32) or sb[lchk] == UInt8(9)):
            lchk -= 1
        var left_ok = True
        if lchk >= 0:
            var lc = sb[lchk]
            if lc == UInt8(42) or lc == UInt8(47) or lc == UInt8(43) or lc == UInt8(45):
                left_ok = False
        var lp = idx + 6
        var rp = _find_matching_paren(s, lp)
        if rp < 0 or not left_ok:
            len_pos = idx + 7
            continue
        var k = rp + 1
        while k < len(sb) and (sb[k] == UInt8(32) or sb[k] == UInt8(9)):
            k += 1
        if k < len(sb) and sb[k] == UInt8(60) and (k + 1 >= len(sb) or sb[k + 1] != UInt8(61)):  # `<` (not `<=`)
            var r_start = k + 1
            while r_start < len(sb) and (sb[r_start] == UInt8(32) or sb[r_start] == UInt8(9)):
                r_start += 1
            var r_end = r_start
            while r_end < len(sb) and (_is_ident_char(sb[r_end]) or sb[r_end] == UInt8(46)):
                r_end += 1
            var r_tok = _slice_bytes(s, r_start, r_end)
            # Check following non-space char doesn't bind tighter (`(`, `[`, `*`, `/`, `+`, `-`)
            var after_r = r_end
            while after_r < len(sb) and (sb[after_r] == UInt8(32) or sb[after_r] == UInt8(9)):
                after_r += 1
            var right_ok = True
            if after_r < len(sb):
                var rc = sb[after_r]
                if rc != UInt8(41) and rc != UInt8(38) and rc != UInt8(124) and rc != UInt8(44) and rc != UInt8(59):
                    right_ok = False
            if right_ok and _is_simple_pos_atom(r_tok):
                var v = _strip(_slice_bytes(s, lp + 1, rp))
                var replacement = "dot(" + v + ", " + v + ") < ((" + r_tok + ") * (" + r_tok + "))"
                s = _slice_bytes(s, 0, idx) + replacement + _slice_bytes(s, r_end, s.byte_length())
                reductions += 1
                len_pos = idx + replacement.byte_length()
                continue
        len_pos = lp + 1

    # 4. Exact power-of-two float reciprocal multiplications
    s = _replace_pow2_div(s, "2.0", "0.5", reductions)
    s = _replace_pow2_div(s, "4.0", "0.25", reductions)
    s = _replace_pow2_div(s, "8.0", "0.125", reductions)
    return s


# ============================================================================
# -O3 Loop-Invariant Code Motion (LICM) & Per-Pixel ALU Estimator
# ============================================================================


def _extract_loop_mutated_vars(loop_lines: List[String], loop_var: String) -> List[String]:
    """Collect all variable names modified inside a loop body (including the loop counter)."""
    var muts = List[String]()
    muts.append(loop_var)
    for i in range(len(loop_lines)):
        var t = _strip(loop_lines[i])
        var lhs = String("")
        if t.startswith("var "):
            var rest = _slice_bytes(t, 4, t.byte_length())
            var eq = rest.find("=").or_else(-1)
            if eq > 0:
                lhs = _strip(_slice_bytes(rest, 0, eq))
                var col = lhs.find(":").or_else(-1)
                if col > 0:
                    lhs = _strip(_slice_bytes(lhs, 0, col))
        else:
            var eq = t.find("=").or_else(-1)
            if eq > 0:
                # Reject `==`, `!=`, `<=`, `>=`
                var b = t.as_bytes()
                var prev_c = b[eq - 1]
                var next_c = b[eq + 1] if (eq + 1 < len(b)) else UInt8(0)
                if next_c != UInt8(61) and prev_c != UInt8(33) and prev_c != UInt8(60) and prev_c != UInt8(62):
                    var raw_l = _strip(_slice_bytes(t, 0, eq))
                    if raw_l.endswith("+") or raw_l.endswith("-") or raw_l.endswith("*") or raw_l.endswith("/"):
                        raw_l = _strip(_slice_bytes(raw_l, 0, raw_l.byte_length() - 1))
                    var dot = raw_l.find(".").or_else(-1)
                    lhs = _strip(_slice_bytes(raw_l, 0, dot)) if dot > 0 else raw_l
        if lhs.byte_length() > 0:
            muts.append(lhs)
    return muts^


def _expr_uses_any(expr: String, names: List[String]) -> Bool:
    for i in range(len(names)):
        if _contains_ident(expr, names[i]):
            return True
    return False


def _estimate_wgsl_alu_ops(wgsl: String) -> Int:
    """Estimate per-pixel weighted GPU ALU cost (trig/pow/sqrt=4, div=2, mul/add=1, loops weighted by trip count)."""
    var lines = _split_lines(wgsl)
    var cost = 0
    var loop_mult = 1
    var loop_brace_depths = List[Int]()
    var brace_depth = 0

    for i in range(len(lines)):
        var t = _strip(lines[i])
        if t.startswith("//") or t.byte_length() == 0:
            continue
        # Detect `for (var i: i32 = i32(0i); i < i32(48); i++)`
        if t.startswith("for ("):
            var lt = t.find("< i32(").or_else(-1)
            if lt > 0:
                var rp = _find_matching_paren(t, lt + 5)
                if rp > lt + 6:
                    var num_s = _strip(_slice_bytes(t, lt + 6, rp))
                    var trip = 16
                    if num_s == "48": trip = 48
                    elif num_s == "64": trip = 64
                    elif num_s == "32": trip = 32
                    elif num_s == "16": trip = 16
                    elif num_s == "6": trip = 6
                    elif num_s == "2": trip = 3
                    loop_mult *= trip
                    loop_brace_depths.append(brace_depth + 1)

        var line_cost = 0
        if t.find("sin(").or_else(-1) >= 0: line_cost += 6
        if t.find("cos(").or_else(-1) >= 0: line_cost += 6
        if t.find("pow(").or_else(-1) >= 0: line_cost += 8
        if t.find("exp(").or_else(-1) >= 0: line_cost += 6
        if t.find("sqrt(").or_else(-1) >= 0: line_cost += 5
        if t.find("inverseSqrt(").or_else(-1) >= 0: line_cost += 2
        if t.find("normalize(").or_else(-1) >= 0: line_cost += 4
        if t.find("length(").or_else(-1) >= 0: line_cost += 4
        if t.find("dot(").or_else(-1) >= 0: line_cost += 2
        if t.find(" * ").or_else(-1) >= 0: line_cost += 1
        if t.find(" / ").or_else(-1) >= 0: line_cost += 3
        cost += line_cost * loop_mult

        var b = t.as_bytes()
        for k in range(len(b)):
            if b[k] == UInt8(123):
                brace_depth += 1
            elif b[k] == UInt8(125):
                if len(loop_brace_depths) > 0 and brace_depth == loop_brace_depths[len(loop_brace_depths) - 1]:
                    _ = loop_brace_depths.pop()
                    loop_mult = 1
                brace_depth = max(0, brace_depth - 1)
    return cost


def _apply_wgsl_licm_pass(wgsl: String, mut hoisted_count: Int) -> String:
    """Post-emission WGSL `-O3` LICM pass: hoists loop-invariant `var x = expr;` statements out of `for` loops."""
    var lines = _split_lines(wgsl)
    var out = List[String]()
    var n = len(lines)
    var i = 0

    while i < n:
        var t = _strip(lines[i])
        if t.startswith("for (var ") and t.endswith("{"):
            # Extract loop counter name
            var rest = _slice_bytes(t, 9, t.byte_length())
            var col = rest.find(":").or_else(-1)
            var loop_var = _strip(_slice_bytes(rest, 0, col)) if col > 0 else String("i")

            # Collect full loop body up to matching closing brace
            var body = List[String]()
            var depth = 1
            var j = i + 1
            while j < n and depth > 0:
                var lb = lines[j].as_bytes()
                for k in range(len(lb)):
                    if lb[k] == UInt8(123): depth += 1
                    elif lb[k] == UInt8(125): depth -= 1
                if depth > 0:
                    body.append(lines[j])
                j += 1

            # Identify variables mutated inside the loop; any `var` whose RHS uses NONE of them is invariant!
            var mutated = _extract_loop_mutated_vars(body, loop_var)
            var hoisted = List[String]()
            var remaining = List[String]()
            var loop_indent = _indent_str(_count_indent(lines[i]) // 4)

            for bi in range(len(body)):
                var bt = _strip(body[bi])
                var can_hoist = False
                if bt.startswith("var ") and bt.endswith(";"):
                    var eq = bt.find("=").or_else(-1)
                    if eq > 4:
                        var lhs_raw = _strip(_slice_bytes(bt, 4, eq))
                        var cpos = lhs_raw.find(":").or_else(-1)
                        var vname = _strip(_slice_bytes(lhs_raw, 0, cpos)) if cpos > 0 else lhs_raw
                        var rhs = _strip(_slice_bytes(bt, eq + 1, bt.byte_length() - 1))
                        # Check if vname is only assigned once AND rhs doesn't depend on loop-varying vars
                        var rhs_depends = False
                        for mi in range(len(mutated)):
                            if mutated[mi] != vname and _contains_ident(rhs, mutated[mi]):
                                rhs_depends = True
                                break
                        # Must be at direct loop body depth (not nested inside an `if` inside the loop)
                        var is_direct = _count_indent(body[bi]) == _count_indent(lines[i]) + 4
                        if is_direct and (not rhs_depends) and (rhs.find("sin(").or_else(-1) >= 0 or rhs.find("cos(").or_else(-1) >= 0 or rhs.find("normalize(").or_else(-1) >= 0 or rhs.find("u.").or_else(-1) >= 0):
                            can_hoist = True
                            # Remove vname from mutated so subsequent invariant vars depending on it can hoist too!
                            var new_mut = List[String]()
                            for mi in range(len(mutated)):
                                if mutated[mi] != vname:
                                    new_mut.append(mutated[mi])
                            mutated = new_mut^
                if can_hoist:
                    hoisted.append(loop_indent + bt + " // [Flint -O3 LICM hoisted]")
                    hoisted_count += 1
                else:
                    remaining.append(body[bi])

            for hi in range(len(hoisted)):
                out.append(hoisted[hi])
            out.append(lines[i])
            for ri in range(len(remaining)):
                out.append(remaining[ri])
            if j - 1 < n:
                out.append(lines[j - 1])
            i = j
            continue

        out.append(lines[i])
        i += 1

    var joined = String("")
    for k in range(len(out)):
        joined += out[k] + "\n"
    return joined


def _apply_wgsl_tet_normal_and_cse_pass(wgsl: String, mut tet_count: Int, mut cse_count: Int) -> String:
    """-O3 Pass 4+5: Reuse hoisted uniform vars (CSE) & rewrite 6-tap central-diff normals -> 4-tap tetrahedral."""
    var lines = _split_lines(wgsl)
    var out = List[String]()
    var n = len(lines)

    # Track hoisted `var NAME = RHS;` expressions for simple CSE reuse inside the same function
    var hoisted_names = List[String]()
    var hoisted_rhs = List[String]()

    var i = 0
    while i < n:
        var t = _strip(lines[i])
        if t.find("[Flint -O3 LICM hoisted]").or_else(-1) >= 0 and t.startswith("var "):
            var eq = t.find("=").or_else(-1)
            var semi = t.find(";").or_else(-1)
            if eq > 4 and semi > eq:
                var vn = _strip(_slice_bytes(t, 4, eq))
                var col = vn.find(":").or_else(-1)
                if col > 0: vn = _strip(_slice_bytes(vn, 0, col))
                hoisted_names.append(vn)
                hoisted_rhs.append(_strip(_slice_bytes(t, eq + 1, semi)))
            out.append(lines[i])
            i += 1
            continue

        # CSE: if a later `var X = SAME_RHS;` matches an already-hoisted RHS, alias it directly (0 trig ops!)
        if t.startswith("var ") and t.endswith(";"):
            var eq = t.find("=").or_else(-1)
            if eq > 4:
                var vn = _strip(_slice_bytes(t, 4, eq))
                var rhs = _strip(_slice_bytes(t, eq + 1, t.byte_length() - 1))
                var matched = String("")
                for hi in range(len(hoisted_names)):
                    if rhs == hoisted_rhs[hi]:
                        matched = hoisted_names[hi]
                        break
                if matched.byte_length() > 0:
                    var pad = _indent_str(_count_indent(lines[i]) // 4)
                    out.append(pad + "var " + vn + " = " + matched + "; // [Flint -O3 CSE reused hoisted]")
                    cse_count += 1
                    i += 1
                    continue

        # 6-tap central-diff SDF normal pattern -> 4-tap tetrahedral gradient (33% fewer SDF calls!)
        if i + 3 < n:
            var t0 = _strip(lines[i])
            var t1 = _strip(lines[i + 1])
            var t2 = _strip(lines[i + 2])
            var t3 = _strip(lines[i + 3])
            if (
                t0.startswith("var nx = map_scene(hp + vec3<f32>(eps, 0.0, 0.0),")
                and t1.startswith("var ny = map_scene(hp + vec3<f32>(0.0, eps, 0.0),")
                and t2.startswith("var nz = map_scene(hp + vec3<f32>(0.0, 0.0, eps),")
                and t3 == "var n = normalize(vec3<f32>(nx, ny, nz));"
            ):
                # Extract extra args after `(hp + vec3<f32>(eps, 0.0, 0.0)` up to `)`
                var args_start = t0.find("eps, 0.0, 0.0)").or_else(-1)
                var args_end = t0.find(") - map_scene(").or_else(-1)
                if args_start > 0 and args_end > args_start + 14:
                    var tail_args = _slice_bytes(t0, args_start + 14, args_end)
                    var pad = _indent_str(_count_indent(lines[i]) // 4)
                    out.append(pad + "// [Flint -O3 6-tap -> 4-tap tetrahedral SDF normal (-33% SDF evals)]")
                    out.append(pad + "let _tk = vec2<f32>(1.0, -1.0);")
                    out.append(
                        pad + "var n = normalize("
                        + "_tk.xyy * map_scene(hp + _tk.xyy * eps" + tail_args + ") + "
                        + "_tk.yyx * map_scene(hp + _tk.yyx * eps" + tail_args + ") + "
                        + "_tk.yxy * map_scene(hp + _tk.yxy * eps" + tail_args + ") + "
                        + "_tk.xxx * map_scene(hp + _tk.xxx * eps" + tail_args + "));"
                    )
                    tet_count += 1
                    i += 4
                    continue

        out.append(lines[i])
        i += 1

    var joined = String("")
    for k in range(len(out)):
        joined += out[k] + "\n"
    return joined


def _apply_wgsl_ssa_let_and_dce_pass(wgsl: String, mut promoted_let: Int, mut dead_eliminated: Int) -> String:
    """-O3 Pass 6+7: Eliminate dead variables/stores after comptime pruning (DCE) & promote single-assignment `var` -> SSA `let`."""
    var lines = _split_lines(wgsl)
    var n = len(lines)

    # First identify dead variables (declared `var x`, maybe assigned `x = ...`, never read in any RHS/expr)
    var dead_vars = List[String]()
    var var_names = List[String]()
    for i in range(n):
        var t = _strip(lines[i])
        if t.startswith("var ") and not t.startswith("var<"):
            var eq = t.find("=").or_else(-1)
            var semi = t.find(";").or_else(-1)
            var end_n = eq if eq > 4 else semi
            if end_n > 4:
                var vn = _strip(_slice_bytes(t, 4, end_n))
                var col = vn.find(":").or_else(-1)
                if col > 0:
                    vn = _strip(_slice_bytes(vn, 0, col))
                if vn.byte_length() > 0:
                    var_names.append(vn)

    # Count reads vs reassignments per declared var across the module
    var single_assign_vars = List[String]()
    for vi in range(len(var_names)):
        var vn = var_names[vi]
        var reads = 0
        var muts = 0
        for i in range(n):
            var raw_no_cmt = lines[i]
            var cpos = raw_no_cmt.find("//").or_else(-1)
            if cpos >= 0:
                raw_no_cmt = _slice_bytes(raw_no_cmt, 0, cpos)
            var t = _strip(raw_no_cmt)
            if not _contains_ident(t, vn):
                continue
            if t.startswith("var " + vn + " ") or t.startswith("var " + vn + ":") or t.startswith("var " + vn + "="):
                var eq = t.find("=").or_else(-1)
                if eq < 0:
                    muts += 1  # uninitialized `var out: VOut;` must stay `var`
                elif _contains_ident(_slice_bytes(t, eq + 1, t.byte_length()), vn):
                    reads += 1
            elif t.startswith(vn + " =") or t.startswith(vn + "+=") or t.startswith(vn + " +=") or t.startswith(vn + "-=") or t.startswith(vn + " -=") or t.startswith(vn + "*=") or t.startswith(vn + " *=") or t.startswith(vn + "/=") or t.startswith(vn + " /=") or t.startswith(vn + ".") or t.startswith(vn + "["):
                muts += 1
                var eq = t.find("=").or_else(-1)
                if eq > 0 and _contains_ident(_slice_bytes(t, eq + 1, t.byte_length()), vn):
                    reads += 1
                if t.startswith(vn + ".") and (eq < 0 or t.find(".").or_else(999) > eq):
                    reads += 1
            elif t.find("&" + vn).or_else(-1) >= 0:
                muts += 1
                reads += 1
            else:
                reads += 1
        if reads == 0:
            dead_vars.append(vn)
        elif muts == 0:
            single_assign_vars.append(vn)

    var out = List[String]()
    for i in range(n):
        var t = _strip(lines[i])
        var drop = False
        for di in range(len(dead_vars)):
            var dv = dead_vars[di]
            if t.startswith("var " + dv + ":") or t.startswith("var " + dv + " ") or t.startswith("var " + dv + "=") or t.startswith(dv + " ="):
                drop = True
                dead_eliminated += 1
                break
        if drop:
            continue
        var line_out = lines[i]
        if t.startswith("var ") and not t.startswith("var<"):
            var eq = t.find("=").or_else(-1)
            if eq > 4:
                var vn = _strip(_slice_bytes(t, 4, eq))
                var col = vn.find(":").or_else(-1)
                if col > 0:
                    vn = _strip(_slice_bytes(vn, 0, col))
                var promote = False
                for si in range(len(single_assign_vars)):
                    if single_assign_vars[si] == vn:
                        promote = True
                        break
                if promote:
                    var pos_v = line_out.find("var ").or_else(-1)
                    if pos_v >= 0:
                        line_out = _slice_bytes(line_out, 0, pos_v) + "let " + _slice_bytes(line_out, pos_v + 4, line_out.byte_length())
                        promoted_let += 1
        out.append(line_out)

    var joined = String("")
    for k in range(len(out)):
        joined += out[k] + "\n"
    return joined


# ============================================================================
# Pillar 1: -O3 Single-Expression Helper Inlining & Dead Helper Pruning
# ============================================================================


def _extract_wgsl_param_name(param: String) -> String:
    var col = param.find(":").or_else(-1)
    if col <= 0:
        return String("")
    var left = _strip(_slice_bytes(param, 0, col))
    var b = left.as_bytes()
    var end = len(b)
    while end > 0 and not _is_ident_char(b[end - 1]):
        end -= 1
    var start = end
    while start > 0 and _is_ident_char(b[start - 1]):
        start -= 1
    return _slice_bytes(left, start, end)


def _strip_wgsl_line_comment(line: String) -> Tuple[String, String]:
    var pos = line.find("//").or_else(-1)
    if pos < 0:
        return (line, String(""))
    return (_slice_bytes(line, 0, pos), _slice_bytes(line, pos, line.byte_length()))


def _apply_wgsl_inline_and_prune_helpers_pass(
    wgsl: String,
    mut inlined_calls: Int,
    mut dead_fns_pruned: Int,
) -> String:
    """-O3 Pass: Inline single-expression non-entry helper functions & prune dead unreferenced helpers."""
    var lines = _split_lines(wgsl)

    # Phase A: Detect single-expression non-entry helpers and inline calls (up to 4 fixed-point passes)
    for _ in range(4):
        var helper_names = List[String]()
        var helper_params = List[List[String]]()
        var helper_exprs = List[String]()
        var n = len(lines)
        var i = 0

        while i < n:
            var t = _strip(lines[i])
            if _count_indent(lines[i]) == 0 and t.startswith("fn ") and t.endswith("{"):
                # Check if immediately preceded by @vertex / @fragment / @compute
                var is_entry = False
                var p = i - 1
                while p >= 0 and _strip(lines[p]).byte_length() == 0:
                    p -= 1
                if p >= 0:
                    var pt = _strip(lines[p])
                    if pt.startswith("@vertex") or pt.startswith("@fragment") or pt.startswith("@compute"):
                        is_entry = True

                # Find matching closing brace of function
                var depth = 1
                var j = i + 1
                var body_stmts = List[String]()
                while j < n and depth > 0:
                    var sc = _strip_wgsl_line_comment(lines[j])[0]
                    var sb = sc.as_bytes()
                    for k in range(len(sb)):
                        if sb[k] == UInt8(123): depth += 1
                        elif sb[k] == UInt8(125): depth -= 1
                    if depth > 0:
                        var st = _strip(sc)
                        if st.byte_length() > 0:
                            body_stmts.append(st)
                    j += 1

                if (not is_entry) and len(body_stmts) == 1:
                    var stmt = body_stmts[0]
                    if stmt.startswith("return ") and stmt.endswith(";"):
                        var lp = t.find("(").or_else(-1)
                        var rp = _find_matching_paren(t, lp) if lp >= 0 else -1
                        if lp > 3 and rp > lp:
                            var fname = _strip(_slice_bytes(t, 3, lp))
                            var ret_expr = _strip(_slice_bytes(stmt, 7, stmt.byte_length() - 1))
                            if fname.byte_length() > 0 and not _contains_ident(ret_expr, fname):
                                var raw_ps = _split_top_level(_slice_bytes(t, lp + 1, rp), UInt8(44))
                                var pnames = List[String]()
                                var all_ok = True
                                for pi in range(len(raw_ps)):
                                    var pn = _extract_wgsl_param_name(raw_ps[pi])
                                    if pn.byte_length() == 0:
                                        all_ok = False
                                        break
                                    pnames.append(pn)
                                if all_ok:
                                    helper_names.append(fname)
                                    helper_params.append(pnames^)
                                    helper_exprs.append(ret_expr)
                i = j
                continue
            i += 1

        if len(helper_names) == 0:
            break

        var any_inlined = False
        for li in range(len(lines)):
            var t_line = _strip(lines[li])
            if t_line.startswith("fn ") or t_line.startswith("//") or t_line.byte_length() == 0:
                continue
            var parts = _strip_wgsl_line_comment(lines[li])
            var code = parts[0]
            var cmt = parts[1]
            var line_changed = False

            for hi in range(len(helper_names)):
                var fname = helper_names[hi]
                var pat = fname + "("
                var search_pos = 0
                while True:
                    var idx = _find_from(code, pat, search_pos)
                    if idx < 0:
                        break
                    var cb = code.as_bytes()
                    var prev_bad = idx > 0 and (_is_ident_char(cb[idx - 1]) or cb[idx - 1] == UInt8(46))
                    if prev_bad:
                        search_pos = idx + pat.byte_length()
                        continue
                    var lp = idx + fname.byte_length()
                    var rp = _find_matching_paren(code, lp)
                    if rp < 0:
                        break
                    var arg_inner = _strip(_slice_bytes(code, lp + 1, rp))
                    var args = _split_top_level(arg_inner, UInt8(44)) if arg_inner.byte_length() > 0 else List[String]()
                    if len(args) != len(helper_params[hi]):
                        search_pos = lp + 1
                        continue
                    var expanded = _substitute_idents_simultaneous(helper_exprs[hi], helper_params[hi], args, True)
                    var wrapped = "(" + expanded + ")"
                    code = _slice_bytes(code, 0, idx) + wrapped + _slice_bytes(code, rp + 1, code.byte_length())
                    inlined_calls += 1
                    any_inlined = True
                    line_changed = True
                    search_pos = idx + wrapped.byte_length()

            if line_changed:
                lines[li] = code + cmt

        if not any_inlined:
            break

    # Phase B: Dead helper function elimination (fixed-point loop)
    for _ in range(8):
        var fn_starts = List[Int]()
        var fn_ends = List[Int]()
        var fn_names = List[String]()
        var fn_is_entry = List[Bool]()
        var n = len(lines)
        var i = 0

        while i < n:
            var t = _strip(lines[i])
            if _count_indent(lines[i]) == 0 and t.startswith("fn ") and t.endswith("{"):
                var is_entry = False
                var p = i - 1
                while p >= 0 and _strip(lines[p]).byte_length() == 0:
                    p -= 1
                if p >= 0:
                    var pt = _strip(lines[p])
                    if pt.startswith("@vertex") or pt.startswith("@fragment") or pt.startswith("@compute"):
                        is_entry = True
                var lp = t.find("(").or_else(-1)
                var fname = _strip(_slice_bytes(t, 3, lp)) if lp > 3 else String("")
                var depth = 1
                var j = i + 1
                while j < n and depth > 0:
                    var sc = _strip_wgsl_line_comment(lines[j])[0]
                    var sb = sc.as_bytes()
                    for k in range(len(sb)):
                        if sb[k] == UInt8(123): depth += 1
                        elif sb[k] == UInt8(125): depth -= 1
                    j += 1
                fn_starts.append(i)
                fn_ends.append(j - 1)
                fn_names.append(fname)
                fn_is_entry.append(is_entry)
                i = j
                continue
            i += 1

        var drop_line = List[Bool]()
        for _ in range(n):
            drop_line.append(False)

        var pruned_this_round = False
        for fi in range(len(fn_names)):
            if fn_is_entry[fi] or fn_names[fi].byte_length() == 0:
                continue
            var fname = fn_names[fi]
            var s_idx = fn_starts[fi]
            var e_idx = fn_ends[fi]
            var used_elsewhere = False
            for li in range(n):
                if li >= s_idx and li <= e_idx:
                    continue
                var code_only = _strip_wgsl_line_comment(lines[li])[0]
                if _contains_ident(code_only, fname):
                    used_elsewhere = True
                    break
            if not used_elsewhere:
                for li in range(s_idx, e_idx + 1):
                    drop_line[li] = True
                if e_idx + 1 < n and _strip(lines[e_idx + 1]).byte_length() == 0:
                    drop_line[e_idx + 1] = True
                dead_fns_pruned += 1
                pruned_this_round = True

        if not pruned_this_round:
            break

        var next_lines = List[String]()
        for li in range(n):
            if not drop_line[li]:
                next_lines.append(lines[li])
        lines = next_lines^

    var joined = String("")
    for k in range(len(lines)):
        joined += lines[k] + "\n"
    return joined


# ============================================================================
# Pillar 3: WGSL `std140`/`std430` Struct Alignment Analyzer & `bind_group_json`
# ============================================================================


def _round_up(val: Int, align: Int) -> Int:
    if align <= 1:
        return val
    return ((val + align - 1) // align) * align


def _wgsl_type_align_size(wgsl_ty: String, layouts: List[WgslStructLayout]) -> Tuple[Int, Int]:
    """Return WGSL `(align, size)` in bytes per WebGPU WGSL Spec §13.4.3."""
    var t = _strip(wgsl_ty)
    if t == "f32" or t == "i32" or t == "u32" or t == "bool" or t == "atomic<u32>" or t == "atomic<i32>":
        return (4, 4)
    if t == "f16":
        return (2, 2)
    if t == "vec2<f32>" or t == "vec2<i32>" or t == "vec2<u32>":
        return (8, 8)
    if t == "vec2<f16>":
        return (4, 4)
    if t == "vec3<f32>" or t == "vec3<i32>" or t == "vec3<u32>":
        return (16, 12)
    if t == "vec3<f16>":
        return (8, 6)
    if t == "vec4<f32>" or t == "vec4<i32>" or t == "vec4<u32>":
        return (16, 16)
    if t == "vec4<f16>":
        return (8, 8)
    if t == "mat2x2<f32>":
        return (8, 16)
    if t == "mat3x3<f32>":
        return (16, 48)
    if t == "mat4x4<f32>":
        return (16, 64)
    if t.startswith("texture_") or t == "sampler" or t == "sampler_comparison":
        return (0, 0)
    if t.startswith("array<") and t.endswith(">"):
        var inner = _slice_bytes(t, 6, t.byte_length() - 1)
        var parts = _split_top_level(inner, UInt8(44))
        if len(parts) >= 1:
            var elem_as = _wgsl_type_align_size(parts[0], layouts)
            var ea = elem_as[0] if elem_as[0] > 0 else 4
            var es = elem_as[1]
            var stride = _round_up(es, ea)
            if len(parts) == 2:
                var cnt = _try_parse_int(parts[1])
                if cnt[0] and cnt[1] >= 0:
                    return (ea, stride * cnt[1])
            return (ea, 0)
    for i in range(len(layouts)):
        if layouts[i].name == t:
            return (layouts[i].align, layouts[i].size)
    return (4, 4)


def _is_scalar_wgsl_type(t: String) -> Bool:
    return t == "f32" or t == "i32" or t == "u32" or t == "f16" or t == "bool" or t == "atomic<u32>" or t == "atomic<i32>"


def compute_wgsl_struct_layout(
    name: String,
    field_names: List[String],
    field_types: List[String],
    field_attrs: List[String],
    is_uniform: Bool,
    existing_layouts: List[WgslStructLayout],
    mut warnings: List[String],
    mut field_needs_align16: List[Bool],
) -> WgslStructLayout:
    """Compute exact WGSL struct field offsets/sizes/alignments, detect `std140` `@uniform` traps, and mark `@align(16)`."""
    var n = len(field_names)
    field_needs_align16 = List[Bool]()
    for _ in range(n):
        field_needs_align16.append(False)

    # Pass 1: Detect natural layout & std140 uniform traps
    var cur_off = 0
    var max_align = 1
    var prev_type = String("")
    var prev_name = String("")

    for i in range(n):
        var fname = field_names[i]
        var ftype = field_types[i]
        var fattr = field_attrs[i]
        var as_pair = _wgsl_type_align_size(ftype, existing_layouts)
        var fa = as_pair[0] if as_pair[0] > 0 else 4
        var fs = as_pair[1]
        var has_explicit_align = fattr.find("@align(").or_else(-1) >= 0

        var aligned_off = _round_up(cur_off, fa)
        var gap = aligned_off - cur_off

        if is_uniform:
            var prev_is_vec3 = prev_type.startswith("vec3<")
            var cur_is_non_scalar = not _is_scalar_wgsl_type(ftype)
            var is_nested_struct_or_arr = ftype.startswith("array<")
            for li in range(len(existing_layouts)):
                if existing_layouts[li].name == ftype:
                    is_nested_struct_or_arr = True
                    break

            if prev_is_vec3 and cur_is_non_scalar:
                var eff_off = _round_up(cur_off, max(fa, 16))
                var eff_gap = eff_off - cur_off
                warnings.append(
                    "std140 uniform '" + name + "': " + prev_type + " '" + prev_name
                    + "' followed by non-scalar '" + fname + "' (" + ftype
                    + ") creates " + String(eff_gap) + "-byte padding gap at offset " + String(eff_off)
                )
                if not has_explicit_align:
                    field_needs_align16[i] = True
            elif gap > 0 and fa >= 16:
                warnings.append(
                    "std140 uniform '" + name + "': implicit " + String(gap)
                    + "-byte padding gap before '" + fname + "' (" + ftype
                    + ", align " + String(fa) + ") at offset " + String(aligned_off)
                )
                if not has_explicit_align:
                    field_needs_align16[i] = True
            elif is_nested_struct_or_arr and fa < 16:
                warnings.append(
                    "std140 uniform '" + name + "': composite field '" + fname + "' (" + ftype
                    + ") requires 16-byte uniform alignment"
                )
                if not has_explicit_align:
                    field_needs_align16[i] = True

        var eff_a = max(fa, 16) if field_needs_align16[i] else fa
        var eff_off = _round_up(cur_off, eff_a)
        cur_off = eff_off + fs
        if eff_a > max_align:
            max_align = eff_a
        prev_type = ftype
        prev_name = fname

    var raw_size = _round_up(cur_off, max_align)
    if is_uniform and n > 0 and (raw_size % 16) != 0:
        var padded = _round_up(raw_size, 16)
        warnings.append(
            "std140 uniform '" + name + "': struct size " + String(raw_size)
            + " bytes is not a multiple of 16 (aligned to " + String(padded) + " bytes with @align(16))"
        )
        if field_attrs[0].find("@align(").or_else(-1) < 0:
            field_needs_align16[0] = True

    # Pass 2: Compute final exact layout matching emitted WGSL (including auto-@align(16))
    var layout = WgslStructLayout()
    layout.name = name
    cur_off = 0
    max_align = 1
    for i in range(n):
        var fname = field_names[i]
        var ftype = field_types[i]
        var as_pair = _wgsl_type_align_size(ftype, existing_layouts)
        var fa = as_pair[0] if as_pair[0] > 0 else 4
        var fs = as_pair[1]
        if field_needs_align16[i] and fa < 16:
            fa = 16
        var aligned_off = _round_up(cur_off, fa)
        layout.fields.append(WgslFieldLayout(fname, ftype, aligned_off, fs, fa))
        cur_off = aligned_off + fs
        if fa > max_align:
            max_align = fa
    layout.align = max_align
    layout.size = _round_up(cur_off, max_align)
    layout.stride = layout.size
    return layout^


def _json_escape(s: String) -> String:
    var b = s.as_bytes()
    var out = String('"')
    for i in range(len(b)):
        var c = b[i]
        if c == UInt8(34):
            out += '\\"'
        elif c == UInt8(92):
            out += "\\\\"
        elif c == UInt8(10):
            out += "\\n"
        elif c == UInt8(13):
            out += "\\r"
        elif c == UInt8(9):
            out += "\\t"
        else:
            out += chr(Int(c))
    out += '"'
    return out


def _build_bind_group_json(resources: List[_BindResource], layouts: List[WgslStructLayout]) -> String:
    """Serialize all `@group/@binding` resources and their exact struct field layouts as valid JSON."""
    var js = String('{"bindings": [')
    for i in range(len(resources)):
        if i > 0:
            js += ", "
        var r = resources[i].copy()
        var grp_p = _try_parse_int(r.group)
        var bnd_p = _try_parse_int(r.binding)
        var grp_s = String(grp_p[1]) if grp_p[0] else String("0")
        var bnd_s = String(bnd_p[1]) if bnd_p[0] else String("0")

        var found_idx = -1
        for li in range(len(layouts)):
            if layouts[li].name == r.wgsl_type:
                found_idx = li
                break

        var sz_bytes = layouts[found_idx].size if found_idx >= 0 else _wgsl_type_align_size(r.wgsl_type, layouts)[1]

        js += '{"group": ' + grp_s
        js += ', "binding": ' + bnd_s
        js += ', "name": ' + _json_escape(r.name)
        js += ', "space": ' + _json_escape(r.space)
        js += ', "type": ' + _json_escape(r.wgsl_type)
        js += ', "struct_size_bytes": ' + String(sz_bytes)
        js += ', "fields": ['
        if found_idx >= 0:
            for fi in range(len(layouts[found_idx].fields)):
                if fi > 0:
                    js += ", "
                var f = layouts[found_idx].fields[fi].copy()
                js += '{"name": ' + _json_escape(f.name)
                js += ', "type": ' + _json_escape(f.wgsl_type)
                js += ', "offset": ' + String(f.offset)
                js += ', "size": ' + String(f.size)
                js += ', "align": ' + String(f.align) + "}"
        js += "]}"
    js += "]}"
    return js


def _flush_struct_definition(
    sname: String,
    field_names: List[String],
    field_types: List[String],
    field_attrs: List[String],
    uniform_struct_names: List[String],
    mut layouts: List[WgslStructLayout],
    mut layout_warnings: List[String],
) -> String:
    var is_uniform = False
    for ui in range(len(uniform_struct_names)):
        if uniform_struct_names[ui] == sname:
            is_uniform = True
            break
    var needs_a16 = List[Bool]()
    var layout = compute_wgsl_struct_layout(
        sname, field_names, field_types, field_attrs, is_uniform, layouts, layout_warnings, needs_a16
    )
    layouts.append(layout^)

    var out = String("struct ") + sname + " {\n"
    for fi in range(len(field_names)):
        var prefix = String("")
        if needs_a16[fi]:
            prefix += "@align(16) "
        if field_attrs[fi].byte_length() > 0:
            prefix += field_attrs[fi] + " "
        out += "    " + prefix + field_names[fi] + ": " + field_types[fi] + ",\n"
    out += "};\n\n"
    return out


# ============================================================================
# Core Compiler: Pure-Mojo GPU Shader Source -> Validated (and -O3 Optimized) WGSL
# ============================================================================


def compile_mojo_shader_to_wgsl(mojo_src: String, opt_level: Int = 3) -> MojoWgslCompileResult:
    """Compile Pure-Mojo 1.3 GPU shader code directly into spec-compliant WGSL (`opt_level`: 0=naive, 3=optimized)."""
    var res = MojoWgslCompileResult()
    res.opt_level = opt_level
    var raw_lines = _split_lines(mojo_src)
    res.lines_in = len(raw_lines)

    # Pillar 3: Join parenthesized multi-line statements before compiling
    var joined_pair = _join_multiline_statements(raw_lines)
    var lines = joined_pair[0].copy()
    var line_nos = joined_pair[1].copy()

    # Pillar 1: Expand `comptime for <var> in range(<N>):` unrolled loops
    var expanded_pair = _expand_comptime_for_loops(lines, line_nos, res.unrolled_loops)
    lines = expanded_pair[0].copy()
    line_nos = expanded_pair[1].copy()

    # Pre-scan joined lines to discover which structs are bound as `@uniform` (for std140 validation + @align(16))
    var uniform_struct_names = List[String]()
    var scan_is_uniform = False
    for si in range(len(lines)):
        var st = _strip(lines[si])
        var sind = _count_indent(lines[si])
        if sind == 0 and st.startswith("@uniform"):
            scan_is_uniform = True
        elif sind == 0 and scan_is_uniform and st.startswith("var "):
            var srest = _slice_bytes(st, 4, st.byte_length())
            var scol = srest.find(":").or_else(-1)
            if scol > 0:
                uniform_struct_names.append(_strip(_slice_bytes(srest, scol + 1, srest.byte_length())))
            scan_is_uniform = False
        elif sind == 0 and st.byte_length() > 0:
            scan_is_uniform = False

    var opt_tag = String("-O3 (inline + unroll + fold + LICM + strength opt)") if opt_level >= 3 else (
        String("-O2 (fold + LICM + strength opt)") if opt_level >= 2 else String("-O0 (unoptimized baseline)")
    )
    var header_line = String("// Compiled from Pure Mojo 1.3 -> WebGPU WGSL by Flint MojoGPU Compiler [" + opt_tag + "]\n")
    var out = String("")
    var pending_stage = String("")
    var pending_workgroup = String("64, 1, 1")
    var pending_binding_kind = String("")
    var pending_group = String("0")
    var pending_binding = String("0")
    var pending_access = String("read")

    # Compile-time boolean & numeric symbol tables for `comptime` folding & dead-branch pruning
    var ct_names = List[String]()
    var ct_bools = List[Bool]()
    var ct_num_names = List[String]()
    var ct_num_raw = List[String]()

    # Struct layout & bind-group reflection state
    var struct_layouts = List[WgslStructLayout]()
    var bind_resources = List[_BindResource]()
    var cur_struct_name = String("")
    var cur_struct_field_names = List[String]()
    var cur_struct_field_types = List[String]()
    var cur_struct_field_attrs = List[String]()

    var in_struct = False
    var in_func = False
    var cur_func_name = String("")
    var base_indent = 0
    var block_indents = List[Int]()
    var block_kinds = List[String]()
    var skip_until_indent = -1

    for li in range(len(lines)):
        var raw = lines[li]
        var trimmed = _strip(raw)
        var indent = _count_indent(raw)
        var lno = line_nos[li]

        if trimmed.byte_length() == 0:
            continue

        # Skip lines inside a `comptime`-pruned dead branch
        if skip_until_indent >= 0:
            if indent > skip_until_indent:
                continue
            else:
                skip_until_indent = -1

        # Static GPU safety guard: reject host-only memory/exception constructs
        if _contains_ident(trimmed, "List") or _contains_ident(trimmed, "Dict") or _contains_ident(trimmed, "String"):
            res.errors.append("Line " + String(lno) + ": host heap container (List/Dict/String) is forbidden in WebGPU shaders — use fixed Array[T, N] or @storage buffers")
        if _contains_ident(trimmed, "UnsafePointer") or _contains_ident(trimmed, "malloc"):
            res.errors.append("Line " + String(lno) + ": raw pointer/heap allocation is forbidden in WebGPU sandbox")
        if _contains_ident(trimmed, "raises") or _contains_ident(trimmed, "try"):
            res.errors.append("Line " + String(lno) + ": exceptions (try/raises) cannot run on GPU hardware")

        if in_struct and indent == 0:
            out += _flush_struct_definition(
                cur_struct_name,
                cur_struct_field_names,
                cur_struct_field_types,
                cur_struct_field_attrs,
                uniform_struct_names,
                struct_layouts,
                res.layout_warnings,
            )
            in_struct = False

        if in_func:
            while len(block_indents) > 0 and indent <= block_indents[len(block_indents) - 1]:
                var is_else_chain = (
                    indent == block_indents[len(block_indents) - 1]
                    and (trimmed.startswith("elif ") or trimmed.startswith("else:"))
                    and block_kinds[len(block_kinds) - 1] == "if"
                )
                if is_else_chain:
                    break
                _ = block_indents.pop()
                _ = block_kinds.pop()
                out += _indent_str(len(block_indents) + 1) + "}\n"

            if indent == 0:
                out += "}\n\n"
                in_func = False
                cur_func_name = String("")

        if indent == 0 and trimmed.startswith("@"):
            if trimmed == "@vertex":
                pending_stage = String("vertex")
            elif trimmed == "@fragment":
                pending_stage = String("fragment")
            elif trimmed.startswith("@compute"):
                pending_stage = String("compute")
                var lp = trimmed.find("(").or_else(-1)
                var rp = trimmed.find(")").or_else(-1)
                pending_workgroup = _strip(_slice_bytes(trimmed, lp + 1, rp)) if (lp >= 0 and rp > lp) else String("64, 1, 1")
            elif trimmed.startswith("@uniform"):
                var bd = _parse_binding_decorator(trimmed)
                pending_binding_kind = String("uniform")
                pending_group = bd[0]; pending_binding = bd[1]
            elif trimmed.startswith("@storage"):
                var bd = _parse_binding_decorator(trimmed)
                pending_binding_kind = String("storage")
                pending_group = bd[0]; pending_binding = bd[1]; pending_access = bd[2]
            elif trimmed.startswith("@texture"):
                var bd = _parse_binding_decorator(trimmed)
                pending_binding_kind = String("texture")
                pending_group = bd[0]; pending_binding = bd[1]
            elif trimmed.startswith("@sampler"):
                var bd = _parse_binding_decorator(trimmed)
                pending_binding_kind = String("sampler")
                pending_group = bd[0]; pending_binding = bd[1]
            elif trimmed == "@workgroup" or trimmed.startswith("@workgroup("):
                pending_binding_kind = String("workgroup")
            continue

        if indent == 0 and trimmed.startswith("struct "):
            var b = trimmed.as_bytes()
            var sname = String("")
            for k in range(7, len(b)):
                if b[k] == UInt8(58) or b[k] == UInt8(40):
                    break
                sname += chr(Int(b[k]))
            cur_struct_name = _strip(sname)
            cur_struct_field_names = List[String]()
            cur_struct_field_types = List[String]()
            cur_struct_field_attrs = List[String]()
            in_struct = True
            res.structs_emitted += 1
            continue

        if in_struct:
            var field_s = _strip(_slice_bytes(trimmed, 4, trimmed.byte_length())) if trimmed.startswith("var ") else trimmed
            var colon = field_s.find(":").or_else(-1)
            if colon > 0:
                var fnm = _strip(_slice_bytes(field_s, 0, colon))
                var raw_rhs = _slice_bytes(field_s, colon + 1, field_s.byte_length())
                var at_pos = raw_rhs.find("@").or_else(-1)
                var fattr = _strip(_slice_bytes(raw_rhs, at_pos, raw_rhs.byte_length())) if at_pos >= 0 else String("")
                var ftype_raw = _slice_bytes(raw_rhs, 0, at_pos) if at_pos >= 0 else raw_rhs
                var ftype = _map_mojo_type_with_ct(ftype_raw, ct_num_names, ct_num_raw)
                cur_struct_field_names.append(fnm)
                cur_struct_field_types.append(ftype)
                cur_struct_field_attrs.append(fattr)
            continue

        if indent == 0 and pending_binding_kind.byte_length() > 0 and trimmed.startswith("var "):
            var rest = _slice_bytes(trimmed, 4, trimmed.byte_length())
            var colon = rest.find(":").or_else(-1)
            if colon > 0:
                var vname = _strip(_slice_bytes(rest, 0, colon))
                var wg_ty = _map_mojo_type_with_ct(_slice_bytes(rest, colon + 1, rest.byte_length()), ct_num_names, ct_num_raw)
                if pending_binding_kind == "uniform":
                    out += "@group(" + pending_group + ") @binding(" + pending_binding + ") var<uniform> " + vname + ": " + wg_ty + ";\n\n"
                    res.uniforms_emitted += 1
                    bind_resources.append(_BindResource(pending_group, pending_binding, vname, String("uniform"), wg_ty))
                elif pending_binding_kind == "storage":
                    out += "@group(" + pending_group + ") @binding(" + pending_binding + ") var<storage, " + pending_access + "> " + vname + ": " + wg_ty + ";\n\n"
                    res.storage_emitted += 1
                    bind_resources.append(_BindResource(pending_group, pending_binding, vname, String("storage"), wg_ty))
                elif pending_binding_kind == "texture":
                    out += "@group(" + pending_group + ") @binding(" + pending_binding + ") var " + vname + ": " + wg_ty + ";\n\n"
                    bind_resources.append(_BindResource(pending_group, pending_binding, vname, String("texture"), wg_ty))
                elif pending_binding_kind == "sampler":
                    out += "@group(" + pending_group + ") @binding(" + pending_binding + ") var " + vname + ": " + wg_ty + ";\n\n"
                    bind_resources.append(_BindResource(pending_group, pending_binding, vname, String("sampler"), wg_ty))
                elif pending_binding_kind == "workgroup":
                    out += "var<workgroup> " + vname + ": " + wg_ty + ";\n\n"
            pending_binding_kind = String("")
            continue

        if indent == 0 and trimmed.startswith("comptime "):
            var rest = _slice_bytes(trimmed, 9, trimmed.byte_length())
            var eq = rest.find("=").or_else(-1)
            if eq > 0:
                var lhs = _strip(_slice_bytes(rest, 0, eq))
                var rhs = _strip(_slice_bytes(rest, eq + 1, rest.byte_length()))
                var colon = lhs.find(":").or_else(-1)
                var cn = _strip(_slice_bytes(lhs, 0, colon)) if colon > 0 else lhs
                var ct = _map_mojo_type_with_ct(_slice_bytes(lhs, colon + 1, lhs.byte_length()), ct_num_names, ct_num_raw) if colon > 0 else String("")
                if rhs == "True" or rhs == "False":
                    ct_names.append(cn)
                    ct_bools.append(rhs == "True")
                    if ct.byte_length() > 0:
                        out += "const " + cn + ": " + ct + " = " + _rewrite_expr_identifiers(rhs) + ";\n"
                    else:
                        out += "const " + cn + " = " + _rewrite_expr_identifiers(rhs) + ";\n"
                else:
                    var rhs_eval = _apply_comptime_folding(rhs, ct_num_names, ct_num_raw)
                    var pi = _try_parse_int(rhs_eval)
                    var pf = _try_parse_float(rhs_eval)
                    if pi[0]:
                        var val_s = _format_f64_wgsl(Float64(pi[1])) if (ct == "f32" or ct == "f16") else String(pi[1])
                        ct_num_names.append(cn)
                        ct_num_raw.append(val_s)
                    elif pf[0]:
                        var val_s = _strip(rhs_eval)
                        if val_s.endswith("f"):
                            val_s = _slice_bytes(val_s, 0, val_s.byte_length() - 1)
                        ct_num_names.append(cn)
                        ct_num_raw.append(val_s)
                    var rhs_emit = _rewrite_expr_identifiers(rhs_eval if opt_level >= 2 else rhs)
                    if ct.byte_length() > 0:
                        out += "const " + cn + ": " + ct + " = " + rhs_emit + ";\n"
                    else:
                        out += "const " + cn + " = " + rhs_emit + ";\n"
            continue

        if indent == 0 and trimmed.startswith("def "):
            var lp = trimmed.find("(").or_else(-1)
            var rp = _find_matching_paren(trimmed, lp) if lp >= 0 else -1
            if lp < 4 or rp < lp:
                res.errors.append("Line " + String(lno) + ": malformed Mojo function signature")
                continue
            var fname = _strip(_slice_bytes(trimmed, 4, lp))
            var param_list = _split_top_level(_slice_bytes(trimmed, lp + 1, rp), UInt8(44))
            var wg_params = String("")
            for pi in range(len(param_list)):
                if pi > 0:
                    wg_params += ", "
                wg_params += _format_fn_param(param_list[pi])

            var arrow = trimmed.find("->").or_else(-1)
            var wg_ret = String("")
            if arrow > rp:
                var ret_raw = _slice_bytes(trimmed, arrow + 2, trimmed.byte_length())
                if ret_raw.endswith(":"):
                    ret_raw = _slice_bytes(ret_raw, 0, ret_raw.byte_length() - 1)
                var rat = _parse_attr_and_type(ret_raw)
                var rap = (rat[0] + " ") if rat[0].byte_length() > 0 else String("")
                wg_ret = String(" -> ") + rap + rat[1]

            if pending_stage == "vertex":
                out += "@vertex\n"
                res.entry_points.append("vertex:" + fname)
            elif pending_stage == "fragment":
                out += "@fragment\n"
                res.entry_points.append("fragment:" + fname)
            elif pending_stage == "compute":
                out += "@compute @workgroup_size(" + pending_workgroup + ")\n"
                res.entry_points.append("compute:" + fname)
            pending_stage = String("")

            out += "fn " + fname + "(" + wg_params + ")" + wg_ret + " {\n"
            in_func = True
            cur_func_name = fname
            base_indent = 0
            continue

        if in_func:
            if base_indent == 0:
                base_indent = indent
            var depth = len(block_indents) + 1

            if cur_func_name.byte_length() > 0 and trimmed.find(cur_func_name + "(").or_else(-1) >= 0:
                res.errors.append("Line " + String(lno) + ": recursion (`" + cur_func_name + "`) is forbidden in WebGPU WGSL")

            if _contains_ident(trimmed, "workgroup_barrier"):
                for bk in range(len(block_kinds)):
                    if block_kinds[bk] == "if":
                        res.errors.append("Line " + String(lno) + ": WebGPU uniformity violation — `workgroup_barrier()` cannot execute inside a divergent `if` branch")
                        break

            # Local `comptime NAME = ...` inside a function
            if trimmed.startswith("comptime "):
                var rest = _slice_bytes(trimmed, 9, trimmed.byte_length())
                var eq = rest.find("=").or_else(-1)
                if eq > 0:
                    var lhs = _strip(_slice_bytes(rest, 0, eq))
                    var rhs = _strip(_slice_bytes(rest, eq + 1, rest.byte_length()))
                    var colon = lhs.find(":").or_else(-1)
                    var cn = _strip(_slice_bytes(lhs, 0, colon)) if colon > 0 else lhs
                    var ct = _map_mojo_type_with_ct(_slice_bytes(lhs, colon + 1, lhs.byte_length()), ct_num_names, ct_num_raw) if colon > 0 else String("")
                    if rhs == "True" or rhs == "False":
                        ct_names.append(cn)
                        ct_bools.append(rhs == "True")
                    else:
                        var rhs_eval = _apply_comptime_folding(rhs, ct_num_names, ct_num_raw)
                        var pi = _try_parse_int(rhs_eval)
                        var pf = _try_parse_float(rhs_eval)
                        if pi[0]:
                            ct_num_names.append(cn)
                            ct_num_raw.append(_format_f64_wgsl(Float64(pi[1])) if (ct == "f32" or ct == "f16") else String(pi[1]))
                        elif pf[0]:
                            ct_num_names.append(cn)
                            ct_num_raw.append(_strip(rhs_eval))
                        var rhs_emit = _rewrite_expr_identifiers(rhs_eval if opt_level >= 2 else rhs)
                        if ct.byte_length() > 0:
                            out += _indent_str(depth) + "const " + cn + ": " + ct + " = " + rhs_emit + ";\n"
                        else:
                            out += _indent_str(depth) + "const " + cn + " = " + rhs_emit + ";\n"
                continue

            # `if cond:` with `-O3` compile-time dead-branch pruning!
            if trimmed.startswith("if ") and trimmed.endswith(":"):
                var cond_raw = _strip(_slice_bytes(trimmed, 3, trimmed.byte_length() - 1))
                if opt_level >= 2:
                    var known_false = cond_raw == "False"
                    for ci in range(len(ct_names)):
                        if cond_raw == ct_names[ci] and not ct_bools[ci]:
                            known_false = True
                        if cond_raw == ("not " + ct_names[ci]) and ct_bools[ci]:
                            known_false = True
                    if known_false:
                        out += _indent_str(depth) + "// [Flint -O3 pruned dead comptime branch: if " + cond_raw + "]\n"
                        res.dead_branches_pruned += 1
                        skip_until_indent = indent
                        continue
                var cond_wg = _rewrite_expr_identifiers(
                    _apply_comptime_folding(cond_raw, ct_num_names, ct_num_raw) if opt_level >= 2 else cond_raw
                )
                if opt_level >= 2:
                    cond_wg = _optimize_expr_strength(cond_wg, res.strength_reductions)
                out += _indent_str(depth) + "if (" + cond_wg + ") {\n"
                block_indents.append(indent)
                block_kinds.append("if")
                continue

            if trimmed.startswith("elif ") and trimmed.endswith(":"):
                var cond_raw = _strip(_slice_bytes(trimmed, 5, trimmed.byte_length() - 1))
                var cond_wg = _rewrite_expr_identifiers(
                    _apply_comptime_folding(cond_raw, ct_num_names, ct_num_raw) if opt_level >= 2 else cond_raw
                )
                if opt_level >= 2:
                    cond_wg = _optimize_expr_strength(cond_wg, res.strength_reductions)
                out += _indent_str(max(1, depth - 1)) + "} else if (" + cond_wg + ") {\n"
                continue

            if trimmed == "else:":
                out += _indent_str(max(1, depth - 1)) + "} else {\n"
                continue

            if trimmed.startswith("for ") and trimmed.endswith(":"):
                var in_pos = trimmed.find(" in range(").or_else(-1)
                var rp = trimmed.find("):").or_else(-1)
                if in_pos > 4 and rp > in_pos:
                    var ivar = _strip(_slice_bytes(trimmed, 4, in_pos))
                    var parts = _split_top_level(_slice_bytes(trimmed, in_pos + 10, rp), UInt8(44))
                    var start_e = String("0i")
                    var end_e = String("0i")
                    if len(parts) == 1:
                        var p0 = _apply_comptime_folding(parts[0], ct_num_names, ct_num_raw) if opt_level >= 2 else parts[0]
                        end_e = _rewrite_expr_identifiers(p0)
                    elif len(parts) >= 2:
                        var p0 = _apply_comptime_folding(parts[0], ct_num_names, ct_num_raw) if opt_level >= 2 else parts[0]
                        var p1 = _apply_comptime_folding(parts[1], ct_num_names, ct_num_raw) if opt_level >= 2 else parts[1]
                        start_e = _rewrite_expr_identifiers(p0)
                        end_e = _rewrite_expr_identifiers(p1)
                    out += _indent_str(depth) + "for (var " + ivar + ": i32 = i32(" + start_e + "); " + ivar + " < i32(" + end_e + "); " + ivar + "++) {\n"
                    block_indents.append(indent)
                    block_kinds.append("for")
                    continue

            if trimmed.startswith("while ") and trimmed.endswith(":"):
                var cond_raw = _strip(_slice_bytes(trimmed, 6, trimmed.byte_length() - 1))
                var cond_wg = _rewrite_expr_identifiers(
                    _apply_comptime_folding(cond_raw, ct_num_names, ct_num_raw) if opt_level >= 2 else cond_raw
                )
                if opt_level >= 2:
                    cond_wg = _optimize_expr_strength(cond_wg, res.strength_reductions)
                out += _indent_str(depth) + "while (" + cond_wg + ") {\n"
                block_indents.append(indent)
                block_kinds.append("while")
                continue

            if trimmed.startswith("return "):
                var expr_raw = _strip(_slice_bytes(trimmed, 7, trimmed.byte_length()))
                var expr_wg = _rewrite_expr_identifiers(
                    _apply_comptime_folding(expr_raw, ct_num_names, ct_num_raw) if opt_level >= 2 else expr_raw
                )
                if opt_level >= 2:
                    expr_wg = _optimize_expr_strength(expr_wg, res.strength_reductions)
                out += _indent_str(depth) + "return " + expr_wg + ";\n"
                continue
            if trimmed == "return" or trimmed == "break" or trimmed == "continue":
                out += _indent_str(depth) + trimmed + ";\n"
                continue

            if trimmed.startswith("var "):
                var rest = _slice_bytes(trimmed, 4, trimmed.byte_length())
                var eq = rest.find("=").or_else(-1)
                if eq > 0:
                    var lhs = _strip(_slice_bytes(rest, 0, eq))
                    var rhs_raw = _strip(_slice_bytes(rest, eq + 1, rest.byte_length()))
                    var rhs_wg = _rewrite_expr_identifiers(
                        _apply_comptime_folding(rhs_raw, ct_num_names, ct_num_raw) if opt_level >= 2 else rhs_raw
                    )
                    if opt_level >= 2:
                        rhs_wg = _optimize_expr_strength(rhs_wg, res.strength_reductions)
                    var colon = lhs.find(":").or_else(-1)
                    if colon > 0:
                        var vn = _strip(_slice_bytes(lhs, 0, colon))
                        var vt = _map_mojo_type_with_ct(_slice_bytes(lhs, colon + 1, lhs.byte_length()), ct_num_names, ct_num_raw)
                        out += _indent_str(depth) + "var " + vn + ": " + vt + " = " + rhs_wg + ";\n"
                    else:
                        out += _indent_str(depth) + "var " + lhs + " = " + rhs_wg + ";\n"
                else:
                    var colon = rest.find(":").or_else(-1)
                    if colon > 0:
                        var vn = _strip(_slice_bytes(rest, 0, colon))
                        var vt = _map_mojo_type_with_ct(_slice_bytes(rest, colon + 1, rest.byte_length()), ct_num_names, ct_num_raw)
                        out += _indent_str(depth) + "var " + vn + ": " + vt + ";\n"
                continue

            var stmt_raw = _apply_comptime_folding(trimmed, ct_num_names, ct_num_raw) if opt_level >= 2 else trimmed
            var stmt_wg = _rewrite_expr_identifiers(stmt_raw)
            if opt_level >= 2:
                stmt_wg = _optimize_expr_strength(stmt_wg, res.strength_reductions)
            out += _indent_str(depth) + stmt_wg + ";\n"

    if in_struct:
        out += _flush_struct_definition(
            cur_struct_name,
            cur_struct_field_names,
            cur_struct_field_types,
            cur_struct_field_attrs,
            uniform_struct_names,
            struct_layouts,
            res.layout_warnings,
        )
    if in_func:
        while len(block_indents) > 0:
            _ = block_indents.pop()
            _ = block_kinds.pop()
            out += _indent_str(len(block_indents) + 1) + "}\n"
        out += "}\n"

    # Prepend header and auto-emit WGSL `enable` directives if f16 / subgroups are used
    var enables = String("")
    if _contains_ident(out, "f16"):
        enables += "enable f16;\n"
    if (
        _contains_ident(out, "subgroupAdd")
        or _contains_ident(out, "subgroupShuffle")
        or _contains_ident(out, "subgroupMin")
        or _contains_ident(out, "subgroupMax")
        or _contains_ident(out, "subgroupBroadcast")
    ):
        enables += "enable subgroups;\n"
    if enables.byte_length() > 0:
        enables += "\n"
    var full_out = header_line + enables + out
    out = full_out

    # Compute unoptimized ALU estimate before post-emission `-O3` passes
    res.est_alu_unopt = _estimate_wgsl_alu_ops(out)

    # Apply `-O3` Helper Inlining + Dead Helper Pruning + LICM + CSE + 4-tap Tetrahedral Normal + DCE + SSA `let`
    if opt_level >= 3:
        out = _apply_wgsl_inline_and_prune_helpers_pass(out, res.inlined_calls, res.dead_fns_pruned)
    if opt_level >= 2:
        out = _apply_wgsl_licm_pass(out, res.licm_hoisted)
        out = _apply_wgsl_tet_normal_and_cse_pass(out, res.tet_normals_rewritten, res.strength_reductions)
        var ssa_prom = 0
        out = _apply_wgsl_ssa_let_and_dce_pass(out, ssa_prom, res.dead_branches_pruned)
        res.strength_reductions += ssa_prom

    res.wgsl = out
    res.lines_out = len(_split_lines(out))
    res.bind_group_json = _build_bind_group_json(bind_resources, struct_layouts)
    res.est_alu_opt = _estimate_wgsl_alu_ops(out)
    if res.est_alu_unopt > 0:
        res.est_alu_savings_pct = (Float64(res.est_alu_unopt - res.est_alu_opt) / Float64(res.est_alu_unopt)) * 100.0

    var val = validate_wgsl_source(out)
    if not val.valid:
        res.errors.append("WGSL validator: " + val.error)

    res.ok = len(res.errors) == 0 and len(res.entry_points) > 0
    return res^


# ============================================================================
# Canonical Built-In Pure-Mojo GPU Shaders (Showcasing -O3 vs -O0 Speedups!)
# ============================================================================


def sample_mojo_pbr_raymarch_shader() -> String:
    """Real Pure-Mojo 1.3 vertex + fragment PBR SDF Raymarcher showcasing LICM + comptime pruning + strength opt."""
    return String(
"""comptime ENABLE_DEBUG_HEATMAP: Bool = False

struct Uniforms:
    time: Float32
    aspect: Float32
    mouse_x: Float32
    mouse_y: Float32

@uniform(0, 0)
var u: Uniforms

struct VOut:
    pos: Vec4 @builtin(position)
    uv: Vec2 @location(0)

@vertex
def vs_main(vid: UInt32 @builtin(vertex_index)) -> VOut:
    var out: VOut
    var x = Float32(Int32(vid & 1u) * 4 - 1)
    var y = Float32(Int32(vid & 2u) * 2 - 1)
    out.pos = Vec4(x, y, 0.0, 1.0)
    out.uv = Vec2(x * 0.5 + 0.5, y * 0.5 + 0.5)
    return out

def sd_sphere(p: Vec3, r: Float32) -> Float32:
    return length(p) - r

def map_scene(p: Vec3, orbit: Vec3, t_phase: Float32) -> Float32:
    var disp = 0.08 * sin(p.x * 5.0 + t_phase) * cos(p.y * 5.0 - t_phase * 0.75) * sin(p.z * 5.0)
    var s0 = sd_sphere(p, 0.62) + disp
    var s1 = sd_sphere(p - orbit, 0.22)
    return min(s0, s1)

@fragment
def fs_main(inp: VOut) -> Vec4 @location(0):
    var p = (inp.uv * 2.0 - Vec2(1.0, 1.0)) * Vec2(u.aspect, 1.0)
    var ro = Vec3(0.0, 0.0, 2.35)
    var rd = normalize(Vec3(p.x, p.y, -1.65))
    var t_ray: Float32 = 0.0
    var hit: Bool = False
    var steps_used: Float32 = 0.0
    for i in range(48):
        var orbit_pos = Vec3(cos(u.time * 1.3) * 1.05, sin(u.time * 0.9) * 0.35, sin(u.time * 1.3) * 1.05)
        var t_phase = u.time * 2.0
        var pos = ro + rd * t_ray
        var d = map_scene(pos, orbit_pos, t_phase)
        steps_used = Float32(i)
        if d < 0.002:
            hit = True
            break
        t_ray += d
        if t_ray > 6.0:
            break
    var inv_len = 1.0 / sqrt(dot(p, p) + 0.25)
    var col = Vec3(0.04, 0.06, 0.10) * (0.85 + 0.25 * inv_len)
    if hit:
        var orbit_n = Vec3(cos(u.time * 1.3) * 1.05, sin(u.time * 0.9) * 0.35, sin(u.time * 1.3) * 1.05)
        var tp_n = u.time * 2.0
        var hp = ro + rd * t_ray
        var eps = 0.002
        var nx = map_scene(hp + Vec3(eps, 0.0, 0.0), orbit_n, tp_n) - map_scene(hp - Vec3(eps, 0.0, 0.0), orbit_n, tp_n)
        var ny = map_scene(hp + Vec3(0.0, eps, 0.0), orbit_n, tp_n) - map_scene(hp - Vec3(0.0, eps, 0.0), orbit_n, tp_n)
        var nz = map_scene(hp + Vec3(0.0, 0.0, eps), orbit_n, tp_n) - map_scene(hp - Vec3(0.0, 0.0, eps), orbit_n, tp_n)
        var n = normalize(Vec3(nx, ny, nz))
        var ldir = normalize(Vec3(0.6, 0.85, 0.7))
        var diff = max(dot(n, ldir), 0.0)
        var hdir = normalize(ldir - rd)
        var spec = pow(max(dot(n, hdir), 0.0), 48.0)
        var rim = pow(1.0 - max(dot(n, -rd), 0.0), 2.0)
        var base_col = Vec3(0.18, 0.62, 0.94) * (0.5 + 0.5 * n.y) + Vec3(0.95, 0.45, 0.18) * max(0.0, n.x)
        col = base_col * (0.18 + 0.92 * diff) + Vec3(1.0, 0.96, 0.90) * spec * 0.75 + Vec3(0.28, 0.78, 1.0) * rim * 0.45
    if ENABLE_DEBUG_HEATMAP:
        col = Vec3(steps_used / 48.0, 0.1, 1.0 - steps_used / 48.0)
    col = col / (col + Vec3(0.85, 0.85, 0.85))
    return Vec4(pow(max(col, Vec3(0.0, 0.0, 0.0)), Vec3(0.4545, 0.4545, 0.4545)), 1.0)
"""
    )


def sample_mojo_compute_particle_shader() -> String:
    """Real Pure-Mojo 1.3 `@compute` WebGPU particle integration kernel."""
    return String(
"""struct SimParams:
    dt: Float32
    gravity: Float32
    count: UInt32
    pad: UInt32

@uniform(0, 0)
var sim: SimParams

@storage(0, 1, read_write)
var pos_vel: Array[Vec4]

@compute(64, 1, 1)
def cs_main(gid: UVec3 @builtin(global_invocation_id)):
    var idx = gid.x
    if idx >= sim.count:
        return
    var pv = pos_vel[idx]
    var vy = pv.w + sim.gravity * sim.dt
    var py = pv.y + vy * sim.dt
    if py < 0.0:
        py = 0.0
        vy = -vy * 0.78
    pos_vel[idx] = Vec4(pv.x + pv.z * sim.dt, py, pv.z, vy)
"""
    )
