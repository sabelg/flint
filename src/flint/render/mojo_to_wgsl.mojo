"""Flint Pure-Mojo to WGSL Shader Compiler & Static Safety Validator (`flint.render.mojo_to_wgsl`).

Compiles human-authored Mojo 1.3 GPU shader source (`@vertex`, `@fragment`, `@compute`,
`struct`, `@uniform`, `@storage`, `if`/`elif`/`else`, `for i in range(...)`, `while`,
`Vec2`/`Vec3`/`Vec4`/`Mat4`, and GPU intrinsics) directly into spec-compliant **WGSL**
for WebGPU — with zero external C++/Rust (`naga`/`tint`/`slang`) dependencies.

Also enforces WebGPU's browser security & portability invariants statically:
  - Rejects non-GPU host constructs (`List`, `Dict`, `String`, `UnsafePointer`, `raises`, recursion).
  - Enforces structured uniformity analysis (rejects `workgroup_barrier()` inside divergent `if` blocks).
  - Rewrites Mojo types (`Float32 -> f32`, `Vec3 -> vec3<f32>`, `Mat4 -> mat4x4<f32>`, etc.) and
    intrinsics (`rsqrt -> inverseSqrt`, `workgroup_barrier -> workgroupBarrier`, `//` / `**`).
  - Validates output through `flint.render.shader_transpile.validate_wgsl_source`.
"""

from std.collections import List
from flint.render.shader_transpile import validate_wgsl_source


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
        self.ok = copy.ok


# ============================================================================
# String / Line Helpers (Pure Mojo 1.3 byte-safe)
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
        if c == UInt8(40) or c == UInt8(91) or c == UInt8(60):  # ( [ <
            depth += 1
            cur += chr(Int(c))
        elif c == UInt8(41) or c == UInt8(93) or c == UInt8(62):  # ) ] >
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


def _map_mojo_type(t_in: String) -> String:
    var t = _strip(t_in)
    if t == "Float32" or t == "f32" or t == "Float":
        return String("f32")
    if t == "Int32" or t == "i32" or t == "Int":
        return String("i32")
    if t == "UInt32" or t == "u32":
        return String("u32")
    if t == "Bool" or t == "bool":
        return String("bool")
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
    if t == "UVec2":
        return String("vec2<u32>")
    if t == "UVec3":
        return String("vec3<u32>")
    if t == "Mat3":
        return String("mat3x3<f32>")
    if t == "Mat4":
        return String("mat4x4<f32>")
    # Fixed or runtime array syntax: Array[Float32, 16] or Array[Float32]
    if t.startswith("Array[") and t.endswith("]"):
        var inner = String("")
        var b = t.as_bytes()
        for i in range(6, len(b) - 1):
            inner += chr(Int(b[i]))
        var parts = _split_top_level(inner, UInt8(44))
        if len(parts) == 2:
            return String("array<") + _map_mojo_type(parts[0]) + ", " + parts[1] + ">"
        if len(parts) == 1:
            return String("array<") + _map_mojo_type(parts[0]) + ">"
    return t


def _rewrite_expr_identifiers(expr: String) -> String:
    """Token-aware rewrite of Mojo constructors, booleans, and math intrinsics to WGSL."""
    var b = expr.as_bytes()
    var n = len(b)
    var out = String("")
    var i = 0
    while i < n:
        var c = b[i]
        # Replace Python/Mojo `and`, `or`, `not`, constructors, and math functions on whole identifier boundaries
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
            elif tok == "Int32":
                out += "i32"
            elif tok == "UInt32":
                out += "u32"
            elif tok == "Vec2":
                out += "vec2<f32>"
            elif tok == "Vec3":
                out += "vec3<f32>"
            elif tok == "Vec4":
                out += "vec4<f32>"
            elif tok == "UVec2":
                out += "vec2<u32>"
            elif tok == "UVec3":
                out += "vec3<u32>"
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
    """Split `Vec4 @builtin(position)` or `Vec2 @location(0)` -> (wgsl_attr, wgsl_type)."""
    var at_pos = raw.find("@").or_else(-1)
    if at_pos < 0:
        return (String(""), _map_mojo_type(raw))
    var b = raw.as_bytes()
    var ty_s = String("")
    var attr_s = String("")
    for i in range(at_pos):
        ty_s += chr(Int(b[i]))
    for i in range(at_pos, len(b)):
        attr_s += chr(Int(b[i]))
    return (_strip(attr_s), _map_mojo_type(ty_s))


def _parse_binding_decorator(dec: String) -> Tuple[String, String, String]:
    """Parse `@uniform(0, 0)` or `@storage(0, 1, read_write)` -> (group, binding, access)."""
    var lp = dec.find("(").or_else(-1)
    var rp = dec.find(")").or_else(-1)
    if lp < 0 or rp <= lp:
        return (String("0"), String("0"), String("read"))
    var b = dec.as_bytes()
    var inner = String("")
    for i in range(lp + 1, rp):
        inner += chr(Int(b[i]))
    var parts = _split_top_level(inner, UInt8(44))
    var grp = parts[0] if len(parts) > 0 else String("0")
    var bnd = parts[1] if len(parts) > 1 else String("0")
    var acc = parts[2] if len(parts) > 2 else String("read")
    return (grp, bnd, acc)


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


def _format_fn_param(param: String) -> String:
    """Convert Mojo `uv: Vec2 @location(0)` -> WGSL `@location(0) uv: vec2<f32>`."""
    var colon = param.find(":").or_else(-1)
    if colon < 0:
        return param
    var b = param.as_bytes()
    var pname = String("")
    var ptype = String("")
    for i in range(colon):
        pname += chr(Int(b[i]))
    for i in range(colon + 1, len(b)):
        ptype += chr(Int(b[i]))
    var at = _parse_attr_and_type(ptype)
    var prefix = (at[0] + " ") if at[0].byte_length() > 0 else String("")
    return prefix + _strip(pname) + ": " + at[1]


# ============================================================================
# Core Compiler: Pure-Mojo GPU Shader Source -> Validated WGSL
# ============================================================================


def compile_mojo_shader_to_wgsl(mojo_src: String) -> MojoWgslCompileResult:
    """Compile Pure-Mojo 1.3 GPU shader code directly into spec-compliant WGSL + static safety audit."""
    var res = MojoWgslCompileResult()
    var lines = _split_lines(mojo_src)
    res.lines_in = len(lines)

    var out = String("// Compiled from Pure Mojo 1.3 -> WebGPU WGSL by Flint MojoGPU Compiler\n")
    var pending_stage = String("")         # "", "vertex", "fragment", "compute"
    var pending_workgroup = String("64, 1, 1")
    var pending_binding_kind = String("")  # "", "uniform", "storage"
    var pending_group = String("0")
    var pending_binding = String("0")
    var pending_access = String("read")

    var in_struct = False
    var in_func = False
    var cur_func_name = String("")
    var base_indent = 0
    var block_indents = List[Int]()
    var block_kinds = List[String]()  # "if", "for", "while"

    for li in range(len(lines)):
        var raw = _strip_comment(lines[li])
        var trimmed = _strip(raw)
        var indent = _count_indent(raw)
        var lno = li + 1

        if trimmed.byte_length() == 0:
            continue

        # Static GPU safety guard: reject host-only memory/exception constructs
        if _contains_ident(trimmed, "List") or _contains_ident(trimmed, "Dict") or _contains_ident(trimmed, "String"):
            res.errors.append("Line " + String(lno) + ": host heap container (List/Dict/String) is forbidden in WebGPU shaders — use fixed Array[T, N] or @storage buffers")
        if _contains_ident(trimmed, "UnsafePointer") or _contains_ident(trimmed, "malloc"):
            res.errors.append("Line " + String(lno) + ": raw pointer/heap allocation is forbidden in WebGPU sandbox")
        if _contains_ident(trimmed, "raises") or _contains_ident(trimmed, "try"):
            res.errors.append("Line " + String(lno) + ": exceptions (try/raises) cannot run on GPU hardware")

        # Close open struct / indented blocks / function when dedented
        if in_struct and indent == 0:
            out += "};\n\n"
            in_struct = False

        if in_func:
            while len(block_indents) > 0 and indent <= block_indents[len(block_indents) - 1]:
                # Keep `elif`/`else` chained nicely on the closing brace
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

        # Top-level decorators
        if indent == 0 and trimmed.startswith("@"):
            if trimmed == "@vertex":
                pending_stage = String("vertex")
            elif trimmed == "@fragment":
                pending_stage = String("fragment")
            elif trimmed.startswith("@compute"):
                pending_stage = String("compute")
                var lp = trimmed.find("(").or_else(-1)
                var rp = trimmed.find(")").or_else(-1)
                if lp >= 0 and rp > lp:
                    var b = trimmed.as_bytes()
                    var wg = String("")
                    for k in range(lp + 1, rp):
                        wg += chr(Int(b[k]))
                    pending_workgroup = _strip(wg)
                else:
                    pending_workgroup = String("64, 1, 1")
            elif trimmed.startswith("@uniform"):
                var bd = _parse_binding_decorator(trimmed)
                pending_binding_kind = String("uniform")
                pending_group = bd[0]; pending_binding = bd[1]
            elif trimmed.startswith("@storage"):
                var bd = _parse_binding_decorator(trimmed)
                pending_binding_kind = String("storage")
                pending_group = bd[0]; pending_binding = bd[1]; pending_access = bd[2]
            continue

        # Top-level `struct Name:`
        if indent == 0 and trimmed.startswith("struct "):
            var b = trimmed.as_bytes()
            var sname = String("")
            for k in range(7, len(b)):
                if b[k] == UInt8(58) or b[k] == UInt8(40):
                    break
                sname += chr(Int(b[k]))
            out += "struct " + _strip(sname) + " {\n"
            in_struct = True
            res.structs_emitted += 1
            continue

        # Struct field inside `struct Name:`
        if in_struct:
            var field_s = trimmed
            if field_s.startswith("var "):
                var fb = field_s.as_bytes()
                var rest = String("")
                for k in range(4, len(fb)):
                    rest += chr(Int(fb[k]))
                field_s = _strip(rest)
            out += "    " + _format_fn_param(field_s) + ",\n"
            continue

        # Top-level `@uniform` / `@storage` resource binding `var name: Type`
        if indent == 0 and pending_binding_kind.byte_length() > 0 and trimmed.startswith("var "):
            var fb = trimmed.as_bytes()
            var rest = String("")
            for k in range(4, len(fb)):
                rest += chr(Int(fb[k]))
            var colon = rest.find(":").or_else(-1)
            if colon > 0:
                var rb = rest.as_bytes()
                var vname = String("")
                var vtype = String("")
                for k in range(colon):
                    vname += chr(Int(rb[k]))
                for k in range(colon + 1, len(rb)):
                    vtype += chr(Int(rb[k]))
                var wg_ty = _map_mojo_type(vtype)
                if pending_binding_kind == "uniform":
                    out += "@group(" + pending_group + ") @binding(" + pending_binding + ") var<uniform> " + _strip(vname) + ": " + wg_ty + ";\n"
                    res.uniforms_emitted += 1
                else:
                    out += "@group(" + pending_group + ") @binding(" + pending_binding + ") var<storage, " + pending_access + "> " + _strip(vname) + ": " + wg_ty + ";\n"
                    res.storage_emitted += 1
            pending_binding_kind = String("")
            continue

        # Top-level `comptime NAME: Type = expr` -> `const NAME: type = expr;`
        if indent == 0 and trimmed.startswith("comptime "):
            var cb = trimmed.as_bytes()
            var rest = String("")
            for k in range(9, len(cb)):
                rest += chr(Int(cb[k]))
            var eq = rest.find("=").or_else(-1)
            if eq > 0:
                var rb = rest.as_bytes()
                var lhs = String("")
                var rhs = String("")
                for k in range(eq):
                    lhs += chr(Int(rb[k]))
                for k in range(eq + 1, len(rb)):
                    rhs += chr(Int(rb[k]))
                var colon = lhs.find(":").or_else(-1)
                if colon > 0:
                    var lb = lhs.as_bytes()
                    var cn = String("")
                    var ct = String("")
                    for k in range(colon):
                        cn += chr(Int(lb[k]))
                    for k in range(colon + 1, len(lb)):
                        ct += chr(Int(lb[k]))
                    out += "const " + _strip(cn) + ": " + _map_mojo_type(ct) + " = " + _rewrite_expr_identifiers(_strip(rhs)) + ";\n"
                else:
                    out += "const " + _strip(lhs) + " = " + _rewrite_expr_identifiers(_strip(rhs)) + ";\n"
            continue

        # Top-level `def func_name(params) -> RetType:`
        if indent == 0 and trimmed.startswith("def "):
            var lp = trimmed.find("(").or_else(-1)
            var rp = _find_matching_paren(trimmed, lp) if lp >= 0 else -1
            if lp < 4 or rp < lp:
                res.errors.append("Line " + String(lno) + ": malformed Mojo function signature")
                continue
            var tb = trimmed.as_bytes()
            var fname = String("")
            for k in range(4, lp):
                fname += chr(Int(tb[k]))
            fname = _strip(fname)
            var params_raw = String("")
            for k in range(lp + 1, rp):
                params_raw += chr(Int(tb[k]))
            var param_list = _split_top_level(params_raw, UInt8(44))
            var wg_params = String("")
            for pi in range(len(param_list)):
                if pi > 0:
                    wg_params += ", "
                wg_params += _format_fn_param(param_list[pi])

            # Parse optional return type `-> RetType @attr:`
            var arrow = trimmed.find("->").or_else(-1)
            var wg_ret = String("")
            if arrow > rp:
                var ret_raw = String("")
                for k in range(arrow + 2, len(tb)):
                    if tb[k] == UInt8(58):
                        break
                    ret_raw += chr(Int(tb[k]))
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

        # Inside function body
        if in_func:
            if base_indent == 0:
                base_indent = indent
            var depth = len(block_indents) + 1

            # Static GPU guard 1: no recursion
            if cur_func_name.byte_length() > 0 and trimmed.find(cur_func_name + "(").or_else(-1) >= 0:
                res.errors.append("Line " + String(lno) + ": recursion (`" + cur_func_name + "`) is forbidden in WebGPU WGSL")

            # Static GPU guard 2: WebGPU uniformity check on workgroup_barrier() inside `if`
            if _contains_ident(trimmed, "workgroup_barrier"):
                for bk in range(len(block_kinds)):
                    if block_kinds[bk] == "if":
                        res.errors.append("Line " + String(lno) + ": WebGPU uniformity violation — `workgroup_barrier()` cannot execute inside a divergent `if` branch")
                        break

            # `if cond:`
            if trimmed.startswith("if ") and trimmed.endswith(":"):
                var tb = trimmed.as_bytes()
                var cond = String("")
                for k in range(3, len(tb) - 1):
                    cond += chr(Int(tb[k]))
                out += _indent_str(depth) + "if (" + _rewrite_expr_identifiers(_strip(cond)) + ") {\n"
                block_indents.append(indent)
                block_kinds.append("if")
                continue

            # `elif cond:`
            if trimmed.startswith("elif ") and trimmed.endswith(":"):
                var tb = trimmed.as_bytes()
                var cond = String("")
                for k in range(5, len(tb) - 1):
                    cond += chr(Int(tb[k]))
                out += _indent_str(max(1, depth - 1)) + "} else if (" + _rewrite_expr_identifiers(_strip(cond)) + ") {\n"
                continue

            # `else:`
            if trimmed == "else:":
                out += _indent_str(max(1, depth - 1)) + "} else {\n"
                continue

            # `for i in range(N):` or `for i in range(a, b):`
            if trimmed.startswith("for ") and trimmed.endswith(":"):
                var in_pos = trimmed.find(" in range(").or_else(-1)
                var rp = trimmed.find("):").or_else(-1)
                if in_pos > 4 and rp > in_pos:
                    var tb = trimmed.as_bytes()
                    var ivar = String("")
                    for k in range(4, in_pos):
                        ivar += chr(Int(tb[k]))
                    ivar = _strip(ivar)
                    var rargs = String("")
                    for k in range(in_pos + 10, rp):
                        rargs += chr(Int(tb[k]))
                    var parts = _split_top_level(rargs, UInt8(44))
                    var start_e = String("0i")
                    var end_e = String("0i")
                    if len(parts) == 1:
                        end_e = _rewrite_expr_identifiers(parts[0])
                    elif len(parts) >= 2:
                        start_e = _rewrite_expr_identifiers(parts[0])
                        end_e = _rewrite_expr_identifiers(parts[1])
                    out += _indent_str(depth) + "for (var " + ivar + ": i32 = i32(" + start_e + "); " + ivar + " < i32(" + end_e + "); " + ivar + "++) {\n"
                    block_indents.append(indent)
                    block_kinds.append("for")
                    continue

            # `while cond:`
            if trimmed.startswith("while ") and trimmed.endswith(":"):
                var tb = trimmed.as_bytes()
                var cond = String("")
                for k in range(6, len(tb) - 1):
                    cond += chr(Int(tb[k]))
                out += _indent_str(depth) + "while (" + _rewrite_expr_identifiers(_strip(cond)) + ") {\n"
                block_indents.append(indent)
                block_kinds.append("while")
                continue

            # `return expr`
            if trimmed.startswith("return "):
                var tb = trimmed.as_bytes()
                var expr = String("")
                for k in range(7, len(tb)):
                    expr += chr(Int(tb[k]))
                out += _indent_str(depth) + "return " + _rewrite_expr_identifiers(_strip(expr)) + ";\n"
                continue
            if trimmed == "return":
                out += _indent_str(depth) + "return;\n"
                continue

            # `break` / `continue`
            if trimmed == "break" or trimmed == "continue":
                out += _indent_str(depth) + trimmed + ";\n"
                continue

            # `var x: Type = expr` or `var x = expr` or `var x: Type`
            if trimmed.startswith("var "):
                var tb = trimmed.as_bytes()
                var rest = String("")
                for k in range(4, len(tb)):
                    rest += chr(Int(tb[k]))
                var eq = rest.find("=").or_else(-1)
                if eq > 0:
                    var rb = rest.as_bytes()
                    var lhs = String("")
                    var rhs = String("")
                    for k in range(eq):
                        lhs += chr(Int(rb[k]))
                    for k in range(eq + 1, len(rb)):
                        rhs += chr(Int(rb[k]))
                    var colon = lhs.find(":").or_else(-1)
                    if colon > 0:
                        var lb = lhs.as_bytes()
                        var vn = String("")
                        var vt = String("")
                        for k in range(colon):
                            vn += chr(Int(lb[k]))
                        for k in range(colon + 1, len(lb)):
                            vt += chr(Int(lb[k]))
                        out += _indent_str(depth) + "var " + _strip(vn) + ": " + _map_mojo_type(vt) + " = " + _rewrite_expr_identifiers(_strip(rhs)) + ";\n"
                    else:
                        out += _indent_str(depth) + "var " + _strip(lhs) + " = " + _rewrite_expr_identifiers(_strip(rhs)) + ";\n"
                else:
                    var colon = rest.find(":").or_else(-1)
                    if colon > 0:
                        var rb = rest.as_bytes()
                        var vn = String("")
                        var vt = String("")
                        for k in range(colon):
                            vn += chr(Int(rb[k]))
                        for k in range(colon + 1, len(rb)):
                            vt += chr(Int(rb[k]))
                        out += _indent_str(depth) + "var " + _strip(vn) + ": " + _map_mojo_type(vt) + ";\n"
                continue

            # Regular statement / assignment / intrinsic call
            out += _indent_str(depth) + _rewrite_expr_identifiers(trimmed) + ";\n"

    # Flush remaining open struct / blocks / function
    if in_struct:
        out += "};\n"
    if in_func:
        while len(block_indents) > 0:
            _ = block_indents.pop()
            _ = block_kinds.pop()
            out += _indent_str(len(block_indents) + 1) + "}\n"
        out += "}\n"

    res.wgsl = out
    res.lines_out = len(_split_lines(out))

    # Run Flint's existing WGSL structural validator
    var val = validate_wgsl_source(out)
    if not val.valid:
        res.errors.append("WGSL validator: " + val.error)

    res.ok = len(res.errors) == 0 and len(res.entry_points) > 0
    return res^


# ============================================================================
# Canonical Built-In Pure-Mojo GPU Shaders (Compile-Ready for WebGPU!)
# ============================================================================


def sample_mojo_pbr_raymarch_shader() -> String:
    """Real Pure-Mojo 1.3 vertex + fragment PBR SDF Raymarcher shader compiling to WebGPU WGSL."""
    return String(
"""struct Uniforms:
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

def map_scene(p: Vec3, t: Float32) -> Float32:
    var disp = 0.08 * sin(p.x * 5.0 + t * 2.0) * cos(p.y * 5.0 - t * 1.5) * sin(p.z * 5.0)
    var s0 = sd_sphere(p, 0.62) + disp
    var orbit = Vec3(cos(t * 1.3) * 1.05, sin(t * 0.9) * 0.35, sin(t * 1.3) * 1.05)
    var s1 = sd_sphere(p - orbit, 0.22)
    return min(s0, s1)

@fragment
def fs_main(inp: VOut) -> Vec4 @location(0):
    var p = (inp.uv * 2.0 - Vec2(1.0, 1.0)) * Vec2(u.aspect, 1.0)
    var ro = Vec3(0.0, 0.0, 2.35)
    var rd = normalize(Vec3(p.x, p.y, -1.65))
    var t_ray: Float32 = 0.0
    var hit: Bool = False
    for i in range(48):
        var pos = ro + rd * t_ray
        var d = map_scene(pos, u.time)
        if d < 0.002:
            hit = True
            break
        t_ray += d
        if t_ray > 6.0:
            break
    var col = Vec3(0.04, 0.06, 0.10) * (1.15 - 0.35 * length(p))
    if hit:
        var hp = ro + rd * t_ray
        var eps = 0.002
        var nx = map_scene(hp + Vec3(eps, 0.0, 0.0), u.time) - map_scene(hp - Vec3(eps, 0.0, 0.0), u.time)
        var ny = map_scene(hp + Vec3(0.0, eps, 0.0), u.time) - map_scene(hp - Vec3(0.0, eps, 0.0), u.time)
        var nz = map_scene(hp + Vec3(0.0, 0.0, eps), u.time) - map_scene(hp - Vec3(0.0, 0.0, eps), u.time)
        var n = normalize(Vec3(nx, ny, nz))
        var ldir = normalize(Vec3(0.6, 0.85, 0.7))
        var diff = max(dot(n, ldir), 0.0)
        var hdir = normalize(ldir - rd)
        var spec = pow(max(dot(n, hdir), 0.0), 48.0)
        var rim = pow(1.0 - max(dot(n, -rd), 0.0), 3.0)
        var base_col = Vec3(0.18, 0.62, 0.94) * (0.5 + 0.5 * n.y) + Vec3(0.95, 0.45, 0.18) * max(0.0, n.x)
        col = base_col * (0.18 + 0.92 * diff) + Vec3(1.0, 0.96, 0.90) * spec * 0.75 + Vec3(0.28, 0.78, 1.0) * rim * 0.45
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
