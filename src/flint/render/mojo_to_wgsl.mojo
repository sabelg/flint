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
from flint.render.mojo_shader_ast import (
    build_source_map,
    format_source_map_json,
    parse_and_typecheck_mojo_shader,
)
from flint.render.mojo_ssa_ir import _copy_text, apply_ssa_ir_optimizations_to_wgsl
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
    var has_auto_pack: Bool
    var packed_size_bytes: Int
    var bytes_saved: Int
    var suggested_order: List[String]

    def __init__(out self):
        self.name = String("")
        self.fields = List[WgslFieldLayout]()
        self.size = 0
        self.align = 1
        self.stride = 0
        self.has_auto_pack = False
        self.packed_size_bytes = 0
        self.bytes_saved = 0
        self.suggested_order = List[String]()

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.fields = copy.fields.copy()
        self.size = copy.size
        self.align = copy.align
        self.stride = copy.stride
        self.has_auto_pack = copy.has_auto_pack
        self.packed_size_bytes = copy.packed_size_bytes
        self.bytes_saved = copy.bytes_saved
        self.suggested_order = copy.suggested_order.copy()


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
    var dead_consts_pruned: Int
    var fma_fused: Int
    var saturate_opts: Int
    var layout_warnings: List[String]
    var bind_group_json: String
    var primary_uniform_bytes: Int
    var est_alu_unopt: Int
    var est_alu_opt: Int
    var est_alu_savings_pct: Float64
    var est_vgprs: Int
    var workgroup_bytes: Int
    var est_occupancy_pct: Float64
    var uses_texture_sampler: Bool
    var uses_workgroup_mem: Bool
    var methods_lowered: Int
    var generics_monomorphized: Int
    var nested_structs_found: Int
    var source_map_json: String
    var ssa_gvn_rewritten: Int
    var ssa_dce_removed: Int
    var ssa_multi_inlined: Int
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
        self.dead_consts_pruned = 0
        self.fma_fused = 0
        self.saturate_opts = 0
        self.layout_warnings = List[String]()
        self.bind_group_json = String('{"bindings": []}')
        self.primary_uniform_bytes = 16
        self.est_alu_unopt = 0
        self.est_alu_opt = 0
        self.est_alu_savings_pct = 0.0
        self.est_vgprs = 0
        self.workgroup_bytes = 0
        self.est_occupancy_pct = 100.0
        self.uses_texture_sampler = False
        self.uses_workgroup_mem = False
        self.methods_lowered = 0
        self.generics_monomorphized = 0
        self.nested_structs_found = 0
        self.source_map_json = String("[]")
        self.ssa_gvn_rewritten = 0
        self.ssa_dce_removed = 0
        self.ssa_multi_inlined = 0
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
        self.dead_consts_pruned = copy.dead_consts_pruned
        self.fma_fused = copy.fma_fused
        self.saturate_opts = copy.saturate_opts
        self.layout_warnings = copy.layout_warnings.copy()
        self.bind_group_json = copy.bind_group_json
        self.primary_uniform_bytes = copy.primary_uniform_bytes
        self.est_alu_unopt = copy.est_alu_unopt
        self.est_alu_opt = copy.est_alu_opt
        self.est_alu_savings_pct = copy.est_alu_savings_pct
        self.est_vgprs = copy.est_vgprs
        self.workgroup_bytes = copy.workgroup_bytes
        self.est_occupancy_pct = copy.est_occupancy_pct
        self.uses_texture_sampler = copy.uses_texture_sampler
        self.uses_workgroup_mem = copy.uses_workgroup_mem
        self.methods_lowered = copy.methods_lowered
        self.generics_monomorphized = copy.generics_monomorphized
        self.nested_structs_found = copy.nested_structs_found
        self.source_map_json = copy.source_map_json
        self.ssa_gvn_rewritten = copy.ssa_gvn_rewritten
        self.ssa_dce_removed = copy.ssa_dce_removed
        self.ssa_multi_inlined = copy.ssa_multi_inlined
        self.ok = copy.ok


# ============================================================================
# String / Token / AST Helpers (Pure Mojo 1.3 byte-safe)
# ============================================================================


def _split_lines(src: String) -> List[String]:
    var out = List[String]()
    var b = src.as_bytes()
    var n = len(b)
    var start = 0
    for i in range(n + 1):
        if i < n and b[i] != UInt8(10):
            continue
        var end = i
        if end > start and b[end - 1] == UInt8(13):
            end -= 1
        if i < n or end > start or len(out) == 0:
            out.append(_copy_text(b, start, end))
        start = i + 1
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
    return _copy_text(b, lo, hi)


def _strip_comment(line: String) -> String:
    var b = line.as_bytes()
    var n = 0
    while n < len(b) and b[n] != UInt8(35):  # '#'
        n += 1
    return _copy_text(b, 0, n)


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
    var start = 0
    for i in range(len(b)):
        var c = b[i]
        if c == UInt8(40) or c == UInt8(91) or c == UInt8(60):
            depth += 1
        elif c == UInt8(41) or c == UInt8(93) or c == UInt8(62):
            if depth > 0:
                depth -= 1
        elif c == delim and depth == 0:
            out.append(_strip(_copy_text(b, start, i)))
            start = i + 1
    var tail = _strip(_copy_text(b, start, len(b)))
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
    var lo = max(0, start)
    return _copy_text(b, lo, min(end, len(b)))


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
    if t == "Texture2DArray":
        return String("texture_2d_array<f32>")
    if t == "TextureDepth2D":
        return String("texture_depth_2d")
    if t == "TextureDepth2DArray":
        return String("texture_depth_2d_array")
    if t == "TextureDepthMultisampled2D":
        return String("texture_depth_multisampled_2d")
    if t == "TextureStorage2D":
        return String("texture_storage_2d<rgba8unorm, write>")
    if t == "Sampler":
        return String("sampler")
    if t == "ComparisonSampler" or t == "SamplerComparison":
        return String("sampler_comparison")
    if t == "Vec2" or t == "SIMD[DType.float32, 2]":
        return String("vec2<f32>")
    if t == "Vec3" or t == "SIMD[DType.float32, 3]":
        return String("vec3<f32>")
    if t == "Vec4" or t == "SIMD[DType.float32, 4]":
        return String("vec4<f32>")
    if t == "IVec2" or t == "Vec2I":
        return String("vec2<i32>")
    if t == "IVec3" or t == "Vec3I":
        return String("vec3<i32>")
    if t == "IVec4" or t == "Vec4I":
        return String("vec4<i32>")
    if t == "UVec2" or t == "Vec2U":
        return String("vec2<u32>")
    if t == "UVec3" or t == "Vec3U":
        return String("vec3<u32>")
    if t == "UVec4" or t == "Vec4U":
        return String("vec4<u32>")
    if t == "Mat2":
        return String("mat2x2<f32>")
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
            var tok_start = i
            while i < n and _is_ident_char(b[i]):
                i += 1
            var tok = _copy_text(b, tok_start, i)
            if tok == "bitcast" and i < n and b[i] == UInt8(91):
                # Mojo `bitcast[T](x)` -> WGSL `bitcast<T>(x)`
                var close = i + 1
                while close < n and b[close] != UInt8(93):
                    close += 1
                if close < n:
                    out += "bitcast<" + _map_mojo_type(_slice_bytes(expr, i + 1, close)) + ">"
                    i = close + 1
                    continue
            if tok == "Array" and i < n and b[i] == UInt8(91):
                # Mojo `Array[T, N](a, b)` -> WGSL `array<T, N>(a, b)`
                var open = 0
                var close = i
                while close < n:
                    if b[close] == UInt8(91):
                        open += 1
                    elif b[close] == UInt8(93):
                        open -= 1
                        if open == 0:
                            break
                    close += 1
                if close < n:
                    out += _map_mojo_type(_slice_bytes(expr, i - 5, close + 1))
                    i = close + 1
                    continue
            if tok.startswith("atomic") and i + 1 < n and b[i] == UInt8(40) and b[i + 1] != UInt8(38):
                # Mojo `atomic_add(count, 1)` -> WGSL `atomicAdd(&count, 1)`
                out += _rewrite_expr_identifiers(tok) + "(&"
                i += 1
                continue
            if tok == "array_length" and i < n and b[i] == UInt8(40):
                # Mojo `array_length(items)` -> WGSL `arrayLength(&items)`
                out += "arrayLength(&"
                i += 1
                continue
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
            elif tok == "IVec2" or tok == "Vec2I":
                out += "vec2<i32>"
            elif tok == "IVec3" or tok == "Vec3I":
                out += "vec3<i32>"
            elif tok == "IVec4" or tok == "Vec4I":
                out += "vec4<i32>"
            elif tok == "UVec2" or tok == "Vec2U":
                out += "vec2<u32>"
            elif tok == "UVec3" or tok == "Vec3U":
                out += "vec3<u32>"
            elif tok == "UVec4" or tok == "Vec4U":
                out += "vec4<u32>"
            elif tok == "Mat2":
                out += "mat2x2<f32>"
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
            elif tok == "subgroup_ballot":
                out += "subgroupBallot"
            elif tok == "texture_sample":
                out += "textureSample"
            elif tok == "texture_sample_compare":
                out += "textureSampleCompare"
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
            out += _copy_text(b, i, i + 1)
            i += 1
    return out


def _contains_ident(s: String, target: String) -> Bool:
    var b = s.as_bytes()
    var t = target.as_bytes()
    var n = len(b)
    var i = 0
    while i < n:
        if _is_ident_char(b[i]):
            var tok_start = i
            while i < n and _is_ident_char(b[i]):
                i += 1
            if i - tok_start != len(t):
                continue
            var same = True
            for k in range(len(t)):
                if b[tok_start + k] != t[k]:
                    same = False
                    break
            if same:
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


def _parse_storage_texture_decorator(dec: String) -> Tuple[String, String, String, String]:
    var lp = dec.find("(").or_else(-1)
    var rp = dec.find(")").or_else(-1)
    if lp < 0 or rp <= lp:
        return (String("0"), String("0"), String("rgba8unorm"), String("write"))
    var parts = _split_top_level(_slice_bytes(dec, lp + 1, rp), UInt8(44))
    var grp = parts[0] if len(parts) > 0 else String("0")
    var bnd = parts[1] if len(parts) > 1 else String("0")
    var fmt = parts[2] if len(parts) > 2 else String("rgba8unorm")
    var acc = parts[3] if len(parts) > 3 else String("write")
    return (grp, bnd, fmt, acc)


def _parse_mojo_param_info(param: String) -> Tuple[String, Bool]:
    var colon = param.find(":").or_else(-1)
    if colon < 0:
        var p = _strip(param)
        if p.startswith("mut "):
            return (_strip(_slice_bytes(p, 4, p.byte_length())), True)
        if p.startswith("inout "):
            return (_strip(_slice_bytes(p, 6, p.byte_length())), True)
        return (p, False)
    var raw_name = _strip(_slice_bytes(param, 0, colon))
    var raw_rhs = _strip(_slice_bytes(param, colon + 1, param.byte_length()))
    var is_mut = False
    if raw_name.startswith("mut "):
        is_mut = True
        raw_name = _strip(_slice_bytes(raw_name, 4, raw_name.byte_length()))
    elif raw_name.startswith("inout "):
        is_mut = True
        raw_name = _strip(_slice_bytes(raw_name, 6, raw_name.byte_length()))
    if raw_rhs.startswith("mut "):
        is_mut = True
    elif raw_rhs.startswith("inout "):
        is_mut = True
    return (raw_name, is_mut)


def _format_fn_param(param: String) -> String:
    var colon = param.find(":").or_else(-1)
    if colon < 0:
        return param
    var raw_name = _strip(_slice_bytes(param, 0, colon))
    var raw_rhs = _strip(_slice_bytes(param, colon + 1, param.byte_length()))
    var is_mut = False
    if raw_name.startswith("mut "):
        is_mut = True
        raw_name = _strip(_slice_bytes(raw_name, 4, raw_name.byte_length()))
    elif raw_name.startswith("inout "):
        is_mut = True
        raw_name = _strip(_slice_bytes(raw_name, 6, raw_name.byte_length()))
    if raw_rhs.startswith("mut "):
        is_mut = True
        raw_rhs = _strip(_slice_bytes(raw_rhs, 4, raw_rhs.byte_length()))
    elif raw_rhs.startswith("inout "):
        is_mut = True
        raw_rhs = _strip(_slice_bytes(raw_rhs, 6, raw_rhs.byte_length()))
    var at = _parse_attr_and_type(raw_rhs)
    var prefix = (at[0] + " ") if at[0].byte_length() > 0 else String("")
    var wg_ty = (String("ptr<function, ") + at[1] + ">") if is_mut else at[1]
    return prefix + raw_name + ": " + wg_ty


def _list_has_str(xs: List[String], target: String) -> Bool:
    for i in range(len(xs)):
        if xs[i] == target:
            return True
    return False


def _list_has_int(xs: List[Int], target: Int) -> Bool:
    for i in range(len(xs)):
        if xs[i] == target:
            return True
    return False


def _rewrite_mut_pointer_expr(
    expr: String,
    cur_mut_params: List[String],
    fn_mut_names: List[String],
    fn_mut_indices: List[List[Int]],
) -> String:
    """Lower Mojo `mut` pointer params cleanly to WGSL `(*x)` derefs & `&arg` call-site addresses."""
    var s = expr

    # 1. Inside a function with `mut` pointer params, rewrite bare param uses -> `(*x)`
    if len(cur_mut_params) > 0:
        var b = s.as_bytes()
        var n = len(b)
        var out = String("")
        var i = 0
        while i < n:
            var c = b[i]
            if _is_ident_char(c) and not _is_digit(c):
                var start = i
                var tok_start = i
                while i < n and _is_ident_char(b[i]):
                    i += 1
                var tok = _copy_text(b, tok_start, i)
                var should_deref = _list_has_str(cur_mut_params, tok)
                if should_deref and start > 0:
                    var prev = b[start - 1]
                    if prev == UInt8(46):  # '.' member access
                        should_deref = False
                    elif prev == UInt8(42) or prev == UInt8(38):  # '*' or '&'
                        # Skip if unary deref `*x` or address-of `&x` (not binary `2.0*x`)
                        var p = start - 2
                        while p >= 0 and (b[p] == UInt8(32) or b[p] == UInt8(9)):
                            p -= 1
                        var is_unary = True
                        if p >= 0:
                            var pc = b[p]
                            if _is_ident_char(pc) or pc == UInt8(41) or pc == UInt8(93):
                                is_unary = False
                        if is_unary:
                            should_deref = False
                if should_deref:
                    # Skip function callees `x(...)`
                    var q = i
                    while q < n and (b[q] == UInt8(32) or b[q] == UInt8(9)):
                        q += 1
                    if q < n and b[q] == UInt8(40):
                        should_deref = False
                if should_deref:
                    out += "(*" + tok + ")"
                else:
                    out += tok
            else:
                out += _copy_text(b, i, i + 1)
                i += 1
        s = out

    # 2. At call sites to functions with `mut` params, auto-insert `&arg` (or unwrap forwarded `(*x)` -> `x`)
    if len(fn_mut_names) > 0:
        for fi in range(len(fn_mut_names)):
            var fn_name = fn_mut_names[fi]
            var pat = fn_name + "("
            var cur = 0
            while True:
                var idx = _find_from(s, pat, cur)
                if idx < 0:
                    break
                var sb = s.as_bytes()
                if idx > 0 and (_is_ident_char(sb[idx - 1]) or sb[idx - 1] == UInt8(46)):
                    cur = idx + pat.byte_length()
                    continue
                var lp = idx + fn_name.byte_length()
                var rp = _find_matching_paren(s, lp)
                if rp < 0:
                    break
                var arg_inner = _slice_bytes(s, lp + 1, rp)
                var args = _split_top_level(arg_inner, UInt8(44))
                var changed = False
                var rebuilt = String("")
                for ai in range(len(args)):
                    if ai > 0:
                        rebuilt += ", "
                    var a = _strip(args[ai])
                    if not _list_has_int(fn_mut_indices[fi], ai):
                        rebuilt += a
                        continue
                    # Unwrap forwarded `(*x)` -> `x` when `x` is already a `mut` pointer param!
                    var unwrapped = String("")
                    if a.startswith("(*") and a.endswith(")") and a.byte_length() > 3:
                        var inner = _strip(_slice_bytes(a, 2, a.byte_length() - 1))
                        if _list_has_str(cur_mut_params, inner):
                            unwrapped = inner
                    if unwrapped.byte_length() > 0:
                        rebuilt += unwrapped
                        changed = True
                    elif a.startswith("&") or _list_has_str(cur_mut_params, a) or a.byte_length() == 0:
                        rebuilt += a
                    else:
                        rebuilt += "&" + a
                        changed = True
                if changed:
                    var rep = fn_name + "(" + rebuilt + ")"
                    s = _slice_bytes(s, 0, idx) + rep + _slice_bytes(s, rp + 1, s.byte_length())
                    cur = idx + rep.byte_length()
                else:
                    cur = lp + 1
    return s


def _detect_call_graph_recursion(lines: List[String], mut errors: List[String]):
    """Run 3-color DFS across the user function call graph to reject direct & mutual recursion."""
    var fn_names = List[String]()
    for i in range(len(lines)):
        if _count_indent(lines[i]) != 0:
            continue
        var t = _strip(lines[i])
        if t.startswith("def "):
            var lp = t.find("(").or_else(-1)
            if lp > 4:
                var fname = _strip(_slice_bytes(t, 4, lp))
                if fname.byte_length() > 0 and not _list_has_str(fn_names, fname):
                    fn_names.append(fname)

    var n_fns = len(fn_names)
    if n_fns == 0:
        return

    var adj = List[List[Int]](capacity=n_fns)
    for _ in range(n_fns):
        adj.append(List[Int]())

    var cur_idx = -1
    for i in range(len(lines)):
        var ind = _count_indent(lines[i])
        var t = _strip(lines[i])
        if t.byte_length() == 0:
            continue
        if ind == 0:
            if t.startswith("def "):
                var lp = t.find("(").or_else(-1)
                var fname = _strip(_slice_bytes(t, 4, lp)) if lp > 4 else String("")
                cur_idx = -1
                for fi in range(n_fns):
                    if fn_names[fi] == fname:
                        cur_idx = fi
                        break
            else:
                cur_idx = -1
            continue
        if cur_idx < 0:
            continue

        # Scan function body line for calls `ident(` (skipping comments and string literals)
        var b = t.as_bytes()
        var bn = len(b)
        var k = 0
        var in_str = UInt8(0)
        while k < bn:
            var ch = b[k]
            if in_str != UInt8(0):
                if ch == UInt8(92) and k + 1 < bn:  # backslash escape
                    k += 2
                    continue
                if ch == in_str:
                    in_str = UInt8(0)
                k += 1
                continue
            if ch == UInt8(34) or ch == UInt8(39):  # '"' or "'"
                in_str = ch
                k += 1
                continue
            if ch == UInt8(35):  # '#' comment
                break
            if ch == UInt8(47) and k + 1 < bn and b[k + 1] == UInt8(47):  # '//' comment
                break
            if _is_ident_char(ch) and not _is_digit(ch):
                var start = k
                var tok_start = k
                while k < bn and _is_ident_char(b[k]):
                    k += 1
                var tok = _copy_text(b, tok_start, k)
                var prev_dot = start > 0 and b[start - 1] == UInt8(46)
                var q = k
                while q < bn and (b[q] == UInt8(32) or b[q] == UInt8(9)):
                    q += 1
                if (not prev_dot) and q < bn and b[q] == UInt8(40):
                    for fi in range(n_fns):
                        if fn_names[fi] == tok:
                            if not _list_has_int(adj[cur_idx], fi):
                                adj[cur_idx].append(fi)
                            break
            else:
                k += 1

    # 3-color iterative DFS: WHITE=0, GRAY=1, BLACK=2
    var color = List[Int](length=n_fns, fill=0)
    var next_edge = List[Int](length=n_fns, fill=0)
    var path = List[Int]()
    var reported = List[String]()

    for start in range(n_fns):
        if color[start] != 0:
            continue
        color[start] = 1
        next_edge[start] = 0
        path.append(start)
        while len(path) > 0:
            var u = path[len(path) - 1]
            if next_edge[u] < len(adj[u]):
                var v = adj[u][next_edge[u]]
                next_edge[u] += 1
                if color[v] == 1:
                    var pos = 0
                    for pi in range(len(path)):
                        if path[pi] == v:
                            pos = pi
                            break
                    var cycle = fn_names[path[pos]]
                    for pi in range(pos + 1, len(path)):
                        cycle += " -> " + fn_names[path[pi]]
                    cycle += " -> " + fn_names[v]
                    if not _list_has_str(reported, cycle):
                        reported.append(cycle)
                        errors.append(
                            "WebGPU safety gate: recursion cycle detected ("
                            + cycle
                            + ") — recursion is forbidden in WGSL"
                        )
                elif color[v] == 0:
                    color[v] = 1
                    next_edge[v] = 0
                    path.append(v)
            else:
                color[u] = 2
                _ = path.pop()


# ============================================================================
# Pillar 1: `comptime` Constant Folding & `comptime for` Unrolling
# ============================================================================


def _starts_with_compound_assign(code: String, name: String) -> Bool:
    """True for `name op= ...` with any WGSL compound operator (`+ - * / % & | ^ << >>`)."""
    if not code.startswith(name):
        return False
    var rest = _strip(_slice_bytes(code, name.byte_length(), code.byte_length()))
    if rest.startswith("<<=") or rest.startswith(">>="):
        return True
    var b = rest.as_bytes()
    if len(b) < 2 or b[1] != UInt8(61):
        return False
    var c = b[0]
    return (
        c == UInt8(43) or c == UInt8(45) or c == UInt8(42) or c == UInt8(47)
        or c == UInt8(37) or c == UInt8(38) or c == UInt8(124) or c == UInt8(94)
    )


def _unsupported_syntax(line: String) -> String:
    """Name the Mojo syntax in `line` that has no translation yet, or return an empty string."""
    var t = _strip(line)
    if t.find("//").or_else(-1) >= 0:
        return String("floor division `//` is not supported; use `/` on integers or `floor(a / b)` on floats")
    if t.find("**").or_else(-1) >= 0:
        return String("power operator `**` is not supported; use `pow(a, b)`")
    var body = t
    if body.startswith("comptime "):
        body = _strip(_slice_bytes(body, 9, body.byte_length()))
    if body.startswith("if "):
        body = _slice_bytes(body, 3, body.byte_length())
    if _contains_ident(body, "if"):
        return String("conditional expression `a if c else b` is not supported; use `select(b, a, c)`")
    if t.startswith("comptime for "):
        var at = t.find(" in range(").or_else(-1)
        var rp = _find_matching_paren(t, at + 9) if at >= 0 else -1
        if rp > 0 and len(_split_top_level(_slice_bytes(t, at + 10, rp), UInt8(44))) > 2:
            return String("`comptime for` with a range step is not supported")
    return String("")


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
    var s = String(Float32(v))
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
            var tok_start = i
            while i < n and _is_ident_char(b[i]):
                i += 1
            var tok = _copy_text(b, tok_start, i)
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
            out += _copy_text(b, i, i + 1)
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
            # The exponent of `1e-20` is not a literal of its own
            if i >= 3 and (b[i - 1] == UInt8(45) or b[i - 1] == UInt8(43)) and (b[i - 2] == UInt8(101) or b[i - 2] == UInt8(69)) and (_is_digit(b[i - 3]) or b[i - 3] == UInt8(46)):
                while i < n and _is_digit(b[i]):
                    i += 1
                continue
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


def _is_nonneg_float_lit(s: String) -> Bool:
    """True ONLY if `s` is a statically non-negative numeric literal `>= 0.0` (never signed runtime vars)."""
    var t = _strip(s)
    var b = t.as_bytes()
    var n = len(b)
    if n == 0 or not _is_digit(b[0]):
        return False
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
    var pf = _try_parse_float(t)
    return pf[0] and pf[1] >= 0.0


def _is_guaranteed_nonneg_builtin(fn_name: String) -> Bool:
    """True if `fn_name(...)` is mathematically guaranteed to return a non-negative float."""
    return (
        fn_name == "abs"
        or fn_name == "saturate"
        or fn_name == "length"
        or fn_name == "distance"
        or fn_name == "sqrt"
        or fn_name == "exp"
        or fn_name == "exp2"
    )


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


def _is_simple_paren_atom(s: String) -> Bool:
    """True if `s` is an unsigned numeric literal or simple identifier/dotted member access safe to unwrap from `(...)`."""
    var t = _strip(s)
    var b = t.as_bytes()
    var n = len(b)
    if n == 0:
        return False
    if _is_digit(b[0]):
        var dots = 0
        for i in range(n):
            var c = b[i]
            if c == UInt8(46):
                dots += 1
                if dots > 1:
                    return False
            elif (c == UInt8(102) or c == UInt8(105) or c == UInt8(117)) and i == n - 1:
                continue
            elif not _is_digit(c):
                return False
        return True
    if _is_ident_char(b[0]) and not _is_digit(b[0]):
        var prev_dot = False
        for i in range(n):
            var c = b[i]
            if c == UInt8(46):
                if prev_dot or i == n - 1:
                    return False
                prev_dot = True
            elif _is_ident_char(c):
                prev_dot = False
            else:
                return False
        return True
    return False


def _collapse_single_atom_parens(expr: String) -> String:
    """Collapse redundant grouping parens around a single simple atom (e.g. `((inv_r) * (inv_r))` -> `(inv_r * inv_r)`)."""
    var s = expr
    for _ in range(16):
        var b = s.as_bytes()
        var n = len(b)
        var changed = False
        var i = 0
        while i < n:
            if b[i] == UInt8(40):
                var rp = _find_matching_paren(s, i)
                if rp > i + 1:
                    var inner = _strip(_slice_bytes(s, i + 1, rp))
                    if _is_simple_paren_atom(inner):
                        var p = i - 1
                        while p >= 0 and (b[p] == UInt8(32) or b[p] == UInt8(9)):
                            p -= 1
                        var can_strip = True
                        if p >= 0:
                            var pc = b[p]
                            if _is_ident_char(pc) or pc == UInt8(41) or pc == UInt8(93):
                                can_strip = False
                            elif pc == UInt8(62) and p == i - 1:
                                # Keep generic type constructor parens like `vec3<f32>(1.0)`
                                can_strip = False
                        var q = rp + 1
                        while q < n and (b[q] == UInt8(32) or b[q] == UInt8(9)):
                            q += 1
                        if can_strip and q < n:
                            var nc = b[q]
                            if nc == UInt8(40):
                                can_strip = False
                            elif nc == UInt8(46) and _is_digit(inner.as_bytes()[0]):
                                can_strip = False
                        if can_strip:
                            s = _slice_bytes(s, 0, i) + inner + _slice_bytes(s, rp + 1, n)
                            changed = True
                            break
            i += 1
        if not changed:
            break
    return s


def _match_exact_lit(s: String, pos: Int, lit: String) -> Int:
    """Match exact float literal `lit` (optionally suffixed with `f`) at `pos` with safe right-boundary check."""
    var sb = s.as_bytes()
    var lb = lit.as_bytes()
    var sn = len(sb)
    var ln = len(lb)
    if pos < 0 or pos + ln > sn:
        return -1
    for j in range(ln):
        if sb[pos + j] != lb[j]:
            return -1
    var end_pos = pos + ln
    if end_pos < sn and sb[end_pos] == UInt8(102):  # optional 'f' suffix
        end_pos += 1
    if end_pos < sn and (_is_ident_char(sb[end_pos]) or sb[end_pos] == UInt8(46)):
        return -1
    return end_pos


def _simplify_identity_ops_once(expr: String) -> Tuple[String, Bool]:
    """Apply one precedence-safe identity rewrite (`x * 1.0`, `1.0 * x`, `x + 0.0`, `x - 0.0` -> `x`)."""
    var b = expr.as_bytes()
    var n = len(b)

    # A. Trailing `* 1.0` -> remove `* 1.0`
    for i in range(n):
        if b[i] == UInt8(42):  # '*'
            if i > 0 and b[i - 1] == UInt8(47):  # '/*'
                continue
            if i + 1 < n and (b[i + 1] == UInt8(61) or b[i + 1] == UInt8(47) or b[i + 1] == UInt8(42)):
                continue
            var l_end = i - 1
            while l_end >= 0 and (b[l_end] == UInt8(32) or b[l_end] == UInt8(9)):
                l_end -= 1
            if l_end < 0:
                continue
            var lc = b[l_end]
            if not (_is_ident_char(lc) or lc == UInt8(41) or lc == UInt8(93)):
                continue
            var num_s = i + 1
            while num_s < n and (b[num_s] == UInt8(32) or b[num_s] == UInt8(9)):
                num_s += 1
            var num_e = _match_exact_lit(expr, num_s, "1.0")
            if num_e > num_s:
                return (_slice_bytes(expr, 0, l_end + 1) + _slice_bytes(expr, num_e, n), True)

    # B. Leading `1.0 * ` -> remove `1.0 * ` (strict left-boundary & precedence guards)
    for i in range(n):
        if b[i] == UInt8(49):  # '1'
            if i > 0 and (_is_ident_char(b[i - 1]) or b[i - 1] == UInt8(46)):
                continue
            var num_e = _match_exact_lit(expr, i, "1.0")
            if num_e <= i:
                continue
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
                or prev_c == UInt8(45)  # '-'
                or prev_c == UInt8(42)  # '*'
                or prev_c == UInt8(60)  # '<'
                or prev_c == UInt8(62)  # '>'
                or prev_c == UInt8(38)  # '&'
                or prev_c == UInt8(124)  # '|'
                or prev_c == UInt8(58)  # ':'
                or prev_c == UInt8(91)  # '['
            )
            if not prev_ok:
                continue
            var op_i = num_e
            while op_i < n and (b[op_i] == UInt8(32) or b[op_i] == UInt8(9)):
                op_i += 1
            if op_i >= n or b[op_i] != UInt8(42):
                continue
            if op_i + 1 < n and (b[op_i + 1] == UInt8(61) or b[op_i + 1] == UInt8(47) or b[op_i + 1] == UInt8(42)):
                continue
            var rhs_s = op_i + 1
            while rhs_s < n and (b[rhs_s] == UInt8(32) or b[rhs_s] == UInt8(9)):
                rhs_s += 1
            if rhs_s >= n:
                continue
            var rc = b[rhs_s]
            var rhs_ok = (
                _is_ident_char(rc)
                or rc == UInt8(40)
                or (rc == UInt8(45) and prev_c != UInt8(45) and prev_c != UInt8(43))
            )
            if not rhs_ok:
                continue
            return (_slice_bytes(expr, 0, i) + _slice_bytes(expr, rhs_s, n), True)

    # C. Trailing `+ 0.0` / `- 0.0` -> remove `+ 0.0` / `- 0.0` (strict precedence guard)
    for i in range(n):
        if b[i] == UInt8(43) or b[i] == UInt8(45):  # '+' or '-'
            if i > 0 and b[i - 1] == b[i]:
                continue
            if i + 1 < n and (
                b[i + 1] == UInt8(61)
                or b[i + 1] == b[i]
                or (b[i] == UInt8(45) and b[i + 1] == UInt8(62))
            ):
                continue
            var l_end = i - 1
            while l_end >= 0 and (b[l_end] == UInt8(32) or b[l_end] == UInt8(9)):
                l_end -= 1
            if l_end < 0:
                continue
            var lc = b[l_end]
            if not (_is_ident_char(lc) or lc == UInt8(41) or lc == UInt8(93)):
                continue
            if l_end >= 5 and _slice_bytes(expr, l_end - 5, l_end + 1) == "return":
                if l_end == 5 or not _is_ident_char(b[l_end - 6]):
                    continue
            var num_s = i + 1
            while num_s < n and (b[num_s] == UInt8(32) or b[num_s] == UInt8(9)):
                num_s += 1
            var num_e = _match_exact_lit(expr, num_s, "0.0")
            if num_e <= num_s:
                continue
            var q = num_e
            while q < n and (b[q] == UInt8(32) or b[q] == UInt8(9)):
                q += 1
            var next_c = b[q] if q < n else UInt8(0)
            var next_ok = (
                next_c == UInt8(0)
                or next_c == UInt8(41)  # ')'
                or next_c == UInt8(44)  # ','
                or next_c == UInt8(59)  # ';'
                or next_c == UInt8(43)  # '+'
                or next_c == UInt8(45)  # '-'
                or next_c == UInt8(60)  # '<'
                or next_c == UInt8(62)  # '>'
                or next_c == UInt8(61)  # '='
                or next_c == UInt8(33)  # '!'
                or next_c == UInt8(38)  # '&'
                or next_c == UInt8(124)  # '|'
                or next_c == UInt8(93)  # ']'
            )
            if not next_ok:
                continue
            return (_slice_bytes(expr, 0, l_end + 1) + _slice_bytes(expr, num_e, n), True)

    return (expr, False)


def _simplify_identity_ops(expr: String, mut reductions: Int) -> String:
    var s = expr
    for _ in range(12):
        var step = _simplify_identity_ops_once(s)
        if not step[1]:
            break
        s = step[0]
        reductions += 1
    return s


def _optimize_expr_strength(
    expr: String,
    mut reductions: Int,
    mut saturate_opts: Int,
    opt_level: Int = 3,
) -> String:
    """Apply GPU hardware strength reductions & algebraic identities: `mix(a, b, 0.0|1.0)`, `clamp(x, 0.0, 1.0) -> saturate(x)`, `pow(x, 0/1/2/3/4/0.5)`, `pow(2.0, x) -> exp2(x)`, `1.0 / sqrt(x) -> inverseSqrt(x)`, `A / sqrt(B) -> (A * inverseSqrt(B))`, `length(v) </> r -> dot(v, v) </> r*r`, `/ 2.0|/ 4.0|/ 8.0|/ 16.0|/ 32.0`, `x * 1.0`, `1.0 * x`, `x +/- 0.0`, and post-strength constant folding & paren cleanup."""
    var s = expr

    # 0. `-O3` Fast-math: `mix(a, b, 0.0) -> a` and `mix(a, b, 1.0) -> b`
    if opt_level >= 3:
        var mix_pos = 0
        while True:
            var idx = _find_from(s, "mix(", mix_pos)
            if idx < 0:
                break
            var sb = s.as_bytes()
            if idx > 0 and (_is_ident_char(sb[idx - 1]) or sb[idx - 1] == UInt8(46)):
                mix_pos = idx + 4
                continue
            var lp = idx + 3
            var rp = _find_matching_paren(s, lp)
            if rp < 0:
                break
            var args = _split_top_level(_slice_bytes(s, lp + 1, rp), UInt8(44))
            if len(args) == 3:
                var t_arg = args[2]
                if t_arg == "0.0" or t_arg == "0.0f":
                    s = _slice_bytes(s, 0, idx) + "(" + args[0] + ")" + _slice_bytes(s, rp + 1, s.byte_length())
                    reductions += 1
                    mix_pos = idx
                    continue
                elif t_arg == "1.0" or t_arg == "1.0f":
                    s = _slice_bytes(s, 0, idx) + "(" + args[1] + ")" + _slice_bytes(s, rp + 1, s.byte_length())
                    reductions += 1
                    mix_pos = idx
                    continue
            mix_pos = lp + 1

    # 1. `pow(ARG, 0.0|1.0|2.0|3.0|4.0|0.5)` -> identity, FMUL chains, or `sqrt(ARG)`, and `pow(2.0, x) -> exp2(x)` (-O3)
    var pow_pos = 0
    while True:
        var idx = _find_from(s, "pow(", pow_pos)
        if idx < 0:
            break
        var sb = s.as_bytes()
        if idx > 0 and (_is_ident_char(sb[idx - 1]) or sb[idx - 1] == UInt8(46)):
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
            if e == "1.0" or e == "1.0f":
                s = _slice_bytes(s, 0, idx) + "(" + a + ")" + _slice_bytes(s, rp + 1, s.byte_length())
                reductions += 1
                pow_pos = idx
                continue
            elif e == "0.0" or e == "0.0f":
                s = _slice_bytes(s, 0, idx) + "1.0" + _slice_bytes(s, rp + 1, s.byte_length())
                reductions += 1
                pow_pos = idx
                continue
            elif e == "2.0" or e == "2.0f":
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
            elif opt_level >= 3 and (a == "2.0" or a == "2.0f"):
                s = _slice_bytes(s, 0, idx) + "exp2(" + e + ")" + _slice_bytes(s, rp + 1, s.byte_length())
                reductions += 1
                pow_pos = idx
                continue
        pow_pos = lp + 1

    # 2. `1.0 / sqrt(B)` -> `inverseSqrt(B)` and `-O3` `A / sqrt(B)` -> `(A * inverseSqrt(B))`
    var div_pos = 0
    while True:
        var slash = _find_from(s, "/", div_pos)
        if slash < 0:
            break
        var sb = s.as_bytes()
        var slen = len(sb)
        if (slash > 0 and sb[slash - 1] == UInt8(47)) or (
            slash + 1 < slen and (sb[slash + 1] == UInt8(47) or sb[slash + 1] == UInt8(42) or sb[slash + 1] == UInt8(61))
        ):
            div_pos = slash + 1
            continue
        var rhs_i = slash + 1
        while rhs_i < slen and (sb[rhs_i] == UInt8(32) or sb[rhs_i] == UInt8(9)):
            rhs_i += 1
        if rhs_i + 5 > slen or _slice_bytes(s, rhs_i, rhs_i + 5) != "sqrt(":
            div_pos = slash + 1
            continue
        var lp = rhs_i + 4
        var rp = _find_matching_paren(s, lp)
        if rp < 0:
            div_pos = slash + 1
            continue
        var b_arg = _slice_bytes(s, lp + 1, rp)

        var a_end = slash - 1
        while a_end >= 0 and (sb[a_end] == UInt8(32) or sb[a_end] == UInt8(9)):
            a_end -= 1
        if a_end < 0:
            div_pos = slash + 1
            continue
        var a_start = -1
        var end_c = sb[a_end]
        if end_c == UInt8(41):  # ')'
            var depth = 0
            var k = a_end
            while k >= 0:
                if sb[k] == UInt8(41):
                    depth += 1
                elif sb[k] == UInt8(40):
                    depth -= 1
                    if depth == 0:
                        break
                k -= 1
            if k >= 0 and depth == 0:
                a_start = k
                var f_end = k - 1
                if f_end >= 0 and sb[f_end] == UInt8(62):  # '>'
                    var adepth = 0
                    var ak = f_end
                    while ak >= 0:
                        if sb[ak] == UInt8(62):
                            adepth += 1
                        elif sb[ak] == UInt8(60):
                            adepth -= 1
                            if adepth == 0:
                                break
                        ak -= 1
                    if ak > 0 and adepth == 0 and _is_ident_char(sb[ak - 1]):
                        f_end = ak - 1
                if f_end >= 0 and _is_ident_char(sb[f_end]):
                    var fk = f_end
                    while fk >= 0 and (_is_ident_char(sb[fk]) or sb[fk] == UInt8(46)):
                        fk -= 1
                    a_start = fk + 1
        elif end_c == UInt8(93):  # ']'
            var depth = 0
            var k = a_end
            while k >= 0:
                if sb[k] == UInt8(93):
                    depth += 1
                elif sb[k] == UInt8(91):
                    depth -= 1
                    if depth == 0:
                        break
                k -= 1
            if k > 0 and depth == 0 and _is_ident_char(sb[k - 1]):
                var fk = k - 1
                while fk >= 0 and (_is_ident_char(sb[fk]) or sb[fk] == UInt8(46)):
                    fk -= 1
                a_start = fk + 1
        elif _is_ident_char(end_c) or end_c == UInt8(46):
            var k = a_end
            while k >= 0 and (_is_ident_char(sb[k]) or sb[k] == UInt8(46)):
                k -= 1
            a_start = k + 1

        if a_start < 0 or a_start > a_end:
            div_pos = slash + 1
            continue

        # Left-associative division safety guard (`x / A / sqrt(B)` must not reorder)
        var prev_i = a_start - 1
        while prev_i >= 0 and (sb[prev_i] == UInt8(32) or sb[prev_i] == UInt8(9)):
            prev_i -= 1
        if prev_i >= 0 and sb[prev_i] == UInt8(47):
            div_pos = slash + 1
            continue

        var a_tok = _strip(_slice_bytes(s, a_start, a_end + 1))
        if a_tok == "1.0" or a_tok == "1.0f":
            s = _slice_bytes(s, 0, a_start) + "inverseSqrt(" + b_arg + ")" + _slice_bytes(s, rp + 1, slen)
            reductions += 1
            div_pos = a_start
            continue
        elif opt_level >= 3 and a_tok.byte_length() > 0:
            s = _slice_bytes(s, 0, a_start) + "(" + a_tok + " * inverseSqrt(" + b_arg + "))" + _slice_bytes(s, rp + 1, slen)
            reductions += 1
            div_pos = a_start
            continue
        div_pos = slash + 1

    # 2b. `-O3` Hardware 0-cycle output modifier: `clamp(x, 0.0, 1.0)` -> `saturate(x)`
    if opt_level >= 3:
        var clamp_pos = 0
        while True:
            var idx = _find_from(s, "clamp(", clamp_pos)
            if idx < 0:
                break
            var sb = s.as_bytes()
            if idx > 0 and (_is_ident_char(sb[idx - 1]) or sb[idx - 1] == UInt8(46)):
                clamp_pos = idx + 6
                continue
            var lp = idx + 5
            var rp = _find_matching_paren(s, lp)
            if rp < 0:
                break
            var args = _split_top_level(_slice_bytes(s, lp + 1, rp), UInt8(44))
            if len(args) == 3:
                var x_arg = args[0]
                var lo_arg = args[1]
                var hi_arg = args[2]
                if (lo_arg == "0.0" or lo_arg == "0.0f") and (hi_arg == "1.0" or hi_arg == "1.0f"):
                    s = _slice_bytes(s, 0, idx) + "saturate(" + x_arg + ")" + _slice_bytes(s, rp + 1, s.byte_length())
                    saturate_opts += 1
                    reductions += 1
                    clamp_pos = idx + 9
                    continue
            clamp_pos = lp + 1

    # 3. Sound `length(v) <|>|<=|>= r` -> `dot(v, v) <|>|<=|>= (r * r)` ONLY when `r` is statically proven >= 0!
    var len_pos = 0
    while True:
        var idx = _find_from(s, "length(", len_pos)
        if idx < 0:
            break
        var sb = s.as_bytes()
        if idx > 0 and (_is_ident_char(sb[idx - 1]) or sb[idx - 1] == UInt8(46)):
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
        if k < len(sb) and (sb[k] == UInt8(60) or sb[k] == UInt8(62)) and (k + 1 >= len(sb) or sb[k + 1] != sb[k]):
            var cmp_op = String("<") if sb[k] == UInt8(60) else String(">")
            var r_start = k + 1
            if k + 1 < len(sb) and sb[k + 1] == UInt8(61):
                cmp_op += "="
                r_start = k + 2
            while r_start < len(sb) and (sb[r_start] == UInt8(32) or sb[r_start] == UInt8(9)):
                r_start += 1
            var r_end = r_start
            var proven_nonneg = False
            if r_start < len(sb) and _is_digit(sb[r_start]):
                while r_end < len(sb) and (_is_ident_char(sb[r_end]) or sb[r_end] == UInt8(46)):
                    r_end += 1
                var lit_tok = _slice_bytes(s, r_start, r_end)
                if _is_nonneg_float_lit(lit_tok):
                    proven_nonneg = True
            elif r_start < len(sb) and _is_ident_char(sb[r_start]):
                var fn_end = r_start
                while fn_end < len(sb) and _is_ident_char(sb[fn_end]):
                    fn_end += 1
                var fn_tok = _slice_bytes(s, r_start, fn_end)
                if _is_guaranteed_nonneg_builtin(fn_tok) and fn_end < len(sb) and sb[fn_end] == UInt8(40):
                    var fn_rp = _find_matching_paren(s, fn_end)
                    if fn_rp > fn_end:
                        r_end = fn_rp + 1
                        proven_nonneg = True
            if proven_nonneg:
                var r_tok = _slice_bytes(s, r_start, r_end)
                # Check following non-space char doesn't bind tighter (`(`, `[`, `*`, `/`, `+`, `-`, `.`)
                var after_r = r_end
                while after_r < len(sb) and (sb[after_r] == UInt8(32) or sb[after_r] == UInt8(9)):
                    after_r += 1
                var right_ok = True
                if after_r < len(sb):
                    var rc = sb[after_r]
                    if rc != UInt8(41) and rc != UInt8(38) and rc != UInt8(124) and rc != UInt8(44) and rc != UInt8(59):
                        right_ok = False
                if right_ok:
                    var v = _strip(_slice_bytes(s, lp + 1, rp))
                    var replacement = "dot(" + v + ", " + v + ") " + cmp_op + " (" + r_tok + " * " + r_tok + ")"
                    s = _slice_bytes(s, 0, idx) + replacement + _slice_bytes(s, r_end, s.byte_length())
                    reductions += 1
                    len_pos = idx + replacement.byte_length()
                    continue
        len_pos = lp + 1

    # 4. Exact power-of-two float reciprocal multiplications
    s = _replace_pow2_div(s, "2.0", "0.5", reductions)
    s = _replace_pow2_div(s, "4.0", "0.25", reductions)
    s = _replace_pow2_div(s, "8.0", "0.125", reductions)
    s = _replace_pow2_div(s, "16.0", "0.0625", reductions)
    s = _replace_pow2_div(s, "32.0", "0.03125", reductions)

    # 5. Post-strength parenthesis cleanup, numeric constant folding & algebraic identity simplification
    for _ in range(6):
        var prev_s = s
        s = _collapse_single_atom_parens(s)
        var folded = _fold_const_binary_exprs(s)
        if folded != s:
            reductions += 1
            s = folded
        s = _collapse_single_atom_parens(s)
        s = _simplify_identity_ops(s, reductions)
        s = _collapse_single_atom_parens(s)
        if s == prev_s:
            break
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
                var is_shift = eq >= 2 and (prev_c == UInt8(60) or prev_c == UInt8(62)) and b[eq - 2] == prev_c
                if is_shift or (next_c != UInt8(61) and prev_c != UInt8(33) and prev_c != UInt8(60) and prev_c != UInt8(62)):
                    var raw_l = _strip(_slice_bytes(t, 0, eq))
                    var rb = raw_l.as_bytes()
                    var cut = len(rb)
                    while cut > 0 and not _is_ident_char(rb[cut - 1]) and rb[cut - 1] != UInt8(93):
                        cut -= 1
                    raw_l = _slice_bytes(raw_l, 0, cut)
                    var dot = raw_l.find(".").or_else(-1)
                    lhs = _strip(_slice_bytes(raw_l, 0, dot)) if dot > 0 else raw_l
        if lhs.byte_length() > 0:
            muts.append(lhs)
        # Also mark any variable passed by pointer `&v` inside the loop as mutated!
        var tb = t.as_bytes()
        var tn = len(tb)
        var ak = 0
        while ak < tn:
            if tb[ak] == UInt8(38):
                var is_and_and = (ak + 1 < tn and tb[ak + 1] == UInt8(38)) or (ak > 0 and tb[ak - 1] == UInt8(38))
                if not is_and_and:
                    var vs = ak + 1
                    while vs < tn and (tb[vs] == UInt8(32) or tb[vs] == UInt8(9)):
                        vs += 1
                    if vs < tn and _is_ident_char(tb[vs]) and not _is_digit(tb[vs]):
                        var ve = vs
                        while ve < tn and _is_ident_char(tb[ve]):
                            ve += 1
                        muts.append(_slice_bytes(t, vs, ve))
                        ak = ve
                        continue
            ak += 1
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
        # Detect `for (var i: i32 = 0i; i < 48i; i++)` or `for (var i: i32 = i32(0i); i < i32(48); i++)`
        if t.startswith("for ("):
            var trip = -1
            var lt_cast = t.find("< i32(").or_else(-1)
            if lt_cast > 0:
                var rp = _find_matching_paren(t, lt_cast + 5)
                if rp > lt_cast + 6:
                    var num_s = _strip(_slice_bytes(t, lt_cast + 6, rp))
                    var pi = _try_parse_int(num_s)
                    trip = pi[1] if (pi[0] and pi[1] > 0) else 16
            else:
                var lt = t.find("< ").or_else(-1)
                if lt > 0:
                    var semi = _find_from(t, ";", lt + 2)
                    if semi > lt + 2:
                        var bound_s = _strip(_slice_bytes(t, lt + 2, semi))
                        if bound_s.endswith("i") or bound_s.endswith("u"):
                            bound_s = _slice_bytes(bound_s, 0, bound_s.byte_length() - 1)
                        var pi = _try_parse_int(bound_s)
                        trip = pi[1] if (pi[0] and pi[1] > 0) else 16
            if trip > 0:
                if trip == 2:
                    trip = 3
                loop_mult *= trip
                loop_brace_depths.append(brace_depth + 1)

        var line_cost = 0
        if t.find("sin(").or_else(-1) >= 0: line_cost += 6
        if t.find("cos(").or_else(-1) >= 0: line_cost += 6
        if t.find("pow(").or_else(-1) >= 0: line_cost += 8
        if t.find("exp(").or_else(-1) >= 0: line_cost += 6
        if t.find("exp2(").or_else(-1) >= 0: line_cost += 2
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


def _is_plain_ident(s: String) -> Bool:
    var b = s.as_bytes()
    var n = len(b)
    if n == 0 or _is_digit(b[0]):
        return False
    for i in range(n):
        if not _is_ident_char(b[i]):
            return False
    return True


def _parse_plain_assign(code_no_cmt: String) -> Tuple[Bool, String, String]:
    """Parse `x = expr;` (plain assignment to simple identifier, excluding compound/comparison/field/index)."""
    var t = _strip(code_no_cmt)
    if not t.endswith(";"):
        return (False, String(""), String(""))
    if (
        t.startswith("var ")
        or t.startswith("let ")
        or t.startswith("const ")
        or t.startswith("return ")
        or t.startswith("if ")
        or t.startswith("for ")
        or t.startswith("while ")
        or t.startswith("else")
    ):
        return (False, String(""), String(""))
    var b = t.as_bytes()
    var n = len(b)
    var eq = t.find("=").or_else(-1)
    if eq <= 0:
        return (False, String(""), String(""))
    if eq + 1 < n and b[eq + 1] == UInt8(61):
        return (False, String(""), String(""))
    var pc = b[eq - 1]
    if (
        pc == UInt8(43)  # +
        or pc == UInt8(45)  # -
        or pc == UInt8(42)  # *
        or pc == UInt8(47)  # /
        or pc == UInt8(33)  # !
        or pc == UInt8(60)  # <
        or pc == UInt8(62)  # >
        or pc == UInt8(38)  # &
        or pc == UInt8(124)  # |
        or pc == UInt8(94)  # ^
        or pc == UInt8(37)  # %
    ):
        return (False, String(""), String(""))
    var lhs = _strip(_slice_bytes(t, 0, eq))
    if not _is_plain_ident(lhs):
        return (False, String(""), String(""))
    var rhs = _strip(_slice_bytes(t, eq + 1, n - 1))
    return (True, lhs, rhs)


def _expr_has_side_effects(expr: String, effectful_fns: List[String] = List[String]()) -> Bool:
    """True if `expr` writes memory, synchronizes, or calls one of `effectful_fns`."""
    for i in range(len(effectful_fns)):
        if _contains_ident(expr, effectful_fns[i]):
            return True
    return (
        expr.find("atomic").or_else(-1) >= 0
        or expr.find("textureStore").or_else(-1) >= 0
        or expr.find("workgroupBarrier").or_else(-1) >= 0
        or expr.find("storageBarrier").or_else(-1) >= 0
        or expr.find("&").or_else(-1) >= 0
    )


def _leading_ident(code: String) -> String:
    var b = code.as_bytes()
    var end = 0
    while end < len(b) and _is_ident_char(b[end]):
        end += 1
    return _slice_bytes(code, 0, end)


def _effectful_wgsl_fns(lines: List[String]) -> List[String]:
    """Names of module functions that write anything but their own locals, directly or through a call."""
    var found = List[String]()
    while True:
        var before = len(found)
        var fn_name = String("")
        var local_names = List[String]()
        for i in range(len(lines)):
            var t = _strip(_strip_wgsl_line_comment(lines[i])[0])
            if t.startswith("fn "):
                fn_name = _leading_ident(_slice_bytes(t, 3, t.byte_length()))
                local_names = List[String]()
                continue
            if fn_name.byte_length() == 0 or t.byte_length() == 0 or _list_has_str(found, fn_name):
                continue
            var head = _leading_ident(t)
            if head == "var" or head == "let" or head == "const":
                local_names.append(_leading_ident(_strip(_slice_bytes(t, head.byte_length(), t.byte_length()))))
            var writes = t.startswith("*") or t.startswith("(*")
            if head.byte_length() > 0 and not _list_has_str(local_names, head):
                var after = _slice_bytes(t, head.byte_length(), t.byte_length())
                writes = writes or after.startswith(".") or after.startswith("[") or after.startswith(" =") or _starts_with_compound_assign(t, head)
            # `&&` is a condition, not an address
            if writes or _expr_has_side_effects(t.replace("&&", ""), found):
                found.append(fn_name)
        if len(found) == before:
            return found^


def _has_addr_of_ident(code: String, ident: String) -> Bool:
    """True if `code` takes the pointer address `&ident` or `& ident` (excluding `&&`)."""
    var b = code.as_bytes()
    var n = len(b)
    var i = 0
    while i < n:
        if b[i] == UInt8(38):  # '&'
            var is_and_and = (i + 1 < n and b[i + 1] == UInt8(38)) or (i > 0 and b[i - 1] == UInt8(38))
            if not is_and_and:
                var j = i + 1
                while j < n and (b[j] == UInt8(32) or b[j] == UInt8(9)):
                    j += 1
                if j < n and _is_ident_char(b[j]) and not _is_digit(b[j]):
                    var start = j
                    while j < n and _is_ident_char(b[j]):
                        j += 1
                    if _slice_bytes(code, start, j) == ident:
                        return True
                    i = j
                    continue
        i += 1
    return False


def _apply_wgsl_ssa_let_and_dce_pass(
    wgsl: String,
    mut promoted_let: Int,
    mut dead_eliminated: Int,
    defer_pure_let_dce: Bool = False,
) -> String:
    """-O3 Pass 6+7: Eliminate dead stores before overwrite & dead variables after comptime pruning (DCE), and promote single-assignment `var` -> SSA `let`."""
    var lines = _split_lines(wgsl)

    var effectful_fns = _effectful_wgsl_fns(lines)

    # Pre-scan local variable names so dead-store-before-overwrite only touches local `var`s
    var local_vars = List[String]()
    for i in range(len(lines)):
        var t = _strip(_strip_wgsl_line_comment(lines[i])[0])
        if t.startswith("var ") and not t.startswith("var<"):
            var eq = t.find("=").or_else(-1)
            var semi = t.find(";").or_else(-1)
            var end_n = eq if eq > 4 else semi
            if end_n > 4:
                var vn = _strip(_slice_bytes(t, 4, end_n))
                var col = vn.find(":").or_else(-1)
                if col > 0:
                    vn = _strip(_slice_bytes(vn, 0, col))
                if _is_plain_ident(vn):
                    local_vars.append(vn)

    # Pass 6a: Trivial same-block dead-store-before-overwrite cleanup (fixed-point)
    for _ in range(8):
        var cur_n = len(lines)
        var drop_store = List[Bool]()
        for _ in range(cur_n):
            drop_store.append(False)
        var changed = False
        var i = 0
        while i < cur_n:
            var parts1 = _strip_wgsl_line_comment(lines[i])
            var code1 = _strip(parts1[0])
            if code1.byte_length() == 0:
                i += 1
                continue
            var next_i = i + 1
            while next_i < cur_n:
                var nc = _strip(_strip_wgsl_line_comment(lines[next_i])[0])
                if nc.byte_length() > 0:
                    break
                next_i += 1
            if next_i >= cur_n:
                break
            if _count_indent(lines[i]) != _count_indent(lines[next_i]):
                i += 1
                continue
            var parts2 = _strip_wgsl_line_comment(lines[next_i])
            var code2 = _strip(parts2[0])
            if (
                code1.find("{").or_else(-1) >= 0
                or code1.find("}").or_else(-1) >= 0
                or code2.find("{").or_else(-1) >= 0
                or code2.find("}").or_else(-1) >= 0
            ):
                i += 1
                continue
            var a2 = _parse_plain_assign(code2)
            if a2[0]:
                var target_var = a2[1]
                var rhs2 = a2[2]
                var is_local = False
                for li in range(len(local_vars)):
                    if local_vars[li] == target_var:
                        is_local = True
                        break
                if is_local and not _contains_ident(rhs2, target_var):
                    var a1 = _parse_plain_assign(code1)
                    if a1[0] and a1[1] == target_var and not _expr_has_side_effects(a1[2], effectful_fns):
                        drop_store[i] = True
                        dead_eliminated += 1
                        changed = True
                        i = next_i
                        continue
                    if code1.startswith("var ") and not code1.startswith("var<") and code1.endswith(";"):
                        var eq1 = code1.find("=").or_else(-1)
                        if eq1 > 4:
                            var lhs1_full = _strip(_slice_bytes(code1, 4, eq1))
                            var col1 = lhs1_full.find(":").or_else(-1)
                            var vn1 = _strip(_slice_bytes(lhs1_full, 0, col1)) if col1 > 0 else lhs1_full
                            var rhs1 = _strip(_slice_bytes(code1, eq1 + 1, code1.byte_length() - 1))
                            if vn1 == target_var and not _expr_has_side_effects(rhs1, effectful_fns):
                                var pad1 = _slice_bytes(lines[i], 0, _count_indent(lines[i]))
                                lines[i] = pad1 + "var " + lhs1_full + " = " + rhs2 + ";" + parts2[1]
                                drop_store[next_i] = True
                                dead_eliminated += 1
                                changed = True
                                i = next_i + 1
                                continue
            i += 1
        if not changed:
            break
        var compacted = List[String]()
        for ci in range(cur_n):
            if not drop_store[ci]:
                compacted.append(lines[ci])
        lines = compacted^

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
        var keep_for_effect = False
        for i in range(n):
            var raw_no_cmt = lines[i]
            var cpos = raw_no_cmt.find("//").or_else(-1)
            if cpos >= 0:
                raw_no_cmt = _slice_bytes(raw_no_cmt, 0, cpos)
            var t = _strip(raw_no_cmt)
            if not _contains_ident(t, vn):
                continue
            var eff_eq = t.find("=").or_else(-1)
            if eff_eq > 0 and _expr_has_side_effects(_slice_bytes(t, eff_eq + 1, t.byte_length()), effectful_fns):
                keep_for_effect = True
            if t.startswith("var " + vn + " ") or t.startswith("var " + vn + ":") or t.startswith("var " + vn + "="):
                var eq = t.find("=").or_else(-1)
                if eq < 0:
                    muts += 1  # uninitialized `var out: VOut;` must stay `var`
                elif _contains_ident(_slice_bytes(t, eq + 1, t.byte_length()), vn):
                    reads += 1
            elif t.startswith(vn + " =") or _starts_with_compound_assign(t, vn) or t.startswith(vn + ".") or t.startswith(vn + "["):
                muts += 1
                var eq = t.find("=").or_else(-1)
                if eq > 0 and _contains_ident(_slice_bytes(t, eq + 1, t.byte_length()), vn):
                    reads += 1
                if t.startswith(vn + ".") and (eq < 0 or t.find(".").or_else(999) > eq):
                    reads += 1
            elif _has_addr_of_ident(t, vn):
                muts += 1
                reads += 1
            else:
                reads += 1
        if reads == 0 and keep_for_effect:
            # Never read, but `x = atomicAdd(...)` must still run
            if muts == 0:
                single_assign_vars.append(vn)
        elif reads == 0:
            if defer_pure_let_dce and muts == 0:
                single_assign_vars.append(vn)
            else:
                dead_vars.append(vn)
        elif muts == 0:
            single_assign_vars.append(vn)

    var out = List[String]()
    for i in range(n):
        var t = _strip(lines[i])
        var drop = False
        for di in range(len(dead_vars)):
            var dv = dead_vars[di]
            if t.startswith("var " + dv + ":") or t.startswith("var " + dv + " ") or t.startswith("var " + dv + "=") or t.startswith(dv + " =") or t.startswith(dv + ".") or t.startswith(dv + "[") or _starts_with_compound_assign(t, dv):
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

                if (not is_entry) and len(body_stmts) == 1 and t.find("ptr<").or_else(-1) < 0:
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
                code = _collapse_single_atom_parens(code)
                code = _fold_const_binary_exprs(code)
                code = _collapse_single_atom_parens(code)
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
# -O3 Type-Safe Scalar `fma(a, b, c)` Fusion Pass
# ============================================================================


def _is_wgsl_scalar_builtin(name: String) -> Bool:
    return (
        name == "sin"
        or name == "cos"
        or name == "tan"
        or name == "asin"
        or name == "acos"
        or name == "atan"
        or name == "atan2"
        or name == "sinh"
        or name == "cosh"
        or name == "tanh"
        or name == "pow"
        or name == "exp"
        or name == "exp2"
        or name == "log"
        or name == "log2"
        or name == "sqrt"
        or name == "inverseSqrt"
        or name == "abs"
        or name == "sign"
        or name == "floor"
        or name == "ceil"
        or name == "round"
        or name == "trunc"
        or name == "fract"
        or name == "min"
        or name == "max"
        or name == "clamp"
        or name == "mix"
        or name == "step"
        or name == "smoothstep"
        or name == "saturate"
        or name == "fma"
        or name == "select"
        or name == "dpdx"
        or name == "dpdy"
        or name == "fwidth"
    )


def _is_swizzle_str(seg: String) -> Bool:
    var b = seg.as_bytes()
    var n = len(b)
    if n < 1 or n > 4:
        return False
    for i in range(n):
        var c = b[i]
        var ok = (
            c == UInt8(120)  # x
            or c == UInt8(121)  # y
            or c == UInt8(122)  # z
            or c == UInt8(119)  # w
            or c == UInt8(114)  # r
            or c == UInt8(103)  # g
            or c == UInt8(98)  # b
            or c == UInt8(97)  # a
        )
        if not ok:
            return False
    return True


def _resolve_wgsl_chain_type(
    chain: String,
    var_names: List[String],
    var_types: List[String],
    struct_field_keys: List[String],
    struct_field_types: List[String],
) -> String:
    """Resolve the WGSL type of an identifier or dotted member chain (e.g. `inv_len`, `n.y`, `u.time`, `inp.uv.x`)."""
    var parts = _split_top_level(chain, UInt8(46))
    if len(parts) == 0:
        return String("")
    var base = parts[0]
    var cur_ty = String("")
    var k = len(var_names) - 1
    while k >= 0:
        if var_names[k] == base:
            cur_ty = var_types[k]
            break
        k -= 1
    if cur_ty.byte_length() == 0:
        return String("")

    for pi in range(1, len(parts)):
        var seg = parts[pi]
        if cur_ty.startswith("vec") and cur_ty.endswith(">"):
            var lt = cur_ty.find("<").or_else(-1)
            if lt < 0 or not _is_swizzle_str(seg):
                return String("")
            var elem_ty = _slice_bytes(cur_ty, lt + 1, cur_ty.byte_length() - 1)
            var sw_len = seg.byte_length()
            if sw_len == 1:
                cur_ty = elem_ty
            else:
                cur_ty = "vec" + String(sw_len) + "<" + elem_ty + ">"
        else:
            var key = cur_ty + "." + seg
            var next_ty = String("")
            for fi in range(len(struct_field_keys)):
                if struct_field_keys[fi] == key:
                    next_ty = struct_field_types[fi]
                    break
            if next_ty.byte_length() == 0:
                return String("")
            cur_ty = next_ty
    return cur_ty


def _replace_known_return_calls(
    expr: String,
    fn_names: List[String],
    fn_ret_types: List[String],
) -> String:
    """Replace calls with fixed scalar/vector return types (`dot`, `length`, `distance`, `f32`, `textureSample`, f32 helpers) for type inference."""
    var s = expr
    for _ in range(16):
        var b = s.as_bytes()
        var n = len(b)
        var changed = False
        var i = 0
        while i < n:
            if _is_ident_char(b[i]) and not _is_digit(b[i]):
                var prev_dot = i > 0 and b[i - 1] == UInt8(46)
                var start = i
                var tok_start = i
                while i < n and _is_ident_char(b[i]):
                    i += 1
                var tok = _copy_text(b, tok_start, i)
                if (not prev_dot) and i < n and b[i] == UInt8(40):
                    var repl = String("")
                    if (
                        tok == "dot"
                        or tok == "length"
                        or tok == "distance"
                        or tok == "determinant"
                        or tok == "f32"
                        or tok == "textureSampleCompare"
                    ):
                        repl = String("0.0")
                    elif tok == "textureSample" or tok == "textureSampleLevel" or tok == "textureLoad":
                        repl = String("vec4<f32>(0.0)")
                    else:
                        for fi in range(len(fn_names)):
                            if fn_names[fi] == tok:
                                if fn_ret_types[fi] == "f32":
                                    repl = String("0.0")
                                elif fn_ret_types[fi].startswith("vec"):
                                    repl = fn_ret_types[fi] + "(0.0)"
                                break
                    if repl.byte_length() > 0:
                        var rp = _find_matching_paren(s, i)
                        if rp > i:
                            s = _slice_bytes(s, 0, start) + repl + _slice_bytes(s, rp + 1, n)
                            changed = True
                            break
            else:
                i += 1
        if not changed:
            break
    return s


def _infer_wgsl_expr_type(
    expr: String,
    var_names: List[String],
    var_types: List[String],
    struct_field_keys: List[String],
    struct_field_types: List[String],
    fn_names: List[String],
    fn_ret_types: List[String],
) -> String:
    """Conservatively infer the WGSL type of an expression (returning `f32` only when guaranteed scalar `f32`)."""
    var s = _replace_known_return_calls(expr, fn_names, fn_ret_types)
    if s.find("mat4x4<f32>").or_else(-1) >= 0:
        return String("mat4x4<f32>")
    if s.find("mat3x3<f32>").or_else(-1) >= 0:
        return String("mat3x3<f32>")
    if s.find("mat2x2<f32>").or_else(-1) >= 0:
        return String("mat2x2<f32>")
    if s.find("vec4<f32>").or_else(-1) >= 0:
        return String("vec4<f32>")
    if s.find("vec3<f32>").or_else(-1) >= 0:
        return String("vec3<f32>")
    if s.find("vec2<f32>").or_else(-1) >= 0:
        return String("vec2<f32>")
    if s.find("vec4<i32>").or_else(-1) >= 0:
        return String("vec4<i32>")
    if s.find("vec3<i32>").or_else(-1) >= 0:
        return String("vec3<i32>")
    if s.find("vec2<i32>").or_else(-1) >= 0:
        return String("vec2<i32>")
    if s.find("vec4<u32>").or_else(-1) >= 0:
        return String("vec4<u32>")
    if s.find("vec3<u32>").or_else(-1) >= 0:
        return String("vec3<u32>")
    if s.find("vec2<u32>").or_else(-1) >= 0:
        return String("vec2<u32>")
    if _contains_ident(s, "f16"):
        return String("f16")
    if _contains_ident(s, "i32"):
        return String("i32")
    if _contains_ident(s, "u32"):
        return String("u32")
    if _contains_ident(s, "true") or _contains_ident(s, "false"):
        return String("bool")

    var b = s.as_bytes()
    var n = len(b)
    var found_vec = String("")
    var has_f32 = False
    var has_non_f32 = False
    var i = 0
    while i < n:
        var c = b[i]
        if _is_digit(c):
            var has_dot = False
            while i < n and (_is_digit(b[i]) or b[i] == UInt8(46)):
                if b[i] == UInt8(46):
                    has_dot = True
                i += 1
            if i < n and (b[i] == UInt8(105) or b[i] == UInt8(117)):  # i / u suffix
                has_non_f32 = True
                i += 1
            elif has_dot:
                has_f32 = True
        elif _is_ident_char(c):
            var tok_start = i
            while i < n and (_is_ident_char(b[i]) or b[i] == UInt8(46)):
                i += 1
            var tok = _copy_text(b, tok_start, i)
            if i < n and b[i] == UInt8(40):
                # Function call
                if (
                    _is_wgsl_scalar_builtin(tok)
                    or tok == "normalize"
                    or tok == "reflect"
                    or tok == "refract"
                    or tok == "cross"
                ):
                    continue
                has_non_f32 = True
            else:
                var ty = _resolve_wgsl_chain_type(tok, var_names, var_types, struct_field_keys, struct_field_types)
                if i < n and b[i] == UInt8(91) and ty.startswith("array<") and ty.endswith(">"):
                    var inner = _slice_bytes(ty, 6, ty.byte_length() - 1)
                    var aparts = _split_top_level(inner, UInt8(44))
                    ty = aparts[0] if len(aparts) >= 1 else String("")
                if ty == "f32":
                    has_f32 = True
                elif ty.startswith("vec"):
                    found_vec = ty
                else:
                    has_non_f32 = True
        else:
            i += 1

    if found_vec.byte_length() > 0:
        return found_vec
    if has_non_f32:
        return String("")
    if has_f32:
        return String("f32")
    return String("")


def _fuse_scalar_fma_in_line(
    code: String,
    var_names: List[String],
    var_types: List[String],
    struct_field_keys: List[String],
    struct_field_types: List[String],
    mut fma_fused: Int,
) -> String:
    """Fuse guaranteed-scalar `K1 + K2 * X` patterns into `fma(K2, X, K1)` (unwrapping redundant grouping parens)."""
    var s = code
    var search_from = 0
    for _ in range(12):
        var b = s.as_bytes()
        var n = len(b)
        var fused_one = False
        var i = search_from
        while i < n:
            if _is_digit(b[i]):
                if i > 0 and (_is_ident_char(b[i - 1]) or b[i - 1] == UInt8(46)):
                    i += 1
                    continue
                # Scan float literal K1 (must contain `.`)
                var k1_start = i
                var j = i
                var k1_dots = 0
                while j < n and (_is_digit(b[j]) or (b[j] == UInt8(46) and k1_dots == 0)):
                    if b[j] == UInt8(46):
                        k1_dots += 1
                    j += 1
                var k1_end = j
                if k1_end < n and b[k1_end] == UInt8(102) and (k1_end + 1 >= n or not _is_ident_char(b[k1_end + 1])):
                    k1_end += 1
                if k1_dots != 1 or (k1_end < n and (_is_ident_char(b[k1_end]) or b[k1_end] == UInt8(46))):
                    i = max(i + 1, k1_end)
                    continue

                # Check preceding non-space char for precedence & sign safety (must NOT be `-`, `*`, `/`, etc.)
                var p = k1_start - 1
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
                    or prev_c == UInt8(58)  # ':'
                )
                if (not prev_ok) and p >= 5 and _slice_bytes(s, p - 5, p + 1) == "return":
                    if p == 5 or not _is_ident_char(b[p - 6]):
                        prev_ok = True
                if not prev_ok:
                    i = k1_end
                    continue

                # Expect `+` (not `+=` or `++`)
                var plus_i = k1_end
                while plus_i < n and (b[plus_i] == UInt8(32) or b[plus_i] == UInt8(9)):
                    plus_i += 1
                if plus_i >= n or b[plus_i] != UInt8(43):
                    i = k1_end
                    continue
                if plus_i + 1 < n and (b[plus_i + 1] == UInt8(61) or b[plus_i + 1] == UInt8(43)):
                    i = k1_end
                    continue

                # Expect float literal K2 (must contain `.`)
                var k2_start = plus_i + 1
                while k2_start < n and (b[k2_start] == UInt8(32) or b[k2_start] == UInt8(9)):
                    k2_start += 1
                if k2_start >= n or not _is_digit(b[k2_start]):
                    i = k1_end
                    continue
                var k2_j = k2_start
                var k2_dots = 0
                while k2_j < n and (_is_digit(b[k2_j]) or (b[k2_j] == UInt8(46) and k2_dots == 0)):
                    if b[k2_j] == UInt8(46):
                        k2_dots += 1
                    k2_j += 1
                var k2_end = k2_j
                if k2_end < n and b[k2_end] == UInt8(102) and (k2_end + 1 >= n or not _is_ident_char(b[k2_end + 1])):
                    k2_end += 1
                if k2_dots != 1 or (k2_end < n and (_is_ident_char(b[k2_end]) or b[k2_end] == UInt8(46))):
                    i = k1_end
                    continue

                # Expect `*` (not `*=`)
                var mul_i = k2_end
                while mul_i < n and (b[mul_i] == UInt8(32) or b[mul_i] == UInt8(9)):
                    mul_i += 1
                if mul_i >= n or b[mul_i] != UInt8(42):
                    i = k1_end
                    continue
                if mul_i + 1 < n and b[mul_i + 1] == UInt8(61):
                    i = k1_end
                    continue

                # Expect simple identifier or dotted member access X
                var x_start = mul_i + 1
                while x_start < n and (b[x_start] == UInt8(32) or b[x_start] == UInt8(9)):
                    x_start += 1
                if x_start >= n or (not _is_ident_char(b[x_start])) or _is_digit(b[x_start]):
                    i = k1_end
                    continue
                var x_end = x_start
                while x_end < n and (_is_ident_char(b[x_end]) or b[x_end] == UInt8(46)):
                    x_end += 1
                var x_str = _slice_bytes(s, x_start, x_end)
                if x_str.endswith(".") or x_str.find("..").or_else(-1) >= 0:
                    i = k1_end
                    continue

                # Check following non-space char: MUST NOT be `*`, `/`, `%`, `(`, `[`, `.`
                var q = x_end
                while q < n and (b[q] == UInt8(32) or b[q] == UInt8(9)):
                    q += 1
                var next_c = b[q] if q < n else UInt8(0)
                var next_ok = (
                    next_c == UInt8(0)
                    or next_c == UInt8(41)  # ')'
                    or next_c == UInt8(44)  # ','
                    or next_c == UInt8(59)  # ';'
                    or next_c == UInt8(43)  # '+'
                    or next_c == UInt8(45)  # '-'
                    or next_c == UInt8(60)  # '<'
                    or next_c == UInt8(62)  # '>'
                    or next_c == UInt8(61)  # '='
                    or next_c == UInt8(33)  # '!'
                    or next_c == UInt8(38)  # '&'
                    or next_c == UInt8(124)  # '|'
                    or next_c == UInt8(93)  # ']'
                )
                if not next_ok:
                    i = k1_end
                    continue

                # Strict WGSL type-safety check: X must be guaranteed scalar `f32`!
                var x_ty = _resolve_wgsl_chain_type(
                    x_str, var_names, var_types, struct_field_keys, struct_field_types
                )
                if x_ty != "f32":
                    i = k1_end
                    continue

                var k1_str = _slice_bytes(s, k1_start, k1_end)
                var k2_str = _slice_bytes(s, k2_start, k2_end)
                var fma_call = "fma(" + k2_str + ", " + x_str + ", " + k1_str + ")"

                # If wrapped in redundant grouping parens `(K1 + K2 * X)`, unwrap them directly to `fma(K2, X, K1)`!
                var rep_start = k1_start
                var rep_end = x_end
                if p >= 0 and b[p] == UInt8(40) and q < n and b[q] == UInt8(41):
                    var pp = p - 1
                    while pp >= 0 and (b[pp] == UInt8(32) or b[pp] == UInt8(9)):
                        pp -= 1
                    var is_group_paren = True
                    if pp >= 0:
                        if _is_ident_char(b[pp]):
                            is_group_paren = False
                        elif b[pp] == UInt8(62) and pp == p - 1:
                            is_group_paren = False
                    if is_group_paren:
                        rep_start = p
                        rep_end = q + 1

                s = _slice_bytes(s, 0, rep_start) + fma_call + _slice_bytes(s, rep_end, n)
                fma_fused += 1
                search_from = rep_start + fma_call.byte_length()
                fused_one = True
                break
            else:
                i += 1
        if not fused_one:
            break
    return s


def _apply_wgsl_fma_fusion_pass(wgsl: String, mut fma_fused: Int) -> String:
    """-O3 Pass: Type-safe scalar `K1 + K2 * X` -> `fma(K2, X, K1)` fusion using WGSL type tracking."""
    var lines = _split_lines(wgsl)
    var n = len(lines)

    # Pre-scan: collect struct fields, function return types, and module-level var/const types
    var struct_field_keys = List[String]()
    var struct_field_types = List[String]()
    var fn_names = List[String]()
    var fn_ret_types = List[String]()
    var global_var_names = List[String]()
    var global_var_types = List[String]()

    var cur_struct = String("")
    for i in range(n):
        var t = _strip(_strip_wgsl_line_comment(lines[i])[0])
        if _count_indent(lines[i]) == 0 and t.startswith("struct ") and t.endswith("{"):
            cur_struct = _strip(_slice_bytes(t, 7, t.byte_length() - 1))
            continue
        if cur_struct.byte_length() > 0:
            if t.startswith("}"):
                cur_struct = String("")
            else:
                var col = t.find(":").or_else(-1)
                if col > 0:
                    var fname = _extract_wgsl_param_name(_slice_bytes(t, 0, col + 1))
                    var fty = _strip(_slice_bytes(t, col + 1, t.byte_length()))
                    if fty.endswith(","):
                        fty = _strip(_slice_bytes(fty, 0, fty.byte_length() - 1))
                    if fname.byte_length() > 0 and fty.byte_length() > 0:
                        struct_field_keys.append(cur_struct + "." + fname)
                        struct_field_types.append(fty)
            continue

        if _count_indent(lines[i]) == 0 and t.startswith("fn ") and t.endswith("{"):
            var lp = t.find("(").or_else(-1)
            var rp = _find_matching_paren(t, lp) if lp >= 0 else -1
            if lp > 3 and rp > lp:
                var fname = _strip(_slice_bytes(t, 3, lp))
                var arrow = t.find("->").or_else(-1)
                var rty = String("")
                if arrow > rp:
                    var rraw = _strip(_slice_bytes(t, arrow + 2, t.byte_length() - 1))
                    # Strip leading `@location(...)` / `@builtin(...)` attributes
                    while rraw.startswith("@"):
                        var alp = rraw.find("(").or_else(-1)
                        var arp = _find_matching_paren(rraw, alp) if alp >= 0 else -1
                        if arp > alp:
                            rraw = _strip(_slice_bytes(rraw, arp + 1, rraw.byte_length()))
                        else:
                            break
                    rty = rraw
                fn_names.append(fname)
                fn_ret_types.append(rty)
            continue

        if _count_indent(lines[i]) == 0 and (t.find("var<").or_else(-1) >= 0 or t.find(") var ").or_else(-1) >= 0):
            var vpos = t.find("var<").or_else(-1)
            var name_start = -1
            if vpos >= 0:
                var gt = _find_from(t, ">", vpos)
                if gt > vpos:
                    name_start = gt + 1
            else:
                var vp2 = t.find(") var ").or_else(-1)
                if vp2 >= 0:
                    name_start = vp2 + 6
            if name_start > 0:
                var rest = _strip(_slice_bytes(t, name_start, t.byte_length()))
                if rest.endswith(";"):
                    rest = _slice_bytes(rest, 0, rest.byte_length() - 1)
                var col = rest.find(":").or_else(-1)
                if col > 0:
                    global_var_names.append(_strip(_slice_bytes(rest, 0, col)))
                    global_var_types.append(_strip(_slice_bytes(rest, col + 1, rest.byte_length())))
            continue

        if _count_indent(lines[i]) == 0 and t.startswith("const "):
            var rest = _slice_bytes(t, 6, t.byte_length())
            if rest.endswith(";"):
                rest = _slice_bytes(rest, 0, rest.byte_length() - 1)
            var eq = rest.find("=").or_else(-1)
            if eq > 0:
                var lhs = _strip(_slice_bytes(rest, 0, eq))
                var rhs = _strip(_slice_bytes(rest, eq + 1, rest.byte_length()))
                var col = lhs.find(":").or_else(-1)
                if col > 0:
                    global_var_names.append(_strip(_slice_bytes(lhs, 0, col)))
                    global_var_types.append(_strip(_slice_bytes(lhs, col + 1, lhs.byte_length())))
                else:
                    var inf = _infer_wgsl_expr_type(
                        rhs, global_var_names, global_var_types, struct_field_keys, struct_field_types, fn_names, fn_ret_types
                    )
                    if inf.byte_length() > 0:
                        global_var_names.append(lhs)
                        global_var_types.append(inf)

    # Main pass: track per-function variable types and fuse guaranteed-scalar FMA expressions
    var var_names = global_var_names.copy()
    var var_types = global_var_types.copy()
    var in_fn = False
    var out = List[String]()

    for i in range(n):
        var parts = _strip_wgsl_line_comment(lines[i])
        var code = parts[0]
        var cmt = parts[1]
        var t = _strip(code)

        if _count_indent(lines[i]) == 0 and t.startswith("fn ") and t.endswith("{"):
            in_fn = True
            var_names = global_var_names.copy()
            var_types = global_var_types.copy()
            var lp = t.find("(").or_else(-1)
            var rp = _find_matching_paren(t, lp) if lp >= 0 else -1
            if lp >= 0 and rp > lp:
                var plist = _split_top_level(_slice_bytes(t, lp + 1, rp), UInt8(44))
                for pi in range(len(plist)):
                    var pcol = plist[pi].find(":").or_else(-1)
                    if pcol > 0:
                        var pname = _extract_wgsl_param_name(_slice_bytes(plist[pi], 0, pcol + 1))
                        var pty = _strip(_slice_bytes(plist[pi], pcol + 1, plist[pi].byte_length()))
                        if pname.byte_length() > 0 and pty.byte_length() > 0:
                            var_names.append(pname)
                            var_types.append(pty)
            out.append(lines[i])
            continue

        if _count_indent(lines[i]) == 0 and t == "}":
            in_fn = False
            out.append(lines[i])
            continue

        if in_fn and t.byte_length() > 0:
            if t.startswith("for (var "):
                var rest = _slice_bytes(t, 9, t.byte_length())
                var col = rest.find(":").or_else(-1)
                if col > 0:
                    var_names.append(_strip(_slice_bytes(rest, 0, col)))
                    var_types.append(String("i32"))
                out.append(lines[i])
                continue

            code = _fuse_scalar_fma_in_line(
                code, var_names, var_types, struct_field_keys, struct_field_types, fma_fused
            )
            var t_after = _strip(code)

            # Record declared local variable / SSA let / const type
            var decl_prefix_len = 0
            if t_after.startswith("var ") and not t_after.startswith("var<"):
                decl_prefix_len = 4
            elif t_after.startswith("let "):
                decl_prefix_len = 4
            elif t_after.startswith("const "):
                decl_prefix_len = 6
            if decl_prefix_len > 0:
                var drest = _slice_bytes(t_after, decl_prefix_len, t_after.byte_length())
                if drest.endswith(";"):
                    drest = _slice_bytes(drest, 0, drest.byte_length() - 1)
                var eq = drest.find("=").or_else(-1)
                if eq > 0:
                    var lhs = _strip(_slice_bytes(drest, 0, eq))
                    var rhs = _strip(_slice_bytes(drest, eq + 1, drest.byte_length()))
                    var col = lhs.find(":").or_else(-1)
                    if col > 0:
                        var_names.append(_strip(_slice_bytes(lhs, 0, col)))
                        var_types.append(_strip(_slice_bytes(lhs, col + 1, lhs.byte_length())))
                    else:
                        var inf = _infer_wgsl_expr_type(
                            rhs, var_names, var_types, struct_field_keys, struct_field_types, fn_names, fn_ret_types
                        )
                        if inf.byte_length() > 0:
                            var_names.append(lhs)
                            var_types.append(inf)
                else:
                    var col = drest.find(":").or_else(-1)
                    if col > 0:
                        var_names.append(_strip(_slice_bytes(drest, 0, col)))
                        var_types.append(_strip(_slice_bytes(drest, col + 1, drest.byte_length())))

            out.append(code + cmt)
            continue

        out.append(lines[i])

    var joined = String("")
    for k in range(len(out)):
        joined += out[k] + "\n"
    return joined


def _apply_wgsl_dead_const_elim_pass(wgsl: String, mut dead_consts_pruned: Int) -> String:
    """-O3 Pass 8: Eliminate unused top-level `const NAME[: T] = ...;` declarations after folding/pruning/unrolling."""
    var lines = _split_lines(wgsl)

    for _ in range(8):
        var n = len(lines)
        var drop_line = List[Bool]()
        for _ in range(n):
            drop_line.append(False)

        var pruned_this_round = False
        for i in range(n):
            if _count_indent(lines[i]) != 0:
                continue
            var code_only = _strip(_strip_wgsl_line_comment(lines[i])[0])
            if not code_only.startswith("const "):
                continue
            var rest = _slice_bytes(code_only, 6, code_only.byte_length())
            var eq = rest.find("=").or_else(-1)
            if eq <= 0:
                continue
            var lhs = _strip(_slice_bytes(rest, 0, eq))
            var col = lhs.find(":").or_else(-1)
            var cname = _strip(_slice_bytes(lhs, 0, col)) if col > 0 else lhs
            if cname.byte_length() == 0:
                continue

            var used_elsewhere = False
            for j in range(n):
                if j == i or drop_line[j]:
                    continue
                var other_code = _strip_wgsl_line_comment(lines[j])[0]
                if _contains_ident(other_code, cname):
                    used_elsewhere = True
                    break

            if not used_elsewhere:
                drop_line[i] = True
                dead_consts_pruned += 1
                pruned_this_round = True

        if not pruned_this_round:
            break

        var next_lines = List[String]()
        for i in range(n):
            if not drop_line[i]:
                next_lines.append(lines[i])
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


def _compute_auto_pack_order(
    field_types: List[String],
    existing_layouts: List[WgslStructLayout],
) -> List[Int]:
    """Compute optimal alignment-descending packed field indices, pairing `vec3` with trailing 4-byte scalars."""
    var n = len(field_types)
    var aligns = List[Int]()
    var sizes = List[Int]()
    var sorted_idx = List[Int]()
    for i in range(n):
        var as_pair = _wgsl_type_align_size(field_types[i], existing_layouts)
        var fa = as_pair[0] if as_pair[0] > 0 else 4
        var fs = as_pair[1]
        aligns.append(fa)
        sizes.append(fs)
        sorted_idx.append(i)

    # Stable descending sort by (align, size)
    for i in range(1, n):
        var key = sorted_idx[i]
        var ka = aligns[key]
        var ks = sizes[key]
        var j = i - 1
        while j >= 0:
            var cur = sorted_idx[j]
            var ca = aligns[cur]
            var cs = sizes[cur]
            if ca < ka or (ca == ka and cs < ks):
                sorted_idx[j + 1] = cur
                j -= 1
            else:
                break
        sorted_idx[j + 1] = key

    # Greedily pack 16-byte lanes: immediately pair `vec3` + trailing scalar into the 4-byte tail!
    var used = List[Bool]()
    for _ in range(n):
        used.append(False)

    var packed = List[Int]()
    var cur_off = 0
    var prev_was_vec3 = False

    for _ in range(n):
        var chosen = -1
        var rem = 16 - (cur_off % 16)
        if rem > 0 and rem < 16:
            var best_size = -1
            for si in range(n):
                var idx = sorted_idx[si]
                if used[idx]:
                    continue
                var ft = field_types[idx]
                var fa = aligns[idx]
                var fs = sizes[idx]
                if prev_was_vec3 and not _is_scalar_wgsl_type(ft):
                    continue
                if fs > 0 and fs <= rem and (cur_off % fa) == 0:
                    if fs > best_size:
                        best_size = fs
                        chosen = idx

        if chosen < 0:
            for si in range(n):
                var idx = sorted_idx[si]
                if not used[idx]:
                    chosen = idx
                    break

        if chosen < 0:
            break
        used[chosen] = True
        packed.append(chosen)

        var c_ty = field_types[chosen]
        var c_a = aligns[chosen]
        var c_s = sizes[chosen]
        var eff_a = max(c_a, 16) if (prev_was_vec3 and not _is_scalar_wgsl_type(c_ty)) else c_a
        cur_off = _round_up(cur_off, eff_a) + c_s
        prev_was_vec3 = c_ty.startswith("vec3<")

    return packed^


def compute_wgsl_struct_layout(
    name: String,
    field_names: List[String],
    field_types: List[String],
    field_attrs: List[String],
    is_uniform: Bool,
    existing_layouts: List[WgslStructLayout],
    mut warnings: List[String],
    mut field_needs_align16: List[Bool],
    compute_auto_pack: Bool = True,
) -> WgslStructLayout:
    """Compute exact WGSL struct field offsets/sizes/alignments, detect `std140` `@uniform` traps, and mark `@align(16)`."""
    var n = len(field_names)
    var warn_start = len(warnings)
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

    # Pass 3: std140 auto-pack field reordering suggestion for padded @uniform structs
    var internal_padding = 0
    var prev_end = 0
    for fi in range(len(layout.fields)):
        if layout.fields[fi].offset > prev_end:
            internal_padding += layout.fields[fi].offset - prev_end
        prev_end = layout.fields[fi].offset + layout.fields[fi].size

    if is_uniform and compute_auto_pack and n > 0 and (len(warnings) > warn_start or internal_padding > 0):
        var order_idx = _compute_auto_pack_order(field_types, existing_layouts)
        var p_names = List[String]()
        var p_types = List[String]()
        var p_attrs = List[String]()
        for oi in range(len(order_idx)):
            var idx = order_idx[oi]
            p_names.append(field_names[idx])
            p_types.append(field_types[idx])
            p_attrs.append(field_attrs[idx])
        var tmp_warns = List[String]()
        var tmp_a16 = List[Bool]()
        var packed_layout = compute_wgsl_struct_layout(
            name, p_names, p_types, p_attrs, True, existing_layouts, tmp_warns, tmp_a16, False
        )
        layout.has_auto_pack = True
        if packed_layout.size <= layout.size:
            layout.packed_size_bytes = packed_layout.size
            layout.bytes_saved = layout.size - packed_layout.size
            layout.suggested_order = p_names^
        else:
            layout.packed_size_bytes = layout.size
            layout.bytes_saved = 0
            layout.suggested_order = field_names.copy()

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
            out += _copy_text(b, i, i + 1)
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
        js += "]"
        if found_idx >= 0 and r.space == "uniform" and layouts[found_idx].has_auto_pack:
            js += ', "auto_pack": {"packed_size_bytes": ' + String(layouts[found_idx].packed_size_bytes)
            js += ', "bytes_saved": ' + String(layouts[found_idx].bytes_saved)
            js += ', "suggested_order": ['
            for si in range(len(layouts[found_idx].suggested_order)):
                if si > 0:
                    js += ", "
                js += _json_escape(layouts[found_idx].suggested_order[si])
            js += "]}"
        js += "}"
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


def _format_wgsl_i32_bound(expr: String) -> String:
    """Format a `for`-loop bound as a direct `Ni` literal when constant integer, else `i32(expr)`."""
    var t = _strip(expr)
    if t.endswith("i") and t.byte_length() > 1:
        var pi_suf = _try_parse_int(_slice_bytes(t, 0, t.byte_length() - 1))
        if pi_suf[0]:
            return String(pi_suf[1]) + "i"
    var pi = _try_parse_int(t)
    if pi[0]:
        return String(pi[1]) + "i"
    return "i32(" + t + ")"


def _try_parse_ct_int(s: String) -> Tuple[Bool, Int]:
    var t = _strip(s)
    if t.byte_length() > 1 and (t.endswith("i") or t.endswith("u")):
        return _try_parse_int(_slice_bytes(t, 0, t.byte_length() - 1))
    return _try_parse_int(t)


def _strip_outer_parens(s: String) -> String:
    var cur = _strip(s)
    while cur.byte_length() >= 2:
        var b = cur.as_bytes()
        if b[0] != UInt8(40) or b[len(b) - 1] != UInt8(41):
            break
        var rp = _find_matching_paren(cur, 0)
        if rp != len(b) - 1:
            break
        cur = _strip(_slice_bytes(cur, 1, len(b) - 1))
    return cur


def _eval_comptime_condition(
    cond_raw: String,
    ct_names: List[String],
    ct_bools: List[Bool],
    ct_num_names: List[String],
    ct_num_raw: List[String],
) -> Int:
    """Evaluate a compile-time `if`/`elif` condition: returns 1 (true), 0 (false), or -1 (runtime)."""
    var c = _strip_outer_parens(cond_raw)
    if c == "True":
        return 1
    if c == "False":
        return 0
    for ci in range(len(ct_names)):
        if c == ct_names[ci]:
            return 1 if ct_bools[ci] else 0
        if c == ("not " + ct_names[ci]):
            return 0 if ct_bools[ci] else 1

    # Top-level numeric comparison: `==`, `!=`, `<=`, `>=`, `<`, `>`
    var b = c.as_bytes()
    var n = len(b)
    var depth = 0
    var op_pos = -1
    var op_len = 0
    var op_str = String("")
    var op_count = 0
    var i = 0
    while i < n:
        var ch = b[i]
        if ch == UInt8(40) or ch == UInt8(91):
            depth += 1
            i += 1
            continue
        if ch == UInt8(41) or ch == UInt8(93):
            if depth > 0:
                depth -= 1
            i += 1
            continue
        if depth == 0:
            if i + 1 < n and ch == UInt8(61) and b[i + 1] == UInt8(61):  # ==
                op_pos = i; op_len = 2; op_str = String("=="); op_count += 1; i += 2; continue
            if i + 1 < n and ch == UInt8(33) and b[i + 1] == UInt8(61):  # !=
                op_pos = i; op_len = 2; op_str = String("!="); op_count += 1; i += 2; continue
            if i + 1 < n and ch == UInt8(60) and b[i + 1] == UInt8(61):  # <=
                op_pos = i; op_len = 2; op_str = String("<="); op_count += 1; i += 2; continue
            if i + 1 < n and ch == UInt8(62) and b[i + 1] == UInt8(61):  # >=
                op_pos = i; op_len = 2; op_str = String(">="); op_count += 1; i += 2; continue
            if ch == UInt8(60) and (i + 1 >= n or b[i + 1] != UInt8(60)):  # <
                op_pos = i; op_len = 1; op_str = String("<"); op_count += 1; i += 1; continue
            if ch == UInt8(62) and (i + 1 >= n or b[i + 1] != UInt8(62)) and (i == 0 or b[i - 1] != UInt8(45)):  # >
                op_pos = i; op_len = 1; op_str = String(">"); op_count += 1; i += 1; continue
        i += 1

    if op_count != 1 or op_pos <= 0:
        return -1

    var lhs_raw = _strip_outer_parens(_slice_bytes(c, 0, op_pos))
    var rhs_raw = _strip_outer_parens(_slice_bytes(c, op_pos + op_len, n))
    var lhs_eval = _strip_outer_parens(_apply_comptime_folding(lhs_raw, ct_num_names, ct_num_raw))
    var rhs_eval = _strip_outer_parens(_apply_comptime_folding(rhs_raw, ct_num_names, ct_num_raw))

    var ia = _try_parse_ct_int(lhs_eval)
    var ib = _try_parse_ct_int(rhs_eval)
    if ia[0] and ib[0]:
        if op_str == "==": return 1 if ia[1] == ib[1] else 0
        if op_str == "!=": return 1 if ia[1] != ib[1] else 0
        if op_str == "<": return 1 if ia[1] < ib[1] else 0
        if op_str == "<=": return 1 if ia[1] <= ib[1] else 0
        if op_str == ">": return 1 if ia[1] > ib[1] else 0
        if op_str == ">=": return 1 if ia[1] >= ib[1] else 0

    var fa = _try_parse_float(lhs_eval)
    var fb = _try_parse_float(rhs_eval)
    if fa[0] and fb[0]:
        if op_str == "==": return 1 if fa[1] == fb[1] else 0
        if op_str == "!=": return 1 if fa[1] != fb[1] else 0
        if op_str == "<": return 1 if fa[1] < fb[1] else 0
        if op_str == "<=": return 1 if fa[1] <= fb[1] else 0
        if op_str == ">": return 1 if fa[1] > fb[1] else 0
        if op_str == ">=": return 1 if fa[1] >= fb[1] else 0

    return -1


def _wgsl_block_depth(block_kinds: List[String]) -> Int:
    """Return current WGSL brace indentation depth inside a function (ignoring unwrapped `comptime_true` blocks)."""
    var d = 1
    for i in range(len(block_kinds)):
        if block_kinds[i] != "comptime_true":
            d += 1
    return d


def _wgsl_workgroup_elem_bytes(ty_in: String) -> Int:
    """Return WGSL element byte stride for `var<workgroup>` shared memory accounting."""
    var t = _strip(ty_in)
    if t == "f32" or t == "i32" or t == "u32" or t == "bool" or t == "atomic<u32>" or t == "atomic<i32>":
        return 4
    if t == "f16":
        return 2
    if t == "vec2<f16>":
        return 4
    if t.startswith("vec2"):
        return 8
    if t == "vec3<f16>" or t == "vec4<f16>":
        return 8
    if t.startswith("vec3") or t.startswith("vec4"):
        return 16
    if t.startswith("mat2x2"):
        return 16
    if t.startswith("mat3x3"):
        return 48
    if t.startswith("mat4x4"):
        return 64
    return 4


def _infer_wgsl_decl_vgpr_weight(
    explicit_ty: String,
    rhs: String,
    var_names: List[String],
    var_weights: List[Int],
) -> Int:
    """Infer 32-bit scalar VGPR width (scalar=1, vec2=2, vec3=3, vec4=4, mat3=9, mat4=16) for a local decl."""
    var t = _strip(explicit_ty)
    if t.byte_length() > 0:
        if t.startswith("mat4"):
            return 16
        if t.startswith("mat3"):
            return 9
        if t.startswith("mat2") or t.startswith("vec4"):
            return 4
        if t.startswith("vec3"):
            return 3
        if t.startswith("vec2"):
            return 2
        if t == "f32" or t == "i32" or t == "u32" or t == "f16" or t == "bool" or t.startswith("atomic"):
            return 1
        return 4

    var r = _strip(rhs)
    if r.byte_length() == 0:
        return 1
    if (
        r.startswith("dot(")
        or r.startswith("length(")
        or r.startswith("distance(")
        or r.startswith("f32(")
        or r.startswith("i32(")
        or r.startswith("u32(")
        or r.startswith("f16(")
        or r.startswith("bool(")
        or r.startswith("atomic")
        or r.startswith("textureSampleCompare(")
    ):
        return 1
    if r.find("mat4x4").or_else(-1) >= 0:
        return 16
    if r.find("mat3x3").or_else(-1) >= 0:
        return 9
    if (
        r.find("vec4<").or_else(-1) >= 0
        or r.find("vec4(").or_else(-1) >= 0
        or r.find("textureSample").or_else(-1) >= 0
        or r.find("textureLoad").or_else(-1) >= 0
    ):
        return 4
    if r.find("vec3<").or_else(-1) >= 0 or r.find("vec3(").or_else(-1) >= 0:
        return 3
    if (
        r.find(".xyy").or_else(-1) >= 0
        or r.find(".yyx").or_else(-1) >= 0
        or r.find(".yxy").or_else(-1) >= 0
        or r.find(".xxx").or_else(-1) >= 0
        or r.find(".xyz").or_else(-1) >= 0
    ):
        return 3
    if r.find("vec2<").or_else(-1) >= 0 or r.find("vec2(").or_else(-1) >= 0:
        return 2

    # Propagate inferred vector width from previously-declared locals in non-reduction expressions
    if (
        r.find("dot(").or_else(-1) < 0
        and r.find("length(").or_else(-1) < 0
        and r.find("distance(").or_else(-1) < 0
    ):
        var best_w = 1
        var rb = r.as_bytes()
        var rn = len(rb)
        var i = 0
        var prev_non_space = UInt8(0)
        while i < rn:
            var ch = rb[i]
            if _is_ident_char(ch) and not _is_digit(ch):
                var tok_start = i
                while i < rn and _is_ident_char(rb[i]):
                    i += 1
                var tok = _copy_text(rb, tok_start, i)
                var is_scalar_swizzle = False
                if i + 1 < rn and rb[i] == UInt8(46):
                    var s_len = 0
                    var k = i + 1
                    while k < rn and _is_ident_char(rb[k]):
                        s_len += 1
                        k += 1
                    if s_len == 1:
                        is_scalar_swizzle = True
                if prev_non_space != UInt8(46) and not is_scalar_swizzle:
                    for vi in range(len(var_names)):
                        if var_names[vi] == tok:
                            var vw = min(4, var_weights[vi])
                            if vw > best_w:
                                best_w = vw
                            break
                prev_non_space = UInt8(97)
            else:
                if ch != UInt8(32) and ch != UInt8(9):
                    prev_non_space = ch
                i += 1
        if best_w > 1:
            return best_w
    return 1


def _estimate_wgsl_gpu_profile(wgsl: String) -> Tuple[Int, Int, Float64]:
    """Estimate `(est_vgprs, workgroup_bytes, est_occupancy_pct)` statically from emitted WGSL."""
    var lines = _split_lines(wgsl)
    var workgroup_bytes = 0
    var max_entry_vgprs = 0
    var cur_entry_vgprs = 0
    var pending_entry = False
    var in_entry = False
    var brace_depth = 0
    var var_names = List[String]()
    var var_weights = List[Int]()

    for i in range(len(lines)):
        var code = _strip(_strip_wgsl_line_comment(lines[i])[0])
        if code.byte_length() == 0:
            continue

        if not in_entry:
            if code.startswith("var<workgroup>"):
                var decl = code
                if decl.endswith(";"):
                    decl = _strip(_slice_bytes(decl, 0, decl.byte_length() - 1))
                var colon = decl.find(":").or_else(-1)
                if colon > 0:
                    var ty_part = _strip(_slice_bytes(decl, colon + 1, decl.byte_length()))
                    if ty_part.startswith("array<") and ty_part.endswith(">"):
                        var inner = _slice_bytes(ty_part, 6, ty_part.byte_length() - 1)
                        var parts = _split_top_level(inner, UInt8(44))
                        if len(parts) >= 2:
                            var eb = _wgsl_workgroup_elem_bytes(parts[0])
                            var cnt = _try_parse_ct_int(parts[1])
                            if cnt[0] and cnt[1] > 0:
                                workgroup_bytes += eb * cnt[1]
                        elif len(parts) == 1:
                            workgroup_bytes += _wgsl_workgroup_elem_bytes(parts[0])
                    else:
                        workgroup_bytes += _wgsl_workgroup_elem_bytes(ty_part)
                pending_entry = False
                continue

            if code.startswith("@vertex") or code.startswith("@fragment") or code.startswith("@compute"):
                pending_entry = True
                continue

            if code.startswith("fn ") and code.endswith("{"):
                if pending_entry:
                    in_entry = True
                    brace_depth = 1
                    cur_entry_vgprs = 0
                    var_names = List[String]()
                    var_weights = List[Int]()
                pending_entry = False
                continue

            if not code.startswith("@"):
                pending_entry = False
            continue

        # Inside an entry-point function: count local `for (var ...)` / `let` / `var` VGPR usage
        if code.startswith("for (var ") or code.startswith("for (let "):
            cur_entry_vgprs += 1
        elif code.startswith("let ") or (code.startswith("var ") and not code.startswith("var<")):
            var is_let = code.startswith("let ")
            var body = _strip(_slice_bytes(code, 4, code.byte_length()))
            if body.endswith(";"):
                body = _strip(_slice_bytes(body, 0, body.byte_length() - 1))
            var eq = body.find("=").or_else(-1)
            var lhs = _strip(_slice_bytes(body, 0, eq)) if eq > 0 else body
            var rhs = _strip(_slice_bytes(body, eq + 1, body.byte_length())) if eq > 0 else String("")
            var col = lhs.find(":").or_else(-1)
            var vn = _strip(_slice_bytes(lhs, 0, col)) if col > 0 else lhs
            var explicit_ty = _strip(_slice_bytes(lhs, col + 1, lhs.byte_length())) if col > 0 else String("")

            # Pure SSA alias (`let y = x;` referencing an existing live local) coalesces into 0 new VGPRs
            var coalesced_weight = 0
            if is_let and explicit_ty.byte_length() == 0 and _is_plain_ident(rhs):
                for vi in range(len(var_names)):
                    if var_names[vi] == rhs:
                        coalesced_weight = var_weights[vi]
                        break
            if coalesced_weight > 0:
                if vn.byte_length() > 0:
                    var_names.append(vn)
                    var_weights.append(coalesced_weight)
            else:
                var w = _infer_wgsl_decl_vgpr_weight(explicit_ty, rhs, var_names, var_weights)
                cur_entry_vgprs += w
                if vn.byte_length() > 0:
                    var_names.append(vn)
                    var_weights.append(w)

        var cb = code.as_bytes()
        for k in range(len(cb)):
            if cb[k] == UInt8(123):
                brace_depth += 1
            elif cb[k] == UInt8(125):
                brace_depth -= 1
        if brace_depth <= 0:
            if cur_entry_vgprs > max_entry_vgprs:
                max_entry_vgprs = cur_entry_vgprs
            in_entry = False

    var est_vgprs = max(4, min(128, max_entry_vgprs))
    var reg_waves = min(16, 256 // max(4, est_vgprs))
    var reg_occ = (Float64(reg_waves) / 16.0) * 100.0
    var smem_occ = 100.0
    if workgroup_bytes > 0:
        var smem_wgs = min(16, 32768 // max(256, workgroup_bytes))
        smem_occ = (Float64(smem_wgs) / 16.0) * 100.0
    var est_occupancy_pct = min(100.0, min(reg_occ, smem_occ))
    return (est_vgprs, workgroup_bytes, est_occupancy_pct)


# ============================================================================
# Core Compiler: Pure-Mojo GPU Shader Source -> Validated (and -O3 Optimized) WGSL
# ============================================================================


def compile_mojo_shader_to_wgsl(mojo_src: String, opt_level: Int = 3) -> MojoWgslCompileResult:
    """Compile Pure-Mojo 1.3 GPU shader code directly into spec-compliant WGSL (`opt_level`: 0=naive, 3=optimized)."""
    var res = MojoWgslCompileResult()
    res.opt_level = opt_level

    # Typed AST frontend: detect nested structs, hoist struct methods, and monomorphize comptime generics
    var ast_mod = parse_and_typecheck_mojo_shader(mojo_src)
    res.methods_lowered = ast_mod.methods_lowered
    res.generics_monomorphized = ast_mod.generics_monomorphized
    res.nested_structs_found = ast_mod.nested_structs_found

    res.lines_in = len(_split_lines(mojo_src))
    var compile_src = mojo_src
    if (
        (ast_mod.methods_lowered > 0 or ast_mod.generics_monomorphized > 0)
        and ast_mod.lowered_mojo.byte_length() > 0
    ):
        compile_src = ast_mod.lowered_mojo
    var raw_lines = _split_lines(compile_src)

    # Pillar 3: Join parenthesized multi-line statements before compiling
    var joined_pair = _join_multiline_statements(raw_lines)
    var lines = joined_pair[0].copy()
    var line_nos = joined_pair[1].copy()

    # Name unsupported syntax by its line instead of emitting WGSL that the browser rejects
    for ui in range(len(lines)):
        var why = _unsupported_syntax(lines[ui])
        if why.byte_length() > 0:
            res.errors.append("Line " + String(line_nos[ui]) + ": " + why)

    # Pillar 1: Expand `comptime for <var> in range(<N>):` unrolled loops
    var expanded_pair = _expand_comptime_for_loops(lines, line_nos, res.unrolled_loops)
    lines = expanded_pair[0].copy()
    line_nos = expanded_pair[1].copy()

    # Pre-scan joined lines to discover which structs are bound as `@uniform` (for std140 validation + @align(16))
    # AND collect user `def` functions with `mut` pointer parameters (`ptr<function, T>`)
    var uniform_struct_names = List[String]()
    var fn_mut_names = List[String]()
    var fn_mut_indices = List[List[Int]]()
    var scan_is_uniform = False
    for si in range(len(lines)):
        var st = _strip(lines[si])
        var sind = _count_indent(lines[si])
        if sind == 0 and st.startswith("def "):
            var lp = st.find("(").or_else(-1)
            var rp = _find_matching_paren(st, lp) if lp >= 0 else -1
            if lp > 4 and rp > lp:
                var fname = _strip(_slice_bytes(st, 4, lp))
                var plist = _split_top_level(_slice_bytes(st, lp + 1, rp), UInt8(44))
                var mut_idxs = List[Int]()
                for pi in range(len(plist)):
                    if _parse_mojo_param_info(plist[pi])[1]:
                        mut_idxs.append(pi)
                if len(mut_idxs) > 0:
                    fn_mut_names.append(fname)
                    fn_mut_indices.append(mut_idxs^)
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

    # Static WebGPU safety gate: full call-graph 3-color DFS cycle detection (direct & mutual recursion)
    _detect_call_graph_recursion(lines, res.errors)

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
    var pending_tex_fmt = String("rgba8unorm")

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
    var cur_mut_params = List[String]()
    var base_indent = 0
    var block_indents = List[Int]()
    var block_kinds = List[String]()
    var skip_until_indent = -1
    var last_pruned_if_indent = -1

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
                var top_ind = block_indents[len(block_indents) - 1]
                var top_kind = block_kinds[len(block_kinds) - 1]
                var is_else_chain = (
                    indent == top_ind
                    and (trimmed.startswith("elif ") or trimmed.startswith("else:"))
                    and (top_kind == "if" or top_kind == "comptime_true")
                )
                if is_else_chain:
                    break
                _ = block_indents.pop()
                _ = block_kinds.pop()
                if top_kind != "comptime_true":
                    out += _indent_str(_wgsl_block_depth(block_kinds)) + "}\n"

            if indent == 0:
                out += "}\n\n"
                in_func = False
                cur_mut_params = List[String]()
                last_pruned_if_indent = -1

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
            elif trimmed.startswith("@storage_texture"):
                var st = _parse_storage_texture_decorator(trimmed)
                pending_binding_kind = String("storage_texture")
                pending_group = st[0]; pending_binding = st[1]; pending_tex_fmt = st[2]; pending_access = st[3]
            elif trimmed.startswith("@storage"):
                var bd = _parse_binding_decorator(trimmed)
                pending_binding_kind = String("storage")
                pending_group = bd[0]; pending_binding = bd[1]; pending_access = bd[2]
            elif trimmed.startswith("@texture"):
                var bd = _parse_binding_decorator(trimmed)
                pending_binding_kind = String("texture")
                pending_group = bd[0]; pending_binding = bd[1]
            elif trimmed.startswith("@depth_texture"):
                var bd = _parse_binding_decorator(trimmed)
                pending_binding_kind = String("depth_texture")
                pending_group = bd[0]; pending_binding = bd[1]
            elif trimmed.startswith("@comparison_sampler"):
                var bd = _parse_binding_decorator(trimmed)
                pending_binding_kind = String("comparison_sampler")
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
                sname += _copy_text(b, k, k + 1)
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
                elif pending_binding_kind == "storage_texture":
                    var st_ty = String("texture_storage_2d<") + pending_tex_fmt + ", " + pending_access + ">"
                    out += "@group(" + pending_group + ") @binding(" + pending_binding + ") var " + vname + ": " + st_ty + ";\n\n"
                    res.uniforms_emitted += 1
                    bind_resources.append(_BindResource(pending_group, pending_binding, vname, String("storage_texture"), st_ty))
                elif pending_binding_kind == "storage":
                    out += "@group(" + pending_group + ") @binding(" + pending_binding + ") var<storage, " + pending_access + "> " + vname + ": " + wg_ty + ";\n\n"
                    res.storage_emitted += 1
                    res.uniforms_emitted += 1
                    bind_resources.append(_BindResource(pending_group, pending_binding, vname, String("storage"), wg_ty))
                elif pending_binding_kind == "texture":
                    out += "@group(" + pending_group + ") @binding(" + pending_binding + ") var " + vname + ": " + wg_ty + ";\n\n"
                    res.uniforms_emitted += 1
                    bind_resources.append(_BindResource(pending_group, pending_binding, vname, String("texture"), wg_ty))
                elif pending_binding_kind == "depth_texture":
                    var dt_ty = String("texture_depth_2d")
                    out += "@group(" + pending_group + ") @binding(" + pending_binding + ") var " + vname + ": " + dt_ty + ";\n\n"
                    res.uniforms_emitted += 1
                    bind_resources.append(_BindResource(pending_group, pending_binding, vname, String("depth_texture"), dt_ty))
                elif pending_binding_kind == "comparison_sampler":
                    var cs_ty = String("sampler_comparison")
                    out += "@group(" + pending_group + ") @binding(" + pending_binding + ") var " + vname + ": " + cs_ty + ";\n\n"
                    res.uniforms_emitted += 1
                    bind_resources.append(_BindResource(pending_group, pending_binding, vname, String("comparison_sampler"), cs_ty))
                elif pending_binding_kind == "sampler":
                    out += "@group(" + pending_group + ") @binding(" + pending_binding + ") var " + vname + ": " + wg_ty + ";\n\n"
                    res.uniforms_emitted += 1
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
            cur_mut_params = List[String]()
            for pi in range(len(param_list)):
                if pi > 0:
                    wg_params += ", "
                wg_params += _format_fn_param(param_list[pi])
                var pinfo = _parse_mojo_param_info(param_list[pi])
                if pinfo[1] and pinfo[0].byte_length() > 0:
                    cur_mut_params.append(pinfo[0])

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
            base_indent = 0
            continue

        if in_func:
            if base_indent == 0:
                base_indent = indent
            var depth = _wgsl_block_depth(block_kinds)

            var is_promoted_elif = (
                last_pruned_if_indent >= 0
                and indent == last_pruned_if_indent
                and trimmed.startswith("elif ")
                and trimmed.endswith(":")
            )
            var is_promoted_else = (
                last_pruned_if_indent >= 0
                and indent == last_pruned_if_indent
                and trimmed == "else:"
            )
            if not is_promoted_elif and not is_promoted_else:
                last_pruned_if_indent = -1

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

            # `if cond:` (or `elif` promoted after a pruned-false `if`) with `-O2`/`-O3` compile-time branch folding!
            if (trimmed.startswith("if ") and trimmed.endswith(":")) or is_promoted_elif:
                last_pruned_if_indent = -1
                var prefix_len = 5 if is_promoted_elif else 3
                var cond_raw = _strip(_slice_bytes(trimmed, prefix_len, trimmed.byte_length() - 1))
                if opt_level >= 2:
                    var ct_eval = _eval_comptime_condition(cond_raw, ct_names, ct_bools, ct_num_names, ct_num_raw)
                    if ct_eval == 0:
                        out += _indent_str(depth) + "// [Flint -O3 pruned dead comptime branch: if " + cond_raw + "]\n"
                        res.dead_branches_pruned += 1
                        skip_until_indent = indent
                        last_pruned_if_indent = indent
                        continue
                    if ct_eval == 1:
                        out += _indent_str(depth) + "// [Flint -O3 folded comptime branch: if " + cond_raw + "]\n"
                        block_indents.append(indent)
                        block_kinds.append("comptime_true")
                        continue
                var cond_wg = _rewrite_mut_pointer_expr(
                    _rewrite_expr_identifiers(
                        _apply_comptime_folding(cond_raw, ct_num_names, ct_num_raw) if opt_level >= 2 else cond_raw
                    ),
                    cur_mut_params,
                    fn_mut_names,
                    fn_mut_indices,
                )
                if opt_level >= 2:
                    cond_wg = _optimize_expr_strength(cond_wg, res.strength_reductions, res.saturate_opts, opt_level)
                out += _indent_str(depth) + "if (" + cond_wg + ") {\n"
                block_indents.append(indent)
                block_kinds.append("if")
                continue

            if trimmed.startswith("elif ") and trimmed.endswith(":"):
                var cond_raw = _strip(_slice_bytes(trimmed, 5, trimmed.byte_length() - 1))
                if len(block_kinds) > 0 and block_kinds[len(block_kinds) - 1] == "comptime_true" and block_indents[len(block_indents) - 1] == indent:
                    out += _indent_str(depth) + "// [Flint -O3 pruned dead comptime branch: elif " + cond_raw + "]\n"
                    res.dead_branches_pruned += 1
                    skip_until_indent = indent
                    continue
                if opt_level >= 2:
                    var ct_eval = _eval_comptime_condition(cond_raw, ct_names, ct_bools, ct_num_names, ct_num_raw)
                    if ct_eval == 0:
                        out += _indent_str(max(1, depth - 1)) + "// [Flint -O3 pruned dead comptime branch: elif " + cond_raw + "]\n"
                        res.dead_branches_pruned += 1
                        skip_until_indent = indent
                        continue
                var cond_wg = _rewrite_mut_pointer_expr(
                    _rewrite_expr_identifiers(
                        _apply_comptime_folding(cond_raw, ct_num_names, ct_num_raw) if opt_level >= 2 else cond_raw
                    ),
                    cur_mut_params,
                    fn_mut_names,
                    fn_mut_indices,
                )
                if opt_level >= 2:
                    cond_wg = _optimize_expr_strength(cond_wg, res.strength_reductions, res.saturate_opts, opt_level)
                out += _indent_str(max(1, depth - 1)) + "} else if (" + cond_wg + ") {\n"
                continue

            if trimmed == "else:":
                if is_promoted_else:
                    last_pruned_if_indent = -1
                    out += _indent_str(depth) + "// [Flint -O3 folded comptime else branch]\n"
                    block_indents.append(indent)
                    block_kinds.append("comptime_true")
                    continue
                if len(block_kinds) > 0 and block_kinds[len(block_kinds) - 1] == "comptime_true" and block_indents[len(block_indents) - 1] == indent:
                    out += _indent_str(depth) + "// [Flint -O3 pruned dead comptime branch: else]\n"
                    res.dead_branches_pruned += 1
                    skip_until_indent = indent
                    continue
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
                        end_e = _rewrite_mut_pointer_expr(_rewrite_expr_identifiers(p0), cur_mut_params, fn_mut_names, fn_mut_indices)
                    elif len(parts) >= 2:
                        var p0 = _apply_comptime_folding(parts[0], ct_num_names, ct_num_raw) if opt_level >= 2 else parts[0]
                        var p1 = _apply_comptime_folding(parts[1], ct_num_names, ct_num_raw) if opt_level >= 2 else parts[1]
                        start_e = _rewrite_mut_pointer_expr(_rewrite_expr_identifiers(p0), cur_mut_params, fn_mut_names, fn_mut_indices)
                        end_e = _rewrite_mut_pointer_expr(_rewrite_expr_identifiers(p1), cur_mut_params, fn_mut_names, fn_mut_indices)
                    var start_wg = _format_wgsl_i32_bound(start_e)
                    var end_wg = _format_wgsl_i32_bound(end_e)
                    var cmp = String(" < ")
                    var advance = ivar + "++"
                    if len(parts) >= 3:
                        var step = _try_parse_int(_apply_comptime_folding(parts[2], ct_num_names, ct_num_raw))
                        if not step[0] or step[1] == 0:
                            res.errors.append("Line " + String(lno) + ": the step of `range(start, end, step)` must be a constant integer other than 0")
                        elif step[1] < 0:
                            cmp = String(" > ")
                            advance = ivar + " -= " + String(-step[1]) + "i"
                        else:
                            advance = ivar + " += " + String(step[1]) + "i"
                    out += _indent_str(depth) + "for (var " + ivar + ": i32 = " + start_wg + "; " + ivar + cmp + end_wg + "; " + advance + ") {\n"
                    block_indents.append(indent)
                    block_kinds.append("for")
                    continue

            if trimmed.startswith("while ") and trimmed.endswith(":"):
                var cond_raw = _strip(_slice_bytes(trimmed, 6, trimmed.byte_length() - 1))
                var cond_wg = _rewrite_mut_pointer_expr(
                    _rewrite_expr_identifiers(
                        _apply_comptime_folding(cond_raw, ct_num_names, ct_num_raw) if opt_level >= 2 else cond_raw
                    ),
                    cur_mut_params,
                    fn_mut_names,
                    fn_mut_indices,
                )
                if opt_level >= 2:
                    cond_wg = _optimize_expr_strength(cond_wg, res.strength_reductions, res.saturate_opts, opt_level)
                out += _indent_str(depth) + "while (" + cond_wg + ") {\n"
                block_indents.append(indent)
                block_kinds.append("while")
                continue

            if trimmed.startswith("match ") and trimmed.endswith(":"):
                var sel_raw = _strip(_slice_bytes(trimmed, 6, trimmed.byte_length() - 1))
                var sel_wg = _rewrite_mut_pointer_expr(
                    _rewrite_expr_identifiers(
                        _apply_comptime_folding(sel_raw, ct_num_names, ct_num_raw) if opt_level >= 2 else sel_raw
                    ),
                    cur_mut_params,
                    fn_mut_names,
                    fn_mut_indices,
                )
                if opt_level >= 2:
                    sel_wg = _optimize_expr_strength(sel_wg, res.strength_reductions, res.saturate_opts, opt_level)
                out += _indent_str(depth) + "switch (" + sel_wg + ") {\n"
                block_indents.append(indent)
                block_kinds.append("switch")
                continue

            if trimmed == "default:":
                out += _indent_str(depth) + "default: {\n"
                block_indents.append(indent)
                block_kinds.append("case")
                continue

            if trimmed.startswith("case ") and trimmed.endswith(":"):
                var val_raw = _strip(_slice_bytes(trimmed, 5, trimmed.byte_length() - 1))
                if val_raw == "_" or val_raw == "default":
                    out += _indent_str(depth) + "default: {\n"
                else:
                    var val_wg = _rewrite_expr_identifiers(
                        _apply_comptime_folding(val_raw, ct_num_names, ct_num_raw) if opt_level >= 2 else val_raw
                    )
                    out += _indent_str(depth) + "case " + val_wg + ": {\n"
                block_indents.append(indent)
                block_kinds.append("case")
                continue

            if trimmed.startswith("return "):
                var expr_raw = _strip(_slice_bytes(trimmed, 7, trimmed.byte_length()))
                var expr_wg = _rewrite_mut_pointer_expr(
                    _rewrite_expr_identifiers(
                        _apply_comptime_folding(expr_raw, ct_num_names, ct_num_raw) if opt_level >= 2 else expr_raw
                    ),
                    cur_mut_params,
                    fn_mut_names,
                    fn_mut_indices,
                )
                if opt_level >= 2:
                    expr_wg = _optimize_expr_strength(expr_wg, res.strength_reductions, res.saturate_opts, opt_level)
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
                    var rhs_wg = _rewrite_mut_pointer_expr(
                        _rewrite_expr_identifiers(
                            _apply_comptime_folding(rhs_raw, ct_num_names, ct_num_raw) if opt_level >= 2 else rhs_raw
                        ),
                        cur_mut_params,
                        fn_mut_names,
                        fn_mut_indices,
                    )
                    if opt_level >= 2:
                        rhs_wg = _optimize_expr_strength(rhs_wg, res.strength_reductions, res.saturate_opts, opt_level)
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
            var stmt_wg = _rewrite_mut_pointer_expr(
                _rewrite_expr_identifiers(stmt_raw),
                cur_mut_params,
                fn_mut_names,
                fn_mut_indices,
            )
            if opt_level >= 2:
                stmt_wg = _optimize_expr_strength(stmt_wg, res.strength_reductions, res.saturate_opts, opt_level)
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
            var bk = block_kinds.pop()
            if bk != "comptime_true":
                out += _indent_str(_wgsl_block_depth(block_kinds)) + "}\n"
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
        or _contains_ident(out, "subgroupBallot")
        or _contains_ident(out, "subgroup_invocation_id")
        or _contains_ident(out, "subgroup_size")
    ):
        enables += "enable subgroups;\n"
    if enables.byte_length() > 0:
        enables += "\n"
    var full_out = header_line + enables + out
    out = full_out

    # Compute unoptimized ALU estimate before post-emission `-O3` passes
    res.est_alu_unopt = _estimate_wgsl_alu_ops(out)

    # Apply `-O3` Helper Inlining + Dead Helper Pruning + LICM + CSE + 4-tap Tetrahedral Normal + DCE + SSA `let` + FMA Fusion
    if opt_level >= 3:
        out = _apply_wgsl_inline_and_prune_helpers_pass(out, res.inlined_calls, res.dead_fns_pruned)
    if opt_level >= 2:
        out = _apply_wgsl_licm_pass(out, res.licm_hoisted)
        out = _apply_wgsl_tet_normal_and_cse_pass(out, res.tet_normals_rewritten, res.strength_reductions)
        var ssa_prom = 0
        out = _apply_wgsl_ssa_let_and_dce_pass(out, ssa_prom, res.dead_branches_pruned, opt_level >= 3)
        res.strength_reductions += ssa_prom
    if opt_level >= 3:
        out = _apply_wgsl_fma_fusion_pass(out, res.fma_fused)
        out = _apply_wgsl_dead_const_elim_pass(out, res.dead_consts_pruned)

    res.wgsl = out
    res.lines_out = len(_split_lines(out))
    res.bind_group_json = _build_bind_group_json(bind_resources, struct_layouts)
    var max_uniform_bytes = 0
    for bi in range(len(bind_resources)):
        if bind_resources[bi].space == "uniform":
            for li in range(len(struct_layouts)):
                if struct_layouts[li].name == bind_resources[bi].wgsl_type:
                    if struct_layouts[li].size > max_uniform_bytes:
                        max_uniform_bytes = struct_layouts[li].size
                    break
    if max_uniform_bytes > 0:
        res.primary_uniform_bytes = max_uniform_bytes
    res.est_alu_opt = _estimate_wgsl_alu_ops(out)
    if res.est_alu_unopt > 0:
        res.est_alu_savings_pct = (Float64(res.est_alu_unopt - res.est_alu_opt) / Float64(res.est_alu_unopt)) * 100.0

    var gpu_prof = _estimate_wgsl_gpu_profile(out)
    res.est_vgprs = gpu_prof[0]
    res.workgroup_bytes = gpu_prof[1]
    res.est_occupancy_pct = gpu_prof[2]
    res.uses_texture_sampler = ("texture_2d<" in out) and ("sampler;" in out)
    res.uses_workgroup_mem = ("var<workgroup>" in out) or ("workgroupBarrier()" in out)

    # Normalize custom entry-point names for `validate_wgsl_source` (which checks `vs_main`/`fs_main`/`cs_main`
    # before running GLSL-leak checks) while keeping emitted `out` entry-point names completely intact.
    var val_src = out
    for ei in range(len(res.entry_points)):
        var ep = res.entry_points[ei]
        var canon_fn = String("")
        var ename = String("")
        if ep.startswith("compute:"):
            ename = _slice_bytes(ep, 8, ep.byte_length())
            canon_fn = String("cs_main")
        elif ep.startswith("vertex:"):
            ename = _slice_bytes(ep, 7, ep.byte_length())
            canon_fn = String("vs_main")
        elif ep.startswith("fragment:"):
            ename = _slice_bytes(ep, 9, ep.byte_length())
            canon_fn = String("fs_main")
        if ename.byte_length() > 0 and ename != canon_fn:
            var pat = "fn " + ename + "("
            var fpos = val_src.find(pat).or_else(-1)
            if fpos >= 0:
                val_src = (
                    _slice_bytes(val_src, 0, fpos)
                    + "fn " + canon_fn + "("
                    + _slice_bytes(val_src, fpos + pat.byte_length(), val_src.byte_length())
                )
    var val = validate_wgsl_source(val_src)
    if not val.valid:
        res.errors.append("WGSL validator: " + val.error)

    res.ok = len(res.errors) == 0 and len(res.entry_points) > 0
    if opt_level >= 3 and res.ok:
        var ssa_opt = apply_ssa_ir_optimizations_to_wgsl(
            res.wgsl,
            res.ssa_gvn_rewritten,
            res.ssa_dce_removed,
            res.ssa_multi_inlined,
        )
        res.wgsl = ssa_opt[0]
        res.lines_out = len(_split_lines(res.wgsl))
        res.est_alu_opt = _estimate_wgsl_alu_ops(res.wgsl)
        if res.est_alu_unopt > 0:
            res.est_alu_savings_pct = (Float64(res.est_alu_unopt - res.est_alu_opt) / Float64(res.est_alu_unopt)) * 100.0
        var gpu_prof_post = _estimate_wgsl_gpu_profile(res.wgsl)
        res.est_vgprs = gpu_prof_post[0]
        res.workgroup_bytes = gpu_prof_post[1]
        res.est_occupancy_pct = gpu_prof_post[2]
        for vi in range(len(ssa_opt[1])):
            res.errors.append(ssa_opt[1][vi])
        if len(ssa_opt[1]) > 0:
            res.ok = False

    res.source_map_json = format_source_map_json(build_source_map(mojo_src, res.wgsl))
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


def sample_mojo_texture_pbr_shader() -> String:
    """Real Pure-Mojo 1.3 vertex + fragment textured PBR shader showcasing Texture2D, Sampler, saturate, exp2 & comptime branch folding."""
    return String(
"""comptime QUALITY: Int = 2

struct Uniforms:
    time: Float32
    aspect: Float32
    roughness: Float32
    exposure: Float32

@uniform(0, 0)
var u: Uniforms

@texture(0, 1)
var albedo_tex: Texture2D

@sampler(0, 2)
var linear_samp: Sampler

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

@fragment
def fs_main(inp: VOut) -> Vec4 @location(0):
    var uv = inp.uv
    var sampled = texture_sample(albedo_tex, linear_samp, uv)
    var albedo = Vec3(sampled.x, sampled.y, sampled.z)
    var p = (uv * 2.0 - Vec2(1.0, 1.0)) * Vec2(u.aspect, 1.0)
    var n = normalize(Vec3(p.x * 0.6, p.y * 0.6, 1.0))
    var vdir = normalize(Vec3(0.0, 0.0, 1.0))
    var ldir = normalize(Vec3(cos(u.time * 0.7), 0.75, sin(u.time * 0.7) + 1.2))
    var hdir = normalize(ldir + vdir)
    var ndotl = clamp(dot(n, ldir), 0.0, 1.0)
    var ndoth = clamp(dot(n, hdir), 0.0, 1.0)
    var vdoth = clamp(dot(vdir, hdir), 0.0, 1.0)
    var fresnel = 0.04 + 0.96 * pow(2.0, (-5.55473 * vdoth - 6.98316) * vdoth)
    var spec_pow = pow(2.0, (1.0 - u.roughness) * 6.0)
    var spec = pow(ndoth, 4.0) * fresnel * (spec_pow * 0.0625)
    var col = albedo * (0.15 + 0.85 * ndotl) + Vec3(1.0, 0.96, 0.92) * spec
    if QUALITY >= 2:
        var rim = clamp(1.0 - dot(n, vdir), 0.0, 1.0)
        col = col + Vec3(0.22, 0.52, 0.88) * pow(rim, 2.0) * 0.35
    if QUALITY < 1:
        col = albedo * 0.5
    var tone = col * u.exposure
    tone = tone / (tone + Vec3(1.0, 1.0, 1.0))
    return Vec4(tone.x, tone.y, tone.z, sampled.w)
"""
    )


def sample_mojo_workgroup_reduce_shader() -> String:
    """Real Pure-Mojo 1.3 `@compute` + `@workgroup` shared-memory parallel tree reduction kernel."""
    return String(
"""comptime WG_SIZE: Int = 64

struct ReduceUniforms:
    count: UInt32
    time: Float32
    scale: Float32
    pad: UInt32

@uniform(0, 0)
var u: ReduceUniforms

@storage(0, 1, read)
var input_data: Array[Float32]

@storage(0, 2, read_write)
var partial_sums: Array[Float32]

@workgroup
var tile: Array[Float32, WG_SIZE]

@compute(64, 1, 1)
def cs_reduce(
    gid: UVec3 @builtin(global_invocation_id),
    lid: UVec3 @builtin(local_invocation_id),
    wgid: UVec3 @builtin(workgroup_id),
):
    var val: Float32 = 0.0
    if gid.x < u.count:
        val = input_data[gid.x] * u.scale
    tile[lid.x] = val
    workgroup_barrier()
    var stride: UInt32 = 32u
    while stride > 0u:
        if lid.x < stride:
            tile[lid.x] = tile[lid.x] + tile[lid.x + stride]
        workgroup_barrier()
        stride = stride >> 1u
    if lid.x == 0u:
        partial_sums[wgid.x] = tile[0u]
"""
    )
