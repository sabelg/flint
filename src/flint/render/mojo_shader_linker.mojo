"""Flint Multi-File Pure-Mojo Shader Module Linker, Tree-Shaker & Incremental Cache Builder (`flint.render.mojo_shader_linker`).

Provides:
  1. **Built-in Virtual Standard Shader Libraries**:
     - `flint.shader.sdf`: `sd_sphere`, `sd_box`, `sd_torus`, `smin`, `op_twist`
     - `flint.shader.pbr`: `fresnel_schlick`, `distribution_ggx`, `geometry_schlick_ggx`, `aces_tonemap`
     - `flint.shader.noise`: `hash21`, `hash22`, `value_noise2d`, `fbm2d`
  2. **Cross-File Shader Linker & Tree-Shaker (`link_mojo_shader_modules`)**:
     - Resolves `from <module> import sym1, sym2, ...` (including relative `from .local_lib import ...`
       and parenthesized multi-line imports) across built-in virtual libraries and disk `.mojo` files.
     - 3-color DFS cycle detection (`Circular shader import detected: A -> B -> A`).
     - Diamond import deduplication (`main -> a, b -> shared` emits `shared` strictly once).
     - Whole-graph reachability tree-shaking (retains only imported symbols and their transitive
       helper/struct/comptime dependencies, counting dropped declarations in `symbols_shaken`).
     - Deterministic topological emission preserving `comptime` -> `struct` -> `var` -> `def` order.
  3. **Incremental Content-Hash Cache Builder (`compile_shader_bundle_incremental`)**:
     - Computes deterministic 16-hex-char 64-bit FNV-1a digest over linked shader source.
     - Returns `cache_hit = True` immediately when `<out_dir>/<stem>.hash` matches and `.wgsl` exists.
     - Otherwise compiles WGSL, verifies full-body SPIR-V 1.5 cross-target parity, generates
       TypeScript host bindings, and writes `.wgsl`, `.spv`, `.layout.json`, `.bindings.ts`, `.hash`.
"""

from std.collections import List
from std.ffi import external_call
from std.sys.defines import is_defined
from std.sys.info import CompilationTarget
from flint.platform.os import (
    close_fd,
    file_size,
    is_directory,
    list_directory,
    make_dirs,
    parent_directory,
    read_bytes,
    write_bytes,
)
from flint.render.mojo_host_bindings import generate_ts_host_bindings
from flint.render.mojo_shader_bundle import (
    verify_wgsl_spirv_cross_target_parity,
    write_shader_bundle_files,
    write_spirv_binary_file,
)
from flint.render.mojo_to_wgsl import compile_mojo_shader_to_wgsl


# ============================================================================
# Public Result Types
# ============================================================================


struct ShaderLinkResult(Copyable, Movable):
    var ok: Bool
    var linked_mojo: String
    var modules_resolved: List[String]
    var symbols_imported: Int
    var symbols_shaken: Int
    var content_hash: String
    var errors: List[String]
    var entry_lines: List[Int]
    """Entry source line of each line in `linked_mojo` (0 for library code). Empty when nothing was linked."""

    def __init__(out self):
        self.ok = False
        self.linked_mojo = String("")
        self.modules_resolved = List[String]()
        self.symbols_imported = 0
        self.symbols_shaken = 0
        self.content_hash = String("")
        self.errors = List[String]()
        self.entry_lines = List[Int]()

    def __init__(out self, *, copy: Self):
        self.ok = copy.ok
        self.linked_mojo = copy.linked_mojo
        self.modules_resolved = copy.modules_resolved.copy()
        self.symbols_imported = copy.symbols_imported
        self.symbols_shaken = copy.symbols_shaken
        self.content_hash = copy.content_hash
        self.errors = copy.errors.copy()
        self.entry_lines = copy.entry_lines.copy()


struct IncrementalBuildResult(Copyable, Movable):
    var ok: Bool
    var cache_hit: Bool
    var content_hash: String
    var wgsl_bytes: Int
    var spv_bytes: Int
    var ts_bytes: Int
    var error: String

    def __init__(out self):
        self.ok = False
        self.cache_hit = False
        self.content_hash = String("")
        self.wgsl_bytes = 0
        self.spv_bytes = 0
        self.ts_bytes = 0
        self.error = String("")

    def __init__(out self, *, copy: Self):
        self.ok = copy.ok
        self.cache_hit = copy.cache_hit
        self.content_hash = copy.content_hash
        self.wgsl_bytes = copy.wgsl_bytes
        self.spv_bytes = copy.spv_bytes
        self.ts_bytes = copy.ts_bytes
        self.error = copy.error


struct WatchSessionReport(Copyable, Movable):
    var ok: Bool
    var inotify_ok: Bool
    var watch_dir: String
    var out_dir: String
    var shaders_scanned: Int
    var initial_built: Int
    var cache_hits: Int
    var events_handled: Int
    var rebuilds: Int
    var error: String

    def __init__(out self):
        self.ok = False
        self.inotify_ok = False
        self.watch_dir = String("")
        self.out_dir = String("")
        self.shaders_scanned = 0
        self.initial_built = 0
        self.cache_hits = 0
        self.events_handled = 0
        self.rebuilds = 0
        self.error = String("")

    def __init__(out self, *, copy: Self):
        self.ok = copy.ok
        self.inotify_ok = copy.inotify_ok
        self.watch_dir = copy.watch_dir
        self.out_dir = copy.out_dir
        self.shaders_scanned = copy.shaders_scanned
        self.initial_built = copy.initial_built
        self.cache_hits = copy.cache_hits
        self.events_handled = copy.events_handled
        self.rebuilds = copy.rebuilds
        self.error = copy.error


# ============================================================================
# 1. Deterministic 64-Bit FNV-1a Hex Digest
# ============================================================================


comptime _FNV1A_64_OFFSET: UInt64 = UInt64(0xCBF29CE484222325)
comptime _FNV1A_64_PRIME: UInt64 = UInt64(0x00000100000001B3)


def compute_fnv1a_64_hex(s: String) -> String:
    """Computes a deterministic 16-hex-char lowercase 64-bit FNV-1a digest over UTF-8 bytes."""
    var h = _FNV1A_64_OFFSET
    var b = s.as_bytes()
    for i in range(len(b)):
        h ^= UInt64(b[i])
        h *= _FNV1A_64_PRIME

    var out = String("")
    for shift_idx in range(16):
        var shift = UInt64((15 - shift_idx) * 4)
        var nib = Int((h >> shift) & UInt64(0xF))
        if nib < 10:
            out += chr(48 + nib)
        else:
            out += chr(87 + nib)  # 'a' (97) - 10 = 87
    return out


# ============================================================================
# 2. Built-In Virtual Standard Shader Libraries
# ============================================================================


def builtin_shader_lib_sdf() -> String:
    """Built-in virtual shader library `flint.shader.sdf`."""
    return String(
        """def sd_sphere(p: Vec3, r: Float32) -> Float32:
    return length(p) - r

def sd_box(p: Vec3, b: Vec3) -> Float32:
    var q = abs(p) - b
    var outside = length(max(q, Vec3(0.0, 0.0, 0.0)))
    var inside = min(max(q.x, max(q.y, q.z)), 0.0)
    return outside + inside

def sd_torus(p: Vec3, t: Vec2) -> Float32:
    var q = Vec2(length(Vec2(p.x, p.z)) - t.x, p.y)
    return length(q) - t.y

def smin(a: Float32, b: Float32, k: Float32) -> Float32:
    var h = max(k - abs(a - b), 0.0) / max(k, 0.0001)
    return min(a, b) - h * h * k * 0.25

def op_twist(p: Vec3, k: Float32) -> Vec3:
    var c = cos(k * p.y)
    var s = sin(k * p.y)
    var qx = c * p.x - s * p.z
    var qz = s * p.x + c * p.z
    return Vec3(qx, p.y, qz)
"""
    )


def builtin_shader_lib_pbr() -> String:
    """Built-in virtual shader library `flint.shader.pbr`."""
    return String(
        """def fresnel_schlick(cos_theta: Float32, f0: Vec3) -> Vec3:
    var omc = clamp(1.0 - cos_theta, 0.0, 1.0)
    var omc2 = omc * omc
    var omc5 = omc2 * omc2 * omc
    return f0 + (Vec3(1.0, 1.0, 1.0) - f0) * omc5

def distribution_ggx(ndh: Float32, roughness: Float32) -> Float32:
    var a = roughness * roughness
    var a2 = a * a
    var ndh2 = ndh * ndh
    var denom = ndh2 * (a2 - 1.0) + 1.0
    return a2 / max(3.14159265 * denom * denom, 0.0001)

def geometry_schlick_ggx(ndv: Float32, roughness: Float32) -> Float32:
    var r = roughness + 1.0
    var k = (r * r) * 0.125
    return ndv / max(ndv * (1.0 - k) + k, 0.0001)

def aces_tonemap(x: Vec3) -> Vec3:
    var a = x * (x * 2.51 + Vec3(0.03, 0.03, 0.03))
    var b = x * (x * 2.43 + Vec3(0.59, 0.59, 0.59)) + Vec3(0.14, 0.14, 0.14)
    return clamp(a / b, Vec3(0.0, 0.0, 0.0), Vec3(1.0, 1.0, 1.0))
"""
    )


def builtin_shader_lib_noise() -> String:
    """Built-in virtual shader library `flint.shader.noise`."""
    return String(
        """def hash21(p: Vec2) -> Float32:
    var q = fract(p * Vec2(123.34, 456.21))
    var d = dot(q, q + Vec2(45.32, 45.32))
    var r = q + Vec2(d, d)
    return fract(r.x * r.y)

def hash22(p: Vec2) -> Vec2:
    var n1 = dot(p, Vec2(127.1, 311.7))
    var n2 = dot(p, Vec2(269.5, 183.3))
    return fract(Vec2(sin(n1) * 43758.5453, sin(n2) * 43758.5453))

def value_noise2d(p: Vec2) -> Float32:
    var i = floor(p)
    var f = fract(p)
    var u = f * f * (Vec2(3.0, 3.0) - f * 2.0)
    var a = hash21(i)
    var b = hash21(i + Vec2(1.0, 0.0))
    var c = hash21(i + Vec2(0.0, 1.0))
    var d = hash21(i + Vec2(1.0, 1.0))
    var ab = mix(a, b, u.x)
    var cd = mix(c, d, u.x)
    return mix(ab, cd, u.y)

def fbm2d(p: Vec2) -> Float32:
    var val: Float32 = 0.0
    var amp: Float32 = 0.5
    var freq_p = p
    for i in range(4):
        val += amp * value_noise2d(freq_p)
        freq_p = freq_p * 2.03 + Vec2(17.1, 31.7)
        amp *= 0.5
    return val
"""
    )


def resolve_builtin_shader_library(module_path: String) -> String:
    """Returns source of a built-in virtual shader library, or empty string if unknown."""
    if module_path == "flint.shader.sdf":
        return builtin_shader_lib_sdf()
    if module_path == "flint.shader.pbr":
        return builtin_shader_lib_pbr()
    if module_path == "flint.shader.noise":
        return builtin_shader_lib_noise()
    return String("")


# ============================================================================
# Internal String / Byte / Path Helpers
# ============================================================================


def _slice_bytes(s: String, start: Int, end: Int) -> String:
    var n = s.byte_length()
    var a = max(0, min(start, n))
    var b = max(a, min(end, n))
    if a == b:
        return String("")
    return String(s[byte=a:b])


def _is_ws(c: UInt8) -> Bool:
    return c == UInt8(32) or c == UInt8(9) or c == UInt8(13) or c == UInt8(10)


def _strip(s: String) -> String:
    var b = s.as_bytes()
    var n = len(b)
    var i = 0
    while i < n and _is_ws(b[i]):
        i += 1
    var j = n
    while j > i and _is_ws(b[j - 1]):
        j -= 1
    return _slice_bytes(s, i, j)


def _count_indent(line: String) -> Int:
    var b = line.as_bytes()
    var n = len(b)
    var ind = 0
    for i in range(n):
        if b[i] == UInt8(32):
            ind += 1
        elif b[i] == UInt8(9):
            ind += 4
        else:
            break
    return ind


def _strip_inline_comment(line: String) -> String:
    var b = line.as_bytes()
    var in_single = False
    var in_double = False
    for i in range(len(b)):
        var c = b[i]
        if c == UInt8(39) and not in_double:
            in_single = not in_single
        elif c == UInt8(34) and not in_single:
            in_double = not in_double
        elif c == UInt8(35) and not in_single and not in_double:
            return _slice_bytes(line, 0, i)
    return line


def _split_lines(src: String) -> List[String]:
    var out = List[String]()
    var b = src.as_bytes()
    var n = len(b)
    var start = 0
    for i in range(n):
        if b[i] == UInt8(10):
            var end = i
            if end > start and b[end - 1] == UInt8(13):
                end -= 1
            out.append(_slice_bytes(src, start, end))
            start = i + 1
    if start < n:
        var end = n
        if end > start and b[end - 1] == UInt8(13):
            end -= 1
        out.append(_slice_bytes(src, start, end))
    return out^


def _string_to_bytes(s: String) -> List[UInt8]:
    var sb = s.as_bytes()
    var out = List[UInt8](capacity=len(sb))
    for i in range(len(sb)):
        out.append(sb[i])
    return out^


def _bytes_to_string(data: List[UInt8]) -> String:
    if len(data) == 0:
        return String("")
    return String(unsafe_from_utf8=data)


def _is_ident_start(c: UInt8) -> Bool:
    return (
        (c >= UInt8(65) and c <= UInt8(90))
        or (c >= UInt8(97) and c <= UInt8(122))
        or c == UInt8(95)
    )


def _is_ident_char(c: UInt8) -> Bool:
    return _is_ident_start(c) or (c >= UInt8(48) and c <= UInt8(57))


def _contains_str(xs: List[String], needle: String) -> Bool:
    for i in range(len(xs)):
        if xs[i] == needle:
            return True
    return False


def _contains_int(xs: List[Int], needle: Int) -> Bool:
    for i in range(len(xs)):
        if xs[i] == needle:
            return True
    return False


def _join_path(base: String, rel: String) -> String:
    if base.byte_length() == 0 or base == ".":
        return rel
    if rel.byte_length() == 0:
        return base
    var rb = rel.as_bytes()
    if rb[0] == UInt8(47):
        return rel
    var bb = base.as_bytes()
    if bb[len(bb) - 1] == UInt8(47):
        return base + rel
    return base + "/" + rel


def _normalize_path(path: String) -> String:
    var b = path.as_bytes()
    var n = len(b)
    if n == 0:
        return String("")
    var is_abs = b[0] == UInt8(47)
    var parts = List[String]()
    var start = 0
    for i in range(n + 1):
        var is_sep = (i == n) or (b[i] == UInt8(47)) or (b[i] == UInt8(92))
        if is_sep:
            if i > start:
                var seg = _slice_bytes(path, start, i)
                if seg == ".":
                    pass
                elif seg == "..":
                    if len(parts) > 0 and parts[len(parts) - 1] != "..":
                        _ = parts.pop()
                    elif not is_abs:
                        parts.append(seg)
                else:
                    parts.append(seg)
            start = i + 1
    var out = String("/") if is_abs else String("")
    for i in range(len(parts)):
        if i > 0:
            out += "/"
        out += parts[i]
    if out.byte_length() == 0:
        return String(".")
    return out


def _path_stem(path: String) -> String:
    var b = path.as_bytes()
    var n = len(b)
    var last_sep = -1
    for i in range(n):
        if b[i] == UInt8(47) or b[i] == UInt8(92):
            last_sep = i
    var base = _slice_bytes(path, last_sep + 1, n)
    var bb = base.as_bytes()
    var last_dot = -1
    for i in range(len(bb)):
        if bb[i] == UInt8(46):
            last_dot = i
    if last_dot > 0:
        return _slice_bytes(base, 0, last_dot)
    return base


def _replace_dots_with_slashes(s: String) -> String:
    var b = s.as_bytes()
    var out = String("")
    for i in range(len(b)):
        if b[i] == UInt8(46):
            out += "/"
        else:
            out += chr(Int(b[i]))
    return out


def _clean_display_name(mod_path: String) -> String:
    var b = mod_path.as_bytes()
    var i = 0
    while i < len(b) and b[i] == UInt8(46):
        i += 1
    var cleaned = _slice_bytes(mod_path, i, len(b))
    if cleaned.byte_length() == 0:
        return mod_path
    return cleaned


def _delimiter_delta(line: String) -> Int:
    var code = _strip_inline_comment(line)
    var b = code.as_bytes()
    var delta = 0
    for i in range(len(b)):
        var c = b[i]
        if c == UInt8(40) or c == UInt8(91):  # '(' or '['
            delta += 1
        elif c == UInt8(41) or c == UInt8(93):  # ')' or ']'
            delta -= 1
    return delta


def _extract_leading_ident(s: String) -> String:
    var st = _strip(s)
    var b = st.as_bytes()
    if len(b) == 0 or not _is_ident_start(b[0]):
        return String("")
    var i = 1
    while i < len(b) and _is_ident_char(b[i]):
        i += 1
    return _slice_bytes(st, 0, i)


# ============================================================================
# Internal AST Structures for Linking & Tree-Shaking
# ============================================================================


comptime _COLOR_WHITE: Int = 0
comptime _COLOR_GRAY: Int = 1
comptime _COLOR_BLACK: Int = 2


struct _ImportStmt(Copyable, Movable):
    var module_path: String
    var symbols: List[String]
    var wildcard: Bool
    var line_no: Int

    def __init__(out self):
        self.module_path = String("")
        self.symbols = List[String]()
        self.wildcard = False
        self.line_no = 0

    def __init__(out self, *, copy: Self):
        self.module_path = copy.module_path
        self.symbols = copy.symbols.copy()
        self.wildcard = copy.wildcard
        self.line_no = copy.line_no


struct _ShaderDecl(Copyable, Movable):
    var name: String
    var kind: String  # "comptime", "struct", "var", "fn"
    var source: String
    var order: Int
    var used: Bool

    def __init__(out self):
        self.name = String("")
        self.kind = String("")
        self.source = String("")
        self.order = 0
        self.used = False

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.kind = copy.kind
        self.source = copy.source
        self.order = copy.order
        self.used = copy.used


struct _ParsedModule(Copyable, Movable):
    var key: String
    var display_name: String
    var dir_path: String
    var color: Int
    var imports: List[_ImportStmt]
    var import_targets: List[Int]
    var decls: List[_ShaderDecl]

    def __init__(out self):
        self.key = String("")
        self.display_name = String("")
        self.dir_path = String("")
        self.color = _COLOR_WHITE
        self.imports = List[_ImportStmt]()
        self.import_targets = List[Int]()
        self.decls = List[_ShaderDecl]()

    def __init__(out self, *, copy: Self):
        self.key = copy.key
        self.display_name = copy.display_name
        self.dir_path = copy.dir_path
        self.color = copy.color
        self.imports = copy.imports.copy()
        self.import_targets = copy.import_targets.copy()
        self.decls = copy.decls.copy()


def _parse_import_line(joined_stmt: String, line_no: Int) -> Tuple[Bool, _ImportStmt, String]:
    """Parses `from <module_path> import sym1, sym2, ...` (with optional parens)."""
    var imp = _ImportStmt()
    imp.line_no = line_no
    var st = _strip(joined_stmt)
    if not st.startswith("from "):
        return (False, imp^, String("not a from-import statement"))

    var rest = _strip(_slice_bytes(st, 5, st.byte_length()))
    var imp_pos = rest.find(" import ").or_else(-1)
    if imp_pos < 0:
        return (
            False,
            imp^,
            "Line " + String(line_no) + ": malformed shader import (expected `from <mod> import <syms>`)",
        )

    var mod_path = _strip(_slice_bytes(rest, 0, imp_pos))
    var syms_part = _strip(_slice_bytes(rest, imp_pos + 8, rest.byte_length()))
    if mod_path.byte_length() == 0:
        return (
            False,
            imp^,
            "Line " + String(line_no) + ": empty module path in shader import",
        )

    # Strip optional outer parentheses around imported symbol list
    var sb = syms_part.as_bytes()
    if len(sb) >= 2 and sb[0] == UInt8(40) and sb[len(sb) - 1] == UInt8(41):
        syms_part = _strip(_slice_bytes(syms_part, 1, len(sb) - 1))

    imp.module_path = mod_path
    if syms_part == "*":
        imp.wildcard = True
        return (True, imp^, String(""))

    # Split comma-separated symbol list
    var pb = syms_part.as_bytes()
    var pn = len(pb)
    var tok_start = 0
    for i in range(pn + 1):
        var at_comma = (i == pn) or (pb[i] == UInt8(44))
        if at_comma:
            var item = _strip(_slice_bytes(syms_part, tok_start, i))
            tok_start = i + 1
            if item.byte_length() == 0:
                continue
            if item == "*":
                imp.wildcard = True
                continue
            # Support optional `as alias` gracefully by taking base symbol name
            var as_pos = item.find(" as ").or_else(-1)
            if as_pos > 0:
                item = _strip(_slice_bytes(item, 0, as_pos))
            var sym_ident = _extract_leading_ident(item)
            if sym_ident.byte_length() == 0 or sym_ident != item:
                return (
                    False,
                    imp^,
                    "Line " + String(line_no) + ": invalid imported symbol `" + item + "`",
                )
            if not _contains_str(imp.symbols, sym_ident):
                imp.symbols.append(sym_ident)

    if not imp.wildcard and len(imp.symbols) == 0:
        return (
            False,
            imp^,
            "Line " + String(line_no) + ": empty symbol list in import from `" + mod_path + "`",
        )
    return (True, imp^, String(""))


def _join_block_lines(lines: List[String], start_idx: Int, end_idx: Int) -> String:
    """Joins `lines[start_idx:end_idx]` trimming trailing blank lines."""
    var last = end_idx
    while last > start_idx and _strip(lines[last - 1]).byte_length() == 0:
        last -= 1
    var out = String("")
    for i in range(start_idx, last):
        if i > start_idx:
            out += "\n"
        out += lines[i]
    return out


def _parse_module_source(
    src: String, is_entry: Bool
) -> Tuple[List[_ImportStmt], List[_ShaderDecl], String, List[String], List[Int]]:
    """Extracts top-level `from ... import ...` statements, declarations, and (for entry) stripped body
    with the source line of each of its lines."""
    var lines = _split_lines(src)
    var n = len(lines)
    var imports = List[_ImportStmt]()
    var decls = List[_ShaderDecl]()
    var errors = List[String]()
    var entry_out_lines = List[String]()
    var entry_out_numbers = List[Int]()
    var body_numbers = List[Int]()

    var pending_decs = List[String]()
    var decl_order = 0
    var i = 0

    while i < n:
        var raw = lines[i]
        var trimmed = _strip(raw)
        var code_trimmed = _strip(_strip_inline_comment(raw))
        var indent = _count_indent(raw)

        # Top-level `from <module> import ...` (single-line or parenthesized multi-line)
        if indent == 0 and code_trimmed.startswith("from "):
            var start_lno = i + 1
            var combined = code_trimmed
            var depth = _delimiter_delta(code_trimmed)
            i += 1
            while depth > 0 and i < n:
                var cont = _strip(_strip_inline_comment(lines[i]))
                if cont.byte_length() > 0:
                    combined += " " + cont
                    depth += _delimiter_delta(cont)
                i += 1
            var parsed = _parse_import_line(combined, start_lno)
            if not parsed[0]:
                errors.append(parsed[2])
            else:
                imports.append(parsed[1].copy())
            continue

        if is_entry:
            entry_out_lines.append(raw)
            entry_out_numbers.append(i + 1)
            i += 1
            continue

        # Library module top-level declaration parsing
        if trimmed.byte_length() == 0 or trimmed.startswith("#"):
            i += 1
            continue

        if indent == 0 and trimmed.startswith("@"):
            pending_decs.append(raw)
            i += 1
            continue

        if indent == 0 and (
            code_trimmed.startswith("def ") or code_trimmed.startswith("struct ")
        ):
            var is_struct = code_trimmed.startswith("struct ")
            var prefix_len = 7 if is_struct else 4
            var sym_name = _extract_leading_ident(
                _slice_bytes(code_trimmed, prefix_len, code_trimmed.byte_length())
            )
            var block_start = i
            var depth = _delimiter_delta(code_trimmed)
            i += 1
            # Consume multi-line header if parentheses/brackets are open
            while depth > 0 and i < n:
                depth += _delimiter_delta(lines[i])
                i += 1
            # Consume indented body lines (including internal blank lines)
            while i < n:
                var lt = _strip(lines[i])
                if lt.byte_length() == 0:
                    i += 1
                    continue
                if _count_indent(lines[i]) > 0:
                    i += 1
                    continue
                break

            var decl_src = String("")
            for di in range(len(pending_decs)):
                decl_src += pending_decs[di] + "\n"
            pending_decs.clear()
            decl_src += _join_block_lines(lines, block_start, i)

            if sym_name.byte_length() > 0:
                var d = _ShaderDecl()
                d.name = sym_name
                d.kind = String("struct") if is_struct else String("fn")
                d.source = decl_src
                d.order = decl_order
                decl_order += 1
                decls.append(d^)
            continue

        if indent == 0 and (
            code_trimmed.startswith("comptime ") or code_trimmed.startswith("var ")
        ):
            var is_ct = code_trimmed.startswith("comptime ")
            var prefix_len = 9 if is_ct else 4
            var sym_name = _extract_leading_ident(
                _slice_bytes(code_trimmed, prefix_len, code_trimmed.byte_length())
            )
            var block_start = i
            var depth = _delimiter_delta(code_trimmed)
            i += 1
            while depth > 0 and i < n:
                depth += _delimiter_delta(lines[i])
                i += 1

            var decl_src = String("")
            for di in range(len(pending_decs)):
                decl_src += pending_decs[di] + "\n"
            pending_decs.clear()
            decl_src += _join_block_lines(lines, block_start, i)

            if sym_name.byte_length() > 0:
                var d = _ShaderDecl()
                d.name = sym_name
                d.kind = String("comptime") if is_ct else String("var")
                d.source = decl_src
                d.order = decl_order
                decl_order += 1
                decls.append(d^)
            continue

        # Any other top-level line inside a library resets pending decorators
        pending_decs.clear()
        i += 1

    # Assemble clean stripped entry source (trimming leading blank lines left by removed imports)
    var entry_body = String("")
    if is_entry:
        var start_line = 0
        while start_line < len(entry_out_lines) and _strip(entry_out_lines[start_line]).byte_length() == 0:
            start_line += 1
        var end_line = len(entry_out_lines)
        while end_line > start_line and _strip(entry_out_lines[end_line - 1]).byte_length() == 0:
            end_line -= 1
        for k in range(start_line, end_line):
            entry_body += entry_out_lines[k] + "\n"
            body_numbers.append(entry_out_numbers[k])

    return (imports^, decls^, entry_body, errors^, body_numbers^)


# ============================================================================
# Module Resolution & 3-Color DFS Cycle Detection
# ============================================================================


def _resolve_module_target(
    mod_path: String, cur_dir: String, search_dir: String
) -> Tuple[Bool, String, String, String, String, String]:
    """Resolves a module path to `(found, canonical_key, display_name, dir_path, source, err_msg)`."""
    # 1. Built-in virtual standard shader libraries
    var vlib = resolve_builtin_shader_library(mod_path)
    if vlib.byte_length() > 0:
        return (True, mod_path, mod_path, String(""), vlib, String(""))

    # A browser module has no files (`sketch_wasm.compile_library` sets this)
    comptime if is_defined["FLINT_NO_FILES"]():
        return (
            False,
            mod_path,
            mod_path,
            String(""),
            String(""),
            "Shader module `" + mod_path + "` not found (built in: flint.shader.sdf, flint.shader.pbr, flint.shader.noise)",
        )

    # 2. Count leading dots for relative imports (`from .local_lib import ...`)
    var mb = mod_path.as_bytes()
    var dot_count = 0
    while dot_count < len(mb) and mb[dot_count] == UInt8(46):
        dot_count += 1
    var rem = _slice_bytes(mod_path, dot_count, len(mb))
    if rem.byte_length() == 0:
        return (
            False,
            String(""),
            mod_path,
            String(""),
            String(""),
            "Invalid relative shader import path: `" + mod_path + "`",
        )
    var rel_file = _replace_dots_with_slashes(rem) + ".mojo"
    var display = _clean_display_name(mod_path)

    var cand_path: String
    if dot_count >= 1:
        var base = cur_dir if cur_dir.byte_length() > 0 else (
            search_dir if search_dir.byte_length() > 0 else String(".")
        )
        for _ in range(dot_count - 1):
            base = parent_directory(base)
        cand_path = _normalize_path(_join_path(base, rel_file))
    else:
        var c1 = _normalize_path(_join_path(cur_dir, rel_file)) if cur_dir.byte_length() > 0 else String("")
        var c2 = _normalize_path(_join_path(search_dir, rel_file)) if search_dir.byte_length() > 0 else String("")
        if c1.byte_length() > 0 and file_size(c1) >= 0:
            cand_path = c1
        elif c2.byte_length() > 0 and file_size(c2) >= 0:
            cand_path = c2
        elif file_size(rel_file) >= 0:
            cand_path = _normalize_path(rel_file)
        else:
            cand_path = c1 if c1.byte_length() > 0 else (c2 if c2.byte_length() > 0 else rel_file)

    if file_size(cand_path) < 0:
        return (
            False,
            cand_path,
            display,
            String(""),
            String(""),
            "Shader module `" + mod_path + "` not found (expected `" + cand_path + "`)",
        )

    var raw_bytes = read_bytes(cand_path)
    var src = _bytes_to_string(raw_bytes)
    var dir_of_mod = parent_directory(cand_path)
    return (True, cand_path, display, dir_of_mod, src, String(""))


def _find_module_by_key(modules: List[_ParsedModule], key: String) -> Int:
    for i in range(len(modules)):
        if modules[i].key == key:
            return i
    return -1


def _format_cycle_error(
    modules: List[_ParsedModule], dfs_stack: List[Int], target_idx: Int
) -> String:
    var start_pos = 0
    for i in range(len(dfs_stack)):
        if dfs_stack[i] == target_idx:
            start_pos = i
            break
    var chain = String("")
    for i in range(start_pos, len(dfs_stack)):
        if chain.byte_length() > 0:
            chain += " -> "
        chain += modules[dfs_stack[i]].display_name
    if chain.byte_length() > 0:
        chain += " -> "
    chain += modules[target_idx].display_name
    return String("Circular shader import detected: ") + chain


def _dfs_load_module(
    mod_path: String,
    cur_dir: String,
    search_dir: String,
    mut modules: List[_ParsedModule],
    mut dfs_stack: List[Int],
    mut topo_order: List[Int],
    mut errors: List[String],
) -> Int:
    """Resolves a module and transitively visits all its imports with 3-color DFS cycle detection."""
    var resolved = _resolve_module_target(mod_path, cur_dir, search_dir)
    if not resolved[0]:
        errors.append(resolved[5])
        return -1

    var key = resolved[1]
    var display_name = resolved[2]
    var mod_dir = resolved[3]
    var mod_src = resolved[4]

    var existing_idx = _find_module_by_key(modules, key)
    if existing_idx >= 0:
        if modules[existing_idx].color == _COLOR_GRAY:
            errors.append(_format_cycle_error(modules, dfs_stack, existing_idx))
            return -1
        # Already BLACK (diamond / shared dependency): reuse without re-visiting!
        return existing_idx

    # WHITE -> parse module, mark GRAY, push to DFS stack
    var parsed = _parse_module_source(mod_src, False)
    for ei in range(len(parsed[3])):
        errors.append(display_name + ": " + parsed[3][ei])

    var m = _ParsedModule()
    m.key = key
    m.display_name = display_name
    m.dir_path = mod_dir
    m.color = _COLOR_GRAY
    m.imports = parsed[0].copy()
    m.decls = parsed[1].copy()
    for _ in range(len(m.imports)):
        m.import_targets.append(-1)

    var my_idx = len(modules)
    modules.append(m^)
    dfs_stack.append(my_idx)

    # Recursively visit child imports
    var n_imp = len(modules[my_idx].imports)
    for ii in range(n_imp):
        var child_path = modules[my_idx].imports[ii].module_path
        var child_idx = _dfs_load_module(
            child_path,
            mod_dir,
            search_dir,
            modules,
            dfs_stack,
            topo_order,
            errors,
        )
        modules[my_idx].import_targets[ii] = child_idx

    # Finish node: GRAY -> BLACK, pop from DFS stack, append to topological order
    _ = dfs_stack.pop()
    modules[my_idx].color = _COLOR_BLACK
    topo_order.append(my_idx)
    return my_idx


# ============================================================================
# Whole-Graph Reachability Tree-Shaker
# ============================================================================


def _is_shader_keyword(tok: String) -> Bool:
    return (
        tok == "def"
        or tok == "struct"
        or tok == "var"
        or tok == "comptime"
        or tok == "return"
        or tok == "if"
        or tok == "elif"
        or tok == "else"
        or tok == "for"
        or tok == "in"
        or tok == "range"
        or tok == "while"
        or tok == "break"
        or tok == "continue"
        or tok == "and"
        or tok == "or"
        or tok == "not"
        or tok == "True"
        or tok == "False"
        or tok == "self"
        or tok == "mut"
        or tok == "out"
        or tok == "pass"
    )


def _extract_referenced_idents(src: String) -> List[String]:
    """Extracts unique non-member identifier tokens referenced in a declaration's source."""
    var out = List[String]()
    var lines = _split_lines(src)
    for li in range(len(lines)):
        var code = _strip_inline_comment(lines[li])
        var b = code.as_bytes()
        var n = len(b)
        var i = 0
        while i < n:
            if _is_ident_start(b[i]):
                var preceded_by_dot = (i > 0 and b[i - 1] == UInt8(46))
                var start = i
                i += 1
                while i < n and _is_ident_char(b[i]):
                    i += 1
                if not preceded_by_dot:
                    var tok = _slice_bytes(code, start, i)
                    if not _is_shader_keyword(tok) and not _contains_str(out, tok):
                        out.append(tok)
            else:
                i += 1
    return out^


def _find_local_decl(mod: _ParsedModule, sym: String) -> Int:
    for i in range(len(mod.decls)):
        if mod.decls[i].name == sym:
            return i
    return -1


def _resolve_symbol_owner(
    modules: List[_ParsedModule],
    mod_idx: Int,
    sym: String,
    mut visited_mods: List[Int],
) -> Tuple[Int, Int]:
    """Finds `(owner_mod_idx, decl_idx)` for `sym` in `mod_idx` (following re-exports if needed)."""
    if mod_idx < 0 or mod_idx >= len(modules):
        return (-1, -1)
    if _contains_int(visited_mods, mod_idx):
        return (-1, -1)
    visited_mods.append(mod_idx)

    var local_d = _find_local_decl(modules[mod_idx], sym)
    if local_d >= 0:
        return (mod_idx, local_d)

    # Check if `mod_idx` re-exports `sym` from one of its imports
    for ii in range(len(modules[mod_idx].imports)):
        var target = modules[mod_idx].import_targets[ii]
        if target < 0:
            continue
        var matches = modules[mod_idx].imports[ii].wildcard or _contains_str(
            modules[mod_idx].imports[ii].symbols, sym
        )
        if matches:
            var found = _resolve_symbol_owner(modules, target, sym, visited_mods)
            if found[0] >= 0:
                return found
    return (-1, -1)


def _mark_and_enqueue(
    mut modules: List[_ParsedModule],
    owner_mod: Int,
    decl_idx: Int,
    mut work_mods: List[Int],
    mut work_decls: List[Int],
):
    if owner_mod < 0 or decl_idx < 0:
        return
    if not modules[owner_mod].decls[decl_idx].used:
        modules[owner_mod].decls[decl_idx].used = True
        work_mods.append(owner_mod)
        work_decls.append(decl_idx)


def _seed_wildcard_from_module(
    mut modules: List[_ParsedModule],
    mod_idx: Int,
    mut visited_mods: List[Int],
    mut work_mods: List[Int],
    mut work_decls: List[Int],
):
    if mod_idx < 0 or mod_idx >= len(modules):
        return
    if _contains_int(visited_mods, mod_idx):
        return
    visited_mods.append(mod_idx)
    for di in range(len(modules[mod_idx].decls)):
        _mark_and_enqueue(modules, mod_idx, di, work_mods, work_decls)


# ============================================================================
# 3. Public Cross-File Shader Linker & Tree-Shaker
# ============================================================================


def link_mojo_shader_modules(entry_src: String, search_dir: String = "") -> ShaderLinkResult:
    """Links multi-file Pure-Mojo shader modules, detects cycles, deduplicates diamonds, and tree-shakes unused symbols."""
    var res = ShaderLinkResult()

    var entry_parsed = _parse_module_source(entry_src, True)
    var entry_imports = entry_parsed[0].copy()
    var entry_body = entry_parsed[2]
    for ei in range(len(entry_parsed[3])):
        res.errors.append(entry_parsed[3][ei])

    # Fast path: no imports at all
    if len(entry_imports) == 0 and len(res.errors) == 0:
        res.linked_mojo = entry_src
        res.content_hash = compute_fnv1a_64_hex(res.linked_mojo)
        res.ok = True
        return res^

    var modules = List[_ParsedModule]()
    var dfs_stack = List[Int]()
    var topo_order = List[Int]()
    var entry_targets = List[Int]()

    # Phase 1: 3-Color DFS module loading & cycle detection
    for ii in range(len(entry_imports)):
        var target_idx = _dfs_load_module(
            entry_imports[ii].module_path,
            search_dir,
            search_dir,
            modules,
            dfs_stack,
            topo_order,
            res.errors,
        )
        entry_targets.append(target_idx)

    if len(res.errors) > 0:
        res.ok = False
        return res^

    # Phase 2: Seed worklist with symbols explicitly imported by entry module
    var work_mods = List[Int]()
    var work_decls = List[Int]()
    var entry_idents = _extract_referenced_idents(entry_body)

    for ii in range(len(entry_imports)):
        var target_idx = entry_targets[ii]
        if target_idx < 0:
            continue
        if entry_imports[ii].wildcard:
            var vis = List[Int]()
            _seed_wildcard_from_module(modules, target_idx, vis, work_mods, work_decls)
        else:
            for si in range(len(entry_imports[ii].symbols)):
                var sym = entry_imports[ii].symbols[si]
                var vis = List[Int]()
                var owner = _resolve_symbol_owner(modules, target_idx, sym, vis)
                if owner[0] < 0:
                    res.errors.append(
                        "Symbol `"
                        + sym
                        + "` not found in shader module `"
                        + entry_imports[ii].module_path
                        + "`"
                    )
                elif _contains_str(entry_idents, sym):  # an import that is never used is dropped
                    _mark_and_enqueue(modules, owner[0], owner[1], work_mods, work_decls)

    if len(res.errors) > 0:
        res.ok = False
        return res^

    # Phase 3: Whole-graph transitive reachability closure (tree-shaking)
    var head = 0
    while head < len(work_mods):
        var m_idx = work_mods[head]
        var d_idx = work_decls[head]
        head += 1

        var decl_src = modules[m_idx].decls[d_idx].source
        var decl_name = modules[m_idx].decls[d_idx].name
        var idents = _extract_referenced_idents(decl_src)

        for ri in range(len(idents)):
            var ident = idents[ri]
            if ident == decl_name:
                continue

            # 1. Same-module helper / struct / comptime dependency
            var local_dep = _find_local_decl(modules[m_idx], ident)
            if local_dep >= 0:
                _mark_and_enqueue(modules, m_idx, local_dep, work_mods, work_decls)
                continue

            # 2. Cross-module imported dependency
            for ii in range(len(modules[m_idx].imports)):
                var child_mod = modules[m_idx].import_targets[ii]
                if child_mod < 0:
                    continue
                var matches = modules[m_idx].imports[ii].wildcard or _contains_str(
                    modules[m_idx].imports[ii].symbols, ident
                )
                if matches:
                    var vis = List[Int]()
                    var owner = _resolve_symbol_owner(modules, child_mod, ident, vis)
                    if owner[0] >= 0:
                        _mark_and_enqueue(modules, owner[0], owner[1], work_mods, work_decls)
                        break

    # Phase 4: Collect resolved modules, count imported vs tree-shaken symbols, emit in topological order
    var comptime_blocks = List[String]()
    var struct_blocks = List[String]()
    var var_blocks = List[String]()
    var fn_blocks = List[String]()
    var emitted_names = List[String]()

    for ti in range(len(topo_order)):
        var m_idx = topo_order[ti]
        res.modules_resolved.append(modules[m_idx].display_name)
        for di in range(len(modules[m_idx].decls)):
            var d = modules[m_idx].decls[di].copy()
            if not d.used:
                res.symbols_shaken += 1
                continue
            if _contains_str(emitted_names, d.name):
                res.errors.append(
                    "Duplicate shader symbol `"
                    + d.name
                    + "` defined in multiple linked modules (conflict in `"
                    + modules[m_idx].display_name
                    + "`)"
                )
                continue
            emitted_names.append(d.name)
            res.symbols_imported += 1
            if d.kind == "comptime":
                comptime_blocks.append(d.source)
            elif d.kind == "struct":
                struct_blocks.append(d.source)
            elif d.kind == "var":
                var_blocks.append(d.source)
            else:
                fn_blocks.append(d.source)

    if len(res.errors) > 0:
        res.ok = False
        return res^

    # Assemble clean, compilable single-file Mojo shader preserving comptime -> struct -> var -> fn -> entry order
    var linked = String("")
    for i in range(len(comptime_blocks)):
        linked += comptime_blocks[i] + "\n"
    if len(comptime_blocks) > 0:
        linked += "\n"

    for i in range(len(struct_blocks)):
        linked += struct_blocks[i] + "\n\n"

    for i in range(len(var_blocks)):
        linked += var_blocks[i] + "\n\n"

    for i in range(len(fn_blocks)):
        linked += fn_blocks[i] + "\n\n"

    for byte in linked.as_bytes():
        if byte == UInt8(10):
            res.entry_lines.append(0)
    for k in range(len(entry_parsed[4])):
        res.entry_lines.append(entry_parsed[4][k])
    linked += entry_body

    res.linked_mojo = linked
    res.content_hash = compute_fnv1a_64_hex(res.linked_mojo)
    res.ok = True
    return res^


# ============================================================================
# 4. Incremental Content-Hash Cache Builder
# ============================================================================


def compile_shader_bundle_incremental(
    entry_path: String, out_dir: String, opt_level: Int = 3
) -> IncrementalBuildResult:
    """Links, caches by FNV-1a 64-bit content hash, and builds `.wgsl`, `.spv`, `.layout.json`, `.bindings.ts`, `.hash`."""
    var res = IncrementalBuildResult()

    if file_size(entry_path) < 0:
        res.error = "Entry shader file not found: `" + entry_path + "`"
        return res^

    var entry_raw = read_bytes(entry_path)
    var entry_src = _bytes_to_string(entry_raw)
    var search_dir = parent_directory(entry_path)
    var stem = _path_stem(entry_path)
    if stem.byte_length() == 0:
        stem = String("shader")

    # Step 1: Link multi-file shader modules & tree-shake unused symbols
    var linked = link_mojo_shader_modules(entry_src, search_dir)
    if not linked.ok:
        res.error = (
            linked.errors[0]
            if len(linked.errors) > 0
            else String("Shader linking failed")
        )
        return res^

    res.content_hash = linked.content_hash

    var wgsl_path = _join_path(out_dir, stem + ".wgsl")
    var spv_path = _join_path(out_dir, stem + ".spv")
    var layout_path = _join_path(out_dir, stem + ".layout.json")
    var ts_path = _join_path(out_dir, stem + ".bindings.ts")
    var hash_path = _join_path(out_dir, stem + ".hash")

    # Step 2: Incremental cache check — hit if `.hash` matches `content_hash` AND `.wgsl` exists
    if file_size(hash_path) > 0 and file_size(wgsl_path) > 0:
        var cached_hash = _strip(_bytes_to_string(read_bytes(hash_path)))
        if cached_hash == linked.content_hash:
            res.ok = True
            res.cache_hit = True
            res.wgsl_bytes = max(0, file_size(wgsl_path))
            res.spv_bytes = max(0, file_size(spv_path))
            res.ts_bytes = max(0, file_size(ts_path))
            return res^

    # Step 3: Cache miss — compile linked Mojo shader to WGSL
    var comp = compile_mojo_shader_to_wgsl(linked.linked_mojo, opt_level)
    if not comp.ok:
        res.error = (
            "WGSL compile failed: " + comp.errors[0]
            if len(comp.errors) > 0
            else String("WGSL compile failed (no entry points)")
        )
        return res^

    # Step 4: Full-body SPIR-V 1.5 cross-target parity verification
    var parity = verify_wgsl_spirv_cross_target_parity(
        comp.entry_points,
        comp.uniforms_emitted,
        comp.ok,
        comp.primary_uniform_bytes,
        comp.uses_texture_sampler,
        comp.uses_workgroup_mem,
        comp.wgsl,
    )
    if not parity.parity_ok:
        res.error = "SPIR-V parity failed: " + parity.spirv_error
        return res^

    # Step 5: Generate TypeScript host bindings
    var ts_code = generate_ts_host_bindings(comp.bind_group_json, stem)

    # Step 6: Ensure output directory exists and write all bundle artifacts
    if out_dir.byte_length() > 0:
        _ = make_dirs(out_dir)

    var written_pair = write_shader_bundle_files(
        wgsl_path, layout_path, comp.wgsl, comp.bind_group_json
    )
    if not written_pair[0] or not written_pair[1]:
        res.error = "Failed to write WGSL/layout bundle files under `" + out_dir + "`"
        return res^

    var spv_written = write_spirv_binary_file(spv_path, parity.primary_spirv_words)
    if not spv_written:
        res.error = "Failed to write SPIR-V binary `" + spv_path + "`"
        return res^

    var ts_bytes = _string_to_bytes(ts_code)
    if not write_bytes(ts_path, ts_bytes):
        res.error = "Failed to write TypeScript host bindings `" + ts_path + "`"
        return res^

    # Write `.hash` last so incomplete builds never poison the incremental cache
    var hash_bytes = _string_to_bytes(linked.content_hash + "\n")
    if not write_bytes(hash_path, hash_bytes):
        res.error = "Failed to write content hash file `" + hash_path + "`"
        return res^

    res.ok = True
    res.cache_hit = False
    res.wgsl_bytes = comp.wgsl.byte_length()
    res.spv_bytes = len(parity.primary_spirv_words) * 4
    res.ts_bytes = ts_code.byte_length()
    return res^


# ============================================================================
# 5. Native Linux `inotify` Hot-Reload Shader Watch Daemon
# ============================================================================


comptime _IN_MODIFY: UInt32 = 0x00000002
comptime _IN_CLOSE_WRITE: UInt32 = 0x00000008
comptime _IN_MOVED_TO: UInt32 = 0x00000080
comptime _IN_CREATE: UInt32 = 0x00000100
comptime _IN_WATCH_MASK: UInt32 = _IN_CLOSE_WRITE | _IN_MODIFY | _IN_MOVED_TO | _IN_CREATE  # 0x18A
comptime _IN_NONBLOCK: Int32 = 0x800
comptime _POLLIN: UInt8 = 1


def _list_mojo_files_in_dir(dir_path: String) -> List[String]:
    """Lists all `*.mojo` regular file paths inside `dir_path` (sorted bytewise via `list_directory`)."""
    var out = List[String]()
    if dir_path.byte_length() == 0:
        return out^
    var entries = list_directory(dir_path)
    for i in range(len(entries)):
        var name = entries[i]
        if not name.endswith(".mojo"):
            continue
        var full = _join_path(dir_path, name)
        if is_directory(full):
            continue
        out.append(full)
    return out^


def _is_shader_entry_source(src: String) -> Bool:
    """Returns True if `src` contains a `@vertex`, `@fragment`, or `@compute` shader entry decorator."""
    var lines = _split_lines(src)
    for i in range(len(lines)):
        var trimmed = _strip(_strip_inline_comment(lines[i]))
        if (
            trimmed.startswith("@vertex")
            or trimmed.startswith("@fragment")
            or trimmed.startswith("@compute")
        ):
            return True
    return False


def watch_shader_directory_inotify(
    watch_dir: String,
    out_dir: String,
    opt_level: Int = 3,
    max_events: Int = 1,
    timeout_ms: Int = 250,
) -> WatchSessionReport:
    """Watches `watch_dir` via native Linux `inotify` + `poll`, performing incremental shader bundle rebuilds."""
    var rep = WatchSessionReport()
    rep.watch_dir = watch_dir
    rep.out_dir = out_dir

    if watch_dir.byte_length() == 0 or not is_directory(watch_dir):
        rep.error = "Watch directory not found: `" + watch_dir + "`"
        return rep^

    if out_dir.byte_length() > 0:
        _ = make_dirs(out_dir)

    # Step 1: Initial scan & incremental build of all entry shaders in watch_dir
    var initial_files = _list_mojo_files_in_dir(watch_dir)
    var build_failed = False
    for i in range(len(initial_files)):
        var fpath = initial_files[i]
        var fsrc = _bytes_to_string(read_bytes(fpath))
        if not _is_shader_entry_source(fsrc):
            continue
        rep.shaders_scanned += 1
        var b = compile_shader_bundle_incremental(fpath, out_dir, opt_level)
        if not b.ok:
            build_failed = True
            if rep.error.byte_length() == 0:
                rep.error = fpath + ": " + b.error
        elif b.cache_hit:
            rep.cache_hits += 1
        else:
            rep.initial_built += 1

    # Step 2: Initialize real Linux inotify_init1(IN_NONBLOCK) + inotify_add_watch
    var fd: Int32
    comptime if CompilationTarget.is_linux():
        fd = external_call["inotify_init1", Int32](_IN_NONBLOCK)
        if fd >= Int32(0):
            var dir_copy = watch_dir
            var wd = external_call["inotify_add_watch", Int32](
                fd, dir_copy.as_c_string_span(), _IN_WATCH_MASK
            )
            _ = dir_copy^
            if wd >= Int32(0):
                rep.inotify_ok = True
            else:
                close_fd(Int(fd))
                fd = Int32(-1)
                if rep.error.byte_length() == 0:
                    rep.error = "inotify_add_watch failed for `" + watch_dir + "`"
        else:
            if rep.error.byte_length() == 0:
                rep.error = "inotify_init1 failed"
    else:
        fd = Int32(-1)
        if rep.error.byte_length() == 0:
            rep.error = "inotify watch is only supported on Linux"

    if not rep.inotify_ok or fd < Int32(0):
        rep.ok = False
        return rep^

    # Step 3: Bounded poll loop handling live inotify events and triggering incremental rebuilds
    comptime if CompilationTarget.is_linux():
        var pfd = List[UInt8](length=8, fill=0)
        var fd_u32 = UInt32(Int(fd))
        pfd[0] = UInt8(fd_u32 & 0xFF)
        pfd[1] = UInt8((fd_u32 >> 8) & 0xFF)
        pfd[2] = UInt8((fd_u32 >> 16) & 0xFF)
        pfd[3] = UInt8((fd_u32 >> 24) & 0xFF)
        pfd[4] = _POLLIN
        pfd[5] = UInt8(0)
        var ev_buf = List[UInt8](length=4096, fill=0)

        while True:
            if max_events > 0 and rep.events_handled >= max_events:
                break

            pfd[6] = UInt8(0)
            pfd[7] = UInt8(0)
            var prc = external_call["poll", Int32](
                pfd.unsafe_ptr(), UInt64(1), Int32(timeout_ms)
            )
            if prc <= Int32(0):
                if max_events > 0 or prc < Int32(0):
                    break
                continue

            # Drain pending inotify_event structs from fd
            var bytes_read = 0
            while True:
                var n = Int(
                    external_call["read", Int64](
                        fd, ev_buf.unsafe_ptr(), Int64(4096)
                    )
                )
                if n <= 0:
                    break
                bytes_read += n

            # Coalesce rapid O_TRUNC + write + close bursts (up to 5 x 10ms) so reads see complete file contents
            var coalesce_iters = 0
            while coalesce_iters < 5:
                pfd[6] = UInt8(0)
                pfd[7] = UInt8(0)
                var more = external_call["poll", Int32](
                    pfd.unsafe_ptr(), UInt64(1), Int32(10)
                )
                if more <= Int32(0):
                    break
                var extra_read = 0
                while True:
                    var n = Int(
                        external_call["read", Int64](
                            fd, ev_buf.unsafe_ptr(), Int64(4096)
                        )
                    )
                    if n <= 0:
                        break
                    extra_read += n
                if extra_read <= 0:
                    break
                bytes_read += extra_read
                coalesce_iters += 1

            if bytes_read <= 0:
                if max_events > 0:
                    break
                continue

            rep.events_handled += 1

            # Re-scan all entry shaders in watch_dir & incrementally rebuild affected bundles
            var cur_files = _list_mojo_files_in_dir(watch_dir)
            var round_failed = False
            var round_error = String("")
            var round_scanned = 0
            for fi in range(len(cur_files)):
                var fpath = cur_files[fi]
                var fsrc = _bytes_to_string(read_bytes(fpath))
                if not _is_shader_entry_source(fsrc):
                    continue
                round_scanned += 1
                var b = compile_shader_bundle_incremental(fpath, out_dir, opt_level)
                if not b.ok:
                    round_failed = True
                    if round_error.byte_length() == 0:
                        round_error = fpath + ": " + b.error
                elif b.cache_hit:
                    rep.cache_hits += 1
                else:
                    rep.rebuilds += 1

            if round_scanned > rep.shaders_scanned:
                rep.shaders_scanned = round_scanned
            build_failed = round_failed
            if round_failed:
                rep.error = round_error
            else:
                rep.error = String("")

        _ = ev_buf^
        _ = pfd^
        close_fd(Int(fd))

    rep.ok = rep.inotify_ok and not build_failed
    return rep^


def _watch_json_bool(v: Bool) -> String:
    return String("true") if v else String("false")


def _watch_json_escape(s: String) -> String:
    var b = s.as_bytes()
    var out = String("")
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
    return out


def format_watch_report_json(r: WatchSessionReport) -> String:
    """Formats a `WatchSessionReport` as JSON fields for CLI/MCP watch mode responses."""
    var err_count = 0 if r.ok else 1
    return (
        String('"inotify_ok": ')
        + _watch_json_bool(r.inotify_ok)
        + ', "watch_dir": "'
        + _watch_json_escape(r.watch_dir)
        + '", "out_dir": "'
        + _watch_json_escape(r.out_dir)
        + '", "shaders_scanned": '
        + String(r.shaders_scanned)
        + ', "initial_built": '
        + String(r.initial_built)
        + ', "cache_hits": '
        + String(r.cache_hits)
        + ', "events_handled": '
        + String(r.events_handled)
        + ', "rebuilds": '
        + String(r.rebuilds)
        + ', "error": "'
        + _watch_json_escape(r.error)
        + '", "errors": '
        + String(err_count)
        + ', "ok": '
        + _watch_json_bool(r.ok)
    )
