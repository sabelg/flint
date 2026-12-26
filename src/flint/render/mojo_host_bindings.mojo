"""Flint Pure-Mojo 1.3 Auto-Generated Typed Host Bindings (`.ts` & `.mojo`) (`flint.render.mojo_host_bindings`).

Parses WebGPU `bind_group_json` reflection metadata emitted by `flint.render.mojo_to_wgsl`
with a zero-dependency Pure-Mojo JSON parser, and emits:
  1. Strict, zero-dependency TypeScript host bindings (`generate_ts_host_bindings`):
     - `export const <STRUCT>_BYTE_SIZE` / `<STRUCT>_FLOAT_COUNT`
     - `export interface <Struct>Data`
     - `export function write<Struct>(out: Float32Array, data: <Struct>Data): Float32Array`
       writing every field at its exact `std140` float offset (with `DataView` for `i32`/`u32`/`bool`)
     - `export const <MODULE>_BIND_GROUP_LAYOUT_ENTRIES: GPUBindGroupLayoutEntry[]`
       covering `uniform`, `storage`, `texture`, `sampler`, and `storage_texture` bindings.
  2. Self-compilable Pure-Mojo 1.3 host bindings (`generate_mojo_host_bindings`):
     - `comptime <STRUCT>_BYTE_SIZE: Int` / `<STRUCT>_FLOAT_COUNT: Int`
     - `def pack_<struct_lower>(...) -> List[Float32]` writing every field at its exact `std140` float index
     - `comptime BINDING_<NAME>_GROUP: Int` / `BINDING_<NAME>_SLOT: Int`
  3. Disk writer (`write_host_binding_files`) via `flint.platform.os.write_bytes`.
"""

from std.collections import List
from flint.platform.os import write_bytes


@fieldwise_init
struct BindingFieldInfo(Copyable, Movable):
    """Reflected WGSL struct field layout entry parsed from `bind_group_json`."""

    var name: String
    var wgsl_type: String
    var offset: Int
    var size: Int
    var align: Int


struct BindingEntryInfo(Copyable, Movable):
    """Reflected `@group/@binding` resource entry parsed from `bind_group_json`."""

    var group: Int
    var binding: Int
    var name: String
    var space: String
    var wgsl_type: String
    var struct_size_bytes: Int
    var fields: List[BindingFieldInfo]

    def __init__(out self):
        self.group = 0
        self.binding = 0
        self.name = String("")
        self.space = String("")
        self.wgsl_type = String("")
        self.struct_size_bytes = 0
        self.fields = List[BindingFieldInfo]()

    def __init__(out self, *, copy: Self):
        self.group = copy.group
        self.binding = copy.binding
        self.name = copy.name
        self.space = copy.space
        self.wgsl_type = copy.wgsl_type
        self.struct_size_bytes = copy.struct_size_bytes
        self.fields = copy.fields.copy()


# ============================================================================
# Pure-Mojo Byte-Safe String & Identifier Helpers
# ============================================================================


def _is_ascii_upper(c: UInt8) -> Bool:
    return c >= UInt8(65) and c <= UInt8(90)


def _is_ascii_lower(c: UInt8) -> Bool:
    return c >= UInt8(97) and c <= UInt8(122)


def _is_ascii_digit(c: UInt8) -> Bool:
    return c >= UInt8(48) and c <= UInt8(57)


def _is_ident_char(c: UInt8) -> Bool:
    return _is_ascii_upper(c) or _is_ascii_lower(c) or _is_ascii_digit(c) or c == UInt8(95)


def _to_lower_char(c: UInt8) -> UInt8:
    if _is_ascii_upper(c):
        return c + UInt8(32)
    return c


def _to_upper_char(c: UInt8) -> UInt8:
    if _is_ascii_lower(c):
        return c - UInt8(32)
    return c


def _strip_ascii(s: String) -> String:
    var b = s.as_bytes()
    var lo = 0
    var hi = len(b)
    while lo < hi and (
        b[lo] == UInt8(32) or b[lo] == UInt8(9) or b[lo] == UInt8(10) or b[lo] == UInt8(13)
    ):
        lo += 1
    while hi > lo and (
        b[hi - 1] == UInt8(32)
        or b[hi - 1] == UInt8(9)
        or b[hi - 1] == UInt8(10)
        or b[hi - 1] == UInt8(13)
    ):
        hi -= 1
    var out = String("")
    for i in range(lo, hi):
        out += chr(Int(b[i]))
    return out


def _slice_bytes(s: String, start: Int, end: Int) -> String:
    var b = s.as_bytes()
    var hi = min(end, len(b))
    var out = String("")
    for i in range(max(0, start), hi):
        out += chr(Int(b[i]))
    return out


def _sanitize_ident(name: String, fallback: String) -> String:
    var b = name.as_bytes()
    var out = String("")
    for i in range(len(b)):
        var c = b[i]
        if _is_ident_char(c):
            out += chr(Int(c))
        else:
            out += "_"
    if out.byte_length() == 0:
        return fallback
    var ob = out.as_bytes()
    if _is_ascii_digit(ob[0]):
        return String("_") + out
    return out


def _to_snake_case(name: String, fallback: String) -> String:
    var b = name.as_bytes()
    var n = len(b)
    var out = String("")
    var last_was_underscore = True
    for i in range(n):
        var c = b[i]
        if not _is_ident_char(c) or c == UInt8(95):
            if not last_was_underscore:
                out += "_"
                last_was_underscore = True
            continue
        if _is_ascii_upper(c):
            var need_sep = False
            if i > 0 and not last_was_underscore:
                var prev = b[i - 1]
                if _is_ascii_lower(prev) or _is_ascii_digit(prev):
                    need_sep = True
                elif _is_ascii_upper(prev) and (i + 1 < n) and _is_ascii_lower(b[i + 1]):
                    need_sep = True
            if need_sep:
                out += "_"
            out += chr(Int(_to_lower_char(c)))
            last_was_underscore = False
        else:
            out += chr(Int(c))
            last_was_underscore = False
    while out.endswith("_") and out.byte_length() > 1:
        out = _slice_bytes(out, 0, out.byte_length() - 1)
    if out.byte_length() == 0 or out == "_":
        return fallback
    var ob = out.as_bytes()
    if _is_ascii_digit(ob[0]):
        return String("_") + out
    return out


def _to_upper_snake_case(name: String, fallback: String) -> String:
    var snake = _to_snake_case(name, fallback)
    var b = snake.as_bytes()
    var out = String("")
    for i in range(len(b)):
        out += chr(Int(_to_upper_char(b[i])))
    return out


def _mojo_safe_param_name(name: String) -> String:
    var clean = _sanitize_ident(name, String("field"))
    if (
        clean == "def"
        or clean == "var"
        or clean == "comptime"
        or clean == "struct"
        or clean == "in"
        or clean == "out"
        or clean == "mut"
        or clean == "ref"
        or clean == "return"
        or clean == "if"
        or clean == "else"
        or clean == "elif"
        or clean == "for"
        or clean == "while"
        or clean == "pass"
        or clean == "break"
        or clean == "continue"
        or clean == "import"
        or clean == "from"
        or clean == "as"
        or clean == "and"
        or clean == "or"
        or clean == "not"
        or clean == "True"
        or clean == "False"
        or clean == "None"
        or clean == "try"
        or clean == "except"
        or clean == "finally"
        or clean == "raise"
        or clean == "raises"
        or clean == "with"
        or clean == "owned"
        or clean == "borrowed"
        or clean == "inout"
        or clean == "alias"
        or clean == "fn"
        or clean == "let"
        or clean == "trait"
        or clean == "deinit"
        or clean == "self"
        or clean == "Self"
    ):
        return clean + "_"
    return clean


def _contains_str(items: List[String], target: String) -> Bool:
    for i in range(len(items)):
        if items[i] == target:
            return True
    return False


# ============================================================================
# 1. Zero-Dependency Pure-Mojo JSON Parser for `bind_group_json`
# ============================================================================


def _json_skip_ws(b: Span[UInt8, _], mut pos: Int):
    var n = len(b)
    while pos < n and (
        b[pos] == UInt8(32)
        or b[pos] == UInt8(9)
        or b[pos] == UInt8(10)
        or b[pos] == UInt8(13)
    ):
        pos += 1


def _json_parse_string(b: Span[UInt8, _], mut pos: Int) -> Tuple[Bool, String]:
    _json_skip_ws(b, pos)
    var n = len(b)
    if pos >= n or b[pos] != UInt8(34):  # '"'
        return (False, String(""))
    pos += 1
    var out = String("")
    while pos < n:
        var c = b[pos]
        if c == UInt8(34):  # closing '"'
            pos += 1
            return (True, out)
        if c == UInt8(92):  # '\'
            pos += 1
            if pos >= n:
                return (False, out)
            var esc = b[pos]
            if esc == UInt8(34):
                out += '"'
            elif esc == UInt8(92):
                out += "\\"
            elif esc == UInt8(47):
                out += "/"
            elif esc == UInt8(110):
                out += "\n"
            elif esc == UInt8(114):
                out += "\r"
            elif esc == UInt8(116):
                out += "\t"
            else:
                out += chr(Int(esc))
            pos += 1
        else:
            out += chr(Int(c))
            pos += 1
    return (False, out)


def _json_parse_int(b: Span[UInt8, _], mut pos: Int) -> Tuple[Bool, Int]:
    _json_skip_ws(b, pos)
    var n = len(b)
    if pos >= n:
        return (False, 0)
    var neg = False
    if b[pos] == UInt8(45):  # '-'
        neg = True
        pos += 1
    elif b[pos] == UInt8(43):  # '+'
        pos += 1
    var start = pos
    var val = 0
    while pos < n and _is_ascii_digit(b[pos]):
        val = val * 10 + Int(b[pos] - UInt8(48))
        pos += 1
    if pos == start:
        return (False, 0)
    # Consume any fractional/exponent tail safely if a float appears
    if pos < n and (b[pos] == UInt8(46) or b[pos] == UInt8(101) or b[pos] == UInt8(69)):
        while pos < n and (
            _is_ascii_digit(b[pos])
            or b[pos] == UInt8(46)
            or b[pos] == UInt8(101)
            or b[pos] == UInt8(69)
            or b[pos] == UInt8(43)
            or b[pos] == UInt8(45)
        ):
            pos += 1
    return (True, -val if neg else val)


def _json_skip_value(b: Span[UInt8, _], mut pos: Int, depth: Int):
    if depth > 64:
        return
    _json_skip_ws(b, pos)
    var n = len(b)
    if pos >= n:
        return
    var c = b[pos]
    if c == UInt8(34):  # string
        _ = _json_parse_string(b, pos)
        return
    if c == UInt8(123):  # '{'
        pos += 1
        _json_skip_ws(b, pos)
        if pos < n and b[pos] == UInt8(125):
            pos += 1
            return
        while pos < n:
            var k = _json_parse_string(b, pos)
            if not k[0]:
                break
            _json_skip_ws(b, pos)
            if pos < n and b[pos] == UInt8(58):  # ':'
                pos += 1
            _json_skip_value(b, pos, depth + 1)
            _json_skip_ws(b, pos)
            if pos < n and b[pos] == UInt8(44):  # ','
                pos += 1
                continue
            if pos < n and b[pos] == UInt8(125):  # '}'
                pos += 1
            break
        return
    if c == UInt8(91):  # '['
        pos += 1
        _json_skip_ws(b, pos)
        if pos < n and b[pos] == UInt8(93):
            pos += 1
            return
        while pos < n:
            _json_skip_value(b, pos, depth + 1)
            _json_skip_ws(b, pos)
            if pos < n and b[pos] == UInt8(44):  # ','
                pos += 1
                continue
            if pos < n and b[pos] == UInt8(93):  # ']'
                pos += 1
            break
        return
    # Number, boolean, or null literal
    while pos < n and (
        b[pos] != UInt8(44)
        and b[pos] != UInt8(125)
        and b[pos] != UInt8(93)
        and b[pos] != UInt8(32)
        and b[pos] != UInt8(9)
        and b[pos] != UInt8(10)
        and b[pos] != UInt8(13)
    ):
        pos += 1


def _json_parse_field_object(b: Span[UInt8, _], mut pos: Int) -> Tuple[Bool, BindingFieldInfo]:
    _json_skip_ws(b, pos)
    var n = len(b)
    var f = BindingFieldInfo(String(""), String(""), 0, 0, 0)
    if pos >= n or b[pos] != UInt8(123):  # '{'
        return (False, f^)
    pos += 1
    _json_skip_ws(b, pos)
    if pos < n and b[pos] == UInt8(125):
        pos += 1
        return (True, f^)
    while pos < n:
        var kp = _json_parse_string(b, pos)
        if not kp[0]:
            break
        var key = kp[1]
        _json_skip_ws(b, pos)
        if pos >= n or b[pos] != UInt8(58):
            break
        pos += 1
        if key == "name":
            var vp = _json_parse_string(b, pos)
            if vp[0]:
                f.name = vp[1]
        elif key == "type":
            var vp = _json_parse_string(b, pos)
            if vp[0]:
                f.wgsl_type = vp[1]
        elif key == "offset":
            var vp = _json_parse_int(b, pos)
            if vp[0]:
                f.offset = vp[1]
        elif key == "size":
            var vp = _json_parse_int(b, pos)
            if vp[0]:
                f.size = vp[1]
        elif key == "align":
            var vp = _json_parse_int(b, pos)
            if vp[0]:
                f.align = vp[1]
        else:
            _json_skip_value(b, pos, 1)
        _json_skip_ws(b, pos)
        if pos < n and b[pos] == UInt8(44):
            pos += 1
            continue
        if pos < n and b[pos] == UInt8(125):
            pos += 1
            return (True, f^)
        break
    return (False, f^)


def _json_parse_binding_object(b: Span[UInt8, _], mut pos: Int) -> Tuple[Bool, BindingEntryInfo]:
    _json_skip_ws(b, pos)
    var n = len(b)
    var entry = BindingEntryInfo()
    if pos >= n or b[pos] != UInt8(123):  # '{'
        return (False, entry^)
    pos += 1
    _json_skip_ws(b, pos)
    if pos < n and b[pos] == UInt8(125):
        pos += 1
        return (True, entry^)
    while pos < n:
        var kp = _json_parse_string(b, pos)
        if not kp[0]:
            break
        var key = kp[1]
        _json_skip_ws(b, pos)
        if pos >= n or b[pos] != UInt8(58):
            break
        pos += 1
        if key == "group":
            var vp = _json_parse_int(b, pos)
            if vp[0]:
                entry.group = vp[1]
        elif key == "binding":
            var vp = _json_parse_int(b, pos)
            if vp[0]:
                entry.binding = vp[1]
        elif key == "name":
            var vp = _json_parse_string(b, pos)
            if vp[0]:
                entry.name = vp[1]
        elif key == "space":
            var vp = _json_parse_string(b, pos)
            if vp[0]:
                entry.space = vp[1]
        elif key == "type":
            var vp = _json_parse_string(b, pos)
            if vp[0]:
                entry.wgsl_type = vp[1]
        elif key == "struct_size_bytes":
            var vp = _json_parse_int(b, pos)
            if vp[0]:
                entry.struct_size_bytes = vp[1]
        elif key == "fields":
            _json_skip_ws(b, pos)
            if pos < n and b[pos] == UInt8(91):  # '['
                pos += 1
                _json_skip_ws(b, pos)
                if pos < n and b[pos] == UInt8(93):
                    pos += 1
                else:
                    while pos < n:
                        var fp = _json_parse_field_object(b, pos)
                        if fp[0]:
                            entry.fields.append(fp[1].copy())
                        else:
                            break
                        _json_skip_ws(b, pos)
                        if pos < n and b[pos] == UInt8(44):
                            pos += 1
                            continue
                        if pos < n and b[pos] == UInt8(93):
                            pos += 1
                        break
            else:
                _json_skip_value(b, pos, 1)
        else:
            _json_skip_value(b, pos, 1)
        _json_skip_ws(b, pos)
        if pos < n and b[pos] == UInt8(44):
            pos += 1
            continue
        if pos < n and b[pos] == UInt8(125):
            pos += 1
            return (True, entry^)
        break
    return (False, entry^)


def parse_bind_group_json(bind_group_json: String) -> List[BindingEntryInfo]:
    """Parses `bind_group_json` emitted by `flint.render.mojo_to_wgsl` into structured binding entries."""
    var out = List[BindingEntryInfo]()
    var b = bind_group_json.as_bytes()
    var n = len(b)
    var pos = 0
    _json_skip_ws(b, pos)
    if pos >= n or b[pos] != UInt8(123):  # '{'
        return out^
    pos += 1
    _json_skip_ws(b, pos)
    if pos < n and b[pos] == UInt8(125):
        return out^
    while pos < n:
        var kp = _json_parse_string(b, pos)
        if not kp[0]:
            break
        var key = kp[1]
        _json_skip_ws(b, pos)
        if pos >= n or b[pos] != UInt8(58):
            break
        pos += 1
        if key == "bindings":
            _json_skip_ws(b, pos)
            if pos < n and b[pos] == UInt8(91):  # '['
                pos += 1
                _json_skip_ws(b, pos)
                if pos < n and b[pos] == UInt8(93):
                    pos += 1
                else:
                    while pos < n:
                        var ep = _json_parse_binding_object(b, pos)
                        if ep[0]:
                            out.append(ep[1].copy())
                        else:
                            break
                        _json_skip_ws(b, pos)
                        if pos < n and b[pos] == UInt8(44):
                            pos += 1
                            continue
                        if pos < n and b[pos] == UInt8(93):
                            pos += 1
                        break
            else:
                _json_skip_value(b, pos, 1)
        else:
            _json_skip_value(b, pos, 1)
        _json_skip_ws(b, pos)
        if pos < n and b[pos] == UInt8(44):
            pos += 1
            continue
        break
    return out^


# ============================================================================
# 2. TypeScript Host Binding Generator
# ============================================================================


def _ts_field_type(wgsl_ty: String) -> String:
    var t = _strip_ascii(wgsl_ty)
    if t == "f32" or t == "f16" or t == "i32" or t == "u32" or t == "atomic<u32>" or t == "atomic<i32>":
        return String("number")
    if t == "bool":
        return String("boolean | number")
    if t == "vec2<f32>" or t == "vec2<f16>" or t == "vec2<i32>" or t == "vec2<u32>":
        return String("[number, number] | Float32Array")
    if t == "vec3<f32>" or t == "vec3<f16>" or t == "vec3<i32>" or t == "vec3<u32>":
        return String("[number, number, number] | Float32Array")
    if t == "vec4<f32>" or t == "vec4<f16>" or t == "vec4<i32>" or t == "vec4<u32>":
        return String("[number, number, number, number] | Float32Array")
    if t == "mat2x2<f32>" or t == "mat3x3<f32>" or t == "mat4x4<f32>" or t.startswith("array<"):
        return String("readonly number[] | Float32Array")
    return String("number | Float32Array")


def _field_needs_int_bits(wgsl_ty: String) -> Bool:
    var t = _strip_ascii(wgsl_ty)
    return (
        t == "u32"
        or t == "i32"
        or t == "bool"
        or t == "atomic<u32>"
        or t == "atomic<i32>"
        or t == "vec2<u32>"
        or t == "vec3<u32>"
        or t == "vec4<u32>"
        or t == "vec2<i32>"
        or t == "vec3<i32>"
        or t == "vec4<i32>"
    )


def _emit_ts_field_write(f: BindingFieldInfo) -> String:
    var t = _strip_ascii(f.wgsl_type)
    var foff = f.offset // 4
    var boff = f.offset
    var fnm = f.name
    var out = String("")

    if t == "f32" or t == "f16":
        out += "  out[" + String(foff) + "] = data." + fnm + ";\n"
    elif t == "u32" or t == "atomic<u32>":
        out += "  _dv.setUint32(" + String(boff) + ", data." + fnm + " >>> 0, true);\n"
    elif t == "i32" or t == "atomic<i32>":
        out += "  _dv.setInt32(" + String(boff) + ", data." + fnm + " | 0, true);\n"
    elif t == "bool":
        out += "  _dv.setUint32(" + String(boff) + ", data." + fnm + " ? 1 : 0, true);\n"
    elif t == "vec2<f32>" or t == "vec2<f16>":
        out += "  out[" + String(foff) + "] = data." + fnm + "[0];\n"
        out += "  out[" + String(foff + 1) + "] = data." + fnm + "[1];\n"
    elif t == "vec3<f32>" or t == "vec3<f16>":
        out += "  out[" + String(foff) + "] = data." + fnm + "[0];\n"
        out += "  out[" + String(foff + 1) + "] = data." + fnm + "[1];\n"
        out += "  out[" + String(foff + 2) + "] = data." + fnm + "[2];\n"
    elif t == "vec4<f32>" or t == "vec4<f16>":
        out += "  out[" + String(foff) + "] = data." + fnm + "[0];\n"
        out += "  out[" + String(foff + 1) + "] = data." + fnm + "[1];\n"
        out += "  out[" + String(foff + 2) + "] = data." + fnm + "[2];\n"
        out += "  out[" + String(foff + 3) + "] = data." + fnm + "[3];\n"
    elif t == "vec2<u32>":
        out += "  _dv.setUint32(" + String(boff) + ", data." + fnm + "[0] >>> 0, true);\n"
        out += "  _dv.setUint32(" + String(boff + 4) + ", data." + fnm + "[1] >>> 0, true);\n"
    elif t == "vec3<u32>":
        out += "  _dv.setUint32(" + String(boff) + ", data." + fnm + "[0] >>> 0, true);\n"
        out += "  _dv.setUint32(" + String(boff + 4) + ", data." + fnm + "[1] >>> 0, true);\n"
        out += "  _dv.setUint32(" + String(boff + 8) + ", data." + fnm + "[2] >>> 0, true);\n"
    elif t == "vec4<u32>":
        out += "  _dv.setUint32(" + String(boff) + ", data." + fnm + "[0] >>> 0, true);\n"
        out += "  _dv.setUint32(" + String(boff + 4) + ", data." + fnm + "[1] >>> 0, true);\n"
        out += "  _dv.setUint32(" + String(boff + 8) + ", data." + fnm + "[2] >>> 0, true);\n"
        out += "  _dv.setUint32(" + String(boff + 12) + ", data." + fnm + "[3] >>> 0, true);\n"
    elif t == "vec2<i32>":
        out += "  _dv.setInt32(" + String(boff) + ", data." + fnm + "[0] | 0, true);\n"
        out += "  _dv.setInt32(" + String(boff + 4) + ", data." + fnm + "[1] | 0, true);\n"
    elif t == "vec3<i32>":
        out += "  _dv.setInt32(" + String(boff) + ", data." + fnm + "[0] | 0, true);\n"
        out += "  _dv.setInt32(" + String(boff + 4) + ", data." + fnm + "[1] | 0, true);\n"
        out += "  _dv.setInt32(" + String(boff + 8) + ", data." + fnm + "[2] | 0, true);\n"
    elif t == "vec4<i32>":
        out += "  _dv.setInt32(" + String(boff) + ", data." + fnm + "[0] | 0, true);\n"
        out += "  _dv.setInt32(" + String(boff + 4) + ", data." + fnm + "[1] | 0, true);\n"
        out += "  _dv.setInt32(" + String(boff + 8) + ", data." + fnm + "[2] | 0, true);\n"
        out += "  _dv.setInt32(" + String(boff + 12) + ", data." + fnm + "[3] | 0, true);\n"
    elif t == "mat3x3<f32>":
        out += "  if (data." + fnm + ".length === 9) {\n"
        out += "    out[" + String(foff) + "] = data." + fnm + "[0];\n"
        out += "    out[" + String(foff + 1) + "] = data." + fnm + "[1];\n"
        out += "    out[" + String(foff + 2) + "] = data." + fnm + "[2];\n"
        out += "    out[" + String(foff + 3) + "] = 0;\n"
        out += "    out[" + String(foff + 4) + "] = data." + fnm + "[3];\n"
        out += "    out[" + String(foff + 5) + "] = data." + fnm + "[4];\n"
        out += "    out[" + String(foff + 6) + "] = data." + fnm + "[5];\n"
        out += "    out[" + String(foff + 7) + "] = 0;\n"
        out += "    out[" + String(foff + 8) + "] = data." + fnm + "[6];\n"
        out += "    out[" + String(foff + 9) + "] = data." + fnm + "[7];\n"
        out += "    out[" + String(foff + 10) + "] = data." + fnm + "[8];\n"
        out += "    out[" + String(foff + 11) + "] = 0;\n"
        out += "  } else {\n"
        out += "    for (let i = 0; i < 12; i++) {\n"
        out += "      out[" + String(foff) + " + i] = data." + fnm + "[i] ?? 0;\n"
        out += "    }\n"
        out += "  }\n"
    elif t == "mat4x4<f32>":
        out += "  for (let i = 0; i < 16; i++) {\n"
        out += "    out[" + String(foff) + " + i] = data." + fnm + "[i] ?? 0;\n"
        out += "  }\n"
    elif t == "mat2x2<f32>":
        out += "  for (let i = 0; i < 4; i++) {\n"
        out += "    out[" + String(foff) + " + i] = data." + fnm + "[i] ?? 0;\n"
        out += "  }\n"
    else:
        var cnt = max(1, (f.size + 3) // 4)
        out += "  if (typeof data." + fnm + " === \"number\") {\n"
        out += "    out[" + String(foff) + "] = data." + fnm + ";\n"
        out += "  } else {\n"
        out += "    for (let i = 0; i < " + String(cnt) + "; i++) {\n"
        out += "      out[" + String(foff) + " + i] = data." + fnm + "[i] ?? 0;\n"
        out += "    }\n"
        out += "  }\n"
    return out


def _ts_texture_view_dim(wgsl_ty: String) -> String:
    if "cube_array" in wgsl_ty:
        return String("cube-array")
    if "cube" in wgsl_ty:
        return String("cube")
    if "2d_array" in wgsl_ty:
        return String("2d-array")
    if "3d" in wgsl_ty:
        return String("3d")
    if "1d" in wgsl_ty:
        return String("1d")
    return String("2d")


def _ts_storage_texture_format_access(wgsl_ty: String) -> Tuple[String, String]:
    var fmt = String("rgba8unorm")
    var acc = String("write-only")
    var lt = wgsl_ty.find("<").or_else(-1)
    var gt = wgsl_ty.find(">").or_else(-1)
    if lt >= 0 and gt > lt + 1:
        var inner = _slice_bytes(wgsl_ty, lt + 1, gt)
        var comma = inner.find(",").or_else(-1)
        if comma >= 0:
            var f_part = _strip_ascii(_slice_bytes(inner, 0, comma))
            var a_part = _strip_ascii(_slice_bytes(inner, comma + 1, inner.byte_length()))
            if f_part.byte_length() > 0:
                fmt = f_part
            if a_part == "read_write":
                acc = String("read-write")
            elif a_part == "read":
                acc = String("read-only")
            else:
                acc = String("write-only")
        else:
            var f_only = _strip_ascii(inner)
            if f_only.byte_length() > 0:
                fmt = f_only
    return (fmt, acc)


def _emit_ts_layout_entry(entry: BindingEntryInfo) -> String:
    var out = String("  {\n")
    out += (
        "    // @group("
        + String(entry.group)
        + ") @binding("
        + String(entry.binding)
        + ") "
        + entry.name
        + ": "
        + entry.wgsl_type
        + "\n"
    )
    out += "    binding: " + String(entry.binding) + ",\n"

    var sp = entry.space
    var ty = entry.wgsl_type
    var is_storage_tex = sp == "storage_texture" or ty.startswith("texture_storage_")

    if sp == "uniform":
        out += "    visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT | GPUShaderStage.COMPUTE,\n"
        if entry.struct_size_bytes > 0:
            out += (
                '    buffer: { type: "uniform", minBindingSize: '
                + String(entry.struct_size_bytes)
                + " },\n"
            )
        else:
            out += '    buffer: { type: "uniform" },\n'
    elif sp == "storage_read" or sp == "read-only-storage" or sp == "read_only_storage":
        out += "    visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT | GPUShaderStage.COMPUTE,\n"
        out += '    buffer: { type: "read-only-storage" },\n'
    elif sp == "storage" or sp == "storage_read_write":
        out += "    visibility: GPUShaderStage.FRAGMENT | GPUShaderStage.COMPUTE,\n"
        out += '    buffer: { type: "storage" },\n'
    elif is_storage_tex:
        var fa = _ts_storage_texture_format_access(ty)
        var vdim = _ts_texture_view_dim(ty)
        out += "    visibility: GPUShaderStage.FRAGMENT | GPUShaderStage.COMPUTE,\n"
        out += (
            '    storageTexture: { access: "'
            + fa[1]
            + '", format: "'
            + fa[0]
            + '", viewDimension: "'
            + vdim
            + '" },\n'
        )
    elif sp == "texture":
        var sample_ty = String("float")
        if "depth" in ty:
            sample_ty = String("depth")
        elif "<u32>" in ty:
            sample_ty = String("uint")
        elif "<i32>" in ty:
            sample_ty = String("sint")
        var vdim = _ts_texture_view_dim(ty)
        out += "    visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT | GPUShaderStage.COMPUTE,\n"
        out += (
            '    texture: { sampleType: "'
            + sample_ty
            + '", viewDimension: "'
            + vdim
            + '" },\n'
        )
    elif sp == "sampler":
        var samp_ty = String("comparison") if ty == "sampler_comparison" else String("filtering")
        out += "    visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT | GPUShaderStage.COMPUTE,\n"
        out += '    sampler: { type: "' + samp_ty + '" },\n'
    else:
        out += "    visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT | GPUShaderStage.COMPUTE,\n"
        out += '    buffer: { type: "uniform" },\n'

    out += "  },\n"
    return out


def generate_ts_host_bindings(
    bind_group_json: String, module_name: String = "FlintShader"
) -> String:
    """Generates strict, zero-dependency TypeScript WebGPU host bindings from `bind_group_json`."""
    var entries = parse_bind_group_json(bind_group_json)
    var mod_upper = _to_upper_snake_case(module_name, String("FLINT_SHADER"))

    var out = String("// Auto-generated by Flint Engine (`flint.render.mojo_host_bindings`).\n")
    out += "// Module: " + module_name + " — DO NOT EDIT BY HAND.\n\n"

    var emitted_structs = List[String]()
    for i in range(len(entries)):
        var e = entries[i].copy()
        if e.space != "uniform" or len(e.fields) == 0:
            continue
        var struct_ident = _sanitize_ident(e.wgsl_type, String("Uniforms"))
        if _contains_str(emitted_structs, struct_ident):
            continue
        emitted_structs.append(struct_ident)

        var struct_upper = _to_upper_snake_case(struct_ident, String("UNIFORMS"))
        var byte_size = e.struct_size_bytes
        if byte_size <= 0:
            for fi in range(len(e.fields)):
                var end_b = e.fields[fi].offset + e.fields[fi].size
                if end_b > byte_size:
                    byte_size = end_b
            byte_size = ((byte_size + 15) // 16) * 16
        var float_count = (byte_size + 3) // 4

        out += "export const " + struct_upper + "_BYTE_SIZE = " + String(byte_size) + ";\n"
        out += "export const " + struct_upper + "_FLOAT_COUNT = " + String(float_count) + ";\n\n"

        out += "export interface " + struct_ident + "Data {\n"
        for fi in range(len(e.fields)):
            var f = e.fields[fi].copy()
            out += "  " + f.name + ": " + _ts_field_type(f.wgsl_type) + ";\n"
        out += "}\n\n"

        var needs_dv = False
        for fi in range(len(e.fields)):
            if _field_needs_int_bits(e.fields[fi].wgsl_type):
                needs_dv = True
                break

        out += (
            "export function write"
            + struct_ident
            + "(out: Float32Array, data: "
            + struct_ident
            + "Data): Float32Array {\n"
        )
        if needs_dv:
            out += "  const _dv = new DataView(out.buffer, out.byteOffset, out.byteLength);\n"
        for fi in range(len(e.fields)):
            out += _emit_ts_field_write(e.fields[fi])
        out += "  return out;\n"
        out += "}\n\n"

    out += (
        "export const "
        + mod_upper
        + "_BIND_GROUP_LAYOUT_ENTRIES: GPUBindGroupLayoutEntry[] = [\n"
    )
    for i in range(len(entries)):
        out += _emit_ts_layout_entry(entries[i])
    out += "];\n"
    return out


# ============================================================================
# 3. Pure-Mojo 1.3 Host Binding Generator
# ============================================================================


def _mojo_field_type(wgsl_ty: String) -> String:
    var t = _strip_ascii(wgsl_ty)
    if t == "f32" or t == "f16":
        return String("Float32")
    if t == "i32" or t == "atomic<i32>":
        return String("Int32")
    if t == "u32" or t == "atomic<u32>":
        return String("UInt32")
    if t == "bool":
        return String("Bool")
    if t == "vec2<f32>" or t == "vec2<f16>":
        return String("Tuple[Float32, Float32]")
    if t == "vec3<f32>" or t == "vec3<f16>":
        return String("Tuple[Float32, Float32, Float32]")
    if t == "vec4<f32>" or t == "vec4<f16>":
        return String("Tuple[Float32, Float32, Float32, Float32]")
    if t == "vec2<i32>":
        return String("Tuple[Int32, Int32]")
    if t == "vec3<i32>":
        return String("Tuple[Int32, Int32, Int32]")
    if t == "vec4<i32>":
        return String("Tuple[Int32, Int32, Int32, Int32]")
    if t == "vec2<u32>":
        return String("Tuple[UInt32, UInt32]")
    if t == "vec3<u32>":
        return String("Tuple[UInt32, UInt32, UInt32]")
    if t == "vec4<u32>":
        return String("Tuple[UInt32, UInt32, UInt32, UInt32]")
    if t == "mat2x2<f32>" or t == "mat3x3<f32>" or t == "mat4x4<f32>" or t.startswith("array<"):
        return String("List[Float32]")
    return String("Float32")


def _emit_mojo_field_write(f: BindingFieldInfo, param_name: String) -> String:
    var t = _strip_ascii(f.wgsl_type)
    var foff = f.offset // 4
    var out = String("")

    if t == "f32" or t == "f16":
        out += "    _out_buf[" + String(foff) + "] = " + param_name + "\n"
    elif t == "i32" or t == "atomic<i32>" or t == "u32" or t == "atomic<u32>":
        out += "    _out_buf[" + String(foff) + "] = bitcast[DType.float32](" + param_name + ")\n"
    elif t == "bool":
        out += (
            "    _out_buf["
            + String(foff)
            + "] = bitcast[DType.float32](UInt32(1) if "
            + param_name
            + " else UInt32(0))\n"
        )
    elif t == "vec2<f32>" or t == "vec2<f16>":
        out += "    _out_buf[" + String(foff) + "] = " + param_name + "[0]\n"
        out += "    _out_buf[" + String(foff + 1) + "] = " + param_name + "[1]\n"
    elif t == "vec3<f32>" or t == "vec3<f16>":
        out += "    _out_buf[" + String(foff) + "] = " + param_name + "[0]\n"
        out += "    _out_buf[" + String(foff + 1) + "] = " + param_name + "[1]\n"
        out += "    _out_buf[" + String(foff + 2) + "] = " + param_name + "[2]\n"
    elif t == "vec4<f32>" or t == "vec4<f16>":
        out += "    _out_buf[" + String(foff) + "] = " + param_name + "[0]\n"
        out += "    _out_buf[" + String(foff + 1) + "] = " + param_name + "[1]\n"
        out += "    _out_buf[" + String(foff + 2) + "] = " + param_name + "[2]\n"
        out += "    _out_buf[" + String(foff + 3) + "] = " + param_name + "[3]\n"
    elif t == "vec2<i32>" or t == "vec2<u32>":
        out += "    _out_buf[" + String(foff) + "] = bitcast[DType.float32](" + param_name + "[0])\n"
        out += "    _out_buf[" + String(foff + 1) + "] = bitcast[DType.float32](" + param_name + "[1])\n"
    elif t == "vec3<i32>" or t == "vec3<u32>":
        out += "    _out_buf[" + String(foff) + "] = bitcast[DType.float32](" + param_name + "[0])\n"
        out += "    _out_buf[" + String(foff + 1) + "] = bitcast[DType.float32](" + param_name + "[1])\n"
        out += "    _out_buf[" + String(foff + 2) + "] = bitcast[DType.float32](" + param_name + "[2])\n"
    elif t == "vec4<i32>" or t == "vec4<u32>":
        out += "    _out_buf[" + String(foff) + "] = bitcast[DType.float32](" + param_name + "[0])\n"
        out += "    _out_buf[" + String(foff + 1) + "] = bitcast[DType.float32](" + param_name + "[1])\n"
        out += "    _out_buf[" + String(foff + 2) + "] = bitcast[DType.float32](" + param_name + "[2])\n"
        out += "    _out_buf[" + String(foff + 3) + "] = bitcast[DType.float32](" + param_name + "[3])\n"
    elif t == "mat3x3<f32>":
        out += "    if len(" + param_name + ") == 9:\n"
        out += "        _out_buf[" + String(foff) + "] = " + param_name + "[0]\n"
        out += "        _out_buf[" + String(foff + 1) + "] = " + param_name + "[1]\n"
        out += "        _out_buf[" + String(foff + 2) + "] = " + param_name + "[2]\n"
        out += "        _out_buf[" + String(foff + 4) + "] = " + param_name + "[3]\n"
        out += "        _out_buf[" + String(foff + 5) + "] = " + param_name + "[4]\n"
        out += "        _out_buf[" + String(foff + 6) + "] = " + param_name + "[5]\n"
        out += "        _out_buf[" + String(foff + 8) + "] = " + param_name + "[6]\n"
        out += "        _out_buf[" + String(foff + 9) + "] = " + param_name + "[7]\n"
        out += "        _out_buf[" + String(foff + 10) + "] = " + param_name + "[8]\n"
        out += "    else:\n"
        out += "        var _lim_" + param_name + " = min(len(" + param_name + "), 12)\n"
        out += "        for _i_" + param_name + " in range(_lim_" + param_name + "):\n"
        out += "            _out_buf[" + String(foff) + " + _i_" + param_name + "] = " + param_name + "[_i_" + param_name + "]\n"
    elif t == "mat4x4<f32>":
        out += "    var _lim_" + param_name + " = min(len(" + param_name + "), 16)\n"
        out += "    for _i_" + param_name + " in range(_lim_" + param_name + "):\n"
        out += "        _out_buf[" + String(foff) + " + _i_" + param_name + "] = " + param_name + "[_i_" + param_name + "]\n"
    elif t == "mat2x2<f32>":
        out += "    var _lim_" + param_name + " = min(len(" + param_name + "), 4)\n"
        out += "    for _i_" + param_name + " in range(_lim_" + param_name + "):\n"
        out += "        _out_buf[" + String(foff) + " + _i_" + param_name + "] = " + param_name + "[_i_" + param_name + "]\n"
    elif t.startswith("array<"):
        var cnt = max(1, (f.size + 3) // 4)
        out += "    var _lim_" + param_name + " = min(len(" + param_name + "), " + String(cnt) + ")\n"
        out += "    for _i_" + param_name + " in range(_lim_" + param_name + "):\n"
        out += "        _out_buf[" + String(foff) + " + _i_" + param_name + "] = " + param_name + "[_i_" + param_name + "]\n"
    else:
        out += "    _out_buf[" + String(foff) + "] = " + param_name + "\n"
    return out


def generate_mojo_host_bindings(
    bind_group_json: String, module_name: String = "flint_shader"
) -> String:
    """Generates self-compilable Pure-Mojo 1.3 (`--Werror` clean) host bindings from `bind_group_json`."""
    var entries = parse_bind_group_json(bind_group_json)

    var has_uniform_struct = False
    var needs_bitcast = False
    for i in range(len(entries)):
        if entries[i].space == "uniform" and len(entries[i].fields) > 0:
            has_uniform_struct = True
            for fi in range(len(entries[i].fields)):
                if _field_needs_int_bits(entries[i].fields[fi].wgsl_type):
                    needs_bitcast = True
                    break

    var out = String('"""Auto-generated Pure-Mojo 1.3 WebGPU host bindings for `') + module_name + '`."""\n\n'
    if has_uniform_struct:
        out += "from std.collections import List\n"
    if needs_bitcast:
        out += "from std.memory import bitcast\n"
    if has_uniform_struct or needs_bitcast:
        out += "\n"

    # Binding group & slot constants
    var emitted_bindings = List[String]()
    for i in range(len(entries)):
        var e = entries[i].copy()
        var b_upper = _to_upper_snake_case(e.name, String("BINDING"))
        if _contains_str(emitted_bindings, b_upper):
            continue
        emitted_bindings.append(b_upper)
        out += "comptime BINDING_" + b_upper + "_GROUP: Int = " + String(e.group) + "\n"
        out += "comptime BINDING_" + b_upper + "_SLOT: Int = " + String(e.binding) + "\n"

    if len(emitted_bindings) > 0 and has_uniform_struct:
        out += "\n"

    # Uniform struct constants and std140 packers
    var emitted_structs = List[String]()
    for i in range(len(entries)):
        var e = entries[i].copy()
        if e.space != "uniform" or len(e.fields) == 0:
            continue
        var struct_ident = _sanitize_ident(e.wgsl_type, String("Uniforms"))
        if _contains_str(emitted_structs, struct_ident):
            continue
        emitted_structs.append(struct_ident)

        var struct_upper = _to_upper_snake_case(struct_ident, String("UNIFORMS"))
        var struct_lower = _to_snake_case(struct_ident, String("uniforms"))
        var byte_size = e.struct_size_bytes
        if byte_size <= 0:
            for fi in range(len(e.fields)):
                var end_b = e.fields[fi].offset + e.fields[fi].size
                if end_b > byte_size:
                    byte_size = end_b
            byte_size = ((byte_size + 15) // 16) * 16
        var float_count = (byte_size + 3) // 4

        out += "comptime " + struct_upper + "_BYTE_SIZE: Int = " + String(byte_size) + "\n"
        out += "comptime " + struct_upper + "_FLOAT_COUNT: Int = " + String(float_count) + "\n\n\n"

        out += "def pack_" + struct_lower + "(\n"
        var param_names = List[String]()
        for fi in range(len(e.fields)):
            var f = e.fields[fi].copy()
            var pname = _mojo_safe_param_name(f.name)
            param_names.append(pname)
            out += "    " + pname + ": " + _mojo_field_type(f.wgsl_type) + ",\n"
        out += ") -> List[Float32]:\n"
        out += (
            '    """Packs `'
            + struct_ident
            + "` into a std140-aligned `List[Float32]` ("
            + String(byte_size)
            + " B / "
            + String(float_count)
            + ' floats)."""\n'
        )
        out += (
            "    var _out_buf = List[Float32](length="
            + struct_upper
            + "_FLOAT_COUNT, fill=Float32(0.0))\n"
        )
        for fi in range(len(e.fields)):
            out += _emit_mojo_field_write(e.fields[fi], param_names[fi])
        out += "    return _out_buf^\n\n"

    return out


# ============================================================================
# 4. File Writer (`flint.platform.os.write_bytes`)
# ============================================================================


def _string_to_bytes(s: String) -> List[UInt8]:
    var sb = s.as_bytes()
    var out = List[UInt8](capacity=len(sb))
    for i in range(len(sb)):
        out.append(sb[i])
    return out^


def write_host_binding_files(
    ts_path: String, mojo_path: String, ts_code: String, mojo_code: String
) -> Tuple[Bool, Bool]:
    """Writes auto-generated TypeScript (`.ts`) and Pure-Mojo (`.mojo`) host bindings to disk."""
    var ts_written = False
    var mojo_written = False
    if ts_path.byte_length() > 0:
        var ts_bytes = _string_to_bytes(ts_code)
        ts_written = write_bytes(ts_path, ts_bytes)
    if mojo_path.byte_length() > 0:
        var mojo_bytes = _string_to_bytes(mojo_code)
        mojo_written = write_bytes(mojo_path, mojo_bytes)
    return (ts_written, mojo_written)
