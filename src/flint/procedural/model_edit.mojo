"""Scoped, source-preserving edits to declarations in an evaluated model recipe."""

from std.collections import Dict
from flint.assets.json import JsonDocument
from flint.assets.json_write import json_quote
from flint.procedural.model_assembly import _name, _tokens, is_model_assembly
from flint.procedural.model_profile import _integer
from flint.procedural.scalar_expr import _number, eval_scalar_expr


def _matches(kind: String, op: String) -> Bool:
    if kind == "placement":
        return op == "place"
    if kind == "pattern":
        return op == "linear" or op == "radial"
    return (
        (kind == "part" and op == "part")
        or (kind == "material" and op == "material")
        or (kind == "param" and op == "param")
        or (kind == "socket" and op == "socket")
        or (kind == "mate" and op == "mate")
    )


def _validate_decl_key(kind: String, key: String) raises:
    if kind == "socket" or kind == "mate":
        var dot = key.find(".").or_else(-1)
        if dot > 0 and dot + 1 < key.byte_length():
            _ = _name(String(key[byte=0:dot]))
            _ = _name(String(key[byte=dot + 1:key.byte_length()]))
            return
    _ = _name(key)


@fieldwise_init
struct ModelDeclaration(Movable):
    var words: List[String]
    var start: Int
    var line: String
    var evidence: String
    var body_end: Int
    var dependent_count: Int
    var placed_instances: Int

    def geometry_edit(self, source: String, body: String) raises -> String:
        if self.words[0] != "part" or self.body_end < 0 or not body or body.byte_length() > 65536:
            raise Error("geometry requires a part and 1..65536 bytes of generator source")
        var count = 0
        for raw in body.split("\n"):
            var w = _tokens(String(raw))
            if not w:
                continue
            if (w[0] != "lathe" and w[0] != "extrude" and w[0] != "sweep"
                and w[0] != "box" and w[0] != "round_box" and w[0] != "sphere"
                and w[0] != "torus" and w[0] != "cylinder" and w[0] != "add"
                and w[0] != "cut" and w[0] != "intersect"):
                raise Error("geometry accepts only profile or solid modeling operations")
            count += 1
        if count == 0:
            raise Error("empty geometry")
        var start = self.start + self.line.byte_length() + 1
        var kept = List[String]()
        for raw in String(source[byte=start:self.body_end]).split("\n"):
            var w = _tokens(String(raw))
            if w and (w[0] == "bore" or w[0] == "dial_print"):
                kept.append(String(raw))
        var replacement = String(body.strip()) + "\n"
        if kept:
            replacement += "\n".join(kept) + "\n"
        return String(source[byte=0:start]) + replacement + String(source[byte=self.body_end:])

    def edit(self, field: String, doc: JsonDocument, value: Int) raises -> String:
        # The caller replaces just this line. Keep unrelated tokens, indentation and comments intact.
        ref w = self.words
        var op = w[0]
        var first = -1
        var width = 1
        var keyword = String("")
        var numeric = True
        var integer = False
        var scan = 0
        # Direct `param` declaration edit: `param NAME = EXPR [# comment]`
        if op == "param" and (field == "value" or field == "expression"):
            if value < 0:
                raise Error("expected a value matching field " + field)
            var expr_str: String
            if doc.nodes[value].kind == 2:
                expr_str = String(_number(String(doc.nodes[value].number)))
            elif doc.nodes[value].kind == 3:
                expr_str = String(doc.text(value).strip())
                if expr_str.byte_length() == 0:
                    raise Error("empty param expression")
            else:
                raise Error("expected a numeric or expression string value for param " + field)
            var eq = self.line.find("=").or_else(-1)
            if eq < 0:
                raise Error("malformed param declaration")
            var comment = self.line.find("#").or_else(-1)
            var tail = String(self.line[byte=comment:self.line.byte_length()]) if (comment >= 0 and comment > eq) else String("")
            var sp = " " if tail.byte_length() > 0 else ""
            return String(self.line[byte=0:eq + 1]) + " " + expr_str + sp + tail

        if (op == "place" or op == "linear" or op == "radial") and (field == "position_m" or field == "rotation_deg"):
            width = 3
            keyword = "at" if field == "position_m" else "rotate"
            scan = 7 if op == "linear" else (5 if op == "radial" else 3)
        elif op == "part" and (field == "material" or field == "pivot_m" or field == "resolution" or field == "uv_scale" or field == "uv_offset"):
            keyword = "pivot" if field == "pivot_m" else field.copy()
            width = 3 if field == "pivot_m" else (2 if keyword.startswith("uv_") else 1)
            numeric = field != "material"
            integer = field == "resolution"
            scan = 2
        elif (op == "radial" or op == "linear") and field == "count":
            first = 3
            integer = True
        elif op == "radial" and field == "radius_m":
            first = 4
        elif op == "linear" and field == "step_m":
            first = 4
            width = 3
        elif op == "material" and (field == "color_linear" or field == "metallic" or field == "roughness"):
            first = 2 if field == "color_linear" else (5 if field == "metallic" else 6)
            width = 3 if field == "color_linear" else 1
        elif op == "socket" and (field == "origin_m" or field == "normal" or field == "tangent"):
            first = 3 if field == "origin_m" else (6 if field == "normal" else 9)
            width = 3
        elif op == "mate" and (field == "mode" or field == "offset_m"):
            first = 5 if field == "mode" else 6
            width = 1
            numeric = field == "offset_m" and value >= 0 and doc.nodes[value].kind == 2
        else:
            raise Error("unsupported field for " + op + ": " + field)
        if keyword:
            while scan < len(w):
                if w[scan] == keyword:
                    first = scan + 1
                    break
                scan += 4 if w[scan] == "at" or w[scan] == "rotate" or w[scan] == "pivot" else (3 if w[scan].startswith("uv_") else 2)
        if value < 0 or (width > 1 and doc.array_size(value) != width):
            raise Error("expected a value matching field " + field)
        var values = List[String]()
        for i in range(width):
            var node = doc.at(value, i) if width > 1 else value
            if not numeric:
                var txt = _name(doc.text(node))
                if op == "mate" and field == "mode":
                    if txt != "flush" and txt != "clearance" and txt != "socket":
                        raise Error("mate mode must be flush, clearance, or socket")
                values.append(txt)
            elif doc.nodes[node].kind != 2:
                raise Error("expected a numeric value for " + field)
            elif integer:
                var num = doc.nodes[node].number
                if num < 1 or num > 2048 or Float64(Int(num)) != num:
                    raise Error("expected a positive integer in range")
                values.append(String(Int(num)))
            else:
                values.append(String(_number(String(doc.nodes[node].number))))
        var ends = List[Int]()
        var starts = List[Int]()
        var pos = 0
        for word in w:
            var begin = self.line.find(word, pos).or_else(-1)
            if begin < 0:
                raise Error("could not locate declaration token")
            starts.append(begin)
            pos = begin + word.byte_length()
            ends.append(pos)
        if first < 0:
            return String(self.line[byte=0:pos]) + " " + keyword + " " + " ".join(values) + String(self.line[byte=pos:])
        if op == "socket" and field == "tangent" and len(ends) == 9:
            return String(self.line[byte=0:pos]) + " " + " ".join(values) + String(self.line[byte=pos:])
        if op == "mate" and field == "offset_m" and len(ends) == 6:
            return String(self.line[byte=0:pos]) + " " + " ".join(values) + String(self.line[byte=pos:])
        if first + width > len(ends):
            raise Error("malformed declaration")
        var old_end = ends[first + width - 1]
        return String(self.line[byte=0:starts[first]]) + " ".join(values) + String(self.line[byte=old_end:])


def read_model_declaration(source: String, kind: String, key: String, offset: Int, read_member: Bool = False) raises -> ModelDeclaration:
    if not is_model_assembly(source):
        raise Error("named declarations require an assembly recipe")
    _validate_decl_key(kind, key)
    var pos = 0
    var start = -1
    var member = -1
    var line = String("")
    var words = List[String]()
    var uses = List[String]()
    var count = 0
    var placed_instances = 0
    var body = List[String]()
    var body_end = -1
    var in_part = False
    var params = Dict[String, Float32]()
    var has_param_val = False
    var param_val = Float32(0.0)
    for piece in source.split("\n"):
        var raw = String(piece)
        var w = _tokens(raw)
        var here = pos
        pos += raw.byte_length() + 1
        if not w:
            continue
        if in_part:
            if w[0] == "end":
                body_end = here
                in_part = False
            else:
                body.append(raw)
            continue
        if len(w) < 2:
            continue
        if w[0] == "param" and len(w) >= 4 and w[2] == "=":
            var eq = raw.find("=").or_else(-1)
            var cmt = raw.find("#").or_else(-1)
            var end_e = cmt if (cmt >= 0 and cmt > eq) else raw.byte_length()
            try:
                var pv = eval_scalar_expr(String(raw[byte=eq + 1:end_e]), params)
                params[w[1]] = pv
                if kind == "param" and w[1] == key:
                    has_param_val = True
                    param_val = pv
            except:
                pass
        if read_member and kind == "placement" and (w[0] == "linear" or w[0] == "radial") and len(w) >= 4:
            var prefix = w[1] + "_"
            if key.startswith(prefix):
                var suffix = String(key[byte=prefix.byte_length():])
                try:
                    var index = _integer(suffix, 0, 2047)
                    if String(index) == suffix and index < _integer(w[3], 1, 2048):
                        member = index
                        start = here
                        line = raw
                        words = w.copy()
                except:
                    pass
        var matched = False
        if _matches(kind, w[0]):
            if kind == "socket" and len(w) >= 3:
                matched = (w[1] + "." + w[2]) == key or w[2] == key
            elif kind == "mate" and len(w) >= 5:
                matched = (w[1] + "." + w[3]) == key or w[3] == key
            else:
                matched = w[1] == key
        if matched:
            start = here
            line = raw
            words = w.copy()
            in_part = kind == "part"
        var linked = False
        if w[0] == "place" or w[0] == "linear" or w[0] == "radial":
            if len(w) < 3:
                raise Error("malformed placement")
            linked = kind == "part" and w[2] == key
            var i = 7 if w[0] == "linear" else (5 if w[0] == "radial" else 3)
            while i < len(w):
                if w[i] == "parent" and kind == "placement" and i + 1 < len(w) and w[i + 1] == key:
                    linked = True
                i += 2 if w[i] == "parent" else 4
        elif w[0] == "part" and kind == "material":
            var i = 2
            while i < len(w):
                if w[i] == "material" and i + 1 < len(w) and w[i + 1] == key:
                    linked = True
                i += 4 if w[i] == "pivot" else (3 if w[i].startswith("uv_") else 2)
        elif w[0] == "socket" and kind == "part" and len(w) >= 3:
            linked = w[1] == key
        elif w[0] == "mate" and len(w) >= 6:
            if kind == "placement":
                linked = w[1] == key or w[3] == key
            elif kind == "param" and len(w) == 7:
                linked = w[6] == key
        if kind == "param" and not matched and (w[0] == "param" or w[0] == "socket" or w[0] == "place" or w[0] == "linear" or w[0] == "radial"):
            for ti in range(2, len(w)):
                if w[ti] == key:
                    linked = True
                    break
        if linked:
            if kind == "part" and (w[0] == "place" or w[0] == "linear" or w[0] == "radial"):
                if w[0] != "place" and len(w) < 4:
                    raise Error("malformed pattern count")
                placed_instances += 1 if w[0] == "place" else _integer(w[3], 1, 2048)
            if count >= offset and count - offset < 16:
                uses.append(json_quote(w[1]))
            count += 1
    if start < 0:
        raise Error("unknown " + kind + " declaration: " + key)
    var evidence = ',"declaration":' + json_quote(line) + ',"dependent_declarations":[' + ",".join(uses) + '],"dependent_count":' + String(count)
    if has_param_val:
        evidence += ',"evaluated_value":' + String(param_val)
    if member >= 0:
        evidence += ',"pattern":' + json_quote(words[1]) + ',"member_index":' + String(member)
    if kind == "pattern":
        var members = List[String]()
        var n = _integer(words[3], 1, 2048)
        for index in range(offset, min(n, offset + 16)):
            members.append(json_quote(key + "_" + String(index)))
        evidence += ',"members":[' + ",".join(members) + '],"member_count":' + String(n)
    if kind == "part":
        evidence += ',"geometry_source":' + json_quote("\n".join(body))
    return ModelDeclaration(words^, start, line^, evidence^, body_end, count, placed_instances)
