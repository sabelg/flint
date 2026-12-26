"""JSON report of a Mojo to WGSL compile, for the studio page and `flint web build`."""

from std.collections import List
from flint.render.mojo_shader_linker import link_mojo_shader_modules
from flint.render.mojo_to_wgsl import MojoWgslCompileResult, compile_mojo_shader_to_wgsl


def _quote(mut out: List[UInt8], text: String):
    """Appends `text` as a JSON string."""
    out.append(34)
    for b in text.as_bytes():
        if b == 34 or b == 92:
            out.append(92)
            out.append(b)
        elif b == 10:
            out.append(92)
            out.append(110)
        elif b < 32:
            out.append(32)
        else:
            out.append(b)
    out.append(34)


def _raw(mut out: List[UInt8], text: String):
    for b in text.as_bytes():
        out.append(b)


def _list(mut out: List[UInt8], name: String, items: List[String]):
    _raw(out, ', "' + name + '": [')
    for i in range(len(items)):
        if i > 0:
            out.append(44)
        _quote(out, items[i])
    out.append(93)


def _entry_line(entry_lines: List[Int], line: Int) -> Int:
    """Editor line of a line in the linked source, 0 when it comes from a shader library."""
    if len(entry_lines) == 0:
        return line
    return entry_lines[line - 1] if line >= 1 and line <= len(entry_lines) else 0


def _in_editor_lines(message: String, entry_lines: List[Int]) -> String:
    """Changes the `Line N` that starts a message from the linked source to the editor's line."""
    if len(entry_lines) == 0 or not message.startswith("Line "):
        return message
    var b = message.as_bytes()
    var i = 5
    var line = 0
    while i < len(b) and b[i] >= 48 and b[i] <= 57:
        line = line * 10 + Int(b[i]) - 48
        i += 1
    var rest = String(unsafe_from_utf8=b[i : len(b)])
    var shown = _entry_line(entry_lines, line)
    return ("Line " + String(shown) if shown > 0 else String("Shader library")) + rest


def compile_report_json(source: String, level: Int, search_dir: String = "") -> List[UInt8]:
    """Links shader library imports, compiles, and returns UTF-8 JSON.

    `sourceMap` counts lines of the linked source. `entryLines` leads from there to lines of `source`
    and is empty when nothing was linked. Errors already name lines of `source`."""
    var linked = link_mojo_shader_modules(source, search_dir)
    var r = MojoWgslCompileResult()
    if linked.ok:
        r = compile_mojo_shader_to_wgsl(linked.linked_mojo, level)
    else:
        r.errors = linked.errors.copy()
    return _report(r, linked.entry_lines, linked.symbols_imported, linked.symbols_shaken)


def _report(r: MojoWgslCompileResult, entry_lines: List[Int], imported: Int, shaken: Int) -> List[UInt8]:
    var out = List[UInt8](capacity=r.wgsl.byte_length() * 2 + 4096)
    _raw(out, '{"ok": ' + (String("true") if r.ok else String("false")) + ', "wgsl": ')
    _quote(out, r.wgsl)
    var errors = List[String]()
    for e in r.errors:
        errors.append(_in_editor_lines(e, entry_lines))
    var warnings = List[String]()
    for w in r.warnings:
        warnings.append(_in_editor_lines(w, entry_lines))
    _list(out, "errors", errors)
    _list(out, "warnings", warnings)
    _list(out, "entries", r.entry_points)
    _raw(out, ', "layout": ' + r.bind_group_json)
    _raw(out, ', "aluUnopt": ' + String(r.est_alu_unopt) + ', "aluOpt": ' + String(r.est_alu_opt))
    _raw(out, ', "stats": {"licm": ' + String(r.licm_hoisted) + ', "cse": ' + String(r.ssa_gvn_rewritten))
    _raw(out, ', "tet": ' + String(r.tet_normals_rewritten))
    _raw(out, ', "pruned": ' + String(r.dead_branches_pruned + r.dead_fns_pruned + shaken))
    _raw(out, ', "deadConstsPruned": ' + String(r.dead_consts_pruned) + ', "strength": ' + String(r.strength_reductions))
    _raw(out, ', "fmaFused": ' + String(r.fma_fused) + ', "ssa": ' + String(r.ssa_dce_removed))
    _raw(out, ', "inlined": ' + String(r.inlined_calls + r.ssa_multi_inlined) + ', "unrolled": ' + String(r.unrolled_loops))
    _raw(out, ', "monomorphized": ' + String(r.generics_monomorphized) + ', "linkedImports": ' + String(imported) + "}")
    _raw(out, ', "sourceMap": ' + (r.source_map_json if r.source_map_json.byte_length() > 0 else String("null")))
    _raw(out, ', "entryLines": [')
    for i in range(len(entry_lines)):
        _raw(out, (String(",") if i > 0 else String("")) + String(entry_lines[i]))
    _raw(out, "]}")
    return out^
