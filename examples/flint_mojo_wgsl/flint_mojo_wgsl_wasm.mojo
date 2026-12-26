"""Browser entry points of the Mojo to WGSL compiler (built by `build_wasm.py`)."""

from std.collections import List
from flint.render.mojo_shader_bundle import compile_wgsl_body_to_spirv
from flint.render.mojo_shader_linker import link_mojo_shader_modules
from flint.render.mojo_to_wgsl import MojoWgslCompileResult, compile_mojo_shader_to_wgsl


def _read(address: Int32, size: Int32) -> String:
    if size <= 0:
        return String("")
    var p = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(address))
    return String(unsafe_from_utf8=Span(unsafe_ptr=p, length=Int(size)))


def _write(data: Span[UInt8, _], address: Int32, capacity: Int32) -> Int32:
    """Copies `data` out and returns its size. A size above `capacity` means nothing was copied."""
    if len(data) <= Int(capacity):
        var p = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(address))
        for i in range(len(data)):
            p[unsafe_offset=i] = data[i]
    return Int32(len(data))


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


@export("flint_wgsl_compile")
def flint_wgsl_compile(src: Int32, size: Int32, level: Int32, out_ptr: Int32, out_cap: Int32) abi("C") -> Int32:
    """Links shader library imports, compiles UTF-8 Mojo and writes a JSON report. Returns its byte count."""
    var linked = link_mojo_shader_modules(_read(src, size))
    var r: MojoWgslCompileResult
    if linked.ok:
        r = compile_mojo_shader_to_wgsl(linked.linked_mojo, Int(level))
    else:
        r = MojoWgslCompileResult()
        r.errors = linked.errors.copy()
    return _write(_report(r, linked.entry_lines, linked.symbols_imported, linked.symbols_shaken), out_ptr, out_cap)


@export("flint_wgsl_spirv")
def flint_wgsl_spirv(src: Int32, size: Int32, level: Int32, stage: Int32, out_ptr: Int32, out_cap: Int32) abi("C") -> Int32:
    """Compiles Mojo and lowers one stage (0 vertex, 1 fragment, 2 compute) to SPIR-V 1.5.

    Returns its byte count, 0 when the shader is refused or has no such stage."""
    var linked = link_mojo_shader_modules(_read(src, size))
    if not linked.ok:
        return 0
    var r = compile_mojo_shader_to_wgsl(linked.linked_mojo, Int(level))
    var name = String("vertex") if stage == 0 else String("fragment") if stage == 1 else String("compute")
    var found = False
    for e in r.entry_points:
        found = found or e.startswith(name + ":")
    if not r.ok or not found:
        return 0
    var lowered = compile_wgsl_body_to_spirv(
        name,
        r.wgsl,
        r.uniforms_emitted + r.storage_emitted,
        r.primary_uniform_bytes,
        r.uses_texture_sampler and stage == 1,
        r.uses_workgroup_mem,
    )
    var data = List[UInt8](capacity=len(lowered[0]) * 4)
    for word in lowered[0]:
        for shift in range(0, 32, 8):
            data.append(UInt8((word >> UInt32(shift)) & 0xFF))
    return _write(data, out_ptr, out_cap)
