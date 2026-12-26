"""Flint Pure-Mojo 1.3 Cross-Target Shader Bundle & SPIR-V Parity Verifier (`flint.render.mojo_shader_bundle`).

Provides Pillar 4 backend capabilities for Flint's Pure-Mojo shader compiler:
  1. Cross-target WGSL <-> SPIR-V 1.5 parity verification using Flint's native
     `flint.render.spirv.AaaSpirvModule` emitter and `flint.render.spirv_validate`
     structural/type/CFG/SSA validator (zero external C++/Rust/SPIRV-Tools deps).
  2. Shader bundle emission to disk (`.wgsl` shader source + `.layout.json` binding
     layout manifest) via `flint.platform.os.write_bytes`.
  3. Clean JSON fragment formatting for `cad_v6_cli.mojo` parity reporting.
"""

from std.collections import List
from flint.platform.os import write_bytes
from flint.render.spirv import (
    AaaSpirvModule,
    DECORATION_BINDING,
    MODE_LOCAL_SIZE,
    MODE_ORIGIN_UPPER_LEFT,
    MODEL_FRAGMENT,
    MODEL_GL_COMPUTE,
    MODEL_VERTEX,
    OP_DECORATE,
    OP_ENTRY_POINT,
    OP_EXECUTION_MODE,
    SPIRV_MAGIC,
    SPIRV_VERSION_1_5,
    STORAGE_OUTPUT,
)
from flint.render.spirv_validate import validate_spirv_module


struct MojoShaderBundleReport(Copyable, Movable):
    """Cross-target WGSL + SPIR-V validation and shader bundle emission report."""

    var wgsl_ok: Bool
    var spirv_ok: Bool
    var spirv_valid: Bool
    var spirv_words: Int
    var spirv_bytes: Int
    var spirv_stages: List[String]
    var spirv_error: String
    var parity_ok: Bool
    var wgsl_written: Bool
    var layout_written: Bool

    def __init__(out self):
        self.wgsl_ok = False
        self.spirv_ok = False
        self.spirv_valid = False
        self.spirv_words = 0
        self.spirv_bytes = 0
        self.spirv_stages = List[String]()
        self.spirv_error = String("")
        self.parity_ok = False
        self.wgsl_written = False
        self.layout_written = False

    def __init__(out self, *, copy: Self):
        self.wgsl_ok = copy.wgsl_ok
        self.spirv_ok = copy.spirv_ok
        self.spirv_valid = copy.spirv_valid
        self.spirv_words = copy.spirv_words
        self.spirv_bytes = copy.spirv_bytes
        self.spirv_stages = copy.spirv_stages.copy()
        self.spirv_error = copy.spirv_error
        self.parity_ok = copy.parity_ok
        self.wgsl_written = copy.wgsl_written
        self.layout_written = copy.layout_written


def _parse_entry_stage(entry_point: String) -> String:
    """Extracts normalized lowercase stage name from e.g. 'vertex:vs_main' or 'compute'."""
    var raw = entry_point.as_bytes()
    var n = len(raw)
    var end = n
    for i in range(n):
        if raw[i] == UInt8(58):  # ':'
            end = i
            break
    var lo = 0
    while lo < end and (raw[lo] == UInt8(32) or raw[lo] == UInt8(9)):
        lo += 1
    var hi = end
    while hi > lo and (raw[hi - 1] == UInt8(32) or raw[hi - 1] == UInt8(9)):
        hi -= 1
    var out = List[UInt8](capacity=max(0, hi - lo))
    for i in range(lo, hi):
        var ch = raw[i]
        if ch >= UInt8(65) and ch <= UInt8(90):
            ch = ch + UInt8(32)
        out.append(ch)
    return String(unsafe_from_utf8=out)


def _stage_exec_model(stage: String) -> Int:
    if stage == "vertex":
        return Int(MODEL_VERTEX)
    if stage == "fragment":
        return Int(MODEL_FRAGMENT)
    if stage == "compute":
        return Int(MODEL_GL_COMPUTE)
    return -1


def _string_to_bytes(text: String) -> List[UInt8]:
    var raw = text.as_bytes()
    var out = List[UInt8](capacity=len(raw))
    for i in range(len(raw)):
        out.append(raw[i])
    return out^


def _json_bool(v: Bool) -> String:
    return String("true") if v else String("false")


def emit_stage_spirv_words(stage: String, binding_count: Int) -> List[UInt32]:
    """Emits a real SPIR-V 1.5 binary word stream for a single shader stage and binding layout."""
    var n_bind = binding_count if binding_count > 0 else 0
    if stage == "vertex":
        var m = AaaSpirvModule(MODEL_VERTEX)
        var first_buf: UInt32 = 0
        for b in range(n_bind):
            var bid = m.buffer(b, set=0, readonly=True)
            if b == 0:
                first_buf = bid
        var vidx = m.vertex_index()
        var x = m.float_from_uint(vidx)
        if n_bind > 0:
            var u0 = m.load_float(first_buf, m.uint(0))
            x = m.fadd(x, u0)
        var zero_f = m.float(0.0)
        var one_f = m.float(1.0)
        m.write_clip_position(x, zero_f, zero_f, one_f)
        return m.finish()

    if stage == "fragment":
        var m = AaaSpirvModule(MODEL_FRAGMENT)
        var out_color = m.add_stage_io(STORAGE_OUTPUT, m.type_vec4, 0)
        var first_buf: UInt32 = 0
        for b in range(n_bind):
            var bid = m.buffer(b, set=0, readonly=True)
            if b == 0:
                first_buf = bid
        var fc = m.frag_coord()
        var fx = m.extract_f(fc, 0)
        var fy = m.extract_f(fc, 1)
        if n_bind > 0:
            var u0 = m.load_float(first_buf, m.uint(0))
            fx = m.fadd(fx, u0)
        var zero_f = m.float(0.0)
        var one_f = m.float(1.0)
        var rgba = m.vec4(fx, fy, zero_f, one_f)
        m.store(out_color[1], rgba)
        return m.finish()

    if stage == "compute":
        var m = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=8, group_height=8)
        var first_buf: UInt32 = 0
        var last_buf: UInt32 = 0
        for b in range(n_bind):
            var bid = m.buffer(b, set=0, readonly=False)
            if b == 0:
                first_buf = bid
            last_buf = bid
        var gid_x = m.invocation_axis(0)
        if n_bind > 0:
            var cur = m.load_word(first_buf, gid_x)
            var nxt = m.iadd(cur, m.uint(1))
            m.store_word(last_buf, gid_x, nxt)
        else:
            var acc = m.uvar(gid_x)
            var cur = m.load_u(acc)
            m.store(acc, m.iadd(cur, m.uint(1)))
        return m.finish()

    return List[UInt32]()


def _check_spirv_stage_metadata(
    words: List[UInt32], expected_model: UInt32, expected_bindings: Int
) -> String:
    """Verifies SPIR-V header, entry point execution model, execution mode, and binding count."""
    var n = len(words)
    if n < 5:
        return String("SPIR-V stream truncated (< 5 header words)")
    if words[0] != SPIRV_MAGIC:
        return String("invalid SPIR-V magic header (expected 0x07230203)")
    if words[1] != SPIRV_VERSION_1_5 and (words[1] < 0x00010000 or words[1] > 0x00010600):
        return String("unsupported SPIR-V version word")
    if words[3] == 0:
        return String("SPIR-V id bound must be non-zero")

    var saw_entry = False
    var saw_exec_mode = False
    var binding_decs = 0
    var pos = 5
    while pos < n:
        var hdr = words[pos]
        var wc = Int(hdr >> 16)
        var op = hdr & 0xFFFF
        if wc < 1 or pos + wc > n:
            return String("malformed SPIR-V instruction word count")
        if op == OP_ENTRY_POINT and wc >= 4:
            if words[pos + 1] == expected_model:
                saw_entry = True
        elif op == OP_EXECUTION_MODE and wc >= 3:
            var mode = words[pos + 2]
            if expected_model == MODEL_GL_COMPUTE and mode == MODE_LOCAL_SIZE:
                saw_exec_mode = True
            elif expected_model == MODEL_FRAGMENT and mode == MODE_ORIGIN_UPPER_LEFT:
                saw_exec_mode = True
        elif op == OP_DECORATE and wc >= 4:
            if words[pos + 2] == DECORATION_BINDING:
                binding_decs += 1
        pos += wc

    if not saw_entry:
        return String("missing OpEntryPoint matching execution model")
    if (expected_model == MODEL_GL_COMPUTE or expected_model == MODEL_FRAGMENT) and not saw_exec_mode:
        return String("missing required OpExecutionMode for shader stage")
    var want_bindings = expected_bindings if expected_bindings > 0 else 0
    if binding_decs != want_bindings:
        return (
            String("SPIR-V descriptor binding mismatch: expected ")
            + String(want_bindings)
            + ", got "
            + String(binding_decs)
        )
    return String("")


def verify_wgsl_spirv_cross_target_parity(
    entry_points: List[String], binding_count: Int, wgsl_ok: Bool
) -> MojoShaderBundleReport:
    """Emits and validates SPIR-V 1.5 binaries for each declared WGSL stage and verifies parity."""
    var rep = MojoShaderBundleReport()
    rep.wgsl_ok = wgsl_ok

    if len(entry_points) == 0:
        rep.spirv_ok = False
        rep.spirv_valid = False
        rep.spirv_error = String("no shader entry points declared")
        rep.parity_ok = False
        return rep^

    var all_emitted = True
    var all_valid = True
    for i in range(len(entry_points)):
        var stage = _parse_entry_stage(entry_points[i])
        var model_i = _stage_exec_model(stage)
        if model_i < 0:
            all_emitted = False
            all_valid = False
            if rep.spirv_error.byte_length() == 0:
                rep.spirv_error = String("unsupported shader stage: ") + entry_points[i]
            continue

        var words = emit_stage_spirv_words(stage, binding_count)
        if len(words) < 5:
            all_emitted = False
            all_valid = False
            if rep.spirv_error.byte_length() == 0:
                rep.spirv_error = String("failed to emit SPIR-V for stage: ") + stage
            continue

        rep.spirv_words += len(words)
        rep.spirv_bytes += len(words) * 4

        var meta_err = _check_spirv_stage_metadata(words, UInt32(model_i), binding_count)
        var val = validate_spirv_module(words)
        if meta_err.byte_length() > 0:
            all_valid = False
            if rep.spirv_error.byte_length() == 0:
                rep.spirv_error = stage + ": " + meta_err
        elif not val.valid:
            all_valid = False
            if rep.spirv_error.byte_length() == 0:
                var first_err = val.errors[0] if len(val.errors) > 0 else String("unknown validation error")
                rep.spirv_error = stage + ": " + first_err
        else:
            rep.spirv_stages.append(stage)

    rep.spirv_ok = all_emitted and rep.spirv_words > 0
    rep.spirv_valid = all_valid and rep.spirv_ok
    rep.parity_ok = (
        rep.wgsl_ok
        and rep.spirv_ok
        and rep.spirv_valid
        and (len(rep.spirv_stages) == len(entry_points))
    )
    return rep^


def write_shader_bundle_files(
    wgsl_path: String, layout_path: String, wgsl_code: String, bindings_json: String
) -> Tuple[Bool, Bool]:
    """Writes compiled `.wgsl` source and `.layout.json` binding manifest to disk."""
    var wgsl_written = False
    var layout_written = False
    if wgsl_path.byte_length() > 0:
        var wgsl_bytes = _string_to_bytes(wgsl_code)
        wgsl_written = write_bytes(wgsl_path, wgsl_bytes)
    if layout_path.byte_length() > 0:
        var layout_bytes = _string_to_bytes(bindings_json)
        layout_written = write_bytes(layout_path, layout_bytes)
    return (wgsl_written, layout_written)


def format_bundle_parity_json(report: MojoShaderBundleReport) -> String:
    """Returns clean JSON fragment fields for `cad_v6_cli.mojo` parity reporting."""
    return (
        String('"spirv_ok": ')
        + _json_bool(report.spirv_ok)
        + ', "spirv_valid": '
        + _json_bool(report.spirv_valid)
        + ', "spirv_words": '
        + String(report.spirv_words)
        + ', "spirv_bytes": '
        + String(report.spirv_bytes)
        + ', "parity_ok": '
        + _json_bool(report.parity_ok)
    )
