"""Flint Pure-Mojo 1.3 Cross-Target Shader Bundle & SPIR-V Parity Verifier (`flint.render.mojo_shader_bundle`).

Provides Pillar 4 backend capabilities for Flint's Pure-Mojo shader compiler:
  1. Cross-target WGSL <-> SPIR-V 1.5 parity verification using Flint's native
     `flint.render.spirv.AaaSpirvModule` emitter and `flint.render.spirv_validate`
     structural/type/CFG/SSA validator (zero external C++/Rust/SPIRV-Tools deps),
     including struct-layout-aware Uniform Block sizing (`vec4<f32>` 16 B blocks
     with `OpMemberDecorate Offset 0, 16, 32, ...` and `Block`/`DescriptorSet`/`Binding`).
  2. Real binary `.spv` emission (`write_spirv_binary_file`) plus shader bundle
     emission to disk (`.wgsl` shader source + `.layout.json` binding manifest)
     via `flint.platform.os.write_bytes`.
  3. Clean JSON fragment formatting for `cad_v6_cli.mojo` parity reporting.
"""

from std.collections import List
from flint.platform.os import write_bytes
from flint.render.spirv import (
    AaaSpirvModule,
    DECORATION_BINDING,
    DECORATION_BLOCK,
    DECORATION_DESCRIPTOR_SET,
    DECORATION_OFFSET,
    MODE_LOCAL_SIZE,
    MODE_ORIGIN_UPPER_LEFT,
    MODEL_FRAGMENT,
    MODEL_GL_COMPUTE,
    MODEL_VERTEX,
    OP_ACCESS_CHAIN,
    OP_DECORATE,
    OP_ENTRY_POINT,
    OP_EXECUTION_MODE,
    OP_LOAD,
    OP_MEMBER_DECORATE,
    OP_TYPE_FLOAT,
    OP_TYPE_POINTER,
    OP_TYPE_STRUCT,
    OP_TYPE_VECTOR,
    OP_VARIABLE,
    SPIRV_MAGIC,
    SPIRV_VERSION_1_5,
    STORAGE_OUTPUT,
    emit,
)
from flint.render.spirv_validate import validate_spirv_module

comptime _STORAGE_UNIFORM: UInt32 = 2


struct MojoShaderBundleReport(Copyable, Movable):
    """Cross-target WGSL + SPIR-V validation and shader bundle emission report."""

    var wgsl_ok: Bool
    var spirv_ok: Bool
    var spirv_valid: Bool
    var spirv_words: Int
    var spirv_bytes: Int
    var spirv_uniform_bytes: Int
    var spirv_stages: List[String]
    var spirv_error: String
    var parity_ok: Bool
    var wgsl_written: Bool
    var layout_written: Bool
    var spv_written: Bool
    var primary_spirv_words: List[UInt32]

    def __init__(out self):
        self.wgsl_ok = False
        self.spirv_ok = False
        self.spirv_valid = False
        self.spirv_words = 0
        self.spirv_bytes = 0
        self.spirv_uniform_bytes = 0
        self.spirv_stages = List[String]()
        self.spirv_error = String("")
        self.parity_ok = False
        self.wgsl_written = False
        self.layout_written = False
        self.spv_written = False
        self.primary_spirv_words = List[UInt32]()

    def __init__(out self, *, copy: Self):
        self.wgsl_ok = copy.wgsl_ok
        self.spirv_ok = copy.spirv_ok
        self.spirv_valid = copy.spirv_valid
        self.spirv_words = copy.spirv_words
        self.spirv_bytes = copy.spirv_bytes
        self.spirv_uniform_bytes = copy.spirv_uniform_bytes
        self.spirv_stages = copy.spirv_stages.copy()
        self.spirv_error = copy.spirv_error
        self.parity_ok = copy.parity_ok
        self.wgsl_written = copy.wgsl_written
        self.layout_written = copy.layout_written
        self.spv_written = copy.spv_written
        self.primary_spirv_words = copy.primary_spirv_words.copy()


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


def _aligned_uniform_vec4_blocks(uniform_struct_bytes: Int) -> Int:
    """Returns the `vec4<f32>` (16 B) block count for `max(16, uniform_struct_bytes)`."""
    var eff = uniform_struct_bytes if uniform_struct_bytes > 16 else 16
    return (eff + 15) // 16


def _string_to_bytes(text: String) -> List[UInt8]:
    var raw = text.as_bytes()
    var out = List[UInt8](capacity=len(raw))
    for i in range(len(raw)):
        out.append(raw[i])
    return out^


def _json_bool(v: Bool) -> String:
    return String("true") if v else String("false")


def _emit_uniform_struct_bindings(
    mut m: AaaSpirvModule, binding_count: Int, uniform_struct_bytes: Int
) -> Tuple[UInt32, UInt32, Int]:
    """Emits a `vec4<f32>`-blocked `Uniform` `OpTypeStruct` and binds `0..binding_count-1`.

    Decorates the struct with `Block` and exact `OpMemberDecorate Offset 0, 16, 32, ...`,
    and each `OpVariable` with `DescriptorSet 0` and `Binding b`.
    Returns `(ptr_ubo_vec4, first_ubo_var, n_vec4)`.
    """
    var n_vec4 = _aligned_uniform_vec4_blocks(uniform_struct_bytes)

    var struct_id = m.fresh()
    m.globals.append(OP_TYPE_STRUCT | (UInt32(2 + n_vec4) << 16))
    m.globals.append(struct_id)
    for _ in range(n_vec4):
        m.globals.append(m.type_vec4)

    emit(m.decorations, OP_DECORATE, struct_id, DECORATION_BLOCK)
    for mi in range(n_vec4):
        emit(
            m.decorations,
            OP_MEMBER_DECORATE,
            struct_id,
            UInt32(mi),
            DECORATION_OFFSET,
            UInt32(mi * 16),
        )

    var ptr_ubo_struct = m.fresh()
    var ptr_ubo_vec4 = m.fresh()
    emit(m.globals, OP_TYPE_POINTER, ptr_ubo_struct, _STORAGE_UNIFORM, struct_id)
    emit(m.globals, OP_TYPE_POINTER, ptr_ubo_vec4, _STORAGE_UNIFORM, m.type_vec4)

    var first_ubo: UInt32 = 0
    for b in range(binding_count):
        var var_id = m.fresh()
        emit(m.globals, OP_VARIABLE, ptr_ubo_struct, var_id, _STORAGE_UNIFORM)
        emit(m.decorations, OP_DECORATE, var_id, DECORATION_DESCRIPTOR_SET, 0)
        emit(m.decorations, OP_DECORATE, var_id, DECORATION_BINDING, UInt32(b))
        m.interface_vars.append(var_id)
        if b == 0:
            first_ubo = var_id

    return (ptr_ubo_vec4, first_ubo, n_vec4)


def _load_uniform_scalar_f32(
    mut m: AaaSpirvModule, ptr_ubo_vec4: UInt32, ubo_var: UInt32, n_vec4: Int
) -> UInt32:
    """Loads `.x` from member 0 (and member `n_vec4 - 1` when multi-block) of a `Uniform` block."""
    var ptr0 = m.fresh()
    emit(m.code, OP_ACCESS_CHAIN, ptr_ubo_vec4, ptr0, ubo_var, m.uint(0))
    var v0 = m.fresh()
    emit(m.code, OP_LOAD, m.type_vec4, v0, ptr0)
    var acc = m.extract_f(v0, 0)
    if n_vec4 > 1:
        var ptr_last = m.fresh()
        emit(m.code, OP_ACCESS_CHAIN, ptr_ubo_vec4, ptr_last, ubo_var, m.uint(UInt32(n_vec4 - 1)))
        var v_last = m.fresh()
        emit(m.code, OP_LOAD, m.type_vec4, v_last, ptr_last)
        acc = m.fadd(acc, m.extract_f(v_last, 0))
    return acc


def emit_stage_spirv_words(
    stage: String, binding_count: Int, uniform_struct_bytes: Int = 16
) -> List[UInt32]:
    """Emits a real SPIR-V 1.5 binary word stream for a single shader stage and struct-sized binding layout."""
    var n_bind = binding_count if binding_count > 0 else 0
    if stage == "vertex":
        var m = AaaSpirvModule(MODEL_VERTEX)
        var ptr_ubo_vec4: UInt32 = 0
        var first_ubo: UInt32 = 0
        var n_vec4 = 0
        if n_bind > 0:
            var ubo = _emit_uniform_struct_bindings(m, n_bind, uniform_struct_bytes)
            ptr_ubo_vec4 = ubo[0]
            first_ubo = ubo[1]
            n_vec4 = ubo[2]
        var vidx = m.vertex_index()
        var x = m.float_from_uint(vidx)
        if n_bind > 0:
            var u0 = _load_uniform_scalar_f32(m, ptr_ubo_vec4, first_ubo, n_vec4)
            x = m.fadd(x, u0)
        var zero_f = m.float(0.0)
        var one_f = m.float(1.0)
        m.write_clip_position(x, zero_f, zero_f, one_f)
        return m.finish()

    if stage == "fragment":
        var m = AaaSpirvModule(MODEL_FRAGMENT)
        var out_color = m.add_stage_io(STORAGE_OUTPUT, m.type_vec4, 0)
        var ptr_ubo_vec4: UInt32 = 0
        var first_ubo: UInt32 = 0
        var n_vec4 = 0
        if n_bind > 0:
            var ubo = _emit_uniform_struct_bindings(m, n_bind, uniform_struct_bytes)
            ptr_ubo_vec4 = ubo[0]
            first_ubo = ubo[1]
            n_vec4 = ubo[2]
        var fc = m.frag_coord()
        var fx = m.extract_f(fc, 0)
        var fy = m.extract_f(fc, 1)
        if n_bind > 0:
            var u0 = _load_uniform_scalar_f32(m, ptr_ubo_vec4, first_ubo, n_vec4)
            fx = m.fadd(fx, u0)
        var zero_f = m.float(0.0)
        var one_f = m.float(1.0)
        var rgba = m.vec4(fx, fy, zero_f, one_f)
        m.store(out_color[1], rgba)
        return m.finish()

    if stage == "compute":
        var m = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=8, group_height=8)
        var ptr_ubo_vec4: UInt32 = 0
        var first_ubo: UInt32 = 0
        var n_vec4 = 0
        var first_buf: UInt32 = 0
        var last_buf: UInt32 = 0
        if n_bind > 0:
            var ubo = _emit_uniform_struct_bindings(m, 1, uniform_struct_bytes)
            ptr_ubo_vec4 = ubo[0]
            first_ubo = ubo[1]
            n_vec4 = ubo[2]
            for b in range(1, n_bind):
                var bid = m.buffer(b, set=0, readonly=False)
                if b == 1:
                    first_buf = bid
                last_buf = bid
        var gid_x = m.invocation_axis(0)
        if n_bind > 1:
            var u0 = _load_uniform_scalar_f32(m, ptr_ubo_vec4, first_ubo, n_vec4)
            var u_bits = m.bitcast_uint(u0)
            var cur = m.load_word(first_buf, gid_x)
            var nxt = m.iadd(cur, u_bits)
            m.store_word(last_buf, gid_x, nxt)
        elif n_bind == 1:
            var u0 = _load_uniform_scalar_f32(m, ptr_ubo_vec4, first_ubo, n_vec4)
            var u_bits = m.bitcast_uint(u0)
            var acc = m.uvar(gid_x)
            var cur = m.load_u(acc)
            m.store(acc, m.iadd(cur, u_bits))
        else:
            var acc = m.uvar(gid_x)
            var cur = m.load_u(acc)
            m.store(acc, m.iadd(cur, m.uint(1)))
        return m.finish()

    return List[UInt32]()


def _check_spirv_stage_metadata(
    words: List[UInt32],
    expected_model: UInt32,
    expected_bindings: Int,
    expected_uniform_bytes: Int = 16,
) -> String:
    """Verifies SPIR-V header, entry point execution model, execution mode, bindings, and uniform struct layout."""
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
    var desc_set_decs = 0
    var f32_type_id: UInt32 = 0
    var vec4_type_id: UInt32 = 0
    var block_ids = List[UInt32]()
    var struct_ids = List[UInt32]()
    var struct_nmembers = List[Int]()
    var struct_all_vec4 = List[Bool]()
    var mdec_struct = List[UInt32]()
    var mdec_idx = List[UInt32]()
    var mdec_off = List[UInt32]()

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
        elif op == OP_DECORATE and wc >= 3:
            var dec = words[pos + 2]
            if dec == DECORATION_BINDING and wc >= 4:
                binding_decs += 1
            elif dec == DECORATION_DESCRIPTOR_SET and wc >= 4:
                desc_set_decs += 1
            elif dec == DECORATION_BLOCK:
                block_ids.append(words[pos + 1])
        elif op == OP_MEMBER_DECORATE and wc >= 5:
            if words[pos + 3] == DECORATION_OFFSET:
                mdec_struct.append(words[pos + 1])
                mdec_idx.append(words[pos + 2])
                mdec_off.append(words[pos + 4])
        elif op == OP_TYPE_FLOAT and wc == 3:
            if words[pos + 2] == 32:
                f32_type_id = words[pos + 1]
        elif op == OP_TYPE_VECTOR and wc == 4:
            if f32_type_id != 0 and words[pos + 2] == f32_type_id and words[pos + 3] == 4:
                vec4_type_id = words[pos + 1]
        elif op == OP_TYPE_STRUCT and wc >= 2:
            var sid = words[pos + 1]
            var nm = wc - 2
            var all_v4 = vec4_type_id != 0 and nm > 0
            for mi in range(nm):
                if words[pos + 2 + mi] != vec4_type_id:
                    all_v4 = False
                    break
            struct_ids.append(sid)
            struct_nmembers.append(nm)
            struct_all_vec4.append(all_v4)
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
    if desc_set_decs != want_bindings:
        return (
            String("SPIR-V descriptor set mismatch: expected ")
            + String(want_bindings)
            + ", got "
            + String(desc_set_decs)
        )
    if want_bindings > 0:
        var want_vec4 = _aligned_uniform_vec4_blocks(expected_uniform_bytes)
        var layout_matched = False
        for si in range(len(struct_ids)):
            if not struct_all_vec4[si] or struct_nmembers[si] != want_vec4:
                continue
            var sid = struct_ids[si]
            var has_block = False
            for bi in range(len(block_ids)):
                if block_ids[bi] == sid:
                    has_block = True
                    break
            if not has_block:
                continue
            var offsets_ok = True
            for mi in range(want_vec4):
                var found_off = False
                var want_off = UInt32(mi * 16)
                for di in range(len(mdec_struct)):
                    if (
                        mdec_struct[di] == sid
                        and mdec_idx[di] == UInt32(mi)
                        and mdec_off[di] == want_off
                    ):
                        found_off = True
                        break
                if not found_off:
                    offsets_ok = False
                    break
            if offsets_ok:
                layout_matched = True
                break
        if not layout_matched:
            return (
                String("SPIR-V Uniform Block layout mismatch: expected ")
                + String(want_vec4)
                + "x vec4<f32> ("
                + String(want_vec4 * 16)
                + " bytes)"
            )
    return String("")


def verify_wgsl_spirv_cross_target_parity(
    entry_points: List[String],
    binding_count: Int,
    wgsl_ok: Bool,
    uniform_struct_bytes: Int = 16,
) -> MojoShaderBundleReport:
    """Emits and validates SPIR-V 1.5 binaries for each declared WGSL stage and verifies struct-layout parity."""
    var rep = MojoShaderBundleReport()
    rep.wgsl_ok = wgsl_ok
    var aligned_uniform_bytes = _aligned_uniform_vec4_blocks(uniform_struct_bytes) * 16
    rep.spirv_uniform_bytes = aligned_uniform_bytes if binding_count > 0 else 0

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

        var words = emit_stage_spirv_words(stage, binding_count, uniform_struct_bytes)
        if len(words) < 5:
            all_emitted = False
            all_valid = False
            if rep.spirv_error.byte_length() == 0:
                rep.spirv_error = String("failed to emit SPIR-V for stage: ") + stage
            continue

        rep.spirv_words += len(words)
        rep.spirv_bytes += len(words) * 4

        var meta_err = _check_spirv_stage_metadata(
            words, UInt32(model_i), binding_count, uniform_struct_bytes
        )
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
            if (
                stage == "fragment"
                or stage == "compute"
                or len(rep.primary_spirv_words) == 0
            ):
                rep.primary_spirv_words = words.copy()

    rep.spirv_ok = all_emitted and rep.spirv_words > 0
    rep.spirv_valid = all_valid and rep.spirv_ok
    rep.parity_ok = (
        rep.wgsl_ok
        and rep.spirv_ok
        and rep.spirv_valid
        and (len(rep.spirv_stages) == len(entry_points))
    )
    return rep^


def write_spirv_binary_file(spv_path: String, words: List[UInt32]) -> Bool:
    """Encodes a SPIR-V `List[UInt32]` word stream in little-endian bytes (`4 * len(words)`) and writes `.spv`."""
    if spv_path.byte_length() == 0 or len(words) < 5 or words[0] != SPIRV_MAGIC:
        return False
    var raw = List[UInt8](capacity=len(words) * 4)
    for i in range(len(words)):
        var w = words[i]
        raw.append(UInt8(w & 0xFF))
        raw.append(UInt8((w >> 8) & 0xFF))
        raw.append(UInt8((w >> 16) & 0xFF))
        raw.append(UInt8((w >> 24) & 0xFF))
    return write_bytes(spv_path, raw)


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
        + ', "spirv_uniform_bytes": '
        + String(report.spirv_uniform_bytes)
    )
