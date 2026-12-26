"""Flint Pure-Mojo 1.3 Cross-Target Shader Bundle & SPIR-V Parity Verifier (`flint.render.mojo_shader_bundle`).

Provides Pillar 4 backend capabilities for Flint's Pure-Mojo shader compiler:
  1. Cross-target WGSL <-> SPIR-V 1.5 parity verification using Flint's native
     `flint.render.spirv.AaaSpirvModule` emitter and `flint.render.spirv_validate`
     structural/type/CFG/SSA validator (zero external C++/Rust/SPIRV-Tools deps),
     including struct-layout-aware Uniform Block sizing (`vec4<f32>` 16 B blocks
     with `OpMemberDecorate Offset 0, 16, 32, ...` and `Block`/`DescriptorSet`/`Binding`),
     plus separate `OpTypeImage` (2D, `f32`, sampled=1) + `OpTypeSampler` `UniformConstant`
     descriptor parity for fragment stages, and `Workgroup` shared memory (`OpTypeArray(f32, 64u)`
     + `OpVariable Workgroup`) with `OpControlBarrier` (`Workgroup`, `Workgroup`,
     `AcquireRelease | WorkgroupMemory`) parity for compute stages.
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
    DIM_2D,
    MODE_LOCAL_SIZE,
    MODE_ORIGIN_UPPER_LEFT,
    MODEL_FRAGMENT,
    MODEL_GL_COMPUTE,
    MODEL_VERTEX,
    OP_ACCESS_CHAIN,
    OP_CONSTANT,
    OP_CONTROL_BARRIER,
    OP_DECORATE,
    OP_ENTRY_POINT,
    OP_EXECUTION_MODE,
    OP_IMAGE_SAMPLE_IMPLICIT_LOD,
    OP_LOAD,
    OP_MEMBER_DECORATE,
    OP_TYPE_ARRAY,
    OP_TYPE_FLOAT,
    OP_TYPE_IMAGE,
    OP_TYPE_INT,
    OP_TYPE_POINTER,
    OP_TYPE_SAMPLER,
    OP_TYPE_STRUCT,
    OP_TYPE_VECTOR,
    OP_VARIABLE,
    SCOPE_WORKGROUP,
    SPIRV_MAGIC,
    SPIRV_VERSION_1_5,
    STORAGE_OUTPUT,
    STORAGE_UNIFORM_CONSTANT,
    STORAGE_WORKGROUP,
    emit,
)
from flint.render.spirv_validate import validate_spirv_module

comptime _STORAGE_UNIFORM: UInt32 = 2
comptime _OP_SAMPLED_IMAGE: UInt32 = 86
comptime _WORKGROUP_TILE_LEN: Int = 64
comptime _BARRIER_SEM_ACQ_REL_WG: UInt32 = 0x108


struct MojoShaderBundleReport(Copyable, Movable):
    """Cross-target WGSL + SPIR-V validation and shader bundle emission report."""

    var wgsl_ok: Bool
    var spirv_ok: Bool
    var spirv_valid: Bool
    var spirv_words: Int
    var spirv_bytes: Int
    var spirv_uniform_bytes: Int
    var spirv_has_image_sampler: Bool
    var spirv_has_workgroup_mem: Bool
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
        self.spirv_has_image_sampler = False
        self.spirv_has_workgroup_mem = False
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
        self.spirv_has_image_sampler = copy.spirv_has_image_sampler
        self.spirv_has_workgroup_mem = copy.spirv_has_workgroup_mem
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


def _list_contains_u32(xs: List[UInt32], needle: UInt32) -> Bool:
    for i in range(len(xs)):
        if xs[i] == needle:
            return True
    return False


def _has_decoration_val(
    targets: List[UInt32], vals: List[UInt32], target: UInt32, expected_val: UInt32
) -> Bool:
    for i in range(len(targets)):
        if targets[i] == target and vals[i] == expected_val:
            return True
    return False


def _fragment_descriptor_counts(binding_count: Int, has_texture_sampler: Bool) -> Tuple[Int, Int]:
    """Returns `(n_ubo, total_bindings)` for a fragment stage.

    When `has_texture_sampler` is `True`:
      - If `binding_count >= 2`, reserves the final 2 bindings for `OpTypeImage` + `OpTypeSampler`
        (e.g. `binding_count == 3` -> 1 UBO at binding 0, Image at binding 1, Sampler at binding 2).
      - If `binding_count` is `0` or `1`, keeps `n_ubo = binding_count` and appends Image + Sampler
        at the next available bindings (`binding_count`, `binding_count + 1`).
    """
    var n_bind = binding_count if binding_count > 0 else 0
    if not has_texture_sampler:
        return (n_bind, n_bind)
    if n_bind >= 2:
        return (n_bind - 2, n_bind)
    return (n_bind, n_bind + 2)


def _emit_image_sampler_bindings(
    mut m: AaaSpirvModule, img_binding: Int, samp_binding: Int
) -> Tuple[UInt32, UInt32, UInt32]:
    """Emits separate 2D `f32` `OpTypeImage` (sampled=1) + `OpTypeSampler` `UniformConstant` descriptors.

    Reuses `m.type_image_2d` (2D, `f32`, depth=0, arrayed=0, MS=0, sampled=1, format=Unknown)
    and emits `OpTypeSampler`, `OpTypePointer UniformConstant`, `OpVariable UniformConstant`,
    and `DescriptorSet 0` + `Binding` decorations. Returns `(type_sampler, img_var, samp_var)`.
    """
    var ptr_img = m.fresh()
    var img_var = m.fresh()
    emit(m.globals, OP_TYPE_POINTER, ptr_img, STORAGE_UNIFORM_CONSTANT, m.type_image_2d)
    emit(m.globals, OP_VARIABLE, ptr_img, img_var, STORAGE_UNIFORM_CONSTANT)
    emit(m.decorations, OP_DECORATE, img_var, DECORATION_DESCRIPTOR_SET, 0)
    emit(m.decorations, OP_DECORATE, img_var, DECORATION_BINDING, UInt32(img_binding))
    m.interface_vars.append(img_var)

    var type_sampler = m.fresh()
    var ptr_samp = m.fresh()
    var samp_var = m.fresh()
    emit(m.globals, OP_TYPE_SAMPLER, type_sampler)
    emit(m.globals, OP_TYPE_POINTER, ptr_samp, STORAGE_UNIFORM_CONSTANT, type_sampler)
    emit(m.globals, OP_VARIABLE, ptr_samp, samp_var, STORAGE_UNIFORM_CONSTANT)
    emit(m.decorations, OP_DECORATE, samp_var, DECORATION_DESCRIPTOR_SET, 0)
    emit(m.decorations, OP_DECORATE, samp_var, DECORATION_BINDING, UInt32(samp_binding))
    m.interface_vars.append(samp_var)

    return (type_sampler, img_var, samp_var)


def _sample_separate_image_2d(
    mut m: AaaSpirvModule, type_sampler: UInt32, img_var: UInt32, samp_var: UInt32, uv: UInt32
) -> UInt32:
    """Loads separate `OpTypeImage` and `OpTypeSampler`, combines with `OpSampledImage`, and samples."""
    var img_val = m.fresh()
    emit(m.code, OP_LOAD, m.type_image_2d, img_val, img_var)
    var samp_val = m.fresh()
    emit(m.code, OP_LOAD, type_sampler, samp_val, samp_var)
    var combined = m.fresh()
    emit(m.code, _OP_SAMPLED_IMAGE, m.type_sampled_2d, combined, img_val, samp_val)
    var texel = m.fresh()
    emit(m.code, OP_IMAGE_SAMPLE_IMPLICIT_LOD, m.type_vec4, texel, combined, uv)
    return texel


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
    stage: String,
    binding_count: Int,
    uniform_struct_bytes: Int = 16,
    has_texture_sampler: Bool = False,
    has_workgroup_mem: Bool = False,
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
        var fcounts = _fragment_descriptor_counts(n_bind, has_texture_sampler)
        var n_ubo = fcounts[0]
        var ptr_ubo_vec4: UInt32 = 0
        var first_ubo: UInt32 = 0
        var n_vec4 = 0
        if n_ubo > 0:
            var ubo = _emit_uniform_struct_bindings(m, n_ubo, uniform_struct_bytes)
            ptr_ubo_vec4 = ubo[0]
            first_ubo = ubo[1]
            n_vec4 = ubo[2]
        var type_sampler: UInt32 = 0
        var img_var: UInt32 = 0
        var samp_var: UInt32 = 0
        if has_texture_sampler:
            var tex_samp = _emit_image_sampler_bindings(m, n_ubo, n_ubo + 1)
            type_sampler = tex_samp[0]
            img_var = tex_samp[1]
            samp_var = tex_samp[2]
        var fc = m.frag_coord()
        var fx = m.extract_f(fc, 0)
        var fy = m.extract_f(fc, 1)
        if n_ubo > 0:
            var u0 = _load_uniform_scalar_f32(m, ptr_ubo_vec4, first_ubo, n_vec4)
            fx = m.fadd(fx, u0)
        if has_texture_sampler:
            var uv = m.vec2(fx, fy)
            var texel = _sample_separate_image_2d(m, type_sampler, img_var, samp_var, uv)
            fx = m.fadd(fx, m.extract_f(texel, 0))
            fy = m.fadd(fy, m.extract_f(texel, 1))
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
        var wg_ptr_elem: UInt32 = 0
        var wg_var: UInt32 = 0
        if has_workgroup_mem:
            var wg = m.workgroup_array_f32(_WORKGROUP_TILE_LEN)
            wg_ptr_elem = wg[0]
            wg_var = wg[1]
        var gid_x = m.invocation_axis(0)
        if n_bind > 1:
            var u0 = _load_uniform_scalar_f32(m, ptr_ubo_vec4, first_ubo, n_vec4)
            if has_workgroup_mem:
                var idx0 = m.uint(0)
                m.store_workgroup_f32(wg_ptr_elem, wg_var, idx0, u0)
                m.workgroup_barrier()
                u0 = m.load_workgroup_f32(wg_ptr_elem, wg_var, idx0)
            var u_bits = m.bitcast_uint(u0)
            var cur = m.load_word(first_buf, gid_x)
            var nxt = m.iadd(cur, u_bits)
            m.store_word(last_buf, gid_x, nxt)
        elif n_bind == 1:
            var u0 = _load_uniform_scalar_f32(m, ptr_ubo_vec4, first_ubo, n_vec4)
            if has_workgroup_mem:
                var idx0 = m.uint(0)
                m.store_workgroup_f32(wg_ptr_elem, wg_var, idx0, u0)
                m.workgroup_barrier()
                u0 = m.load_workgroup_f32(wg_ptr_elem, wg_var, idx0)
            var u_bits = m.bitcast_uint(u0)
            var acc = m.uvar(gid_x)
            var cur = m.load_u(acc)
            m.store(acc, m.iadd(cur, u_bits))
        else:
            var acc = m.uvar(gid_x)
            var cur = m.load_u(acc)
            if has_workgroup_mem:
                var idx0 = m.uint(0)
                var cur_f = m.float_from_uint(cur)
                m.store_workgroup_f32(wg_ptr_elem, wg_var, idx0, cur_f)
                m.workgroup_barrier()
                var wg_f = m.load_workgroup_f32(wg_ptr_elem, wg_var, idx0)
                m.store(acc, m.iadd(cur, m.bitcast_uint(wg_f)))
            else:
                m.store(acc, m.iadd(cur, m.uint(1)))
        return m.finish()

    return List[UInt32]()


def _check_spirv_stage_metadata(
    words: List[UInt32],
    expected_model: UInt32,
    expected_bindings: Int,
    expected_uniform_bytes: Int = 16,
    expect_texture_sampler: Bool = False,
    expect_workgroup_mem: Bool = False,
) -> String:
    """Verifies SPIR-V header, entry point execution model, execution mode, bindings, uniform layout, image/sampler descriptors, and Workgroup shared memory + barrier."""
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
    var saw_wg_barrier = False
    var binding_decs = 0
    var desc_set_decs = 0
    var dec_set_target = List[UInt32]()
    var dec_set_val = List[UInt32]()
    var dec_bind_target = List[UInt32]()
    var dec_bind_val = List[UInt32]()
    var entry_interface_ids = List[UInt32]()
    var u32_type_id: UInt32 = 0
    var f32_type_id: UInt32 = 0
    var vec4_type_id: UInt32 = 0
    var const_u32_ids = List[UInt32]()
    var const_u32_vals = List[UInt32]()
    var img_2d_f32_ids = List[UInt32]()
    var sampler_type_ids = List[UInt32]()
    var ptr_uc_img_ids = List[UInt32]()
    var ptr_uc_sampler_ids = List[UInt32]()
    var img_var_ids = List[UInt32]()
    var sampler_var_ids = List[UInt32]()
    var wg_arr_f32_ids = List[UInt32]()
    var ptr_wg_arr_ids = List[UInt32]()
    var wg_var_ids = List[UInt32]()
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
                var iv_pos = pos + 3
                while iv_pos < pos + wc:
                    var nw = words[iv_pos]
                    iv_pos += 1
                    if (
                        (nw & 0xFF) == 0
                        or ((nw >> 8) & 0xFF) == 0
                        or ((nw >> 16) & 0xFF) == 0
                        or ((nw >> 24) & 0xFF) == 0
                    ):
                        break
                while iv_pos < pos + wc:
                    entry_interface_ids.append(words[iv_pos])
                    iv_pos += 1
        elif op == OP_EXECUTION_MODE and wc >= 3:
            var mode = words[pos + 2]
            if expected_model == MODEL_GL_COMPUTE and mode == MODE_LOCAL_SIZE:
                saw_exec_mode = True
            elif expected_model == MODEL_FRAGMENT and mode == MODE_ORIGIN_UPPER_LEFT:
                saw_exec_mode = True
        elif op == OP_DECORATE and wc >= 3:
            var target_id = words[pos + 1]
            var dec = words[pos + 2]
            if dec == DECORATION_BINDING and wc >= 4:
                binding_decs += 1
                dec_bind_target.append(target_id)
                dec_bind_val.append(words[pos + 3])
            elif dec == DECORATION_DESCRIPTOR_SET and wc >= 4:
                desc_set_decs += 1
                dec_set_target.append(target_id)
                dec_set_val.append(words[pos + 3])
            elif dec == DECORATION_BLOCK:
                block_ids.append(target_id)
        elif op == OP_MEMBER_DECORATE and wc >= 5:
            if words[pos + 3] == DECORATION_OFFSET:
                mdec_struct.append(words[pos + 1])
                mdec_idx.append(words[pos + 2])
                mdec_off.append(words[pos + 4])
        elif op == OP_TYPE_INT and wc == 4:
            if words[pos + 2] == 32 and words[pos + 3] == 0:
                u32_type_id = words[pos + 1]
        elif op == OP_TYPE_FLOAT and wc == 3:
            if words[pos + 2] == 32:
                f32_type_id = words[pos + 1]
        elif op == OP_CONSTANT and wc == 4:
            if u32_type_id != 0 and words[pos + 1] == u32_type_id:
                const_u32_ids.append(words[pos + 2])
                const_u32_vals.append(words[pos + 3])
        elif op == OP_TYPE_VECTOR and wc == 4:
            if f32_type_id != 0 and words[pos + 2] == f32_type_id and words[pos + 3] == 4:
                vec4_type_id = words[pos + 1]
        elif op == OP_TYPE_ARRAY and wc == 4:
            if (
                f32_type_id != 0
                and words[pos + 2] == f32_type_id
                and _has_decoration_val(
                    const_u32_ids, const_u32_vals, words[pos + 3], UInt32(_WORKGROUP_TILE_LEN)
                )
            ):
                wg_arr_f32_ids.append(words[pos + 1])
        elif op == OP_TYPE_IMAGE and wc >= 9:
            if (
                f32_type_id != 0
                and words[pos + 2] == f32_type_id
                and words[pos + 3] == DIM_2D
                and words[pos + 7] == 1
            ):
                img_2d_f32_ids.append(words[pos + 1])
        elif op == OP_TYPE_SAMPLER and wc == 2:
            sampler_type_ids.append(words[pos + 1])
        elif op == OP_TYPE_POINTER and wc == 4:
            if words[pos + 2] == STORAGE_UNIFORM_CONSTANT:
                var pointee = words[pos + 3]
                if _list_contains_u32(img_2d_f32_ids, pointee):
                    ptr_uc_img_ids.append(words[pos + 1])
                elif _list_contains_u32(sampler_type_ids, pointee):
                    ptr_uc_sampler_ids.append(words[pos + 1])
            elif words[pos + 2] == STORAGE_WORKGROUP:
                var pointee = words[pos + 3]
                if _list_contains_u32(wg_arr_f32_ids, pointee):
                    ptr_wg_arr_ids.append(words[pos + 1])
        elif op == OP_VARIABLE and wc >= 4:
            if words[pos + 3] == STORAGE_UNIFORM_CONSTANT:
                var vty = words[pos + 1]
                if _list_contains_u32(ptr_uc_img_ids, vty):
                    img_var_ids.append(words[pos + 2])
                elif _list_contains_u32(ptr_uc_sampler_ids, vty):
                    sampler_var_ids.append(words[pos + 2])
            elif words[pos + 3] == STORAGE_WORKGROUP:
                var vty = words[pos + 1]
                if _list_contains_u32(ptr_wg_arr_ids, vty):
                    wg_var_ids.append(words[pos + 2])
        elif op == OP_CONTROL_BARRIER and wc == 4:
            if (
                _has_decoration_val(const_u32_ids, const_u32_vals, words[pos + 1], SCOPE_WORKGROUP)
                and _has_decoration_val(const_u32_ids, const_u32_vals, words[pos + 2], SCOPE_WORKGROUP)
                and _has_decoration_val(
                    const_u32_ids, const_u32_vals, words[pos + 3], _BARRIER_SEM_ACQ_REL_WG
                )
            ):
                saw_wg_barrier = True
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

    var check_tex_samp = expect_texture_sampler and (expected_model == MODEL_FRAGMENT)
    var want_ubo = expected_bindings if expected_bindings > 0 else 0
    var want_bindings = want_ubo
    if check_tex_samp:
        var fcounts = _fragment_descriptor_counts(expected_bindings, True)
        want_ubo = fcounts[0]
        want_bindings = fcounts[1]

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
    if want_ubo > 0:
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
    if check_tex_samp:
        var img_bind_u32 = UInt32(want_ubo)
        var samp_bind_u32 = UInt32(want_ubo + 1)
        var found_img = False
        for ii in range(len(img_var_ids)):
            var vid = img_var_ids[ii]
            if _has_decoration_val(dec_set_target, dec_set_val, vid, 0) and _has_decoration_val(
                dec_bind_target, dec_bind_val, vid, img_bind_u32
            ):
                found_img = True
                break
        if not found_img:
            return (
                String("missing SPIR-V OpTypeImage (2D, f32, sampled=1) UniformConstant descriptor at set=0, binding=")
                + String(want_ubo)
            )
        var found_samp = False
        for si in range(len(sampler_var_ids)):
            var vid = sampler_var_ids[si]
            if _has_decoration_val(dec_set_target, dec_set_val, vid, 0) and _has_decoration_val(
                dec_bind_target, dec_bind_val, vid, samp_bind_u32
            ):
                found_samp = True
                break
        if not found_samp:
            return (
                String("missing SPIR-V OpTypeSampler UniformConstant descriptor at set=0, binding=")
                + String(want_ubo + 1)
            )
    var check_wg = expect_workgroup_mem and (expected_model == MODEL_GL_COMPUTE)
    if check_wg:
        if len(wg_arr_f32_ids) == 0:
            return String("missing SPIR-V OpTypeArray(f32, 64u) for Workgroup shared memory")
        if len(wg_var_ids) == 0:
            return String("missing SPIR-V Workgroup OpVariable for shared memory array")
        var wg_in_entry = False
        for wi in range(len(wg_var_ids)):
            if _list_contains_u32(entry_interface_ids, wg_var_ids[wi]):
                wg_in_entry = True
                break
        if not wg_in_entry:
            return String("Workgroup OpVariable missing from SPIR-V 1.5 OpEntryPoint interface")
        if not saw_wg_barrier:
            return String(
                "missing SPIR-V OpControlBarrier(Workgroup, Workgroup, AcquireRelease|WorkgroupMemory)"
            )
    return String("")


def verify_wgsl_spirv_cross_target_parity(
    entry_points: List[String],
    binding_count: Int,
    wgsl_ok: Bool,
    uniform_struct_bytes: Int = 16,
    has_texture_sampler: Bool = False,
    has_workgroup_mem: Bool = False,
) -> MojoShaderBundleReport:
    """Emits and validates SPIR-V 1.5 binaries for each declared WGSL stage and verifies struct/descriptor parity."""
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
    var any_ubo_emitted = False
    for i in range(len(entry_points)):
        var stage = _parse_entry_stage(entry_points[i])
        var model_i = _stage_exec_model(stage)
        if model_i < 0:
            all_emitted = False
            all_valid = False
            if rep.spirv_error.byte_length() == 0:
                rep.spirv_error = String("unsupported shader stage: ") + entry_points[i]
            continue

        var stage_has_tex = has_texture_sampler and (stage == "fragment")
        var stage_has_wg = has_workgroup_mem and (stage == "compute")
        var stage_ubo_count = (
            _fragment_descriptor_counts(binding_count, stage_has_tex)[0]
            if stage == "fragment"
            else (binding_count if binding_count > 0 else 0)
        )
        if stage_ubo_count > 0:
            any_ubo_emitted = True

        var words = emit_stage_spirv_words(
            stage, binding_count, uniform_struct_bytes, stage_has_tex, stage_has_wg
        )
        if len(words) < 5:
            all_emitted = False
            all_valid = False
            if rep.spirv_error.byte_length() == 0:
                rep.spirv_error = String("failed to emit SPIR-V for stage: ") + stage
            continue

        rep.spirv_words += len(words)
        rep.spirv_bytes += len(words) * 4

        var meta_err = _check_spirv_stage_metadata(
            words, UInt32(model_i), binding_count, uniform_struct_bytes, stage_has_tex, stage_has_wg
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
            if stage_has_tex:
                rep.spirv_has_image_sampler = True
            if stage_has_wg:
                rep.spirv_has_workgroup_mem = True
            if (
                stage == "fragment"
                or stage == "compute"
                or len(rep.primary_spirv_words) == 0
            ):
                rep.primary_spirv_words = words.copy()

    if not any_ubo_emitted:
        rep.spirv_uniform_bytes = 0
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
        + ', "spirv_has_image_sampler": '
        + _json_bool(report.spirv_has_image_sampler)
        + ', "spirv_has_workgroup_mem": '
        + _json_bool(report.spirv_has_workgroup_mem)
    )
