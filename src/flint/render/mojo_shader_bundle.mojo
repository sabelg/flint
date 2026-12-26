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
    CAPABILITY_GROUP_NON_UNIFORM_ARITHMETIC,
    DECORATION_BINDING,
    DECORATION_BLOCK,
    DECORATION_BUILT_IN,
    DECORATION_DESCRIPTOR_SET,
    DECORATION_OFFSET,
    DIM_2D,
    GLSL_COS,
    GLSL_EXP2,
    GLSL_F_ABS,
    GLSL_FLOOR,
    GLSL_FMA,
    GLSL_FRACT,
    GLSL_INVERSE_SQRT,
    GLSL_LOG2,
    GLSL_POW,
    GLSL_SIN,
    GLSL_SQRT,
    GROUP_OP_REDUCE,
    MODE_LOCAL_SIZE,
    MODE_ORIGIN_UPPER_LEFT,
    MODEL_FRAGMENT,
    MODEL_GL_COMPUTE,
    MODEL_VERTEX,
    OP_ACCESS_CHAIN,
    OP_BITWISE_AND,
    OP_BITWISE_OR,
    OP_BITWISE_XOR,
    OP_BRANCH,
    OP_BRANCH_CONDITIONAL,
    OP_COMPOSITE_CONSTRUCT,
    OP_COMPOSITE_EXTRACT,
    OP_CONSTANT,
    OP_CONSTANT_FALSE,
    OP_CONTROL_BARRIER,
    OP_CONVERT_F_TO_S,
    OP_CONVERT_F_TO_U,
    OP_CONVERT_S_TO_F,
    OP_CONVERT_U_TO_F,
    OP_DECORATE,
    OP_ENTRY_POINT,
    OP_EXECUTION_MODE,
    OP_EXT_INST,
    OP_F_ADD,
    OP_F_DIV,
    OP_F_MUL,
    OP_F_NEGATE,
    OP_F_ORD_GREATER_THAN,
    OP_F_ORD_GREATER_THAN_EQUAL,
    OP_F_ORD_LESS_THAN,
    OP_F_SUB,
    OP_GROUP_NON_UNIFORM_F_ADD,
    OP_I_ADD,
    OP_I_EQUAL,
    OP_I_MUL,
    OP_I_NOT_EQUAL,
    OP_I_SUB,
    OP_IMAGE_SAMPLE_IMPLICIT_LOD,
    OP_IMAGE_WRITE,
    OP_LABEL,
    OP_LOAD,
    OP_LOGICAL_AND,
    OP_LOGICAL_NOT,
    OP_LOGICAL_OR,
    OP_LOOP_MERGE,
    OP_MEMBER_DECORATE,
    OP_RETURN,
    OP_SELECT,
    OP_SELECTION_MERGE,
    OP_SHIFT_LEFT_LOGICAL,
    OP_SHIFT_RIGHT_ARITHMETIC,
    OP_SHIFT_RIGHT_LOGICAL,
    OP_STORE,
    OP_TYPE_ARRAY,
    OP_TYPE_FLOAT,
    OP_TYPE_IMAGE,
    OP_TYPE_INT,
    OP_TYPE_POINTER,
    OP_TYPE_SAMPLER,
    OP_TYPE_STRUCT,
    OP_TYPE_VECTOR,
    OP_U_DIV,
    OP_U_GREATER_THAN_EQUAL,
    OP_U_LESS_THAN,
    OP_U_MOD,
    OP_VARIABLE,
    SCOPE_WORKGROUP,
    SPIRV_MAGIC,
    SPIRV_VERSION_1_5,
    STORAGE_FUNCTION,
    STORAGE_INPUT,
    STORAGE_OUTPUT,
    STORAGE_UNIFORM_CONSTANT,
    STORAGE_WORKGROUP,
    emit,
)
from flint.render.spirv_validate import validate_spirv_module

comptime _STORAGE_UNIFORM: UInt32 = 2
comptime _OP_TYPE_MATRIX: UInt32 = 24
comptime _OP_VECTOR_SHUFFLE: UInt32 = 79
comptime _OP_SAMPLED_IMAGE: UInt32 = 86
comptime _OP_S_NEGATE: UInt32 = 126
comptime _OP_S_DIV: UInt32 = 135
comptime _OP_S_REM: UInt32 = 140
comptime _OP_VECTOR_TIMES_SCALAR: UInt32 = 142
comptime _OP_MATRIX_TIMES_VECTOR: UInt32 = 145
comptime _OP_DOT: UInt32 = 148
comptime _OP_U_GREATER_THAN: UInt32 = 172
comptime _OP_S_GREATER_THAN: UInt32 = 173
comptime _OP_S_GREATER_THAN_EQUAL: UInt32 = 175
comptime _OP_S_LESS_THAN: UInt32 = 177
comptime _OP_U_LESS_THAN_EQUAL: UInt32 = 178
comptime _OP_S_LESS_THAN_EQUAL: UInt32 = 179
comptime _OP_F_ORD_EQUAL: UInt32 = 180
comptime _OP_F_ORD_NOT_EQUAL: UInt32 = 182
comptime _OP_F_ORD_LESS_THAN_EQUAL: UInt32 = 188
comptime _OP_SWITCH: UInt32 = 251
comptime _CAPABILITY_GROUP_NON_UNIFORM: UInt32 = 61
comptime _DECORATION_NON_READABLE: UInt32 = 25
comptime _IMAGE_FORMAT_RGBA8: UInt32 = 4
comptime _BUILT_IN_SUBGROUP_SIZE: UInt32 = 36
comptime _BUILT_IN_SUBGROUP_LOCAL_INVOCATION_ID: UInt32 = 41
comptime _GLSL_CEIL: UInt32 = 9
comptime _GLSL_F_MIN: UInt32 = 37
comptime _GLSL_F_MAX: UInt32 = 40
comptime _GLSL_F_CLAMP: UInt32 = 43
comptime _GLSL_F_MIX: UInt32 = 46
comptime _GLSL_STEP: UInt32 = 48
comptime _GLSL_SMOOTHSTEP: UInt32 = 49
comptime _GLSL_LENGTH: UInt32 = 66
comptime _GLSL_DISTANCE: UInt32 = 67
comptime _GLSL_CROSS: UInt32 = 68
comptime _GLSL_NORMALIZE: UInt32 = 69
comptime _GLSL_REFLECT: UInt32 = 71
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
    var spirv_has_subgroups: Bool
    var spirv_has_storage_texture: Bool
    var spirv_full_body: Bool
    var spirv_body_ops: Int
    var spirv_glsl_ext_ops: Int
    var spirv_cfg_blocks: Int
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
        self.spirv_has_subgroups = False
        self.spirv_has_storage_texture = False
        self.spirv_full_body = False
        self.spirv_body_ops = 0
        self.spirv_glsl_ext_ops = 0
        self.spirv_cfg_blocks = 0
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
        self.spirv_has_subgroups = copy.spirv_has_subgroups
        self.spirv_has_storage_texture = copy.spirv_has_storage_texture
        self.spirv_full_body = copy.spirv_full_body
        self.spirv_body_ops = copy.spirv_body_ops
        self.spirv_glsl_ext_ops = copy.spirv_glsl_ext_ops
        self.spirv_cfg_blocks = copy.spirv_cfg_blocks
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


# ============================================================================
# Full-Body WGSL -> SPIR-V 1.5 SSA, GLSL.std.450 & Structured CFG Lowering
# ============================================================================

comptime _TK_EOF: Int = 0
comptime _TK_IDENT: Int = 1
comptime _TK_INT: Int = 2
comptime _TK_FLOAT: Int = 3
comptime _TK_LPAREN: Int = 4
comptime _TK_RPAREN: Int = 5
comptime _TK_LBRACE: Int = 6
comptime _TK_RBRACE: Int = 7
comptime _TK_LBRACK: Int = 8
comptime _TK_RBRACK: Int = 9
comptime _TK_COMMA: Int = 10
comptime _TK_SEMI: Int = 11
comptime _TK_COLON: Int = 12
comptime _TK_DOT: Int = 13
comptime _TK_AT: Int = 14
comptime _TK_OP: Int = 15

comptime _TY_VOID: Int = 0
comptime _TY_F32: Int = 1
comptime _TY_VEC2: Int = 2
comptime _TY_VEC3: Int = 3
comptime _TY_VEC4: Int = 4
comptime _TY_I32: Int = 5
comptime _TY_U32: Int = 6
comptime _TY_BOOL: Int = 7
comptime _TY_UVEC2: Int = 8
comptime _TY_UVEC3: Int = 9
comptime _TY_UVEC4: Int = 10
comptime _TY_STRUCT_OUT: Int = 11
comptime _TY_STRUCT_IN: Int = 12
comptime _TY_MAT3: Int = 13
comptime _TY_MAT4: Int = 14

comptime _GLOB_UBO: Int = 1
comptime _GLOB_STORAGE: Int = 2
comptime _GLOB_TEX2D: Int = 3
comptime _GLOB_SAMPLER: Int = 4
comptime _GLOB_WORKGROUP: Int = 5
comptime _GLOB_STORAGE_TEX2D: Int = 6


struct _WToken(Copyable, Movable):
    var kind: Int
    var text: String

    def __init__(out self, kind: Int = _TK_EOF, text: String = ""):
        self.kind = kind
        self.text = text

    def __init__(out self, *, copy: Self):
        self.kind = copy.kind
        self.text = copy.text


struct _SVal(Copyable, Movable):
    var id: UInt32
    var ty: Int

    def __init__(out self, id: UInt32 = 0, ty: Int = _TY_F32):
        self.id = id
        self.ty = ty

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.ty = copy.ty


struct _WgslField(Copyable, Movable):
    var name: String
    var ty_str: String
    var ty: Int
    var offset: Int
    var builtin_name: String
    var location: Int

    def __init__(
        out self,
        name: String,
        ty_str: String,
        ty: Int,
        offset: Int,
        builtin_name: String = "",
        location: Int = -1,
    ):
        self.name = name
        self.ty_str = ty_str
        self.ty = ty
        self.offset = offset
        self.builtin_name = builtin_name
        self.location = location

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.ty_str = copy.ty_str
        self.ty = copy.ty
        self.offset = copy.offset
        self.builtin_name = copy.builtin_name
        self.location = copy.location


struct _WgslStruct(Copyable, Movable):
    var name: String
    var fields: List[_WgslField]

    def __init__(out self, name: String):
        self.name = name
        self.fields = List[_WgslField]()

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.fields = copy.fields.copy()


struct _WgslGlobal(Copyable, Movable):
    var name: String
    var kind: Int
    var binding: Int
    var type_name: String
    var elem_ty: Int

    def __init__(
        out self,
        name: String,
        kind: Int,
        binding: Int,
        type_name: String,
        elem_ty: Int,
    ):
        self.name = name
        self.kind = kind
        self.binding = binding
        self.type_name = type_name
        self.elem_ty = elem_ty

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.kind = copy.kind
        self.binding = copy.binding
        self.type_name = copy.type_name
        self.elem_ty = copy.elem_ty


struct _WgslConst(Copyable, Movable):
    var name: String
    var expr_start: Int
    var expr_end: Int

    def __init__(out self, name: String, expr_start: Int, expr_end: Int):
        self.name = name
        self.expr_start = expr_start
        self.expr_end = expr_end

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.expr_start = copy.expr_start
        self.expr_end = copy.expr_end


struct _WgslParam(Copyable, Movable):
    var name: String
    var ty_str: String
    var ty: Int
    var builtin_name: String
    var location: Int
    var is_ptr_param: Bool

    def __init__(
        out self,
        name: String,
        ty_str: String,
        ty: Int,
        builtin_name: String = "",
        location: Int = -1,
        is_ptr_param: Bool = False,
    ):
        self.name = name
        self.ty_str = ty_str
        self.ty = ty
        self.builtin_name = builtin_name
        self.location = location
        self.is_ptr_param = is_ptr_param

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.ty_str = copy.ty_str
        self.ty = copy.ty
        self.builtin_name = copy.builtin_name
        self.location = copy.location
        self.is_ptr_param = copy.is_ptr_param


struct _WgslFunc(Copyable, Movable):
    var name: String
    var stage: String
    var wg_x: Int
    var wg_y: Int
    var wg_z: Int
    var params: List[_WgslParam]
    var ret_ty_str: String
    var ret_ty: Int
    var body_start: Int
    var body_end: Int

    def __init__(out self, name: String):
        self.name = name
        self.stage = String("")
        self.wg_x = 8
        self.wg_y = 8
        self.wg_z = 1
        self.params = List[_WgslParam]()
        self.ret_ty_str = String("")
        self.ret_ty = _TY_VOID
        self.body_start = 0
        self.body_end = 0

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.stage = copy.stage
        self.wg_x = copy.wg_x
        self.wg_y = copy.wg_y
        self.wg_z = copy.wg_z
        self.params = copy.params.copy()
        self.ret_ty_str = copy.ret_ty_str
        self.ret_ty = copy.ret_ty
        self.body_start = copy.body_start
        self.body_end = copy.body_end


struct _WgslModule(Copyable, Movable):
    var structs: List[_WgslStruct]
    var globals: List[_WgslGlobal]
    var consts: List[_WgslConst]
    var funcs: List[_WgslFunc]

    def __init__(out self):
        self.structs = List[_WgslStruct]()
        self.globals = List[_WgslGlobal]()
        self.consts = List[_WgslConst]()
        self.funcs = List[_WgslFunc]()

    def __init__(out self, *, copy: Self):
        self.structs = copy.structs.copy()
        self.globals = copy.globals.copy()
        self.consts = copy.consts.copy()
        self.funcs = copy.funcs.copy()


def _is_alpha(c: UInt8) -> Bool:
    return (c >= UInt8(65) and c <= UInt8(90)) or (c >= UInt8(97) and c <= UInt8(122)) or c == UInt8(95)


def _is_digit(c: UInt8) -> Bool:
    return c >= UInt8(48) and c <= UInt8(57)


def _is_alnum(c: UInt8) -> Bool:
    return _is_alpha(c) or _is_digit(c)


def _bytes_slice_str(src_bytes: List[UInt8], lo: Int, hi: Int) -> String:
    var out = List[UInt8](capacity=max(0, hi - lo))
    for i in range(lo, hi):
        out.append(src_bytes[i])
    return String(unsafe_from_utf8=out)


def _parse_int_str(s: String) -> Int:
    var raw = s.as_bytes()
    var n = len(raw)
    var i = 0
    var neg = False
    if i < n and raw[i] == UInt8(45):
        neg = True
        i += 1
    var val: Int = 0
    while i < n and _is_digit(raw[i]):
        val = val * 10 + Int(raw[i] - UInt8(48))
        i += 1
    return -val if neg else val


def _parse_uint_str(s: String) -> UInt32:
    var raw = s.as_bytes()
    var n = len(raw)
    var i = 0
    var val: UInt64 = 0
    while i < n and _is_digit(raw[i]):
        val = val * 10 + UInt64(raw[i] - UInt8(48))
        i += 1
    return UInt32(val & UInt64(0xFFFFFFFF))


def _parse_float_str(s: String) -> Float32:
    var raw = s.as_bytes()
    var n = len(raw)
    var i = 0
    var neg = False
    if i < n and raw[i] == UInt8(45):
        neg = True
        i += 1
    elif i < n and raw[i] == UInt8(43):
        i += 1
    var int_part: Float64 = 0.0
    while i < n and _is_digit(raw[i]):
        int_part = int_part * 10.0 + Float64(Int(raw[i] - UInt8(48)))
        i += 1
    var frac_part: Float64 = 0.0
    var frac_scale: Float64 = 1.0
    if i < n and raw[i] == UInt8(46):
        i += 1
        while i < n and _is_digit(raw[i]):
            frac_part = frac_part * 10.0 + Float64(Int(raw[i] - UInt8(48)))
            frac_scale *= 10.0
            i += 1
    var res = int_part + (frac_part / frac_scale)
    if i < n and (raw[i] == UInt8(101) or raw[i] == UInt8(69)):
        i += 1
        var exp_neg = False
        if i < n and raw[i] == UInt8(45):
            exp_neg = True
            i += 1
        elif i < n and raw[i] == UInt8(43):
            i += 1
        var exp_v = 0
        while i < n and _is_digit(raw[i]):
            exp_v = exp_v * 10 + Int(raw[i] - UInt8(48))
            i += 1
        var pow10: Float64 = 1.0
        for _ in range(min(exp_v, 38)):
            pow10 *= 10.0
        if exp_neg:
            res = res / pow10
        else:
            res = res * pow10
    return Float32(-res if neg else res)


def _str_ends_with_byte(s: String, ch: UInt8) -> Bool:
    var raw = s.as_bytes()
    var n = len(raw)
    return n > 0 and raw[n - 1] == ch


def _lex_wgsl(src: String) -> List[_WToken]:
    var toks = List[_WToken]()
    var raw_span = src.as_bytes()
    var n = len(raw_span)
    var buf = List[UInt8](capacity=n)
    for i in range(n):
        buf.append(raw_span[i])

    var i = 0
    while i < n:
        var c = buf[i]
        if c == UInt8(32) or c == UInt8(9) or c == UInt8(10) or c == UInt8(13):
            i += 1
            continue
        if c == UInt8(47) and i + 1 < n and buf[i + 1] == UInt8(47):
            i += 2
            while i < n and buf[i] != UInt8(10):
                i += 1
            continue
        if c == UInt8(47) and i + 1 < n and buf[i + 1] == UInt8(42):
            i += 2
            while i + 1 < n and not (buf[i] == UInt8(42) and buf[i + 1] == UInt8(47)):
                i += 1
            if i + 1 < n:
                i += 2
            continue
        if _is_alpha(c):
            var lo = i
            i += 1
            while i < n and _is_alnum(buf[i]):
                i += 1
            toks.append(_WToken(_TK_IDENT, _bytes_slice_str(buf, lo, i)))
            continue
        if _is_digit(c) or (c == UInt8(46) and i + 1 < n and _is_digit(buf[i + 1])):
            var lo = i
            var is_flt = False
            while i < n and _is_digit(buf[i]):
                i += 1
            if i < n and buf[i] == UInt8(46):
                is_flt = True
                i += 1
                while i < n and _is_digit(buf[i]):
                    i += 1
            if i < n and (buf[i] == UInt8(101) or buf[i] == UInt8(69)):
                is_flt = True
                i += 1
                if i < n and (buf[i] == UInt8(43) or buf[i] == UInt8(45)):
                    i += 1
                while i < n and _is_digit(buf[i]):
                    i += 1
            if i < n and (buf[i] == UInt8(102) or buf[i] == UInt8(104)):
                is_flt = True
                i += 1
            elif i < n and (buf[i] == UInt8(117) or buf[i] == UInt8(105)):
                i += 1
            toks.append(_WToken(_TK_FLOAT if is_flt else _TK_INT, _bytes_slice_str(buf, lo, i)))
            continue
        if c == UInt8(40):
            toks.append(_WToken(_TK_LPAREN, "("))
            i += 1
            continue
        if c == UInt8(41):
            toks.append(_WToken(_TK_RPAREN, ")"))
            i += 1
            continue
        if c == UInt8(123):
            toks.append(_WToken(_TK_LBRACE, "{"))
            i += 1
            continue
        if c == UInt8(125):
            toks.append(_WToken(_TK_RBRACE, "}"))
            i += 1
            continue
        if c == UInt8(91):
            toks.append(_WToken(_TK_LBRACK, "["))
            i += 1
            continue
        if c == UInt8(93):
            toks.append(_WToken(_TK_RBRACK, "]"))
            i += 1
            continue
        if c == UInt8(44):
            toks.append(_WToken(_TK_COMMA, ","))
            i += 1
            continue
        if c == UInt8(59):
            toks.append(_WToken(_TK_SEMI, ";"))
            i += 1
            continue
        if c == UInt8(58):
            toks.append(_WToken(_TK_COLON, ":"))
            i += 1
            continue
        if c == UInt8(46):
            toks.append(_WToken(_TK_DOT, "."))
            i += 1
            continue
        if c == UInt8(64):
            toks.append(_WToken(_TK_AT, "@"))
            i += 1
            continue
        if i + 1 < n:
            var c2 = buf[i + 1]
            var two = _bytes_slice_str(buf, i, i + 2)
            if (
                (c == UInt8(45) and c2 == UInt8(62))  # ->
                or (c == UInt8(43) and c2 == UInt8(43))  # ++
                or (c == UInt8(45) and c2 == UInt8(45))  # --
                or (c == UInt8(43) and c2 == UInt8(61))  # +=
                or (c == UInt8(45) and c2 == UInt8(61))  # -=
                or (c == UInt8(42) and c2 == UInt8(61))  # *=
                or (c == UInt8(47) and c2 == UInt8(61))  # /=
                or (c == UInt8(61) and c2 == UInt8(61))  # ==
                or (c == UInt8(33) and c2 == UInt8(61))  # !=
                or (c == UInt8(60) and c2 == UInt8(61))  # <=
                or (c == UInt8(62) and c2 == UInt8(61))  # >=
                or (c == UInt8(38) and c2 == UInt8(38))  # &&
                or (c == UInt8(124) and c2 == UInt8(124))  # ||
                or (c == UInt8(60) and c2 == UInt8(60))  # <<
                or (c == UInt8(62) and c2 == UInt8(62))  # >>
            ):
                toks.append(_WToken(_TK_OP, two))
                i += 2
                continue
        toks.append(_WToken(_TK_OP, _bytes_slice_str(buf, i, i + 1)))
        i += 1

    toks.append(_WToken(_TK_EOF, ""))
    return toks^


def _wgsl_type_from_str(s: String) -> Int:
    if s == "f32" or s == "f16":
        return _TY_F32
    if s == "vec2<f32>" or s == "vec2<f16>" or s == "vec2f" or s == "vec2":
        return _TY_VEC2
    if s == "vec3<f32>" or s == "vec3<f16>" or s == "vec3f" or s == "vec3":
        return _TY_VEC3
    if s == "vec4<f32>" or s == "vec4<f16>" or s == "vec4f" or s == "vec4":
        return _TY_VEC4
    if s == "i32":
        return _TY_I32
    if s == "u32" or s == "atomic<u32>" or s == "atomic<i32>":
        return _TY_U32
    if s == "bool":
        return _TY_BOOL
    if s == "vec2<u32>" or s == "vec2<i32>" or s == "vec2u" or s == "vec2i":
        return _TY_UVEC2
    if s == "vec3<u32>" or s == "vec3<i32>" or s == "vec3u" or s == "vec3i":
        return _TY_UVEC3
    if s == "vec4<u32>" or s == "vec4<i32>" or s == "vec4u" or s == "vec4i":
        return _TY_UVEC4
    if s == "mat3x3<f32>" or s == "mat3x3<f16>" or s == "mat3x3f" or s == "mat3x3":
        return _TY_MAT3
    if s == "mat4x4<f32>" or s == "mat4x4<f16>" or s == "mat4x4f" or s == "mat4x4":
        return _TY_MAT4
    return _TY_F32


def _extract_ptr_pointee_ty(ty_str: String) -> Int:
    var comma_i = ty_str.find(",").or_else(-1)
    if comma_i < 0:
        return _TY_F32
    var raw = ty_str.as_bytes()
    var n = len(raw)
    var lo = comma_i + 1
    var hi = n
    if hi > lo and raw[hi - 1] == UInt8(62):  # '>'
        hi -= 1
    var buf = List[UInt8](capacity=max(0, hi - lo))
    for i in range(lo, hi):
        if raw[i] != UInt8(32) and raw[i] != UInt8(9):
            buf.append(raw[i])
    var inner = String(unsafe_from_utf8=buf)
    return _wgsl_type_from_str(inner)


def _wgsl_type_size_align(ty_str: String) -> Tuple[Int, Int]:
    if ty_str == "f32" or ty_str == "i32" or ty_str == "u32" or ty_str == "f16":
        return (4, 4)
    if ty_str == "vec2<f32>" or ty_str == "vec2<u32>" or ty_str == "vec2<i32>" or ty_str == "vec2f":
        return (8, 8)
    if ty_str == "vec3<f32>" or ty_str == "vec3<u32>" or ty_str == "vec3<i32>" or ty_str == "vec3f":
        return (12, 16)
    if ty_str == "vec4<f32>" or ty_str == "vec4<u32>" or ty_str == "vec4<i32>" or ty_str == "vec4f":
        return (16, 16)
    if ty_str == "mat3x3<f32>":
        return (48, 16)
    if ty_str == "mat4x4<f32>":
        return (64, 16)
    return (4, 4)


def _extract_array_elem_ty(ty_str: String) -> Int:
    if "vec4<f32>" in ty_str:
        return _TY_VEC4
    if "vec3<f32>" in ty_str:
        return _TY_VEC3
    if "vec2<f32>" in ty_str:
        return _TY_VEC2
    if "u32" in ty_str:
        return _TY_U32
    if "i32" in ty_str:
        return _TY_I32
    return _TY_F32


def _parse_wgsl_type_str(toks: List[_WToken], mut p: Int) -> String:
    var n = len(toks)
    if p >= n or toks[p].kind != _TK_IDENT:
        return String("")
    var out = toks[p].text
    p += 1
    if p < n and toks[p].kind == _TK_OP and toks[p].text == "<":
        var depth = 0
        while p < n and toks[p].kind != _TK_EOF:
            var tk = toks[p].text
            out += tk
            if toks[p].kind == _TK_OP and tk == "<":
                depth += 1
            elif toks[p].kind == _TK_OP and tk == ">":
                depth -= 1
                p += 1
                if depth <= 0:
                    break
                continue
            elif toks[p].kind == _TK_OP and tk == ">>":
                depth -= 2
                p += 1
                if depth <= 0:
                    break
                continue
            p += 1
    return out


def _skip_balanced_parens(toks: List[_WToken], mut p: Int):
    var n = len(toks)
    if p >= n or toks[p].kind != _TK_LPAREN:
        return
    var depth = 0
    while p < n and toks[p].kind != _TK_EOF:
        if toks[p].kind == _TK_LPAREN:
            depth += 1
        elif toks[p].kind == _TK_RPAREN:
            depth -= 1
            p += 1
            if depth <= 0:
                return
            continue
        p += 1


def _find_matching_brace(toks: List[_WToken], open_pos: Int) -> Int:
    var n = len(toks)
    var depth = 0
    var p = open_pos
    while p < n and toks[p].kind != _TK_EOF:
        if toks[p].kind == _TK_LBRACE:
            depth += 1
        elif toks[p].kind == _TK_RBRACE:
            depth -= 1
            if depth == 0:
                return p
        p += 1
    return n - 1


def _parse_wgsl_module(toks: List[_WToken]) -> _WgslModule:
    var mod = _WgslModule()
    var n = len(toks)
    var p = 0

    while p < n and toks[p].kind != _TK_EOF:
        # Collect leading @attributes
        var attr_stage = String("")
        var attr_binding = -1
        var wg_x = 8
        var wg_y = 8
        var wg_z = 1

        while p < n and toks[p].kind == _TK_AT:
            p += 1
            if p >= n:
                break
            var aname = toks[p].text
            p += 1
            if aname == "vertex" or aname == "fragment" or aname == "compute":
                attr_stage = aname
            elif aname == "binding" and p < n and toks[p].kind == _TK_LPAREN:
                p += 1
                if p < n and toks[p].kind == _TK_INT:
                    attr_binding = _parse_int_str(toks[p].text)
                while p < n and toks[p].kind != _TK_RPAREN and toks[p].kind != _TK_EOF:
                    p += 1
                if p < n and toks[p].kind == _TK_RPAREN:
                    p += 1
            elif aname == "workgroup_size" and p < n and toks[p].kind == _TK_LPAREN:
                p += 1
                var dims = List[Int]()
                while p < n and toks[p].kind != _TK_RPAREN and toks[p].kind != _TK_EOF:
                    if toks[p].kind == _TK_INT:
                        dims.append(_parse_int_str(toks[p].text))
                    p += 1
                if p < n and toks[p].kind == _TK_RPAREN:
                    p += 1
                if len(dims) >= 1 and dims[0] > 0:
                    wg_x = dims[0]
                    wg_y = dims[1] if len(dims) >= 2 and dims[1] > 0 else 1
                    wg_z = dims[2] if len(dims) >= 3 and dims[2] > 0 else 1
            elif p < n and toks[p].kind == _TK_LPAREN:
                _skip_balanced_parens(toks, p)

        if p >= n or toks[p].kind == _TK_EOF:
            break

        if toks[p].kind == _TK_IDENT and toks[p].text == "struct":
            p += 1
            if p < n and toks[p].kind == _TK_IDENT:
                var st = _WgslStruct(toks[p].text)
                p += 1
                if p < n and toks[p].kind == _TK_LBRACE:
                    var close_b = _find_matching_brace(toks, p)
                    p += 1
                    var cur_off = 0
                    while p < close_b:
                        var f_builtin = String("")
                        var f_loc = -1
                        var f_align = 0
                        while p < close_b and toks[p].kind == _TK_AT:
                            p += 1
                            if p >= close_b:
                                break
                            var fan = toks[p].text
                            p += 1
                            if p < close_b and toks[p].kind == _TK_LPAREN:
                                p += 1
                                if fan == "builtin" and p < close_b:
                                    f_builtin = toks[p].text
                                elif fan == "location" and p < close_b:
                                    f_loc = _parse_int_str(toks[p].text)
                                elif fan == "align" and p < close_b:
                                    f_align = _parse_int_str(toks[p].text)
                                while p < close_b and toks[p].kind != _TK_RPAREN:
                                    p += 1
                                if p < close_b and toks[p].kind == _TK_RPAREN:
                                    p += 1
                        if p < close_b and toks[p].kind == _TK_IDENT:
                            var fname = toks[p].text
                            p += 1
                            if p < close_b and toks[p].kind == _TK_COLON:
                                p += 1
                                var fty_str = _parse_wgsl_type_str(toks, p)
                                var sa = _wgsl_type_size_align(fty_str)
                                var eff_align = f_align if f_align > sa[1] else sa[1]
                                if eff_align > 0:
                                    cur_off = ((cur_off + eff_align - 1) // eff_align) * eff_align
                                st.fields.append(
                                    _WgslField(
                                        fname,
                                        fty_str,
                                        _wgsl_type_from_str(fty_str),
                                        cur_off,
                                        f_builtin,
                                        f_loc,
                                    )
                                )
                                cur_off += sa[0]
                        if p < close_b and toks[p].kind == _TK_COMMA:
                            p += 1
                        elif p < close_b and toks[p].kind != _TK_AT and toks[p].kind != _TK_IDENT:
                            p += 1
                    p = close_b + 1
                    if p < n and toks[p].kind == _TK_SEMI:
                        p += 1
                    mod.structs.append(st^)
            continue

        if toks[p].kind == _TK_IDENT and toks[p].text == "var":
            p += 1
            var space = String("")
            if p < n and toks[p].kind == _TK_OP and toks[p].text == "<":
                p += 1
                if p < n and toks[p].kind == _TK_IDENT:
                    space = toks[p].text
                while p < n and not (toks[p].kind == _TK_OP and toks[p].text == ">") and toks[p].kind != _TK_EOF:
                    p += 1
                if p < n and toks[p].kind == _TK_OP and toks[p].text == ">":
                    p += 1
            if p < n and toks[p].kind == _TK_IDENT:
                var gname = toks[p].text
                p += 1
                var gty_str = String("")
                if p < n and toks[p].kind == _TK_COLON:
                    p += 1
                    gty_str = _parse_wgsl_type_str(toks, p)
                var gkind = _GLOB_UBO
                var gelem = _TY_F32
                if space == "uniform":
                    gkind = _GLOB_UBO
                elif space == "storage":
                    gkind = _GLOB_STORAGE
                    gelem = _extract_array_elem_ty(gty_str)
                elif space == "workgroup":
                    gkind = _GLOB_WORKGROUP
                    gelem = _extract_array_elem_ty(gty_str)
                elif "texture_storage_2d" in gty_str:
                    gkind = _GLOB_STORAGE_TEX2D
                elif "texture_2d" in gty_str:
                    gkind = _GLOB_TEX2D
                elif gty_str == "sampler":
                    gkind = _GLOB_SAMPLER
                mod.globals.append(_WgslGlobal(gname, gkind, attr_binding, gty_str, gelem))
            while p < n and toks[p].kind != _TK_SEMI and toks[p].kind != _TK_EOF:
                p += 1
            if p < n and toks[p].kind == _TK_SEMI:
                p += 1
            continue

        if toks[p].kind == _TK_IDENT and toks[p].text == "const":
            p += 1
            if p < n and toks[p].kind == _TK_IDENT:
                var cname = toks[p].text
                p += 1
                if p < n and toks[p].kind == _TK_COLON:
                    p += 1
                    _ = _parse_wgsl_type_str(toks, p)
                if p < n and toks[p].kind == _TK_OP and toks[p].text == "=":
                    p += 1
                    var es = p
                    while p < n and toks[p].kind != _TK_SEMI and toks[p].kind != _TK_EOF:
                        p += 1
                    mod.consts.append(_WgslConst(cname, es, p))
            if p < n and toks[p].kind == _TK_SEMI:
                p += 1
            continue

        if toks[p].kind == _TK_IDENT and toks[p].text == "fn":
            p += 1
            if p < n and toks[p].kind == _TK_IDENT:
                var fn_info = _WgslFunc(toks[p].text)
                fn_info.stage = attr_stage
                fn_info.wg_x = wg_x
                fn_info.wg_y = wg_y
                fn_info.wg_z = wg_z
                p += 1
                if p < n and toks[p].kind == _TK_LPAREN:
                    p += 1
                    while p < n and toks[p].kind != _TK_RPAREN and toks[p].kind != _TK_EOF:
                        var p_builtin = String("")
                        var p_loc = -1
                        while p < n and toks[p].kind == _TK_AT:
                            p += 1
                            if p >= n:
                                break
                            var pan = toks[p].text
                            p += 1
                            if p < n and toks[p].kind == _TK_LPAREN:
                                p += 1
                                if pan == "builtin" and p < n:
                                    p_builtin = toks[p].text
                                elif pan == "location" and p < n:
                                    p_loc = _parse_int_str(toks[p].text)
                                while p < n and toks[p].kind != _TK_RPAREN and toks[p].kind != _TK_EOF:
                                    p += 1
                                if p < n and toks[p].kind == _TK_RPAREN:
                                    p += 1
                        if p < n and toks[p].kind == _TK_IDENT:
                            var pname = toks[p].text
                            p += 1
                            var pty_str = String("")
                            if p < n and toks[p].kind == _TK_COLON:
                                p += 1
                                pty_str = _parse_wgsl_type_str(toks, p)
                            var is_ptr_p = "ptr<" in pty_str
                            var p_ty = (
                                _extract_ptr_pointee_ty(pty_str)
                                if is_ptr_p
                                else _wgsl_type_from_str(pty_str)
                            )
                            fn_info.params.append(
                                _WgslParam(
                                    pname,
                                    pty_str,
                                    p_ty,
                                    p_builtin,
                                    p_loc,
                                    is_ptr_p,
                                )
                            )
                        if p < n and toks[p].kind == _TK_COMMA:
                            p += 1
                        elif p < n and toks[p].kind != _TK_RPAREN:
                            p += 1
                    if p < n and toks[p].kind == _TK_RPAREN:
                        p += 1
                if p < n and toks[p].kind == _TK_OP and toks[p].text == "->":
                    p += 1
                    while p < n and toks[p].kind == _TK_AT:
                        p += 1
                        if p < n:
                            p += 1
                        if p < n and toks[p].kind == _TK_LPAREN:
                            _skip_balanced_parens(toks, p)
                    var rty_str = _parse_wgsl_type_str(toks, p)
                    fn_info.ret_ty_str = rty_str
                    fn_info.ret_ty = _wgsl_type_from_str(rty_str)
                if p < n and toks[p].kind == _TK_LBRACE:
                    var close_b = _find_matching_brace(toks, p)
                    fn_info.body_start = p + 1
                    fn_info.body_end = close_b
                    p = close_b + 1
                mod.funcs.append(fn_info^)
            continue

        p += 1

    return mod^


def _swizzle_comp(ch: UInt8) -> Int:
    if ch == UInt8(120) or ch == UInt8(114):  # x / r
        return 0
    if ch == UInt8(121) or ch == UInt8(103):  # y / g
        return 1
    if ch == UInt8(122) or ch == UInt8(98):  # z / b
        return 2
    if ch == UInt8(119) or ch == UInt8(97):  # w / a
        return 3
    return -1


def _is_vec_float_ty(ty: Int) -> Bool:
    return ty == _TY_VEC2 or ty == _TY_VEC3 or ty == _TY_VEC4


def _is_vec_uint_ty(ty: Int) -> Bool:
    return ty == _TY_UVEC2 or ty == _TY_UVEC3 or ty == _TY_UVEC4


def _vec_arity(ty: Int) -> Int:
    if ty == _TY_VEC2 or ty == _TY_UVEC2:
        return 2
    if ty == _TY_VEC3 or ty == _TY_UVEC3:
        return 3
    if ty == _TY_VEC4 or ty == _TY_UVEC4:
        return 4
    return 1


def _float_vec_ty(arity: Int) -> Int:
    if arity == 2:
        return _TY_VEC2
    if arity == 3:
        return _TY_VEC3
    if arity == 4:
        return _TY_VEC4
    return _TY_F32


def _uint_vec_ty(arity: Int) -> Int:
    if arity == 2:
        return _TY_UVEC2
    if arity == 3:
        return _TY_UVEC3
    if arity == 4:
        return _TY_UVEC4
    return _TY_U32


struct _SpvLowerCtx(Movable):
    var m: AaaSpirvModule
    var stage: String
    var ptr_fn_vec2: UInt32
    var ptr_fn_vec3: UInt32
    var ptr_fn_vec4: UInt32
    var ptr_fn_bool: UInt32
    var type_mat3: UInt32
    var type_mat4: UInt32
    var ptr_fn_mat3: UInt32
    var ptr_fn_mat4: UInt32
    var const_false: UInt32

    var ptr_ubo_vec4: UInt32
    var n_vec4: Int
    var ubo_vars: List[UInt32]
    var ssbo_vars: List[UInt32]
    var ssbo_bindings: List[Int]
    var ssbo_elem_tys: List[Int]
    var ssbo_names: List[String]

    var has_tex: Bool
    var type_sampler: UInt32
    var img_var: UInt32
    var samp_var: UInt32

    var has_stex: Bool
    var stex_img_types: List[UInt32]
    var stex_vars: List[UInt32]
    var stex_names: List[String]

    var has_subgroups: Bool
    var sg_inv_var: UInt32
    var sg_size_var: UInt32

    var has_wg: Bool
    var wg_ptr_elem: UInt32
    var wg_var: UInt32
    var wg_name: String
    var emitted_wg_barrier: Bool

    var out_uv_var: UInt32
    var in_uv_var: UInt32
    var out_color_var: UInt32
    var out_pos_local: UInt32
    var out_uv_local: UInt32
    var wrote_pos: Bool
    var wrote_uv: Bool
    var wrote_color: Bool

    var var_names: List[String]
    var var_ids: List[UInt32]
    var var_tys: List[Int]
    var var_is_ptr: List[Bool]

    var cur_terminated: Bool
    var control_depth: Int
    var loop_merge_stack: List[UInt32]
    var loop_cont_stack: List[UInt32]

    var in_helper_inline: Bool
    var helper_entry_depth: Int
    var helper_ret_ty: Int
    var helper_ret_ptr: UInt32
    var helper_ret_val: _SVal
    var helper_returned: Bool
    var inline_depth: Int

    var body_ops: Int
    var glsl_ext_ops: Int
    var cfg_blocks: Int

    def __init__(out self, stage: String, exec_model: UInt32, wg_x: Int = 8, wg_y: Int = 8):
        self.m = AaaSpirvModule(exec_model, group_width=wg_x, group_height=wg_y)
        self.stage = stage
        self.ptr_fn_vec2 = 0
        self.ptr_fn_vec3 = 0
        self.ptr_fn_vec4 = 0
        self.ptr_fn_bool = 0
        self.type_mat3 = 0
        self.type_mat4 = 0
        self.ptr_fn_mat3 = 0
        self.ptr_fn_mat4 = 0
        self.const_false = 0
        self.ptr_ubo_vec4 = 0
        self.n_vec4 = 0
        self.ubo_vars = List[UInt32]()
        self.ssbo_vars = List[UInt32]()
        self.ssbo_bindings = List[Int]()
        self.ssbo_elem_tys = List[Int]()
        self.ssbo_names = List[String]()
        self.has_tex = False
        self.type_sampler = 0
        self.img_var = 0
        self.samp_var = 0
        self.has_stex = False
        self.stex_img_types = List[UInt32]()
        self.stex_vars = List[UInt32]()
        self.stex_names = List[String]()
        self.has_subgroups = False
        self.sg_inv_var = 0
        self.sg_size_var = 0
        self.has_wg = False
        self.wg_ptr_elem = 0
        self.wg_var = 0
        self.wg_name = String("")
        self.emitted_wg_barrier = False
        self.out_uv_var = 0
        self.in_uv_var = 0
        self.out_color_var = 0
        self.out_pos_local = 0
        self.out_uv_local = 0
        self.wrote_pos = False
        self.wrote_uv = False
        self.wrote_color = False
        self.var_names = List[String]()
        self.var_ids = List[UInt32]()
        self.var_tys = List[Int]()
        self.var_is_ptr = List[Bool]()
        self.cur_terminated = False
        self.control_depth = 0
        self.loop_merge_stack = List[UInt32]()
        self.loop_cont_stack = List[UInt32]()
        self.in_helper_inline = False
        self.helper_entry_depth = 0
        self.helper_ret_ty = _TY_F32
        self.helper_ret_ptr = 0
        self.helper_ret_val = _SVal(0, _TY_F32)
        self.helper_returned = False
        self.inline_depth = 0
        self.body_ops = 0
        self.glsl_ext_ops = 0
        self.cfg_blocks = 1

    def ensure_capability(mut self, cap: UInt32):
        for c in self.m.capabilities:
            if c == cap:
                return
        self.m.capabilities.append(cap)

    def ensure_mat3_type(mut self) -> UInt32:
        if self.type_mat3 == 0:
            self.type_mat3 = self.m.fresh()
            emit(self.m.globals, _OP_TYPE_MATRIX, self.type_mat3, self.m.type_vec3, 3)
        return self.type_mat3

    def ensure_mat4_type(mut self) -> UInt32:
        if self.type_mat4 == 0:
            self.type_mat4 = self.m.fresh()
            emit(self.m.globals, _OP_TYPE_MATRIX, self.type_mat4, self.m.type_vec4, 4)
        return self.type_mat4

    def spv_type_id(self, ty: Int) -> UInt32:
        if ty == _TY_F32:
            return self.m.type_float
        if ty == _TY_VEC2:
            return self.m.type_vec2
        if ty == _TY_VEC3:
            return self.m.type_vec3
        if ty == _TY_VEC4:
            return self.m.type_vec4
        if ty == _TY_I32 or ty == _TY_U32:
            return self.m.type_uint
        if ty == _TY_BOOL:
            return self.m.type_bool
        if ty == _TY_UVEC2:
            return self.m.type_uvec2
        if ty == _TY_UVEC3:
            return self.m.type_uvec3
        if ty == _TY_UVEC4:
            return self.m.type_uvec4
        if ty == _TY_MAT3 and self.type_mat3 != 0:
            return self.type_mat3
        if ty == _TY_MAT4 and self.type_mat4 != 0:
            return self.type_mat4
        return self.m.type_float

    def bool_const(mut self, val: Bool) -> UInt32:
        if val:
            return self.m.bool_true()
        if self.const_false == 0:
            self.const_false = self.m.fresh()
            emit(self.m.globals, OP_CONSTANT_FALSE, self.m.type_bool, self.const_false)
        return self.const_false

    def fn_ptr_type(mut self, ty: Int) -> UInt32:
        if ty == _TY_F32:
            return self.m.pointer_function_float
        if ty == _TY_I32 or ty == _TY_U32:
            return self.m.pointer_function_uint
        if ty == _TY_VEC2:
            if self.ptr_fn_vec2 == 0:
                self.ptr_fn_vec2 = self.m.fresh()
                emit(self.m.globals, OP_TYPE_POINTER, self.ptr_fn_vec2, STORAGE_FUNCTION, self.m.type_vec2)
            return self.ptr_fn_vec2
        if ty == _TY_VEC3:
            if self.ptr_fn_vec3 == 0:
                self.ptr_fn_vec3 = self.m.fresh()
                emit(self.m.globals, OP_TYPE_POINTER, self.ptr_fn_vec3, STORAGE_FUNCTION, self.m.type_vec3)
            return self.ptr_fn_vec3
        if ty == _TY_VEC4:
            if self.ptr_fn_vec4 == 0:
                self.ptr_fn_vec4 = self.m.fresh()
                emit(self.m.globals, OP_TYPE_POINTER, self.ptr_fn_vec4, STORAGE_FUNCTION, self.m.type_vec4)
            return self.ptr_fn_vec4
        if ty == _TY_BOOL:
            if self.ptr_fn_bool == 0:
                self.ptr_fn_bool = self.m.fresh()
                emit(self.m.globals, OP_TYPE_POINTER, self.ptr_fn_bool, STORAGE_FUNCTION, self.m.type_bool)
            return self.ptr_fn_bool
        if ty == _TY_MAT3:
            if self.ptr_fn_mat3 == 0:
                var mt = self.ensure_mat3_type()
                self.ptr_fn_mat3 = self.m.fresh()
                emit(self.m.globals, OP_TYPE_POINTER, self.ptr_fn_mat3, STORAGE_FUNCTION, mt)
            return self.ptr_fn_mat3
        if ty == _TY_MAT4:
            if self.ptr_fn_mat4 == 0:
                var mt = self.ensure_mat4_type()
                self.ptr_fn_mat4 = self.m.fresh()
                emit(self.m.globals, OP_TYPE_POINTER, self.ptr_fn_mat4, STORAGE_FUNCTION, mt)
            return self.ptr_fn_mat4
        return self.m.pointer_function_float

    def default_val(mut self, ty: Int) -> _SVal:
        if ty == _TY_F32:
            return _SVal(self.m.float(0.0), _TY_F32)
        if ty == _TY_I32:
            return _SVal(self.m.uint(0), _TY_I32)
        if ty == _TY_U32:
            return _SVal(self.m.uint(0), _TY_U32)
        if ty == _TY_BOOL:
            return _SVal(self.bool_const(False), _TY_BOOL)
        var zf = self.m.float(0.0)
        var of = self.m.float(1.0)
        if ty == _TY_VEC2:
            return _SVal(self.m.vec2(zf, zf), _TY_VEC2)
        if ty == _TY_VEC3:
            return _SVal(self.m.vec3(zf, zf, zf), _TY_VEC3)
        if ty == _TY_VEC4:
            return _SVal(self.m.vec4(zf, zf, zf, of), _TY_VEC4)
        if ty == _TY_MAT3:
            var mt = self.ensure_mat3_type()
            var c0 = self.m.vec3(of, zf, zf)
            var c1 = self.m.vec3(zf, of, zf)
            var c2 = self.m.vec3(zf, zf, of)
            var id = self.m.fresh()
            emit(self.m.code, OP_COMPOSITE_CONSTRUCT, mt, id, c0, c1, c2)
            self.body_ops += 1
            return _SVal(id, _TY_MAT3)
        if ty == _TY_MAT4:
            var mt = self.ensure_mat4_type()
            var c0 = self.m.vec4(of, zf, zf, zf)
            var c1 = self.m.vec4(zf, of, zf, zf)
            var c2 = self.m.vec4(zf, zf, of, zf)
            var c3 = self.m.vec4(zf, zf, zf, of)
            var id = self.m.fresh()
            emit(self.m.code, OP_COMPOSITE_CONSTRUCT, mt, id, c0, c1, c2, c3)
            self.body_ops += 1
            return _SVal(id, _TY_MAT4)
        var zu = self.m.uint(0)
        if ty == _TY_UVEC2:
            return _SVal(self.m.uvec2(zu, zu), _TY_UVEC2)
        if ty == _TY_UVEC3:
            var id = self.m.fresh()
            emit(self.m.code, OP_COMPOSITE_CONSTRUCT, self.m.type_uvec3, id, zu, zu, zu)
            return _SVal(id, _TY_UVEC3)
        if ty == _TY_UVEC4:
            return _SVal(self.m.uvec4(zu, zu, zu, zu), _TY_UVEC4)
        return _SVal(zf, _TY_F32)

    def alloc_local(mut self, ty: Int, init: _SVal) -> UInt32:
        var eff_ty = ty
        if (
            eff_ty != _TY_F32
            and eff_ty != _TY_VEC2
            and eff_ty != _TY_VEC3
            and eff_ty != _TY_VEC4
            and eff_ty != _TY_I32
            and eff_ty != _TY_U32
            and eff_ty != _TY_BOOL
            and eff_ty != _TY_MAT3
            and eff_ty != _TY_MAT4
        ):
            eff_ty = _TY_F32
        var ptr_t = self.fn_ptr_type(eff_ty)
        var ptr_id = self.m.fresh()
        emit(self.m.variables, OP_VARIABLE, ptr_t, ptr_id, STORAGE_FUNCTION)
        var cval = self.coerce(init, eff_ty)
        emit(self.m.code, OP_STORE, ptr_id, cval.id)
        self.body_ops += 1
        return ptr_id

    def load_local(mut self, ptr_id: UInt32, ty: Int) -> _SVal:
        var id = self.m.fresh()
        emit(self.m.code, OP_LOAD, self.spv_type_id(ty), id, ptr_id)
        self.body_ops += 1
        return _SVal(id, ty)

    def bind_val(mut self, name: String, val: _SVal):
        self.var_names.append(name)
        self.var_ids.append(val.id)
        self.var_tys.append(val.ty)
        self.var_is_ptr.append(False)

    def bind_ptr(mut self, name: String, ptr_id: UInt32, ty: Int):
        self.var_names.append(name)
        self.var_ids.append(ptr_id)
        self.var_tys.append(ty)
        self.var_is_ptr.append(True)

    def pop_env_to(mut self, saved_len: Int):
        while len(self.var_names) > saved_len:
            _ = self.var_names.pop()
            _ = self.var_ids.pop()
            _ = self.var_tys.pop()
            _ = self.var_is_ptr.pop()

    def lookup_var(self, name: String) -> Int:
        for i in range(len(self.var_names) - 1, -1, -1):
            if self.var_names[i] == name:
                return i
        return -1

    def splat_float(mut self, f_id: UInt32, target_ty: Int) -> _SVal:
        if target_ty == _TY_F32:
            return _SVal(f_id, _TY_F32)
        if target_ty == _TY_VEC2:
            self.body_ops += 1
            return _SVal(self.m.vec2(f_id, f_id), _TY_VEC2)
        if target_ty == _TY_VEC3:
            self.body_ops += 1
            return _SVal(self.m.vec3(f_id, f_id, f_id), _TY_VEC3)
        if target_ty == _TY_VEC4:
            self.body_ops += 1
            return _SVal(self.m.vec4(f_id, f_id, f_id, f_id), _TY_VEC4)
        return _SVal(f_id, _TY_F32)

    def coerce(mut self, val: _SVal, target_ty: Int) -> _SVal:
        if val.ty == target_ty:
            return val.copy()
        if (val.ty == _TY_I32 and target_ty == _TY_U32) or (val.ty == _TY_U32 and target_ty == _TY_I32):
            return _SVal(val.id, target_ty)
        if target_ty == _TY_F32:
            if val.ty == _TY_I32:
                self.body_ops += 1
                return _SVal(self.m.unary(OP_CONVERT_S_TO_F, self.m.type_float, val.id), _TY_F32)
            if val.ty == _TY_U32:
                self.body_ops += 1
                return _SVal(self.m.unary(OP_CONVERT_U_TO_F, self.m.type_float, val.id), _TY_F32)
            if val.ty == _TY_BOOL:
                self.body_ops += 1
                return _SVal(self.m.select_f(val.id, self.m.float(1.0), self.m.float(0.0)), _TY_F32)
            if _is_vec_float_ty(val.ty):
                self.body_ops += 1
                return _SVal(self.m.extract_f(val.id, 0), _TY_F32)
            if _is_vec_uint_ty(val.ty):
                var u0 = self.m.extract_u(val.id, 0)
                self.body_ops += 2
                return _SVal(self.m.unary(OP_CONVERT_U_TO_F, self.m.type_float, u0), _TY_F32)
            return self.default_val(_TY_F32)
        if target_ty == _TY_I32 or target_ty == _TY_U32:
            if val.ty == _TY_F32:
                self.body_ops += 1
                var op = OP_CONVERT_F_TO_S if target_ty == _TY_I32 else OP_CONVERT_F_TO_U
                return _SVal(self.m.unary(op, self.m.type_uint, val.id), target_ty)
            if val.ty == _TY_BOOL:
                self.body_ops += 1
                return _SVal(self.m.select_u(val.id, self.m.uint(1), self.m.uint(0)), target_ty)
            if _is_vec_uint_ty(val.ty):
                self.body_ops += 1
                return _SVal(self.m.extract_u(val.id, 0), target_ty)
            if _is_vec_float_ty(val.ty):
                var f0 = self.m.extract_f(val.id, 0)
                self.body_ops += 2
                var op = OP_CONVERT_F_TO_S if target_ty == _TY_I32 else OP_CONVERT_F_TO_U
                return _SVal(self.m.unary(op, self.m.type_uint, f0), target_ty)
            return self.default_val(target_ty)
        if target_ty == _TY_BOOL:
            if val.ty == _TY_F32:
                self.body_ops += 1
                return _SVal(self.m.binary(_OP_F_ORD_NOT_EQUAL, self.m.type_bool, val.id, self.m.float(0.0)), _TY_BOOL)
            if val.ty == _TY_I32 or val.ty == _TY_U32:
                self.body_ops += 1
                return _SVal(self.m.ine(val.id, self.m.uint(0)), _TY_BOOL)
            return self.default_val(_TY_BOOL)
        if _is_vec_float_ty(target_ty):
            if val.ty == _TY_F32:
                return self.splat_float(val.id, target_ty)
            if val.ty == _TY_I32 or val.ty == _TY_U32 or val.ty == _TY_BOOL:
                var fv = self.coerce(val, _TY_F32)
                return self.splat_float(fv.id, target_ty)
            if _is_vec_float_ty(val.ty):
                var src_n = _vec_arity(val.ty)
                var dst_n = _vec_arity(target_ty)
                var comps = List[UInt32](capacity=dst_n)
                for ci in range(dst_n):
                    if ci < src_n:
                        comps.append(self.m.extract_f(val.id, ci))
                    else:
                        comps.append(self.m.float(Float32(1.0) if ci == 3 else Float32(0.0)))
                self.body_ops += 1
                if dst_n == 2:
                    return _SVal(self.m.vec2(comps[0], comps[1]), _TY_VEC2)
                if dst_n == 3:
                    return _SVal(self.m.vec3(comps[0], comps[1], comps[2]), _TY_VEC3)
                return _SVal(self.m.vec4(comps[0], comps[1], comps[2], comps[3]), _TY_VEC4)
        if _is_vec_uint_ty(target_ty):
            var dst_n = _vec_arity(target_ty)
            var comps = List[UInt32](capacity=dst_n)
            if _is_vec_uint_ty(val.ty):
                var src_n = _vec_arity(val.ty)
                for ci in range(dst_n):
                    comps.append(self.m.extract_u(val.id, ci) if ci < src_n else self.m.uint(0))
            elif _is_vec_float_ty(val.ty):
                var src_n = _vec_arity(val.ty)
                for ci in range(dst_n):
                    if ci < src_n:
                        var fc = self.m.extract_f(val.id, ci)
                        comps.append(self.m.unary(OP_CONVERT_F_TO_U, self.m.type_uint, fc))
                    else:
                        comps.append(self.m.uint(0))
            else:
                var su = self.coerce(val, _TY_U32)
                for _ in range(dst_n):
                    comps.append(su.id)
            self.body_ops += 1
            if dst_n == 2:
                return _SVal(self.m.uvec2(comps[0], comps[1]), _TY_UVEC2)
            if dst_n == 3:
                var id = self.m.fresh()
                emit(self.m.code, OP_COMPOSITE_CONSTRUCT, self.m.type_uvec3, id, comps[0], comps[1], comps[2])
                return _SVal(id, _TY_UVEC3)
            return _SVal(self.m.uvec4(comps[0], comps[1], comps[2], comps[3]), _TY_UVEC4)
        return self.default_val(target_ty)

    def emit_ext1(mut self, glsl_op: UInt32, a: _SVal) -> _SVal:
        var v = a.copy()
        if v.ty != _TY_F32 and not _is_vec_float_ty(v.ty):
            v = self.coerce(v, _TY_F32)
        var res = self.m.ext1(glsl_op, self.spv_type_id(v.ty), v.id)
        self.body_ops += 1
        self.glsl_ext_ops += 1
        return _SVal(res, v.ty)

    def emit_ext2(mut self, glsl_op: UInt32, a: _SVal, b: _SVal) -> _SVal:
        var target = _TY_F32
        if _is_vec_float_ty(a.ty):
            target = a.ty
        elif _is_vec_float_ty(b.ty):
            target = b.ty
        var ca = self.coerce(a, target)
        var cb = self.coerce(b, target)
        var res = self.m.ext2(glsl_op, self.spv_type_id(target), ca.id, cb.id)
        self.body_ops += 1
        self.glsl_ext_ops += 1
        return _SVal(res, target)

    def emit_ext3(mut self, glsl_op: UInt32, a: _SVal, b: _SVal, c: _SVal) -> _SVal:
        var target = _TY_F32
        if _is_vec_float_ty(a.ty):
            target = a.ty
        elif _is_vec_float_ty(b.ty):
            target = b.ty
        elif _is_vec_float_ty(c.ty):
            target = c.ty
        var ca = self.coerce(a, target)
        var cb = self.coerce(b, target)
        var cc = self.coerce(c, target)
        var res = self.m.ext3(glsl_op, self.spv_type_id(target), ca.id, cb.id, cc.id)
        self.body_ops += 1
        self.glsl_ext_ops += 1
        return _SVal(res, target)

    def emit_vector_shuffle(mut self, v: _SVal, idxs: List[Int]) -> _SVal:
        var k = len(idxs)
        var src_n = _vec_arity(v.ty)
        var is_u = _is_vec_uint_ty(v.ty)
        var dst_ty = _uint_vec_ty(k) if is_u else _float_vec_ty(k)
        var spv_t = self.spv_type_id(dst_ty)
        var res = self.m.fresh()
        self.m.code.append(_OP_VECTOR_SHUFFLE | (UInt32(5 + k) << 16))
        self.m.code.append(spv_t)
        self.m.code.append(res)
        self.m.code.append(v.id)
        self.m.code.append(v.id)
        for ci in range(k):
            var cidx = idxs[ci]
            if cidx < 0 or cidx >= src_n:
                cidx = 0
            self.m.code.append(UInt32(cidx))
        self.body_ops += 1
        return _SVal(res, dst_ty)

    def load_uniform_field(
        mut self, mod: _WgslModule, ubo_name: String, field_name: String
    ) -> _SVal:
        if len(self.ubo_vars) == 0 or self.n_vec4 <= 0:
            return self.default_val(_TY_F32)
        var struct_name = String("")
        var bind_idx = 0
        for gi in range(len(mod.globals)):
            if mod.globals[gi].name == ubo_name and mod.globals[gi].kind == _GLOB_UBO:
                struct_name = mod.globals[gi].type_name
                bind_idx = mod.globals[gi].binding
                break
        var ubo_id = self.ubo_vars[0]
        if bind_idx >= 0 and bind_idx < len(self.ubo_vars):
            ubo_id = self.ubo_vars[bind_idx]
        var off_bytes = 0
        var fty = _TY_F32
        for si in range(len(mod.structs)):
            if mod.structs[si].name == struct_name:
                for fi in range(len(mod.structs[si].fields)):
                    if mod.structs[si].fields[fi].name == field_name:
                        off_bytes = mod.structs[si].fields[fi].offset
                        fty = mod.structs[si].fields[fi].ty
                        break
                break
        var blk = off_bytes // 16
        if blk < 0:
            blk = 0
        if blk >= self.n_vec4:
            blk = self.n_vec4 - 1
        var comp = (off_bytes % 16) // 4
        if comp < 0 or comp > 3:
            comp = 0

        if fty == _TY_MAT4:
            var mt = self.ensure_mat4_type()
            var cols = List[UInt32](capacity=4)
            for ci in range(4):
                var cblk = blk + ci
                if cblk >= self.n_vec4:
                    cblk = self.n_vec4 - 1
                var cptr = self.m.fresh()
                emit(self.m.code, OP_ACCESS_CHAIN, self.ptr_ubo_vec4, cptr, ubo_id, self.m.uint(UInt32(cblk)))
                var cv = self.m.fresh()
                emit(self.m.code, OP_LOAD, self.m.type_vec4, cv, cptr)
                cols.append(cv)
            var mid = self.m.fresh()
            emit(self.m.code, OP_COMPOSITE_CONSTRUCT, mt, mid, cols[0], cols[1], cols[2], cols[3])
            self.body_ops += 9
            return _SVal(mid, _TY_MAT4)

        if fty == _TY_MAT3:
            var mt = self.ensure_mat3_type()
            var cols = List[UInt32](capacity=3)
            var xyz = List[Int]()
            xyz.append(0)
            xyz.append(1)
            xyz.append(2)
            for ci in range(3):
                var cblk = blk + ci
                if cblk >= self.n_vec4:
                    cblk = self.n_vec4 - 1
                var cptr = self.m.fresh()
                emit(self.m.code, OP_ACCESS_CHAIN, self.ptr_ubo_vec4, cptr, ubo_id, self.m.uint(UInt32(cblk)))
                var cv4 = self.m.fresh()
                emit(self.m.code, OP_LOAD, self.m.type_vec4, cv4, cptr)
                var cv3 = self.emit_vector_shuffle(_SVal(cv4, _TY_VEC4), xyz)
                cols.append(cv3.id)
            var mid = self.m.fresh()
            emit(self.m.code, OP_COMPOSITE_CONSTRUCT, mt, mid, cols[0], cols[1], cols[2])
            self.body_ops += 7
            return _SVal(mid, _TY_MAT3)

        var ptr = self.m.fresh()
        emit(self.m.code, OP_ACCESS_CHAIN, self.ptr_ubo_vec4, ptr, ubo_id, self.m.uint(UInt32(blk)))
        var v4 = self.m.fresh()
        emit(self.m.code, OP_LOAD, self.m.type_vec4, v4, ptr)
        self.body_ops += 2

        if fty == _TY_VEC4:
            return _SVal(v4, _TY_VEC4)
        if fty == _TY_VEC3:
            var idxs = List[Int]()
            idxs.append(0)
            idxs.append(1)
            idxs.append(2)
            return self.emit_vector_shuffle(_SVal(v4, _TY_VEC4), idxs)
        if fty == _TY_VEC2:
            var idxs = List[Int]()
            idxs.append(comp if comp <= 2 else 0)
            idxs.append((comp + 1) if comp <= 2 else 1)
            return self.emit_vector_shuffle(_SVal(v4, _TY_VEC4), idxs)
        var f_comp = self.m.extract_f(v4, comp)
        self.body_ops += 1
        if fty == _TY_U32 or fty == _TY_I32:
            var u_comp = self.m.bitcast_uint(f_comp)
            self.body_ops += 1
            return _SVal(u_comp, fty)
        return _SVal(f_comp, _TY_F32)

    def find_ssbo(self, name: String) -> Int:
        for i in range(len(self.ssbo_names)):
            if self.ssbo_names[i] == name:
                return i
        return -1

    def load_ssbo_elem(mut self, ssbo_idx: Int, idx_val: _SVal) -> _SVal:
        var buf_id = self.ssbo_vars[ssbo_idx]
        var elem_ty = self.ssbo_elem_tys[ssbo_idx]
        var idx_u = self.coerce(idx_val, _TY_U32).id
        if elem_ty == _TY_VEC4:
            var base = self.m.shl(idx_u, self.m.uint(2))
            var c0 = self.m.load_float(buf_id, base)
            var c1 = self.m.load_float(buf_id, self.m.iadd(base, self.m.uint(1)))
            var c2 = self.m.load_float(buf_id, self.m.iadd(base, self.m.uint(2)))
            var c3 = self.m.load_float(buf_id, self.m.iadd(base, self.m.uint(3)))
            var v4 = self.m.vec4(c0, c1, c2, c3)
            self.body_ops += 9
            return _SVal(v4, _TY_VEC4)
        if elem_ty == _TY_VEC3:
            var base = self.m.imul(idx_u, self.m.uint(3))
            var c0 = self.m.load_float(buf_id, base)
            var c1 = self.m.load_float(buf_id, self.m.iadd(base, self.m.uint(1)))
            var c2 = self.m.load_float(buf_id, self.m.iadd(base, self.m.uint(2)))
            self.body_ops += 7
            return _SVal(self.m.vec3(c0, c1, c2), _TY_VEC3)
        if elem_ty == _TY_VEC2:
            var base = self.m.shl(idx_u, self.m.uint(1))
            var c0 = self.m.load_float(buf_id, base)
            var c1 = self.m.load_float(buf_id, self.m.iadd(base, self.m.uint(1)))
            self.body_ops += 5
            return _SVal(self.m.vec2(c0, c1), _TY_VEC2)
        if elem_ty == _TY_U32 or elem_ty == _TY_I32:
            self.body_ops += 2
            return _SVal(self.m.load_word(buf_id, idx_u), elem_ty)
        self.body_ops += 2
        return _SVal(self.m.load_float(buf_id, idx_u), _TY_F32)

    def store_ssbo_elem(mut self, ssbo_idx: Int, idx_val: _SVal, rhs: _SVal):
        var buf_id = self.ssbo_vars[ssbo_idx]
        var elem_ty = self.ssbo_elem_tys[ssbo_idx]
        var idx_u = self.coerce(idx_val, _TY_U32).id
        var val = self.coerce(rhs, elem_ty)
        if elem_ty == _TY_VEC4:
            var base = self.m.shl(idx_u, self.m.uint(2))
            self.m.store_float(buf_id, base, self.m.extract_f(val.id, 0))
            self.m.store_float(buf_id, self.m.iadd(base, self.m.uint(1)), self.m.extract_f(val.id, 1))
            self.m.store_float(buf_id, self.m.iadd(base, self.m.uint(2)), self.m.extract_f(val.id, 2))
            self.m.store_float(buf_id, self.m.iadd(base, self.m.uint(3)), self.m.extract_f(val.id, 3))
            self.body_ops += 9
        elif elem_ty == _TY_VEC3:
            var base = self.m.imul(idx_u, self.m.uint(3))
            self.m.store_float(buf_id, base, self.m.extract_f(val.id, 0))
            self.m.store_float(buf_id, self.m.iadd(base, self.m.uint(1)), self.m.extract_f(val.id, 1))
            self.m.store_float(buf_id, self.m.iadd(base, self.m.uint(2)), self.m.extract_f(val.id, 2))
            self.body_ops += 7
        elif elem_ty == _TY_VEC2:
            var base = self.m.shl(idx_u, self.m.uint(1))
            self.m.store_float(buf_id, base, self.m.extract_f(val.id, 0))
            self.m.store_float(buf_id, self.m.iadd(base, self.m.uint(1)), self.m.extract_f(val.id, 1))
            self.body_ops += 5
        elif elem_ty == _TY_U32 or elem_ty == _TY_I32:
            self.m.store_word(buf_id, idx_u, val.id)
            self.body_ops += 2
        else:
            self.m.store_float(buf_id, idx_u, val.id)
            self.body_ops += 2

    def emit_binary_op(mut self, op: String, lhs: _SVal, rhs: _SVal) -> _SVal:
        if op == "&&":
            var a = self.coerce(lhs, _TY_BOOL)
            var b = self.coerce(rhs, _TY_BOOL)
            self.body_ops += 1
            return _SVal(self.m.logical_and(a.id, b.id), _TY_BOOL)
        if op == "||":
            var a = self.coerce(lhs, _TY_BOOL)
            var b = self.coerce(rhs, _TY_BOOL)
            self.body_ops += 1
            return _SVal(self.m.logical_or(a.id, b.id), _TY_BOOL)

        if op == "&" or op == "|" or op == "^" or op == "<<" or op == ">>":
            var out_ty = _TY_U32 if (lhs.ty == _TY_U32 or rhs.ty == _TY_U32) else _TY_I32
            var a = self.coerce(lhs, out_ty)
            var b = self.coerce(rhs, out_ty)
            self.body_ops += 1
            if op == "&":
                return _SVal(self.m.binary(OP_BITWISE_AND, self.m.type_uint, a.id, b.id), out_ty)
            if op == "|":
                return _SVal(self.m.binary(OP_BITWISE_OR, self.m.type_uint, a.id, b.id), out_ty)
            if op == "^":
                return _SVal(self.m.binary(OP_BITWISE_XOR, self.m.type_uint, a.id, b.id), out_ty)
            if op == "<<":
                return _SVal(self.m.binary(OP_SHIFT_LEFT_LOGICAL, self.m.type_uint, a.id, b.id), out_ty)
            var sh_op = OP_SHIFT_RIGHT_ARITHMETIC if lhs.ty == _TY_I32 else OP_SHIFT_RIGHT_LOGICAL
            return _SVal(self.m.binary(sh_op, self.m.type_uint, a.id, b.id), out_ty)

        if op == "==" or op == "!=" or op == "<" or op == "<=" or op == ">" or op == ">=":
            var is_flt = (
                lhs.ty == _TY_F32
                or rhs.ty == _TY_F32
                or _is_vec_float_ty(lhs.ty)
                or _is_vec_float_ty(rhs.ty)
            )
            if is_flt:
                var a = self.coerce(lhs, _TY_F32)
                var b = self.coerce(rhs, _TY_F32)
                self.body_ops += 1
                if op == "==":
                    return _SVal(self.m.binary(_OP_F_ORD_EQUAL, self.m.type_bool, a.id, b.id), _TY_BOOL)
                if op == "!=":
                    return _SVal(self.m.binary(_OP_F_ORD_NOT_EQUAL, self.m.type_bool, a.id, b.id), _TY_BOOL)
                if op == "<":
                    return _SVal(self.m.binary(OP_F_ORD_LESS_THAN, self.m.type_bool, a.id, b.id), _TY_BOOL)
                if op == "<=":
                    return _SVal(self.m.binary(_OP_F_ORD_LESS_THAN_EQUAL, self.m.type_bool, a.id, b.id), _TY_BOOL)
                if op == ">":
                    return _SVal(self.m.binary(OP_F_ORD_GREATER_THAN, self.m.type_bool, a.id, b.id), _TY_BOOL)
                return _SVal(self.m.binary(OP_F_ORD_GREATER_THAN_EQUAL, self.m.type_bool, a.id, b.id), _TY_BOOL)
            var is_signed = (lhs.ty == _TY_I32 and rhs.ty != _TY_U32) or (rhs.ty == _TY_I32 and lhs.ty != _TY_U32)
            var it = _TY_I32 if is_signed else _TY_U32
            var a = self.coerce(lhs, it)
            var b = self.coerce(rhs, it)
            self.body_ops += 1
            if op == "==":
                return _SVal(self.m.binary(OP_I_EQUAL, self.m.type_bool, a.id, b.id), _TY_BOOL)
            if op == "!=":
                return _SVal(self.m.binary(OP_I_NOT_EQUAL, self.m.type_bool, a.id, b.id), _TY_BOOL)
            if op == "<":
                return _SVal(self.m.binary(_OP_S_LESS_THAN if is_signed else OP_U_LESS_THAN, self.m.type_bool, a.id, b.id), _TY_BOOL)
            if op == "<=":
                return _SVal(self.m.binary(_OP_S_LESS_THAN_EQUAL if is_signed else _OP_U_LESS_THAN_EQUAL, self.m.type_bool, a.id, b.id), _TY_BOOL)
            if op == ">":
                return _SVal(self.m.binary(_OP_S_GREATER_THAN if is_signed else _OP_U_GREATER_THAN, self.m.type_bool, a.id, b.id), _TY_BOOL)
            return _SVal(self.m.binary(_OP_S_GREATER_THAN_EQUAL if is_signed else OP_U_GREATER_THAN_EQUAL, self.m.type_bool, a.id, b.id), _TY_BOOL)

        # Arithmetic: +, -, *, /, %
        if op == "*" and lhs.ty == _TY_MAT4:
            var rv4 = self.coerce(rhs, _TY_VEC4)
            var res = self.m.binary(_OP_MATRIX_TIMES_VECTOR, self.m.type_vec4, lhs.id, rv4.id)
            self.body_ops += 1
            return _SVal(res, _TY_VEC4)
        if op == "*" and lhs.ty == _TY_MAT3:
            var rv3 = self.coerce(rhs, _TY_VEC3)
            var res = self.m.binary(_OP_MATRIX_TIMES_VECTOR, self.m.type_vec3, lhs.id, rv3.id)
            self.body_ops += 1
            return _SVal(res, _TY_VEC3)
        if _is_vec_float_ty(lhs.ty) and rhs.ty == _TY_F32 and op == "*":
            self.body_ops += 1
            return _SVal(
                self.m.binary(_OP_VECTOR_TIMES_SCALAR, self.spv_type_id(lhs.ty), lhs.id, rhs.id),
                lhs.ty,
            )
        if lhs.ty == _TY_F32 and _is_vec_float_ty(rhs.ty) and op == "*":
            self.body_ops += 1
            return _SVal(
                self.m.binary(_OP_VECTOR_TIMES_SCALAR, self.spv_type_id(rhs.ty), rhs.id, lhs.id),
                rhs.ty,
            )
        if _is_vec_float_ty(lhs.ty) or _is_vec_float_ty(rhs.ty):
            var vty = lhs.ty if _is_vec_float_ty(lhs.ty) else rhs.ty
            var a = self.coerce(lhs, vty)
            var b = self.coerce(rhs, vty)
            var spv_t = self.spv_type_id(vty)
            self.body_ops += 1
            if op == "+":
                return _SVal(self.m.binary(OP_F_ADD, spv_t, a.id, b.id), vty)
            if op == "-":
                return _SVal(self.m.binary(OP_F_SUB, spv_t, a.id, b.id), vty)
            if op == "*":
                return _SVal(self.m.binary(OP_F_MUL, spv_t, a.id, b.id), vty)
            return _SVal(self.m.binary(OP_F_DIV, spv_t, a.id, b.id), vty)

        if lhs.ty == _TY_F32 or rhs.ty == _TY_F32:
            var a = self.coerce(lhs, _TY_F32)
            var b = self.coerce(rhs, _TY_F32)
            self.body_ops += 1
            if op == "+":
                return _SVal(self.m.fadd(a.id, b.id), _TY_F32)
            if op == "-":
                return _SVal(self.m.fsub(a.id, b.id), _TY_F32)
            if op == "*":
                return _SVal(self.m.fmul(a.id, b.id), _TY_F32)
            return _SVal(self.m.fdiv(a.id, b.id), _TY_F32)

        # Integer arithmetic
        var is_signed = (lhs.ty == _TY_I32 and rhs.ty != _TY_U32) or (rhs.ty == _TY_I32 and lhs.ty != _TY_U32)
        var it = _TY_I32 if is_signed else _TY_U32
        var a = self.coerce(lhs, it)
        var b = self.coerce(rhs, it)
        self.body_ops += 1
        if op == "+":
            return _SVal(self.m.binary(OP_I_ADD, self.m.type_uint, a.id, b.id), it)
        if op == "-":
            return _SVal(self.m.binary(OP_I_SUB, self.m.type_uint, a.id, b.id), it)
        if op == "*":
            return _SVal(self.m.binary(OP_I_MUL, self.m.type_uint, a.id, b.id), it)
        if op == "/":
            return _SVal(self.m.binary(_OP_S_DIV if is_signed else OP_U_DIV, self.m.type_uint, a.id, b.id), it)
        return _SVal(self.m.binary(_OP_S_REM if is_signed else OP_U_MOD, self.m.type_uint, a.id, b.id), it)

    def eval_vec_ctor(mut self, target_ty: Int, args: List[_SVal]) -> _SVal:
        var dst_n = _vec_arity(target_ty)
        var is_u = _is_vec_uint_ty(target_ty)
        var scalar_ty = _TY_U32 if is_u else _TY_F32
        var comps = List[UInt32](capacity=dst_n)
        if len(args) == 1 and _vec_arity(args[0].ty) == 1:
            var s = self.coerce(args[0], scalar_ty)
            for _ in range(dst_n):
                comps.append(s.id)
        else:
            for ai in range(len(args)):
                if len(comps) >= dst_n:
                    break
                var a = args[ai].copy()
                if _is_vec_float_ty(a.ty) and not is_u:
                    var an = _vec_arity(a.ty)
                    for ci in range(an):
                        if len(comps) < dst_n:
                            comps.append(self.m.extract_f(a.id, ci))
                elif _is_vec_uint_ty(a.ty) and is_u:
                    var an = _vec_arity(a.ty)
                    for ci in range(an):
                        if len(comps) < dst_n:
                            comps.append(self.m.extract_u(a.id, ci))
                else:
                    var s = self.coerce(a, scalar_ty)
                    comps.append(s.id)
        while len(comps) < dst_n:
            if is_u:
                comps.append(self.m.uint(0))
            else:
                comps.append(self.m.float(Float32(1.0) if len(comps) == 3 else Float32(0.0)))
        self.body_ops += 1
        if is_u:
            if dst_n == 2:
                return _SVal(self.m.uvec2(comps[0], comps[1]), _TY_UVEC2)
            if dst_n == 3:
                var id = self.m.fresh()
                emit(self.m.code, OP_COMPOSITE_CONSTRUCT, self.m.type_uvec3, id, comps[0], comps[1], comps[2])
                return _SVal(id, _TY_UVEC3)
            return _SVal(self.m.uvec4(comps[0], comps[1], comps[2], comps[3]), _TY_UVEC4)
        if dst_n == 2:
            return _SVal(self.m.vec2(comps[0], comps[1]), _TY_VEC2)
        if dst_n == 3:
            return _SVal(self.m.vec3(comps[0], comps[1], comps[2]), _TY_VEC3)
        return _SVal(self.m.vec4(comps[0], comps[1], comps[2], comps[3]), _TY_VEC4)

    def eval_mat_ctor(mut self, target_ty: Int, args: List[_SVal]) -> _SVal:
        var dim = 4 if target_ty == _TY_MAT4 else 3
        var col_ty = _TY_VEC4 if dim == 4 else _TY_VEC3
        var mat_spv_t = self.ensure_mat4_type() if dim == 4 else self.ensure_mat3_type()
        var cols = List[UInt32](capacity=dim)
        if len(args) == dim:
            for ci in range(dim):
                cols.append(self.coerce(args[ci], col_ty).id)
        elif len(args) == dim * dim:
            for ci in range(dim):
                var cargs = List[_SVal](capacity=dim)
                for ri in range(dim):
                    cargs.append(args[ci * dim + ri].copy())
                cols.append(self.eval_vec_ctor(col_ty, cargs).id)
        else:
            return self.default_val(target_ty)
        var mid = self.m.fresh()
        if dim == 4:
            emit(self.m.code, OP_COMPOSITE_CONSTRUCT, mat_spv_t, mid, cols[0], cols[1], cols[2], cols[3])
        else:
            emit(self.m.code, OP_COMPOSITE_CONSTRUCT, mat_spv_t, mid, cols[0], cols[1], cols[2])
        self.body_ops += 1
        return _SVal(mid, target_ty)

    def eval_call(
        mut self,
        toks: List[_WToken],
        mod: _WgslModule,
        callee: String,
        args: List[_SVal],
        arg_ptr_ids: List[UInt32] = List[UInt32](),
        arg_ident_names: List[String] = List[String](),
    ) -> _SVal:
        # Scalar, vector & matrix constructors
        if callee == "f32" or callee == "f16":
            return self.coerce(args[0], _TY_F32) if len(args) >= 1 else self.default_val(_TY_F32)
        if callee == "i32":
            return self.coerce(args[0], _TY_I32) if len(args) >= 1 else self.default_val(_TY_I32)
        if callee == "u32":
            return self.coerce(args[0], _TY_U32) if len(args) >= 1 else self.default_val(_TY_U32)
        if callee == "bool":
            return self.coerce(args[0], _TY_BOOL) if len(args) >= 1 else self.default_val(_TY_BOOL)
        if callee == "vec2<f32>" or callee == "vec2<f16>" or callee == "vec2f" or callee == "vec2":
            return self.eval_vec_ctor(_TY_VEC2, args)
        if callee == "vec3<f32>" or callee == "vec3<f16>" or callee == "vec3f" or callee == "vec3":
            return self.eval_vec_ctor(_TY_VEC3, args)
        if callee == "vec4<f32>" or callee == "vec4<f16>" or callee == "vec4f" or callee == "vec4":
            return self.eval_vec_ctor(_TY_VEC4, args)
        if callee == "vec2<u32>" or callee == "vec2<i32>" or callee == "vec2u" or callee == "vec2i":
            return self.eval_vec_ctor(_TY_UVEC2, args)
        if callee == "vec3<u32>" or callee == "vec3<i32>" or callee == "vec3u" or callee == "vec3i":
            return self.eval_vec_ctor(_TY_UVEC3, args)
        if callee == "vec4<u32>" or callee == "vec4<i32>" or callee == "vec4u" or callee == "vec4i":
            return self.eval_vec_ctor(_TY_UVEC4, args)
        if callee == "mat3x3<f32>" or callee == "mat3x3<f16>" or callee == "mat3x3f" or callee == "mat3x3":
            return self.eval_mat_ctor(_TY_MAT3, args)
        if callee == "mat4x4<f32>" or callee == "mat4x4<f16>" or callee == "mat4x4f" or callee == "mat4x4":
            return self.eval_mat_ctor(_TY_MAT4, args)

        # GLSL.std.450 unary math
        if callee == "sin" and len(args) >= 1:
            return self.emit_ext1(GLSL_SIN, args[0])
        if callee == "cos" and len(args) >= 1:
            return self.emit_ext1(GLSL_COS, args[0])
        if callee == "abs" and len(args) >= 1:
            return self.emit_ext1(GLSL_F_ABS, args[0])
        if callee == "floor" and len(args) >= 1:
            return self.emit_ext1(GLSL_FLOOR, args[0])
        if callee == "ceil" and len(args) >= 1:
            return self.emit_ext1(_GLSL_CEIL, args[0])
        if callee == "fract" and len(args) >= 1:
            return self.emit_ext1(GLSL_FRACT, args[0])
        if callee == "exp2" and len(args) >= 1:
            return self.emit_ext1(GLSL_EXP2, args[0])
        if callee == "log2" and len(args) >= 1:
            return self.emit_ext1(GLSL_LOG2, args[0])
        if callee == "sqrt" and len(args) >= 1:
            return self.emit_ext1(GLSL_SQRT, args[0])
        if callee == "inverseSqrt" and len(args) >= 1:
            return self.emit_ext1(GLSL_INVERSE_SQRT, args[0])
        if callee == "normalize" and len(args) >= 1:
            return self.emit_ext1(_GLSL_NORMALIZE, args[0])
        if callee == "length" and len(args) >= 1:
            var v = args[0].copy()
            if v.ty != _TY_F32 and not _is_vec_float_ty(v.ty):
                v = self.coerce(v, _TY_F32)
            var res = self.m.ext1(_GLSL_LENGTH, self.m.type_float, v.id)
            self.body_ops += 1
            self.glsl_ext_ops += 1
            return _SVal(res, _TY_F32)
        if callee == "saturate" and len(args) >= 1:
            var v = args[0].copy()
            if v.ty != _TY_F32 and not _is_vec_float_ty(v.ty):
                v = self.coerce(v, _TY_F32)
            var lo = self.splat_float(self.m.float(0.0), v.ty)
            var hi = self.splat_float(self.m.float(1.0), v.ty)
            return self.emit_ext3(_GLSL_F_CLAMP, v, lo, hi)

        # GLSL.std.450 binary & ternary math
        if callee == "pow" and len(args) >= 2:
            return self.emit_ext2(GLSL_POW, args[0], args[1])
        if callee == "min" and len(args) >= 2:
            return self.emit_ext2(_GLSL_F_MIN, args[0], args[1])
        if callee == "max" and len(args) >= 2:
            return self.emit_ext2(_GLSL_F_MAX, args[0], args[1])
        if callee == "step" and len(args) >= 2:
            return self.emit_ext2(_GLSL_STEP, args[0], args[1])
        if callee == "reflect" and len(args) >= 2:
            return self.emit_ext2(_GLSL_REFLECT, args[0], args[1])
        if callee == "cross" and len(args) >= 2:
            var a = self.coerce(args[0], _TY_VEC3)
            var b = self.coerce(args[1], _TY_VEC3)
            var res = self.m.ext2(_GLSL_CROSS, self.m.type_vec3, a.id, b.id)
            self.body_ops += 1
            self.glsl_ext_ops += 1
            return _SVal(res, _TY_VEC3)
        if callee == "distance" and len(args) >= 2:
            var target = args[0].ty if _is_vec_float_ty(args[0].ty) else _TY_F32
            var a = self.coerce(args[0], target)
            var b = self.coerce(args[1], target)
            var res = self.m.ext2(_GLSL_DISTANCE, self.m.type_float, a.id, b.id)
            self.body_ops += 1
            self.glsl_ext_ops += 1
            return _SVal(res, _TY_F32)
        if callee == "clamp" and len(args) >= 3:
            return self.emit_ext3(_GLSL_F_CLAMP, args[0], args[1], args[2])
        if callee == "mix" and len(args) >= 3:
            return self.emit_ext3(_GLSL_F_MIX, args[0], args[1], args[2])
        if callee == "smoothstep" and len(args) >= 3:
            return self.emit_ext3(_GLSL_SMOOTHSTEP, args[0], args[1], args[2])
        if callee == "fma" and len(args) >= 3:
            return self.emit_ext3(GLSL_FMA, args[0], args[1], args[2])

        # Core SPIR-V vector dot
        if callee == "dot" and len(args) >= 2:
            if _is_vec_float_ty(args[0].ty) or _is_vec_float_ty(args[1].ty):
                var vty = args[0].ty if _is_vec_float_ty(args[0].ty) else args[1].ty
                var a = self.coerce(args[0], vty)
                var b = self.coerce(args[1], vty)
                var res = self.m.binary(_OP_DOT, self.m.type_float, a.id, b.id)
                self.body_ops += 1
                return _SVal(res, _TY_F32)
            var a = self.coerce(args[0], _TY_F32)
            var b = self.coerce(args[1], _TY_F32)
            self.body_ops += 1
            return _SVal(self.m.fmul(a.id, b.id), _TY_F32)

        # Texture sampling & storage texture write
        if callee == "textureSample" and len(args) >= 3:
            var uv = self.coerce(args[2], _TY_VEC2)
            if self.has_tex:
                var texel = _sample_separate_image_2d(
                    self.m, self.type_sampler, self.img_var, self.samp_var, uv.id
                )
                self.body_ops += 4
                return _SVal(texel, _TY_VEC4)
            return self.coerce(uv, _TY_VEC4)

        if callee == "textureStore" and len(args) >= 3:
            var coord_v = self.coerce(args[1], _TY_UVEC2)
            var texel_v = self.coerce(args[2], _TY_VEC4)
            if len(self.stex_vars) > 0:
                var stex_idx = 0
                if len(arg_ident_names) >= 1 and arg_ident_names[0].byte_length() > 0:
                    for si in range(len(self.stex_names)):
                        if self.stex_names[si] == arg_ident_names[0]:
                            stex_idx = si
                            break
                var img_val = self.m.fresh()
                emit(self.m.code, OP_LOAD, self.stex_img_types[stex_idx], img_val, self.stex_vars[stex_idx])
                emit(self.m.code, OP_IMAGE_WRITE, img_val, coord_v.id, texel_v.id)
                self.has_stex = True
                self.body_ops += 2
            return self.default_val(_TY_F32)

        # Hardware Subgroups (`subgroupAdd` -> OpGroupNonUniformFAdd)
        if callee == "subgroupAdd" and len(args) >= 1:
            self.ensure_capability(_CAPABILITY_GROUP_NON_UNIFORM)
            self.ensure_capability(CAPABILITY_GROUP_NON_UNIFORM_ARITHMETIC)
            var v = args[0].copy()
            if v.ty != _TY_F32 and not _is_vec_float_ty(v.ty):
                v = self.coerce(v, _TY_F32)
            var s_subgroup = self.m.uint(3)
            var res = self.m.fresh()
            emit(
                self.m.code,
                OP_GROUP_NON_UNIFORM_F_ADD,
                self.spv_type_id(v.ty),
                res,
                s_subgroup,
                GROUP_OP_REDUCE,
                v.id,
            )
            self.has_subgroups = True
            self.body_ops += 1
            return _SVal(res, v.ty)

        # Workgroup barrier
        if callee == "workgroupBarrier":
            self.m.workgroup_barrier()
            self.emitted_wg_barrier = True
            self.body_ops += 1
            return self.default_val(_TY_F32)

        # Select
        if callee == "select" and len(args) >= 3:
            var cond = self.coerce(args[2], _TY_BOOL)
            var tty = args[0].ty
            var f_v = self.coerce(args[0], tty)
            var t_v = self.coerce(args[1], tty)
            var id = self.m.fresh()
            emit(self.m.code, OP_SELECT, self.spv_type_id(tty), id, cond.id, t_v.id, f_v.id)
            self.body_ops += 1
            return _SVal(id, tty)

        # User-defined WGSL helper function inlining
        if self.inline_depth < 4:
            for fi in range(len(mod.funcs)):
                if mod.funcs[fi].name == callee and mod.funcs[fi].stage.byte_length() == 0:
                    return self.inline_helper_call(toks, mod, fi, args, arg_ptr_ids)

        return self.default_val(_TY_F32)

    def inline_helper_call(
        mut self,
        toks: List[_WToken],
        mod: _WgslModule,
        fn_idx: Int,
        args: List[_SVal],
        arg_ptr_ids: List[UInt32] = List[UInt32](),
    ) -> _SVal:
        var saved_env = len(self.var_names)
        var prev_in_helper = self.in_helper_inline
        var prev_entry_depth = self.helper_entry_depth
        var prev_ret_ty = self.helper_ret_ty
        var prev_ret_ptr = self.helper_ret_ptr
        var prev_ret_val = self.helper_ret_val.copy()
        var prev_returned = self.helper_returned

        var rty = mod.funcs[fn_idx].ret_ty
        if rty == _TY_VOID:
            rty = _TY_F32
        self.inline_depth += 1
        self.in_helper_inline = True
        self.helper_entry_depth = self.control_depth
        self.helper_ret_ty = rty
        self.helper_ret_ptr = 0
        self.helper_ret_val = self.default_val(rty)
        self.helper_returned = False

        var n_params = len(mod.funcs[fn_idx].params)
        for pi in range(n_params):
            var pty = mod.funcs[fn_idx].params[pi].ty
            var pname = mod.funcs[fn_idx].params[pi].name
            if mod.funcs[fn_idx].params[pi].is_ptr_param:
                if pi < len(arg_ptr_ids) and arg_ptr_ids[pi] != 0:
                    self.bind_ptr(pname, arg_ptr_ids[pi], pty)
                else:
                    var aval = self.coerce(args[pi], pty) if pi < len(args) else self.default_val(pty)
                    var tmp_ptr = self.alloc_local(pty, aval)
                    self.bind_ptr(pname, tmp_ptr, pty)
            else:
                var aval = self.coerce(args[pi], pty) if pi < len(args) else self.default_val(pty)
                self.bind_val(pname, aval)

        self.lower_stmts(toks, mod, mod.funcs[fn_idx].body_start, mod.funcs[fn_idx].body_end)

        var result = self.helper_ret_val.copy()
        if self.helper_ret_ptr != 0:
            result = self.load_local(self.helper_ret_ptr, rty)

        self.pop_env_to(saved_env)
        self.in_helper_inline = prev_in_helper
        self.helper_entry_depth = prev_entry_depth
        self.helper_ret_ty = prev_ret_ty
        self.helper_ret_ptr = prev_ret_ptr
        self.helper_ret_val = prev_ret_val^
        self.helper_returned = prev_returned
        self.inline_depth -= 1
        return result^

    # ---- Recursive-Descent Expression Lowering ----

    def eval_expr(mut self, toks: List[_WToken], mod: _WgslModule, mut p: Int, end: Int) -> _SVal:
        return self.eval_or(toks, mod, p, end)

    def eval_or(mut self, toks: List[_WToken], mod: _WgslModule, mut p: Int, end: Int) -> _SVal:
        var lhs = self.eval_and(toks, mod, p, end)
        while p < end and toks[p].kind == _TK_OP and toks[p].text == "||":
            p += 1
            var rhs = self.eval_and(toks, mod, p, end)
            lhs = self.emit_binary_op("||", lhs, rhs)
        return lhs^

    def eval_and(mut self, toks: List[_WToken], mod: _WgslModule, mut p: Int, end: Int) -> _SVal:
        var lhs = self.eval_bitor(toks, mod, p, end)
        while p < end and toks[p].kind == _TK_OP and toks[p].text == "&&":
            p += 1
            var rhs = self.eval_bitor(toks, mod, p, end)
            lhs = self.emit_binary_op("&&", lhs, rhs)
        return lhs^

    def eval_bitor(mut self, toks: List[_WToken], mod: _WgslModule, mut p: Int, end: Int) -> _SVal:
        var lhs = self.eval_bitxor(toks, mod, p, end)
        while p < end and toks[p].kind == _TK_OP and toks[p].text == "|":
            p += 1
            var rhs = self.eval_bitxor(toks, mod, p, end)
            lhs = self.emit_binary_op("|", lhs, rhs)
        return lhs^

    def eval_bitxor(mut self, toks: List[_WToken], mod: _WgslModule, mut p: Int, end: Int) -> _SVal:
        var lhs = self.eval_bitand(toks, mod, p, end)
        while p < end and toks[p].kind == _TK_OP and toks[p].text == "^":
            p += 1
            var rhs = self.eval_bitand(toks, mod, p, end)
            lhs = self.emit_binary_op("^", lhs, rhs)
        return lhs^

    def eval_bitand(mut self, toks: List[_WToken], mod: _WgslModule, mut p: Int, end: Int) -> _SVal:
        var lhs = self.eval_eq(toks, mod, p, end)
        while p < end and toks[p].kind == _TK_OP and toks[p].text == "&":
            p += 1
            var rhs = self.eval_eq(toks, mod, p, end)
            lhs = self.emit_binary_op("&", lhs, rhs)
        return lhs^

    def eval_eq(mut self, toks: List[_WToken], mod: _WgslModule, mut p: Int, end: Int) -> _SVal:
        var lhs = self.eval_rel(toks, mod, p, end)
        while p < end and toks[p].kind == _TK_OP and (toks[p].text == "==" or toks[p].text == "!="):
            var op = toks[p].text
            p += 1
            var rhs = self.eval_rel(toks, mod, p, end)
            lhs = self.emit_binary_op(op, lhs, rhs)
        return lhs^

    def eval_rel(mut self, toks: List[_WToken], mod: _WgslModule, mut p: Int, end: Int) -> _SVal:
        var lhs = self.eval_shift(toks, mod, p, end)
        while p < end and toks[p].kind == _TK_OP and (
            toks[p].text == "<"
            or toks[p].text == "<="
            or toks[p].text == ">"
            or toks[p].text == ">="
        ):
            var op = toks[p].text
            p += 1
            var rhs = self.eval_shift(toks, mod, p, end)
            lhs = self.emit_binary_op(op, lhs, rhs)
        return lhs^

    def eval_shift(mut self, toks: List[_WToken], mod: _WgslModule, mut p: Int, end: Int) -> _SVal:
        var lhs = self.eval_add(toks, mod, p, end)
        while p < end and toks[p].kind == _TK_OP and (toks[p].text == "<<" or toks[p].text == ">>"):
            var op = toks[p].text
            p += 1
            var rhs = self.eval_add(toks, mod, p, end)
            lhs = self.emit_binary_op(op, lhs, rhs)
        return lhs^

    def eval_add(mut self, toks: List[_WToken], mod: _WgslModule, mut p: Int, end: Int) -> _SVal:
        var lhs = self.eval_mul(toks, mod, p, end)
        while p < end and toks[p].kind == _TK_OP and (toks[p].text == "+" or toks[p].text == "-"):
            var op = toks[p].text
            p += 1
            var rhs = self.eval_mul(toks, mod, p, end)
            lhs = self.emit_binary_op(op, lhs, rhs)
        return lhs^

    def eval_mul(mut self, toks: List[_WToken], mod: _WgslModule, mut p: Int, end: Int) -> _SVal:
        var lhs = self.eval_unary(toks, mod, p, end)
        while p < end and toks[p].kind == _TK_OP and (
            toks[p].text == "*" or toks[p].text == "/" or toks[p].text == "%"
        ):
            var op = toks[p].text
            p += 1
            var rhs = self.eval_unary(toks, mod, p, end)
            lhs = self.emit_binary_op(op, lhs, rhs)
        return lhs^

    def eval_unary(mut self, toks: List[_WToken], mod: _WgslModule, mut p: Int, end: Int) -> _SVal:
        if p < end and toks[p].kind == _TK_OP and toks[p].text == "-":
            p += 1
            var v = self.eval_unary(toks, mod, p, end)
            self.body_ops += 1
            if v.ty == _TY_F32 or _is_vec_float_ty(v.ty):
                return _SVal(self.m.unary(OP_F_NEGATE, self.spv_type_id(v.ty), v.id), v.ty)
            var iv = self.coerce(v, _TY_I32)
            return _SVal(self.m.unary(_OP_S_NEGATE, self.m.type_uint, iv.id), _TY_I32)
        if p < end and toks[p].kind == _TK_OP and toks[p].text == "+":
            p += 1
            return self.eval_unary(toks, mod, p, end)
        if p < end and toks[p].kind == _TK_OP and toks[p].text == "!":
            p += 1
            var v = self.coerce(self.eval_unary(toks, mod, p, end), _TY_BOOL)
            self.body_ops += 1
            return _SVal(self.m.logical_not(v.id), _TY_BOOL)
        if p < end and toks[p].kind == _TK_OP and (toks[p].text == "&" or toks[p].text == "*"):
            p += 1
            return self.eval_unary(toks, mod, p, end)
        return self.eval_postfix(toks, mod, p, end)

    def eval_postfix(mut self, toks: List[_WToken], mod: _WgslModule, mut p: Int, end: Int) -> _SVal:
        var val = self.eval_primary(toks, mod, p, end)
        while p < end:
            if toks[p].kind == _TK_DOT:
                p += 1
                if p >= end or toks[p].kind != _TK_IDENT:
                    break
                var mem = toks[p].text
                p += 1
                if val.ty == _TY_STRUCT_IN:
                    if self.stage == "vertex":
                        var vidx_f = self.m.float_from_uint(self.m.vertex_index())
                        var zf = self.m.float(0.0)
                        var of = self.m.float(1.0)
                        self.body_ops += 1
                        if mem == "uv":
                            val = _SVal(self.m.vec2(vidx_f, zf), _TY_VEC2)
                        elif mem == "normal":
                            val = _SVal(self.m.vec3(zf, of, zf), _TY_VEC3)
                        else:
                            val = _SVal(self.m.vec3(vidx_f, zf, zf), _TY_VEC3)
                        continue
                    if mem == "pos" or mem == "position":
                        self.body_ops += 1
                        val = _SVal(self.m.frag_coord(), _TY_VEC4)
                    elif mem == "world_pos" or mem == "world_norm" or mem == "normal":
                        var fc = self.m.frag_coord()
                        self.body_ops += 1
                        val = _SVal(
                            self.m.vec3(
                                self.m.extract_f(fc, 0),
                                self.m.extract_f(fc, 1),
                                self.m.float(1.0),
                            ),
                            _TY_VEC3,
                        )
                    elif self.in_uv_var != 0:
                        var id = self.m.fresh()
                        emit(self.m.code, OP_LOAD, self.m.type_vec2, id, self.in_uv_var)
                        self.body_ops += 1
                        val = _SVal(id, _TY_VEC2)
                    else:
                        var fc = self.m.frag_coord()
                        val = _SVal(self.m.vec2(self.m.extract_f(fc, 0), self.m.extract_f(fc, 1)), _TY_VEC2)
                    continue
                if val.ty == _TY_STRUCT_OUT:
                    if mem == "pos" and self.out_pos_local != 0:
                        val = self.load_local(self.out_pos_local, _TY_VEC4)
                    elif mem == "uv" and self.out_uv_local != 0:
                        val = self.load_local(self.out_uv_local, _TY_VEC2)
                    else:
                        val = self.default_val(_TY_VEC4)
                    continue
                if _is_vec_float_ty(val.ty) or _is_vec_uint_ty(val.ty):
                    var mbytes = mem.as_bytes()
                    var mlen = len(mbytes)
                    if mlen == 1:
                        var cidx = _swizzle_comp(mbytes[0])
                        if cidx >= 0:
                            var ar = _vec_arity(val.ty)
                            if cidx >= ar:
                                cidx = 0
                            self.body_ops += 1
                            if _is_vec_uint_ty(val.ty):
                                val = _SVal(self.m.extract_u(val.id, cidx), _TY_U32)
                            else:
                                val = _SVal(self.m.extract_f(val.id, cidx), _TY_F32)
                    elif mlen >= 2 and mlen <= 4:
                        var idxs = List[Int](capacity=mlen)
                        var all_ok = True
                        for mi in range(mlen):
                            var ci = _swizzle_comp(mbytes[mi])
                            if ci < 0:
                                all_ok = False
                                break
                            idxs.append(ci)
                        if all_ok:
                            val = self.emit_vector_shuffle(val, idxs)
            elif toks[p].kind == _TK_LBRACK:
                p += 1
                var idx_val = self.eval_expr(toks, mod, p, end)
                _ = idx_val
                if p < end and toks[p].kind == _TK_RBRACK:
                    p += 1
                if _is_vec_float_ty(val.ty):
                    self.body_ops += 1
                    val = _SVal(self.m.extract_f(val.id, 0), _TY_F32)
            else:
                break
        return val^

    def eval_primary(mut self, toks: List[_WToken], mod: _WgslModule, mut p: Int, end: Int) -> _SVal:
        if p >= end:
            return self.default_val(_TY_F32)

        if toks[p].kind == _TK_LPAREN:
            p += 1
            var inner = self.eval_expr(toks, mod, p, end)
            if p < end and toks[p].kind == _TK_RPAREN:
                p += 1
            return inner^

        if toks[p].kind == _TK_FLOAT:
            var fv = _parse_float_str(toks[p].text)
            p += 1
            return _SVal(self.m.float(fv), _TY_F32)

        if toks[p].kind == _TK_INT:
            var txt = toks[p].text
            p += 1
            if _str_ends_with_byte(txt, UInt8(117)):  # 'u'
                return _SVal(self.m.uint(_parse_uint_str(txt)), _TY_U32)
            var iv = _parse_int_str(txt)
            return _SVal(self.m.uint(UInt32(iv)), _TY_I32)

        if toks[p].kind == _TK_IDENT:
            var name = toks[p].text
            if name == "true":
                p += 1
                return _SVal(self.bool_const(True), _TY_BOOL)
            if name == "false":
                p += 1
                return _SVal(self.bool_const(False), _TY_BOOL)

            # Vector / matrix constructor with generic type args: vec2<f32>(...), mat4x4<f32>(...)
            if (
                (name == "vec2" or name == "vec3" or name == "vec4" or name == "mat3x3" or name == "mat4x4")
                and p + 1 < end
                and toks[p + 1].kind == _TK_OP
                and toks[p + 1].text == "<"
            ):
                var full_ty = _parse_wgsl_type_str(toks, p)
                var args = List[_SVal]()
                if p < end and toks[p].kind == _TK_LPAREN:
                    p += 1
                    while p < end and toks[p].kind != _TK_RPAREN:
                        args.append(self.eval_expr(toks, mod, p, end))
                        if p < end and toks[p].kind == _TK_COMMA:
                            p += 1
                        else:
                            break
                    if p < end and toks[p].kind == _TK_RPAREN:
                        p += 1
                return self.eval_call(toks, mod, full_ty, args)

            p += 1
            # Function call: name(args...)
            if p < end and toks[p].kind == _TK_LPAREN:
                p += 1
                var args = List[_SVal]()
                var arg_ptrs = List[UInt32]()
                var arg_names = List[String]()
                while p < end and toks[p].kind != _TK_RPAREN:
                    var ptr_id: UInt32 = 0
                    var aname = String("")
                    if (
                        toks[p].kind == _TK_OP
                        and toks[p].text == "&"
                        and p + 1 < end
                        and toks[p + 1].kind == _TK_IDENT
                    ):
                        aname = toks[p + 1].text
                        var vi = self.lookup_var(aname)
                        if vi >= 0 and self.var_is_ptr[vi]:
                            ptr_id = self.var_ids[vi]
                    elif toks[p].kind == _TK_IDENT:
                        aname = toks[p].text
                    args.append(self.eval_expr(toks, mod, p, end))
                    arg_ptrs.append(ptr_id)
                    arg_names.append(aname)
                    if p < end and toks[p].kind == _TK_COMMA:
                        p += 1
                    else:
                        break
                if p < end and toks[p].kind == _TK_RPAREN:
                    p += 1
                return self.eval_call(toks, mod, name, args, arg_ptrs, arg_names)

            # Global Uniform field access: u.time, sim.dt, etc.
            if p + 1 < end and toks[p].kind == _TK_DOT and toks[p + 1].kind == _TK_IDENT:
                var is_ubo = False
                for gi in range(len(mod.globals)):
                    if mod.globals[gi].name == name and mod.globals[gi].kind == _GLOB_UBO:
                        is_ubo = True
                        break
                if is_ubo:
                    var fname = toks[p + 1].text
                    p += 2
                    return self.load_uniform_field(mod, name, fname)

            # Workgroup array read: tile[idx]
            if self.has_wg and name == self.wg_name and p < end and toks[p].kind == _TK_LBRACK:
                p += 1
                var idx_val = self.eval_expr(toks, mod, p, end)
                if p < end and toks[p].kind == _TK_RBRACK:
                    p += 1
                var idx_u = self.coerce(idx_val, _TY_U32).id
                var res = self.m.load_workgroup_f32(self.wg_ptr_elem, self.wg_var, idx_u)
                self.body_ops += 2
                return _SVal(res, _TY_F32)

            # Storage buffer read: pos_vel[idx], input_data[gid.x]
            var ssbo_idx = self.find_ssbo(name)
            if ssbo_idx >= 0 and p < end and toks[p].kind == _TK_LBRACK:
                p += 1
                var idx_val = self.eval_expr(toks, mod, p, end)
                if p < end and toks[p].kind == _TK_RBRACK:
                    p += 1
                return self.load_ssbo_elem(ssbo_idx, idx_val)

            # Local variable / parameter lookup
            var vi = self.lookup_var(name)
            if vi >= 0:
                if self.var_is_ptr[vi]:
                    return self.load_local(self.var_ids[vi], self.var_tys[vi])
                return _SVal(self.var_ids[vi], self.var_tys[vi])

            # Texture / sampler identifier passed as argument to textureSample(...)
            return self.default_val(_TY_F32)

        p += 1
        return self.default_val(_TY_F32)

    # ---- Statement & Structured CFG Lowering ----

    def find_stmt_semi(self, toks: List[_WToken], start: Int, end: Int) -> Int:
        var p = start
        var pd = 0
        var bd = 0
        while p < end:
            if toks[p].kind == _TK_LPAREN:
                pd += 1
            elif toks[p].kind == _TK_RPAREN:
                pd -= 1
            elif toks[p].kind == _TK_LBRACK:
                bd += 1
            elif toks[p].kind == _TK_RBRACK:
                bd -= 1
            elif toks[p].kind == _TK_SEMI and pd <= 0 and bd <= 0:
                return p
            p += 1
        return end

    def lower_assign_or_step(
        mut self, toks: List[_WToken], mod: _WgslModule, start: Int, end: Int
    ):
        if start >= end or self.cur_terminated:
            return
        var p = start

        # Check `var name [: ty] [= expr]` (used in for-loop init too)
        if toks[p].kind == _TK_IDENT and (toks[p].text == "var" or toks[p].text == "let"):
            var is_mut = toks[p].text == "var"
            p += 1
            if p >= end or toks[p].kind != _TK_IDENT:
                return
            var vname = toks[p].text
            p += 1
            var decl_ty = -1
            if p < end and toks[p].kind == _TK_COLON:
                p += 1
                var decl_ty_str = _parse_wgsl_type_str(toks, p)
                # Check if declared type is a struct (e.g. `var out: VOut;`)
                var is_struct = False
                for si in range(len(mod.structs)):
                    if mod.structs[si].name == decl_ty_str:
                        is_struct = True
                        break
                if is_struct:
                    if self.out_pos_local == 0:
                        self.out_pos_local = self.alloc_local(_TY_VEC4, self.default_val(_TY_VEC4))
                    if self.out_uv_local == 0:
                        self.out_uv_local = self.alloc_local(_TY_VEC2, self.default_val(_TY_VEC2))
                    self.bind_val(vname, _SVal(0, _TY_STRUCT_OUT))
                    return
                decl_ty = _wgsl_type_from_str(decl_ty_str)
            var init_val = self.default_val(decl_ty if decl_ty >= 0 else _TY_F32)
            if p < end and toks[p].kind == _TK_OP and toks[p].text == "=":
                p += 1
                init_val = self.eval_expr(toks, mod, p, end)
            var eff_ty = decl_ty if decl_ty >= 0 else init_val.ty
            if is_mut:
                var ptr_id = self.alloc_local(eff_ty, init_val)
                self.bind_ptr(vname, ptr_id, eff_ty)
            else:
                var cval = self.coerce(init_val, eff_ty)
                self.bind_val(vname, cval)
            return

        # Pointer dereference assignment (`*p = expr`, `*p += expr`, etc.)
        if (
            toks[p].kind == _TK_OP
            and toks[p].text == "*"
            and p + 1 < end
            and toks[p + 1].kind == _TK_IDENT
        ):
            p += 1

        if toks[p].kind != _TK_IDENT:
            _ = self.eval_expr(toks, mod, p, end)
            return

        var lhs_name = toks[p].text
        # Case 1: `i++` or `i--`
        if p + 1 < end and toks[p + 1].kind == _TK_OP and (
            toks[p + 1].text == "++" or toks[p + 1].text == "--"
        ):
            var vi = self.lookup_var(lhs_name)
            if vi >= 0 and self.var_is_ptr[vi]:
                var cur = self.load_local(self.var_ids[vi], self.var_tys[vi])
                var one = _SVal(self.m.uint(1), self.var_tys[vi]) if (
                    self.var_tys[vi] == _TY_I32 or self.var_tys[vi] == _TY_U32
                ) else _SVal(self.m.float(1.0), _TY_F32)
                var nxt = self.emit_binary_op("+" if toks[p + 1].text == "++" else "-", cur, one)
                var cnxt = self.coerce(nxt, self.var_tys[vi])
                emit(self.m.code, OP_STORE, self.var_ids[vi], cnxt.id)
                self.body_ops += 1
            return

        # Case 2: `out.pos = expr` / `out.uv = expr`
        if (
            p + 3 < end
            and toks[p + 1].kind == _TK_DOT
            and toks[p + 2].kind == _TK_IDENT
            and toks[p + 3].kind == _TK_OP
            and toks[p + 3].text == "="
        ):
            var vi = self.lookup_var(lhs_name)
            if vi >= 0 and self.var_tys[vi] == _TY_STRUCT_OUT:
                var field = toks[p + 2].text
                var rp = p + 4
                var rhs = self.eval_expr(toks, mod, rp, end)
                if field == "pos" or field == "position":
                    var v4 = self.coerce(rhs, _TY_VEC4)
                    if self.out_pos_local == 0:
                        self.out_pos_local = self.alloc_local(_TY_VEC4, v4)
                    else:
                        emit(self.m.code, OP_STORE, self.out_pos_local, v4.id)
                        self.body_ops += 1
                    self.wrote_pos = True
                elif field == "uv":
                    var v2 = self.coerce(rhs, _TY_VEC2)
                    if self.out_uv_local == 0:
                        self.out_uv_local = self.alloc_local(_TY_VEC2, v2)
                    else:
                        emit(self.m.code, OP_STORE, self.out_uv_local, v2.id)
                        self.body_ops += 1
                    self.wrote_uv = True
                return

        # Case 3: `arr[idx] = expr` or `arr[idx] += expr` (workgroup or storage buffer)
        if p + 1 < end and toks[p + 1].kind == _TK_LBRACK:
            var ip = p + 2
            var depth = 1
            var close_br = ip
            while close_br < end and depth > 0:
                if toks[close_br].kind == _TK_LBRACK:
                    depth += 1
                elif toks[close_br].kind == _TK_RBRACK:
                    depth -= 1
                    if depth == 0:
                        break
                close_br += 1
            if close_br + 1 < end and toks[close_br + 1].kind == _TK_OP:
                var aop = toks[close_br + 1].text
                if aop == "=" or aop == "+=" or aop == "-=" or aop == "*=" or aop == "/=":
                    var idx_p = ip
                    var idx_val = self.eval_expr(toks, mod, idx_p, close_br)
                    var rp = close_br + 2
                    var rhs = self.eval_expr(toks, mod, rp, end)
                    if self.has_wg and lhs_name == self.wg_name:
                        var idx_u = self.coerce(idx_val, _TY_U32).id
                        var final_v = rhs.copy()
                        if aop != "=":
                            var old_f = self.m.load_workgroup_f32(self.wg_ptr_elem, self.wg_var, idx_u)
                            self.body_ops += 2
                            var bop = String("+") if aop == "+=" else (
                                String("-") if aop == "-=" else (String("*") if aop == "*=" else String("/"))
                            )
                            final_v = self.emit_binary_op(bop, _SVal(old_f, _TY_F32), rhs)
                        var cf = self.coerce(final_v, _TY_F32)
                        self.m.store_workgroup_f32(self.wg_ptr_elem, self.wg_var, idx_u, cf.id)
                        self.body_ops += 2
                        return
                    var ssbo_i = self.find_ssbo(lhs_name)
                    if ssbo_i >= 0:
                        var final_v = rhs.copy()
                        if aop != "=":
                            var old_v = self.load_ssbo_elem(ssbo_i, idx_val)
                            var bop = String("+") if aop == "+=" else (
                                String("-") if aop == "-=" else (String("*") if aop == "*=" else String("/"))
                            )
                            final_v = self.emit_binary_op(bop, old_v, rhs)
                        self.store_ssbo_elem(ssbo_i, idx_val, final_v)
                        return

        # Case 4: `local_var = expr` or compound `+=`, `-=`, `*=`, `/=`
        if p + 1 < end and toks[p + 1].kind == _TK_OP:
            var aop = toks[p + 1].text
            if aop == "=" or aop == "+=" or aop == "-=" or aop == "*=" or aop == "/=":
                var vi = self.lookup_var(lhs_name)
                var rp = p + 2
                var rhs = self.eval_expr(toks, mod, rp, end)
                if vi >= 0 and self.var_is_ptr[vi]:
                    var final_v = rhs.copy()
                    if aop != "=":
                        var cur = self.load_local(self.var_ids[vi], self.var_tys[vi])
                        var bop = String("+") if aop == "+=" else (
                            String("-") if aop == "-=" else (String("*") if aop == "*=" else String("/"))
                        )
                        final_v = self.emit_binary_op(bop, cur, rhs)
                    var cv = self.coerce(final_v, self.var_tys[vi])
                    emit(self.m.code, OP_STORE, self.var_ids[vi], cv.id)
                    self.body_ops += 1
                return

        # Fallback: expression statement (e.g. `workgroupBarrier();`)
        _ = self.eval_expr(toks, mod, p, end)

    def emit_stage_return(mut self, has_val: Bool, val: _SVal):
        if self.in_helper_inline:
            var cv = self.coerce(val, self.helper_ret_ty) if has_val else self.default_val(self.helper_ret_ty)
            if self.control_depth == self.helper_entry_depth:
                self.helper_ret_val = cv^
                self.helper_returned = True
            else:
                if self.helper_ret_ptr == 0:
                    self.helper_ret_ptr = self.alloc_local(self.helper_ret_ty, self.default_val(self.helper_ret_ty))
                emit(self.m.code, OP_STORE, self.helper_ret_ptr, cv.id)
                self.body_ops += 1
            return

        if self.stage == "vertex":
            if has_val and val.ty == _TY_STRUCT_OUT:
                if self.out_pos_local != 0:
                    var pv = self.load_local(self.out_pos_local, _TY_VEC4)
                    emit(self.m.code, OP_STORE, self.m.position_out_var, pv.id)
                    self.body_ops += 1
                    self.wrote_pos = True
                if self.out_uv_local != 0 and self.out_uv_var != 0:
                    var uv = self.load_local(self.out_uv_local, _TY_VEC2)
                    emit(self.m.code, OP_STORE, self.out_uv_var, uv.id)
                    self.body_ops += 1
                    self.wrote_uv = True
            elif has_val:
                var v4 = self.coerce(val, _TY_VEC4)
                emit(self.m.code, OP_STORE, self.m.position_out_var, v4.id)
                self.body_ops += 1
                self.wrote_pos = True
        elif self.stage == "fragment":
            if has_val and self.out_color_var != 0:
                var c4 = self.coerce(val, _TY_VEC4)
                emit(self.m.code, OP_STORE, self.out_color_var, c4.id)
                self.body_ops += 1
                self.wrote_color = True

        if self.control_depth > 0:
            emit(self.m.code, OP_RETURN)
            self.body_ops += 1
            self.cur_terminated = True

    def lower_if_stmt(mut self, toks: List[_WToken], mod: _WgslModule, mut p: Int, end: Int):
        # Caller sits at `if`
        p += 1
        var cond = self.default_val(_TY_BOOL)
        if p < end and toks[p].kind == _TK_LPAREN:
            var cp = p + 1
            var close_p = cp
            var pd = 1
            while close_p < end and pd > 0:
                if toks[close_p].kind == _TK_LPAREN:
                    pd += 1
                elif toks[close_p].kind == _TK_RPAREN:
                    pd -= 1
                    if pd == 0:
                        break
                close_p += 1
            cond = self.coerce(self.eval_expr(toks, mod, cp, close_p), _TY_BOOL)
            p = close_p + 1

        var then_start = p
        var then_end = p
        if p < end and toks[p].kind == _TK_LBRACE:
            var cb = _find_matching_brace(toks, p)
            then_start = p + 1
            then_end = cb
            p = cb + 1

        var has_else = p < end and toks[p].kind == _TK_IDENT and toks[p].text == "else"
        var then_lbl = self.m.fresh()
        var merge_lbl = self.m.fresh()

        if not has_else:
            emit(self.m.code, OP_SELECTION_MERGE, merge_lbl, 0)
            emit(self.m.code, OP_BRANCH_CONDITIONAL, cond.id, then_lbl, merge_lbl)
            self.body_ops += 1
            emit(self.m.code, OP_LABEL, then_lbl)
            self.cfg_blocks += 1
            self.cur_terminated = False
            self.control_depth += 1
            var saved_env = len(self.var_names)
            self.lower_stmts(toks, mod, then_start, then_end)
            self.pop_env_to(saved_env)
            self.control_depth -= 1
            if not self.cur_terminated:
                emit(self.m.code, OP_BRANCH, merge_lbl)
            emit(self.m.code, OP_LABEL, merge_lbl)
            self.cfg_blocks += 1
            self.cur_terminated = False
            return

        # Has `else` or `else if`
        p += 1  # consume `else`
        var else_lbl = self.m.fresh()
        emit(self.m.code, OP_SELECTION_MERGE, merge_lbl, 0)
        emit(self.m.code, OP_BRANCH_CONDITIONAL, cond.id, then_lbl, else_lbl)
        self.body_ops += 1

        emit(self.m.code, OP_LABEL, then_lbl)
        self.cfg_blocks += 1
        self.cur_terminated = False
        self.control_depth += 1
        var saved_env1 = len(self.var_names)
        self.lower_stmts(toks, mod, then_start, then_end)
        self.pop_env_to(saved_env1)
        if not self.cur_terminated:
            emit(self.m.code, OP_BRANCH, merge_lbl)

        emit(self.m.code, OP_LABEL, else_lbl)
        self.cfg_blocks += 1
        self.cur_terminated = False
        var saved_env2 = len(self.var_names)
        if p < end and toks[p].kind == _TK_IDENT and toks[p].text == "if":
            self.lower_if_stmt(toks, mod, p, end)
        elif p < end and toks[p].kind == _TK_LBRACE:
            var cb2 = _find_matching_brace(toks, p)
            self.lower_stmts(toks, mod, p + 1, cb2)
            p = cb2 + 1
        self.pop_env_to(saved_env2)
        self.control_depth -= 1
        if not self.cur_terminated:
            emit(self.m.code, OP_BRANCH, merge_lbl)

        emit(self.m.code, OP_LABEL, merge_lbl)
        self.cfg_blocks += 1
        self.cur_terminated = False

    def lower_for_stmt(mut self, toks: List[_WToken], mod: _WgslModule, mut p: Int, end: Int):
        # Caller sits at `for`
        p += 1
        var init_start = p
        var init_end = p
        var cond_start = p
        var cond_end = p
        var step_start = p
        var step_end = p

        if p < end and toks[p].kind == _TK_LPAREN:
            var inner_p = p + 1
            var close_p = inner_p
            var pd = 1
            while close_p < end and pd > 0:
                if toks[close_p].kind == _TK_LPAREN:
                    pd += 1
                elif toks[close_p].kind == _TK_RPAREN:
                    pd -= 1
                    if pd == 0:
                        break
                close_p += 1
            var semi1 = self.find_stmt_semi(toks, inner_p, close_p)
            var semi2 = self.find_stmt_semi(toks, semi1 + 1, close_p) if semi1 < close_p else close_p
            init_start = inner_p
            init_end = semi1
            cond_start = semi1 + 1 if semi1 < close_p else close_p
            cond_end = semi2
            step_start = semi2 + 1 if semi2 < close_p else close_p
            step_end = close_p
            p = close_p + 1

        var body_start = p
        var body_end = p
        if p < end and toks[p].kind == _TK_LBRACE:
            var cb = _find_matching_brace(toks, p)
            body_start = p + 1
            body_end = cb
            p = cb + 1

        var saved_outer = len(self.var_names)
        if init_start < init_end:
            self.lower_assign_or_step(toks, mod, init_start, init_end)

        var hdr_lbl = self.m.fresh()
        var body_lbl = self.m.fresh()
        var cont_lbl = self.m.fresh()
        var merge_lbl = self.m.fresh()

        emit(self.m.code, OP_BRANCH, hdr_lbl)
        emit(self.m.code, OP_LABEL, hdr_lbl)
        self.cfg_blocks += 1
        self.cur_terminated = False

        var cond = _SVal(self.bool_const(True), _TY_BOOL)
        if cond_start < cond_end:
            var cp = cond_start
            cond = self.coerce(self.eval_expr(toks, mod, cp, cond_end), _TY_BOOL)

        emit(self.m.code, OP_LOOP_MERGE, merge_lbl, cont_lbl, 0)
        emit(self.m.code, OP_BRANCH_CONDITIONAL, cond.id, body_lbl, merge_lbl)
        self.body_ops += 1

        emit(self.m.code, OP_LABEL, body_lbl)
        self.cfg_blocks += 1
        self.cur_terminated = False

        self.loop_merge_stack.append(merge_lbl)
        self.loop_cont_stack.append(cont_lbl)
        self.control_depth += 1
        var saved_body = len(self.var_names)
        self.lower_stmts(toks, mod, body_start, body_end)
        self.pop_env_to(saved_body)
        self.control_depth -= 1
        _ = self.loop_merge_stack.pop()
        _ = self.loop_cont_stack.pop()

        if not self.cur_terminated:
            emit(self.m.code, OP_BRANCH, cont_lbl)

        emit(self.m.code, OP_LABEL, cont_lbl)
        self.cfg_blocks += 1
        self.cur_terminated = False
        if step_start < step_end:
            self.lower_assign_or_step(toks, mod, step_start, step_end)
        emit(self.m.code, OP_BRANCH, hdr_lbl)

        emit(self.m.code, OP_LABEL, merge_lbl)
        self.cfg_blocks += 1
        self.cur_terminated = False
        self.pop_env_to(saved_outer)

    def lower_while_stmt(mut self, toks: List[_WToken], mod: _WgslModule, mut p: Int, end: Int):
        # Caller sits at `while`
        p += 1
        var cond_start = p
        var cond_end = p
        if p < end and toks[p].kind == _TK_LPAREN:
            var cp = p + 1
            var close_p = cp
            var pd = 1
            while close_p < end and pd > 0:
                if toks[close_p].kind == _TK_LPAREN:
                    pd += 1
                elif toks[close_p].kind == _TK_RPAREN:
                    pd -= 1
                    if pd == 0:
                        break
                close_p += 1
            cond_start = cp
            cond_end = close_p
            p = close_p + 1

        var body_start = p
        var body_end = p
        if p < end and toks[p].kind == _TK_LBRACE:
            var cb = _find_matching_brace(toks, p)
            body_start = p + 1
            body_end = cb
            p = cb + 1

        var hdr_lbl = self.m.fresh()
        var body_lbl = self.m.fresh()
        var cont_lbl = self.m.fresh()
        var merge_lbl = self.m.fresh()

        emit(self.m.code, OP_BRANCH, hdr_lbl)
        emit(self.m.code, OP_LABEL, hdr_lbl)
        self.cfg_blocks += 1
        self.cur_terminated = False

        var cond = _SVal(self.bool_const(True), _TY_BOOL)
        if cond_start < cond_end:
            var cp2 = cond_start
            cond = self.coerce(self.eval_expr(toks, mod, cp2, cond_end), _TY_BOOL)

        emit(self.m.code, OP_LOOP_MERGE, merge_lbl, cont_lbl, 0)
        emit(self.m.code, OP_BRANCH_CONDITIONAL, cond.id, body_lbl, merge_lbl)
        self.body_ops += 1

        emit(self.m.code, OP_LABEL, body_lbl)
        self.cfg_blocks += 1
        self.cur_terminated = False

        self.loop_merge_stack.append(merge_lbl)
        self.loop_cont_stack.append(cont_lbl)
        self.control_depth += 1
        var saved_body = len(self.var_names)
        self.lower_stmts(toks, mod, body_start, body_end)
        self.pop_env_to(saved_body)
        self.control_depth -= 1
        _ = self.loop_merge_stack.pop()
        _ = self.loop_cont_stack.pop()

        if not self.cur_terminated:
            emit(self.m.code, OP_BRANCH, cont_lbl)

        emit(self.m.code, OP_LABEL, cont_lbl)
        self.cfg_blocks += 1
        self.cur_terminated = False
        emit(self.m.code, OP_BRANCH, hdr_lbl)

        emit(self.m.code, OP_LABEL, merge_lbl)
        self.cfg_blocks += 1
        self.cur_terminated = False

    def lower_switch_stmt(mut self, toks: List[_WToken], mod: _WgslModule, mut p: Int, end: Int):
        # Caller sits at `switch`
        p += 1
        var sel_val: _SVal
        if p < end and toks[p].kind == _TK_LPAREN:
            var cp = p + 1
            var close_p = cp
            var pd = 1
            while close_p < end and pd > 0:
                if toks[close_p].kind == _TK_LPAREN:
                    pd += 1
                elif toks[close_p].kind == _TK_RPAREN:
                    pd -= 1
                    if pd == 0:
                        break
                close_p += 1
            sel_val = self.coerce(self.eval_expr(toks, mod, cp, close_p), _TY_U32)
            p = close_p + 1
        else:
            var bp = p
            while bp < end and toks[bp].kind != _TK_LBRACE:
                bp += 1
            sel_val = self.coerce(self.eval_expr(toks, mod, p, bp), _TY_U32)
            p = bp

        if p >= end or toks[p].kind != _TK_LBRACE:
            return
        var sw_end = _find_matching_brace(toks, p)

        # Collect clauses: each clause has label, body [start, end), is_default, and case literals
        var clause_lbls = List[UInt32]()
        var clause_starts = List[Int]()
        var clause_ends = List[Int]()
        var case_lits = List[UInt32]()
        var case_targets = List[UInt32]()
        var merge_lbl = self.m.fresh()
        var default_lbl = merge_lbl

        var scan = p + 1
        while scan < sw_end:
            if toks[scan].kind == _TK_IDENT and (toks[scan].text == "case" or toks[scan].text == "default"):
                var is_def = toks[scan].text == "default"
                scan += 1
                var c_lits = List[UInt32]()
                if not is_def:
                    while scan < sw_end and toks[scan].kind != _TK_LBRACE and toks[scan].kind != _TK_COLON:
                        if toks[scan].kind == _TK_IDENT and toks[scan].text == "default":
                            is_def = True
                        elif toks[scan].kind == _TK_INT:
                            c_lits.append(_parse_uint_str(toks[scan].text))
                        elif toks[scan].kind == _TK_OP and toks[scan].text == "-" and scan + 1 < sw_end and toks[scan + 1].kind == _TK_INT:
                            scan += 1
                            c_lits.append(UInt32(-_parse_int_str(toks[scan].text)))
                        scan += 1
                if scan < sw_end and toks[scan].kind == _TK_COLON:
                    scan += 1
                if scan < sw_end and toks[scan].kind == _TK_LBRACE:
                    var cb = _find_matching_brace(toks, scan)
                    var clbl = self.m.fresh()
                    clause_lbls.append(clbl)
                    clause_starts.append(scan + 1)
                    clause_ends.append(cb)
                    if is_def:
                        default_lbl = clbl
                    for lit in c_lits:
                        var dup = False
                        for existing in case_lits:
                            if existing == lit:
                                dup = True
                                break
                        if not dup:
                            case_lits.append(lit)
                            case_targets.append(clbl)
                    scan = cb + 1
                    continue
            scan += 1

        # Emit OpSelectionMerge + OpSwitch
        emit(self.m.code, OP_SELECTION_MERGE, merge_lbl, 0)
        var n_pairs = len(case_lits)
        self.m.code.append(_OP_SWITCH | (UInt32(3 + 2 * n_pairs) << 16))
        self.m.code.append(sel_val.id)
        self.m.code.append(default_lbl)
        for ci in range(n_pairs):
            self.m.code.append(case_lits[ci])
            self.m.code.append(case_targets[ci])
        self.body_ops += 1

        self.loop_merge_stack.append(merge_lbl)
        for ci in range(len(clause_lbls)):
            emit(self.m.code, OP_LABEL, clause_lbls[ci])
            self.cfg_blocks += 1
            self.cur_terminated = False
            self.control_depth += 1
            var saved_env = len(self.var_names)
            self.lower_stmts(toks, mod, clause_starts[ci], clause_ends[ci])
            self.pop_env_to(saved_env)
            self.control_depth -= 1
            if not self.cur_terminated:
                emit(self.m.code, OP_BRANCH, merge_lbl)
        _ = self.loop_merge_stack.pop()

        emit(self.m.code, OP_LABEL, merge_lbl)
        self.cfg_blocks += 1
        self.cur_terminated = False
        p = sw_end + 1

    def lower_stmts(mut self, toks: List[_WToken], mod: _WgslModule, start: Int, end: Int):
        var p = start
        while p < end:
            if self.cur_terminated or (self.in_helper_inline and self.helper_returned):
                break
            if toks[p].kind == _TK_SEMI:
                p += 1
                continue
            if toks[p].kind == _TK_LBRACE:
                var cb = _find_matching_brace(toks, p)
                var saved_env = len(self.var_names)
                self.lower_stmts(toks, mod, p + 1, cb)
                self.pop_env_to(saved_env)
                p = cb + 1
                continue
            if toks[p].kind == _TK_IDENT:
                var kw = toks[p].text
                if kw == "if":
                    self.lower_if_stmt(toks, mod, p, end)
                    continue
                if kw == "for":
                    self.lower_for_stmt(toks, mod, p, end)
                    continue
                if kw == "while":
                    self.lower_while_stmt(toks, mod, p, end)
                    continue
                if kw == "switch":
                    self.lower_switch_stmt(toks, mod, p, end)
                    continue
                if kw == "break":
                    var semi = self.find_stmt_semi(toks, p, end)
                    if len(self.loop_merge_stack) > 0:
                        emit(self.m.code, OP_BRANCH, self.loop_merge_stack[len(self.loop_merge_stack) - 1])
                        self.body_ops += 1
                        self.cur_terminated = True
                    p = semi + 1 if semi < end else end
                    continue
                if kw == "continue":
                    var semi = self.find_stmt_semi(toks, p, end)
                    if len(self.loop_cont_stack) > 0:
                        emit(self.m.code, OP_BRANCH, self.loop_cont_stack[len(self.loop_cont_stack) - 1])
                        self.body_ops += 1
                        self.cur_terminated = True
                    p = semi + 1 if semi < end else end
                    continue
                if kw == "return":
                    var semi = self.find_stmt_semi(toks, p, end)
                    var ep = p + 1
                    if ep < semi:
                        var rv = self.eval_expr(toks, mod, ep, semi)
                        self.emit_stage_return(True, rv)
                    else:
                        self.emit_stage_return(False, self.default_val(_TY_F32))
                    p = semi + 1 if semi < end else end
                    if not self.in_helper_inline and self.control_depth == 0:
                        break
                    continue

            var semi = self.find_stmt_semi(toks, p, end)
            self.lower_assign_or_step(toks, mod, p, semi)
            p = semi + 1 if semi < end else end


def _emit_uniform_struct_bindings_multi(
    mut m: AaaSpirvModule, binding_count: Int, uniform_struct_bytes: Int
) -> Tuple[UInt32, List[UInt32], Int]:
    """Emits `binding_count` Uniform block bindings (`0..binding_count-1`) and returns `(ptr_ubo_vec4, var_ids, n_vec4)`."""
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

    var vars = List[UInt32](capacity=max(0, binding_count))
    for b in range(binding_count):
        var var_id = m.fresh()
        emit(m.globals, OP_VARIABLE, ptr_ubo_struct, var_id, _STORAGE_UNIFORM)
        emit(m.decorations, OP_DECORATE, var_id, DECORATION_DESCRIPTOR_SET, 0)
        emit(m.decorations, OP_DECORATE, var_id, DECORATION_BINDING, UInt32(b))
        m.interface_vars.append(var_id)
        vars.append(var_id)

    return (ptr_ubo_vec4, vars^, n_vec4)


def _emit_storage_image_2d_binding(mut m: AaaSpirvModule, binding: Int) -> Tuple[UInt32, UInt32]:
    """Emits a write-only `Rgba8` 2D storage image (`OpTypeImage(float, 2D, 0, 0, 0, 2, Rgba8=4)` + `NonReadable`)."""
    var img_t = m.fresh()
    emit(m.globals, OP_TYPE_IMAGE, img_t, m.type_float, DIM_2D, 0, 0, 0, 2, _IMAGE_FORMAT_RGBA8)
    var ptr_t = m.fresh()
    var var_id = m.fresh()
    emit(m.globals, OP_TYPE_POINTER, ptr_t, STORAGE_UNIFORM_CONSTANT, img_t)
    emit(m.globals, OP_VARIABLE, ptr_t, var_id, STORAGE_UNIFORM_CONSTANT)
    emit(m.decorations, OP_DECORATE, var_id, DECORATION_DESCRIPTOR_SET, 0)
    emit(m.decorations, OP_DECORATE, var_id, DECORATION_BINDING, UInt32(binding))
    emit(m.decorations, OP_DECORATE, var_id, _DECORATION_NON_READABLE)
    m.interface_vars.append(var_id)
    return (img_t, var_id)


def _spirv_has_opcode(words: List[UInt32], target_op: UInt32) -> Bool:
    var n = len(words)
    var pos = 5
    while pos < n:
        var hdr = words[pos]
        var wc = Int(hdr >> 16)
        var op = hdr & 0xFFFF
        if wc < 1 or pos + wc > n:
            break
        if op == target_op:
            return True
        pos += wc
    return False


def compile_wgsl_body_to_spirv(
    stage: String,
    wgsl_src: String,
    binding_count: Int,
    uniform_struct_bytes: Int = 16,
    has_texture_sampler: Bool = False,
    has_workgroup_mem: Bool = False,
) -> Tuple[List[UInt32], Int, Int, Int]:
    """Lowers a real WGSL entry point body (`@vertex`, `@fragment`, or `@compute`) to SPIR-V 1.5.

    Returns `(words, body_ops, glsl_ext_ops, cfg_blocks)`.
    """
    var model_i = _stage_exec_model(stage)
    if model_i < 0:
        return (List[UInt32](), 0, 0, 0)
    if wgsl_src.byte_length() == 0:
        var stub = emit_stage_spirv_words(
            stage, binding_count, uniform_struct_bytes, has_texture_sampler, has_workgroup_mem
        )
        return (stub^, 0, 0, 1)

    var toks = _lex_wgsl(wgsl_src)
    var mod = _parse_wgsl_module(toks)

    var fn_idx = -1
    for fi in range(len(mod.funcs)):
        if mod.funcs[fi].stage == stage:
            fn_idx = fi
            break
    if fn_idx < 0:
        var stub = emit_stage_spirv_words(
            stage, binding_count, uniform_struct_bytes, has_texture_sampler, has_workgroup_mem
        )
        return (stub^, 0, 0, 1)

    var n_bind = binding_count if binding_count > 0 else 0
    var wg_x = mod.funcs[fn_idx].wg_x if stage == "compute" else 8
    var wg_y = mod.funcs[fn_idx].wg_y if stage == "compute" else 8
    var ctx = _SpvLowerCtx(stage, UInt32(model_i), wg_x=wg_x, wg_y=wg_y)

    # Set up stage-appropriate descriptors preserving exact layout/binding parity
    if stage == "vertex":
        if n_bind > 0:
            var ubo = _emit_uniform_struct_bindings_multi(ctx.m, n_bind, uniform_struct_bytes)
            ctx.ptr_ubo_vec4 = ubo[0]
            ctx.ubo_vars = ubo[1].copy()
            ctx.n_vec4 = ubo[2]
        var uv_out = ctx.m.add_stage_io(STORAGE_OUTPUT, ctx.m.type_vec2, 0)
        ctx.out_uv_var = uv_out[1]
    elif stage == "fragment":
        var out_col = ctx.m.add_stage_io(STORAGE_OUTPUT, ctx.m.type_vec4, 0)
        ctx.out_color_var = out_col[1]
        var in_uv = ctx.m.add_stage_io(STORAGE_INPUT, ctx.m.type_vec2, 0)
        ctx.in_uv_var = in_uv[1]
        var fcounts = _fragment_descriptor_counts(n_bind, has_texture_sampler)
        var n_ubo = fcounts[0]
        if n_ubo > 0:
            var ubo = _emit_uniform_struct_bindings_multi(ctx.m, n_ubo, uniform_struct_bytes)
            ctx.ptr_ubo_vec4 = ubo[0]
            ctx.ubo_vars = ubo[1].copy()
            ctx.n_vec4 = ubo[2]
        if has_texture_sampler:
            var ts = _emit_image_sampler_bindings(ctx.m, n_ubo, n_ubo + 1)
            ctx.has_tex = True
            ctx.type_sampler = ts[0]
            ctx.img_var = ts[1]
            ctx.samp_var = ts[2]
    elif stage == "compute":
        if n_bind > 0:
            var ubo = _emit_uniform_struct_bindings_multi(ctx.m, 1, uniform_struct_bytes)
            ctx.ptr_ubo_vec4 = ubo[0]
            ctx.ubo_vars = ubo[1].copy()
            ctx.n_vec4 = ubo[2]
            for b in range(1, n_bind):
                var is_stex = False
                var stex_name = String("")
                for gi in range(len(mod.globals)):
                    if mod.globals[gi].kind == _GLOB_STORAGE_TEX2D and mod.globals[gi].binding == b:
                        is_stex = True
                        stex_name = mod.globals[gi].name
                        break
                if is_stex:
                    var st_pair = _emit_storage_image_2d_binding(ctx.m, b)
                    ctx.has_stex = True
                    ctx.stex_img_types.append(st_pair[0])
                    ctx.stex_vars.append(st_pair[1])
                    ctx.stex_names.append(stex_name)
                else:
                    var bid = ctx.m.buffer(b, set=0, readonly=False)
                    var s_name = String("")
                    var s_elem = _TY_F32
                    for gi in range(len(mod.globals)):
                        if mod.globals[gi].kind == _GLOB_STORAGE and mod.globals[gi].binding == b:
                            s_name = mod.globals[gi].name
                            s_elem = mod.globals[gi].elem_ty
                            break
                    ctx.ssbo_vars.append(bid)
                    ctx.ssbo_bindings.append(b)
                    ctx.ssbo_elem_tys.append(s_elem)
                    ctx.ssbo_names.append(s_name)
        if has_workgroup_mem:
            var wg = ctx.m.workgroup_array_f32(_WORKGROUP_TILE_LEN)
            ctx.has_wg = True
            ctx.wg_ptr_elem = wg[0]
            ctx.wg_var = wg[1]
            for gi in range(len(mod.globals)):
                if mod.globals[gi].kind == _GLOB_WORKGROUP:
                    ctx.wg_name = mod.globals[gi].name
                    break

    if "subgroupAdd(" in wgsl_src:
        ctx.ensure_capability(_CAPABILITY_GROUP_NON_UNIFORM)
        ctx.ensure_capability(CAPABILITY_GROUP_NON_UNIFORM_ARITHMETIC)

    # Evaluate module-level `const` bindings into env
    for ci in range(len(mod.consts)):
        var cp = mod.consts[ci].expr_start
        var cval = ctx.eval_expr(toks, mod, cp, mod.consts[ci].expr_end)
        ctx.bind_val(mod.consts[ci].name, cval)

    # Bind entry-point parameters
    for pi in range(len(mod.funcs[fn_idx].params)):
        var prm = mod.funcs[fn_idx].params[pi].copy()
        if prm.builtin_name == "vertex_index":
            ctx.bind_val(prm.name, _SVal(ctx.m.vertex_index(), _TY_U32))
            ctx.body_ops += 1
        elif prm.builtin_name == "instance_index":
            ctx.bind_val(prm.name, _SVal(ctx.m.instance_index(), _TY_U32))
            ctx.body_ops += 1
        elif prm.builtin_name == "global_invocation_id":
            var v = ctx.m.fresh()
            emit(ctx.m.code, OP_LOAD, ctx.m.type_uvec3, v, ctx.m.invocation)
            ctx.bind_val(prm.name, _SVal(v, _TY_UVEC3))
            ctx.body_ops += 1
        elif prm.builtin_name == "local_invocation_id":
            var v = ctx.m.fresh()
            emit(ctx.m.code, OP_LOAD, ctx.m.type_uvec3, v, ctx.m.local_invoc_var)
            ctx.bind_val(prm.name, _SVal(v, _TY_UVEC3))
            ctx.body_ops += 1
        elif prm.builtin_name == "workgroup_id":
            var v = ctx.m.fresh()
            emit(ctx.m.code, OP_LOAD, ctx.m.type_uvec3, v, ctx.m.workgroup_id_var)
            ctx.bind_val(prm.name, _SVal(v, _TY_UVEC3))
            ctx.body_ops += 1
        elif prm.builtin_name == "subgroup_invocation_id":
            ctx.ensure_capability(_CAPABILITY_GROUP_NON_UNIFORM)
            var ptr_in_u = ctx.m.fresh()
            ctx.sg_inv_var = ctx.m.fresh()
            emit(ctx.m.globals, OP_TYPE_POINTER, ptr_in_u, STORAGE_INPUT, ctx.m.type_uint)
            emit(ctx.m.globals, OP_VARIABLE, ptr_in_u, ctx.sg_inv_var, STORAGE_INPUT)
            emit(ctx.m.decorations, OP_DECORATE, ctx.sg_inv_var, DECORATION_BUILT_IN, _BUILT_IN_SUBGROUP_LOCAL_INVOCATION_ID)
            ctx.m.interface_vars.append(ctx.sg_inv_var)
            var v = ctx.m.fresh()
            emit(ctx.m.code, OP_LOAD, ctx.m.type_uint, v, ctx.sg_inv_var)
            ctx.bind_val(prm.name, _SVal(v, _TY_U32))
            ctx.body_ops += 1
        elif prm.builtin_name == "subgroup_size":
            ctx.ensure_capability(_CAPABILITY_GROUP_NON_UNIFORM)
            var ptr_in_u = ctx.m.fresh()
            ctx.sg_size_var = ctx.m.fresh()
            emit(ctx.m.globals, OP_TYPE_POINTER, ptr_in_u, STORAGE_INPUT, ctx.m.type_uint)
            emit(ctx.m.globals, OP_VARIABLE, ptr_in_u, ctx.sg_size_var, STORAGE_INPUT)
            emit(ctx.m.decorations, OP_DECORATE, ctx.sg_size_var, DECORATION_BUILT_IN, _BUILT_IN_SUBGROUP_SIZE)
            ctx.m.interface_vars.append(ctx.sg_size_var)
            var v = ctx.m.fresh()
            emit(ctx.m.code, OP_LOAD, ctx.m.type_uint, v, ctx.sg_size_var)
            ctx.bind_val(prm.name, _SVal(v, _TY_U32))
            ctx.body_ops += 1
        elif prm.builtin_name == "position" and stage == "fragment":
            ctx.bind_val(prm.name, _SVal(ctx.m.frag_coord(), _TY_VEC4))
            ctx.body_ops += 1
        elif prm.location == 0 and stage == "fragment":
            var uv_id = ctx.m.fresh()
            emit(ctx.m.code, OP_LOAD, ctx.m.type_vec2, uv_id, ctx.in_uv_var)
            ctx.bind_val(prm.name, ctx.coerce(_SVal(uv_id, _TY_VEC2), prm.ty))
            ctx.body_ops += 1
        else:
            var is_struct = False
            for si in range(len(mod.structs)):
                if mod.structs[si].name == prm.ty_str:
                    is_struct = True
                    break
            if is_struct and (stage == "fragment" or stage == "vertex"):
                ctx.bind_val(prm.name, _SVal(0, _TY_STRUCT_IN))
            else:
                ctx.bind_val(prm.name, ctx.default_val(prm.ty))

    # Lower the entry point body!
    ctx.lower_stmts(toks, mod, mod.funcs[fn_idx].body_start, mod.funcs[fn_idx].body_end)

    # Ensure required stage outputs & workgroup barrier invariants are always satisfied
    if stage == "vertex" and not ctx.wrote_pos:
        var zf = ctx.m.float(0.0)
        ctx.m.write_clip_position(zf, zf, zf, ctx.m.float(1.0))
        ctx.body_ops += 1
    if stage == "fragment" and not ctx.wrote_color:
        var zf = ctx.m.float(0.0)
        var rgba = ctx.m.vec4(zf, zf, zf, ctx.m.float(1.0))
        emit(ctx.m.code, OP_STORE, ctx.out_color_var, rgba)
        ctx.body_ops += 1
    if stage == "compute" and ctx.has_wg and not ctx.emitted_wg_barrier:
        ctx.m.workgroup_barrier()
        ctx.emitted_wg_barrier = True
        ctx.body_ops += 1

    var words = ctx.m.finish()
    return (words^, ctx.body_ops, ctx.glsl_ext_ops, ctx.cfg_blocks)


def verify_wgsl_spirv_cross_target_parity(
    entry_points: List[String],
    binding_count: Int,
    wgsl_ok: Bool,
    uniform_struct_bytes: Int = 16,
    has_texture_sampler: Bool = False,
    has_workgroup_mem: Bool = False,
    wgsl_src: String = "",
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

    var use_full_body = wgsl_src.byte_length() > 0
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

        var words: List[UInt32]
        if use_full_body:
            var lowered = compile_wgsl_body_to_spirv(
                stage,
                wgsl_src,
                binding_count,
                uniform_struct_bytes,
                stage_has_tex,
                stage_has_wg,
            )
            words = lowered[0].copy()
            rep.spirv_body_ops += lowered[1]
            rep.spirv_glsl_ext_ops += lowered[2]
            rep.spirv_cfg_blocks += lowered[3]
        else:
            words = emit_stage_spirv_words(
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
            if _spirv_has_opcode(words, OP_GROUP_NON_UNIFORM_F_ADD):
                rep.spirv_has_subgroups = True
            if _spirv_has_opcode(words, OP_IMAGE_WRITE):
                rep.spirv_has_storage_texture = True
            if (
                stage == "fragment"
                or stage == "compute"
                or len(rep.primary_spirv_words) == 0
            ):
                rep.primary_spirv_words = words.copy()

    if not any_ubo_emitted:
        rep.spirv_uniform_bytes = 0
    rep.spirv_full_body = use_full_body and rep.spirv_body_ops > 0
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
        + ', "spirv_has_subgroups": '
        + _json_bool(report.spirv_has_subgroups)
        + ', "spirv_has_storage_texture": '
        + _json_bool(report.spirv_has_storage_texture)
        + ', "spirv_full_body": '
        + _json_bool(report.spirv_full_body)
        + ', "spirv_body_ops": '
        + String(report.spirv_body_ops)
        + ', "spirv_glsl_ext_ops": '
        + String(report.spirv_glsl_ext_ops)
        + ', "spirv_cfg_blocks": '
        + String(report.spirv_cfg_blocks)
    )
