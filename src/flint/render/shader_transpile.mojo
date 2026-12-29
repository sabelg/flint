"""Direct Pure-Mojo Multi-Target Shader Transpiler (`shader_transpile.mojo`).

Lowers `ShaderDsl` / `SurfaceShader` structured SSA IR (`ShaderIrGraph`) directly into
valid, deterministic **WGSL** (`emit_wgsl`, `emit_surface_wgsl`) and **GLSL ES 3.00**
(`emit_glsl_es300`, `emit_surface_glsl_es300`) with zero external C++ `shaderc`, `naga`,
or `Slang` dependencies.

Supports the full `ShaderDsl` expression language (float/uint/bool ALU, trig/exp/pow,
`noise3d`, `fbm`, `voronoi`, `fresnel`, `cosine_palette`, `triplanar`, `smoothstep`,
`sample_lod`, `sample_grad`, mutable locals, structured `if`/`else`/`loop`) plus typed
16-float `ShaderParamBlock` uniform bindings (`array<vec4<f32>, 4>` / `vec4[4]`).
"""
from std.collections import Dict
from std.math import isfinite
from std.memory import bitcast
from flint.render.shader_dsl import (
    IR_OP_ATAN2,
    IR_OP_ATOMIC_ADD_U32,
    IR_OP_BITCAST_F32,
    IR_OP_BITCAST_U32,
    IR_OP_BIT_AND,
    IR_OP_BIT_OR,
    IR_OP_BIT_XOR,
    IR_OP_BREAK_IF,
    IR_OP_CONST_BOOL,
    IR_OP_CONST_F32,
    IR_OP_CONST_I32,
    IR_OP_CONST_U32,
    IR_OP_CONSTRUCT_UVEC2,
    IR_OP_CONSTRUCT_VEC2,
    IR_OP_CONSTRUCT_VEC3,
    IR_OP_CONSTRUCT_VEC4,
    IR_OP_CONTINUE_IF,
    IR_OP_COS,
    IR_OP_ELSE,
    IR_OP_EXP2,
    IR_OP_EXTRACT,
    IR_OP_FABS,
    IR_OP_FADD,
    IR_OP_FCLAMP,
    IR_OP_FDIV,
    IR_OP_FGE,
    IR_OP_FLE,
    IR_OP_FGT,
    IR_OP_FLOOR,
    IR_OP_FLT,
    IR_OP_FMA,
    IR_OP_FMAX,
    IR_OP_FMIN,
    IR_OP_FMUL,
    IR_OP_FNEG,
    IR_OP_FRACT,
    IR_OP_FSUB,
    IR_OP_F_TO_S,
    IR_OP_F_TO_U,
    IR_OP_GLOBAL_ID_X,
    IR_OP_GLOBAL_ID_Y,
    IR_OP_GLOBAL_ID_Z,
    IR_OP_IADD,
    IR_OP_IEQ,
    IR_OP_IF_BEGIN,
    IR_OP_IF_END,
    IR_OP_IMAGE_LOAD_RGBA,
    IR_OP_IMAGE_STORE_RGBA,
    IR_OP_IMUL,
    IR_OP_INE,
    IR_OP_INPUT,
    IR_OP_ISUB,
    IR_OP_LDS_LOAD_F32,
    IR_OP_LDS_LOAD_U32,
    IR_OP_LDS_STORE_F32,
    IR_OP_LDS_STORE_U32,
    IR_OP_LOAD_VAR,
    IR_OP_LOCAL_ID_X,
    IR_OP_LOCAL_ID_Y,
    IR_OP_LOG2,
    IR_OP_LOGICAL_AND,
    IR_OP_LOGICAL_NOT,
    IR_OP_LOGICAL_OR,
    IR_OP_LOOP_BEGIN,
    IR_OP_LOOP_END,
    IR_OP_MAT4_CONSTRUCT,
    IR_OP_MAT4_MUL_MAT4,
    IR_OP_MAT4_MUL_VEC4,
    IR_OP_MEMORY_BARRIER,
    IR_OP_PACK_F16X2,
    IR_OP_PARAM_F32,
    IR_OP_POW,
    IR_OP_PUSH_F32,
    IR_OP_PUSH_U32,
    IR_OP_RETURN_IF,
    IR_OP_RSQRT,
    IR_OP_SADD,
    IR_OP_SAMPLE_2D,
    IR_OP_SAMPLE_GRAD,
    IR_OP_SAMPLE_LOD,
    IR_OP_SAR,
    IR_OP_SELECT_F32,
    IR_OP_SELECT_U32,
    IR_OP_SGE,
    IR_OP_SHL,
    IR_OP_SHR,
    IR_OP_SIN,
    IR_OP_SLT,
    IR_OP_SMUL,
    IR_OP_SPEC_CONST_BOOL,
    IR_OP_SPEC_CONST_U32,
    IR_OP_SQRT,
    IR_OP_SSUB,
    IR_OP_STAGE_INPUT,
    IR_OP_STAGE_OUTPUT,
    IR_OP_STORAGE_LOAD_F32,
    IR_OP_STORAGE_LOAD_U32,
    IR_OP_STORAGE_STORE_F32,
    IR_OP_STORAGE_STORE_U32,
    IR_OP_STORE_VAR,
    IR_OP_SUBGROUP_ADD_F32,
    IR_OP_SUBGROUP_ADD_U32,
    IR_OP_SUBGROUP_BALLOT,
    IR_OP_SUBGROUP_ELECT,
    IR_OP_S_TO_F,
    IR_OP_UDIV,
    IR_OP_UGE,
    IR_OP_ULT,
    IR_OP_UMAX,
    IR_OP_UMIN,
    IR_OP_UMOD,
    IR_OP_UNPACK_F16X2,
    IR_OP_U_TO_F,
    IR_OP_VAR_F32,
    IR_OP_VAR_U32,
    IR_OP_VEC_CROSS,
    IR_OP_VEC_DOT,
    IR_OP_WORKGROUP_BARRIER,
    IR_OP_WORKGROUP_ID_X,
    IR_STAGE_COMPUTE,
    IR_STAGE_FRAGMENT,
    IR_STAGE_VERTEX,
    IR_TYPE_BOOL,
    IR_TYPE_F32,
    IR_TYPE_I32,
    IR_TYPE_MAT4,
    IR_TYPE_U32,
    IR_TYPE_UVEC2,
    IR_TYPE_VEC2,
    IR_TYPE_VEC3,
    IR_TYPE_VEC4,
    SHADER_PARAM_MAX_FLOATS,
    ShaderIrGraph,
    ShaderIrInst,
)

# Extended IR opcodes lowered by WGSL & GLSL transpilers (#016):
# - `IR_OP_SPEC_CONST_F32`: `const_u32` = specialization constant id, `const_f32` = default f32 value.
# - `IR_OP_DISCARD_IF`: `a` = bool SSA id (or 0 for unconditional discard).
comptime IR_OP_SPEC_CONST_F32: Int = 136
comptime IR_OP_DISCARD_IF: Int = 137


def _spec_const_id(ins: ShaderIrInst) -> Int:
    if ins.op == IR_OP_SPEC_CONST_F32:
        return Int(ins.const_u32)
    return max(0, Int(ins.const_f32))


def _is_hoisted_op(op: Int) -> Bool:
    return (
        op == IR_OP_INPUT
        or op == IR_OP_PARAM_F32
        or op == IR_OP_CONST_F32
        or op == IR_OP_CONST_U32
        or op == IR_OP_CONST_I32
        or op == IR_OP_CONST_BOOL
        or op == IR_OP_SPEC_CONST_BOOL
        or op == IR_OP_SPEC_CONST_U32
        or op == IR_OP_SPEC_CONST_F32
        or op == IR_OP_VAR_F32
        or op == IR_OP_VAR_U32
    )


def _emit_wgsl_spec_consts(ir: ShaderIrGraph) -> String:
    """Emits deduplicated module-scope WGSL `@id(N) override` specialization constants."""
    var s = String("")
    var seen = Dict[Int, Bool]()
    for i in range(len(ir.insts)):
        ref ins = ir.insts[i]
        var op = ins.op
        if op != IR_OP_SPEC_CONST_BOOL and op != IR_OP_SPEC_CONST_U32 and op != IR_OP_SPEC_CONST_F32:
            continue
        var sid = _spec_const_id(ins)
        if seen.get(sid):
            continue
        seen[sid] = True
        if op == IR_OP_SPEC_CONST_BOOL:
            var bl = String("true") if ins.const_u32 != 0 else String("false")
            s += "@id(" + String(sid) + ") override flint_spec_" + String(sid) + ": bool = " + bl + ";\n"
        elif op == IR_OP_SPEC_CONST_U32:
            s += "@id(" + String(sid) + ") override flint_spec_" + String(sid) + ": u32 = " + String(ins.const_u32) + "u;\n"
        else:
            s += "@id(" + String(sid) + ") override flint_spec_" + String(sid) + ": f32 = " + _fmt_f32_literal(ins.const_f32) + ";\n"
    return s^


def _emit_glsl_spec_consts(ir: ShaderIrGraph) -> String:
    """Emits deduplicated module-scope GLSL `layout(constant_id = N) const` specialization constants."""
    var s = String("")
    var seen = Dict[Int, Bool]()
    for i in range(len(ir.insts)):
        ref ins = ir.insts[i]
        var op = ins.op
        if op != IR_OP_SPEC_CONST_BOOL and op != IR_OP_SPEC_CONST_U32 and op != IR_OP_SPEC_CONST_F32:
            continue
        var sid = _spec_const_id(ins)
        if seen.get(sid):
            continue
        seen[sid] = True
        if op == IR_OP_SPEC_CONST_BOOL:
            var bl = String("true") if ins.const_u32 != 0 else String("false")
            s += "layout(constant_id = " + String(sid) + ") const bool flint_spec_" + String(sid) + " = " + bl + ";\n"
        elif op == IR_OP_SPEC_CONST_U32:
            s += "layout(constant_id = " + String(sid) + ") const uint flint_spec_" + String(sid) + " = " + String(ins.const_u32) + "u;\n"
        else:
            s += "layout(constant_id = " + String(sid) + ") const float flint_spec_" + String(sid) + " = " + _fmt_f32_literal(ins.const_f32) + ";\n"
    return s^


def _emit_wgsl_spec_const_bindings(ir: ShaderIrGraph) -> String:
    var s = String("")
    for i in range(len(ir.insts)):
        ref ins = ir.insts[i]
        if ins.op == IR_OP_SPEC_CONST_BOOL:
            s += "    let " + _ssa(ins.result_id) + ": bool = flint_spec_" + String(_spec_const_id(ins)) + ";\n"
        elif ins.op == IR_OP_SPEC_CONST_U32:
            s += "    let " + _ssa(ins.result_id) + ": u32 = flint_spec_" + String(_spec_const_id(ins)) + ";\n"
        elif ins.op == IR_OP_SPEC_CONST_F32:
            s += "    let " + _ssa(ins.result_id) + ": f32 = flint_spec_" + String(_spec_const_id(ins)) + ";\n"
    return s^


def _emit_glsl_spec_const_bindings(ir: ShaderIrGraph) -> String:
    var s = String("")
    for i in range(len(ir.insts)):
        ref ins = ir.insts[i]
        if ins.op == IR_OP_SPEC_CONST_BOOL:
            s += "    bool " + _ssa(ins.result_id) + " = flint_spec_" + String(_spec_const_id(ins)) + ";\n"
        elif ins.op == IR_OP_SPEC_CONST_U32:
            s += "    uint " + _ssa(ins.result_id) + " = flint_spec_" + String(_spec_const_id(ins)) + ";\n"
        elif ins.op == IR_OP_SPEC_CONST_F32:
            s += "    float " + _ssa(ins.result_id) + " = flint_spec_" + String(_spec_const_id(ins)) + ";\n"
    return s^


def _fmt_f32_literal(v: Float32) -> String:
    """Formats a `Float32` deterministically as a valid WGSL / GLSL ES 3.00 float literal."""
    if not isfinite(v):
        return String("0.0")
    if v == Float32(0.0):
        return String("0.0")
    var s = String(Float64(v))
    if s.find(".").or_else(-1) < 0 and s.find("e").or_else(-1) < 0 and s.find("E").or_else(-1) < 0:
        s += ".0"
    return s^


def _comp_swizzle(idx: UInt32) -> String:
    var i = Int(idx) & 3
    if i == 0:
        return String("x")
    if i == 1:
        return String("y")
    if i == 2:
        return String("z")
    return String("w")


def _indent_str(level: Int) -> String:
    var out = String()
    for _ in range(level):
        out += "    "
    return out^


def _ssa(id: UInt32) -> String:
    return "s" + String(id)


def _lvar(id: UInt32) -> String:
    return "v" + String(id)


def _wgsl_type(kind: Int) -> String:
    if kind == IR_TYPE_BOOL:
        return String("bool")
    if kind == IR_TYPE_U32:
        return String("u32")
    if kind == IR_TYPE_I32:
        return String("i32")
    if kind == IR_TYPE_F32:
        return String("f32")
    if kind == IR_TYPE_VEC2:
        return String("vec2<f32>")
    if kind == IR_TYPE_VEC3:
        return String("vec3<f32>")
    if kind == IR_TYPE_VEC4:
        return String("vec4<f32>")
    if kind == IR_TYPE_UVEC2:
        return String("vec2<u32>")
    if kind == IR_TYPE_MAT4:
        return String("mat4x4<f32>")
    return String("f32")


def _glsl_type(kind: Int) -> String:
    if kind == IR_TYPE_BOOL:
        return String("bool")
    if kind == IR_TYPE_U32:
        return String("uint")
    if kind == IR_TYPE_I32:
        return String("int")
    if kind == IR_TYPE_F32:
        return String("float")
    if kind == IR_TYPE_VEC2:
        return String("vec2")
    if kind == IR_TYPE_VEC3:
        return String("vec3")
    if kind == IR_TYPE_VEC4:
        return String("vec4")
    if kind == IR_TYPE_UVEC2:
        return String("uvec2")
    if kind == IR_TYPE_MAT4:
        return String("mat4")
    return String("float")


def _param_access_wgsl(slot: Int) -> String:
    var clamped = max(0, min(SHADER_PARAM_MAX_FLOATS - 1, slot))
    var vec_idx = clamped // 4
    var comp = _comp_swizzle(UInt32(clamped % 4))
    return "flint_params.data[" + String(vec_idx) + "u]." + comp


def _param_access_glsl(slot: Int) -> String:
    var clamped = max(0, min(SHADER_PARAM_MAX_FLOATS - 1, slot))
    var vec_idx = clamped // 4
    var comp = _comp_swizzle(UInt32(clamped % 4))
    return "u_flint_params[" + String(vec_idx) + "]." + comp


def _audio_access_wgsl(slot: Int) -> String:
    var clamped = max(0, min(15, slot))
    var vec_idx = clamped // 4
    var comp = _comp_swizzle(UInt32(clamped % 4))
    return "flint_audio.data[" + String(vec_idx) + "u]." + comp


def _audio_access_glsl(slot: Int) -> String:
    var clamped = max(0, min(15, slot))
    var vec_idx = clamped // 4
    var comp = _comp_swizzle(UInt32(clamped % 4))
    return "u_audio[" + String(vec_idx) + "]." + comp


def _parse_audio_slot(label: String) -> Int:
    if not label.startswith("u_audio_"):
        return -1
    var n = label.byte_length()
    if n <= 8:
        return -1
    var val = 0
    for i in range(8, n):
        var b = label.as_bytes()[i]
        if b < 48 or b > 57:
            return -1
        val = val * 10 + Int(b - 48)
    return val if (val >= 0 and val < 16) else -1


def _ir_uses_audio(ir: ShaderIrGraph) -> Bool:
    for i in range(len(ir.insts)):
        if ir.insts[i].op == IR_OP_INPUT and _parse_audio_slot(ir.insts[i].label) >= 0:
            return True
    return False


def _input_expr(label: String, is_wgsl: Bool, glsl_web_abi: Bool = True) -> String:
    """Maps symbolic `SurfaceShaderInputs` IR names to `inp.<field>` expressions."""
    var audio_slot = _parse_audio_slot(label)
    if audio_slot >= 0:
        return _audio_access_wgsl(audio_slot) if is_wgsl else _audio_access_glsl(audio_slot)
    if label == "world_pos.x": return String("inp.world_pos.x")
    if label == "world_pos.y": return String("inp.world_pos.y")
    if label == "world_pos.z": return String("inp.world_pos.z")
    if label == "normal.x": return String("inp.normal.x")
    if label == "normal.y": return String("inp.normal.y")
    if label == "normal.z": return String("inp.normal.z")
    if label == "uv.x": return String("inp.uv.x")
    if label == "uv.y": return String("inp.uv.y")
    if label == "view_dir.x": return String("inp.view_dir.x")
    if label == "view_dir.y": return String("inp.view_dir.y")
    if label == "view_dir.z": return String("inp.view_dir.z")
    if label == "time": return String("inp.time")
    if label == "color.x": return String("inp.color.x")
    if label == "color.y": return String("inp.color.y")
    if label == "color.z": return String("inp.color.z")
    if label == "values.x": return String("inp.values.x")
    if label == "values.y": return String("inp.values.y")
    if label == "values.z": return String("inp.values.z")
    if (not is_wgsl) and glsl_web_abi:
        # Exact `tools/sketch_web.html` 7-field `FlintSurfaceIn` ABI compatibility
        if label == "local_pos.x": return String("inp.world_pos.x")
        if label == "local_pos.y": return String("inp.world_pos.y")
        if label == "local_pos.z": return String("inp.world_pos.z")
        if label == "ddx_uv.x": return String("dFdx(inp.uv).x")
        if label == "ddx_uv.y": return String("dFdx(inp.uv).y")
        if label == "ddy_uv.x": return String("dFdy(inp.uv).x")
        if label == "ddy_uv.y": return String("dFdy(inp.uv).y")
        if label == "has_texture": return String("false")
        if label == "has_normal_tex": return String("false")
        if label == "has_orm_tex": return String("false")
        if label == "has_detail_tex": return String("false")
        if label == "albedo_tex": return String("0u")
        if label == "normal_tex": return String("0u")
        if label == "orm_tex": return String("0u")
        if label == "detail_tex": return String("0u")
        if label == "vertex_ao": return String("1.0")
        if label == "instance_id": return String("0u")
        if label == "material_id": return String("0u")
        if label == "camera_pos.x": return String("(inp.world_pos.x + inp.view_dir.x)")
        if label == "camera_pos.y": return String("(inp.world_pos.y + inp.view_dir.y)")
        if label == "camera_pos.z": return String("(inp.world_pos.z + inp.view_dir.z)")
        if label == "tex_slot": return String("0u")
        return String("0.0")
    if label == "local_pos.x": return String("inp.local_pos.x")
    if label == "local_pos.y": return String("inp.local_pos.y")
    if label == "local_pos.z": return String("inp.local_pos.z")
    if label == "ddx_uv.x": return String("inp.ddx_uv.x")
    if label == "ddx_uv.y": return String("inp.ddx_uv.y")
    if label == "ddy_uv.x": return String("inp.ddy_uv.x")
    if label == "ddy_uv.y": return String("inp.ddy_uv.y")
    if label == "has_texture": return String("inp.has_texture")
    if label == "has_normal_tex": return String("inp.has_normal_tex")
    if label == "has_orm_tex": return String("inp.has_orm_tex")
    if label == "has_detail_tex": return String("inp.has_detail_tex")
    if label == "albedo_tex": return String("inp.albedo_tex")
    if label == "normal_tex": return String("inp.normal_tex")
    if label == "orm_tex": return String("inp.orm_tex")
    if label == "detail_tex": return String("inp.detail_tex")
    if label == "vertex_ao": return String("inp.vertex_ao")
    if label == "instance_param": return String("inp.instance_param")
    if label == "instance_id": return String("inp.instance_id")
    if label == "material_id": return String("inp.material_id")
    if label == "camera_pos.x": return String("inp.camera_pos.x")
    if label == "camera_pos.y": return String("inp.camera_pos.y")
    if label == "camera_pos.z": return String("inp.camera_pos.z")
    if label == "tex_slot": return String("inp.albedo_tex")
    return String("0.0")


def _image_effect_input_expr(label: String, is_wgsl: Bool) -> String:
    """Maps symbolic `ImageEffectInputs` IR names to `inp.<field>` expressions."""
    var audio_slot = _parse_audio_slot(label)
    if audio_slot >= 0:
        return _audio_access_wgsl(audio_slot) if is_wgsl else _audio_access_glsl(audio_slot)
    if label == "color.x": return String("inp.color.x")
    if label == "color.y": return String("inp.color.y")
    if label == "color.z": return String("inp.color.z")
    if label == "previous.x": return String("inp.previous.x")
    if label == "previous.y": return String("inp.previous.y")
    if label == "previous.z": return String("inp.previous.z")
    if label == "uv.x": return String("inp.uv.x")
    if label == "uv.y": return String("inp.uv.y")
    if label == "time": return String("inp.time")
    if label == "dt": return String("inp.dt")
    return String("0.0")


def _lookup_out(out_map: Dict[String, UInt32], key: String, fallback: String) -> String:
    var found = out_map.get(key)
    if found and found.value() != 0:
        return _ssa(found.value())
    return fallback


# ============================================================================
# 1. Direct WGSL Emission (`emit_wgsl`, `emit_surface_wgsl`)
# ============================================================================

def _emit_wgsl_inst(
    ins: ShaderIrInst, indent: Int, return_fallback: String = "flint_default_surface_out()"
) -> String:
    var pad = _indent_str(indent)
    var op = ins.op
    var res = _ssa(ins.result_id)
    var ty = _wgsl_type(ins.result_type)

    if op == IR_OP_IF_BEGIN:
        return pad + "if (" + _ssa(ins.a) + ") {\n"
    if op == IR_OP_ELSE:
        return pad + "} else {\n"
    if op == IR_OP_IF_END:
        return pad + "}\n"
    if op == IR_OP_LOOP_BEGIN:
        return pad + "loop {\n"
    if op == IR_OP_BREAK_IF:
        return pad + "if (" + _ssa(ins.a) + ") { break; }\n"
    if op == IR_OP_CONTINUE_IF:
        return pad + "if (" + _ssa(ins.a) + ") { continue; }\n"
    if op == IR_OP_LOOP_END:
        return pad + "}\n"
    if op == IR_OP_RETURN_IF:
        if return_fallback.byte_length() == 0:
            return pad + "if (" + _ssa(ins.a) + ") { return; }\n"
        return pad + "if (" + _ssa(ins.a) + ") { return " + return_fallback + "; }\n"
    if op == IR_OP_STORE_VAR:
        return pad + _lvar(ins.a) + " = " + _ssa(ins.b) + ";\n"
    if op == IR_OP_STORAGE_STORE_U32:
        return pad + "flint_buf_" + String(ins.const_u32) + "[" + _ssa(ins.a) + "] = " + _ssa(ins.b) + ";\n"
    if op == IR_OP_STORAGE_STORE_F32:
        return pad + "flint_buf_" + String(ins.const_u32) + "[" + _ssa(ins.a) + "] = bitcast<u32>(" + _ssa(ins.b) + ");\n"
    if op == IR_OP_LDS_STORE_U32 or op == IR_OP_LDS_STORE_F32:
        return pad + "flint_lds_" + String(ins.const_u32) + "[" + _ssa(ins.a) + "] = " + _ssa(ins.b) + ";\n"
    if op == IR_OP_WORKGROUP_BARRIER:
        return pad + "workgroupBarrier();\n"
    if op == IR_OP_MEMORY_BARRIER:
        var has_wg = (ins.const_u32 & UInt32(0x100)) != 0
        var has_st = (ins.const_u32 & UInt32(0x40)) != 0
        if has_wg and not has_st:
            return pad + "workgroupBarrier();\n"
        if has_st and not has_wg:
            return pad + "storageBarrier();\n"
        return pad + "storageBarrier();\n" + pad + "workgroupBarrier();\n"
    if op == IR_OP_DISCARD_IF:
        if ins.a == 0:
            return pad + "discard;\n"
        return pad + "if (" + _ssa(ins.a) + ") { discard; }\n"

    var rhs: String
    if op == IR_OP_LOAD_VAR:
        rhs = _lvar(ins.a)
    elif op == IR_OP_GLOBAL_ID_X:
        rhs = "gid.x"
    elif op == IR_OP_GLOBAL_ID_Y:
        rhs = "gid.y"
    elif op == IR_OP_GLOBAL_ID_Z:
        rhs = "gid.z"
    elif op == IR_OP_LOCAL_ID_X:
        rhs = "lid.x"
    elif op == IR_OP_LOCAL_ID_Y:
        rhs = "lid.y"
    elif op == IR_OP_WORKGROUP_ID_X:
        rhs = "wgid.x"
    elif op == IR_OP_PUSH_U32:
        var vi = Int(ins.const_u32) // 4
        var cc = _comp_swizzle(ins.const_u32 % UInt32(4))
        rhs = "flint_push.words[" + String(vi) + "u]." + cc
    elif op == IR_OP_PUSH_F32:
        var vi = Int(ins.const_u32) // 4
        var cc = _comp_swizzle(ins.const_u32 % UInt32(4))
        rhs = "bitcast<f32>(flint_push.words[" + String(vi) + "u]." + cc + ")"
    elif op == IR_OP_STORAGE_LOAD_U32:
        rhs = "flint_buf_" + String(ins.const_u32) + "[" + _ssa(ins.a) + "]"
    elif op == IR_OP_STORAGE_LOAD_F32:
        rhs = "bitcast<f32>(flint_buf_" + String(ins.const_u32) + "[" + _ssa(ins.a) + "])"
    elif op == IR_OP_LDS_LOAD_U32 or op == IR_OP_LDS_LOAD_F32:
        rhs = "flint_lds_" + String(ins.const_u32) + "[" + _ssa(ins.a) + "]"
    elif op == IR_OP_ATOMIC_ADD_U32:
        rhs = "atomicAdd(&flint_buf_" + String(ins.const_u32) + "[" + _ssa(ins.a) + "], " + _ssa(ins.b) + ")"
    elif op == IR_OP_FNEG:
        rhs = "(-" + _ssa(ins.a) + ")"
    elif op == IR_OP_FADD:
        rhs = "(" + _ssa(ins.a) + " + " + _ssa(ins.b) + ")"
    elif op == IR_OP_FSUB:
        rhs = "(" + _ssa(ins.a) + " - " + _ssa(ins.b) + ")"
    elif op == IR_OP_FMUL:
        rhs = "(" + _ssa(ins.a) + " * " + _ssa(ins.b) + ")"
    elif op == IR_OP_FDIV:
        rhs = "(" + _ssa(ins.a) + " / " + _ssa(ins.b) + ")"
    elif op == IR_OP_FMA:
        rhs = "fma(" + _ssa(ins.a) + ", " + _ssa(ins.b) + ", " + _ssa(ins.c) + ")"
    elif op == IR_OP_FABS:
        rhs = "abs(" + _ssa(ins.a) + ")"
    elif op == IR_OP_FLOOR:
        rhs = "floor(" + _ssa(ins.a) + ")"
    elif op == IR_OP_FRACT:
        rhs = "fract(" + _ssa(ins.a) + ")"
    elif op == IR_OP_SIN:
        rhs = "sin(" + _ssa(ins.a) + ")"
    elif op == IR_OP_COS:
        rhs = "cos(" + _ssa(ins.a) + ")"
    elif op == IR_OP_ATAN2:
        rhs = "atan2(" + _ssa(ins.a) + ", " + _ssa(ins.b) + ")"
    elif op == IR_OP_POW:
        rhs = "pow(" + _ssa(ins.a) + ", " + _ssa(ins.b) + ")"
    elif op == IR_OP_EXP2:
        rhs = "exp2(" + _ssa(ins.a) + ")"
    elif op == IR_OP_LOG2:
        rhs = "log2(" + _ssa(ins.a) + ")"
    elif op == IR_OP_SQRT:
        rhs = "sqrt(" + _ssa(ins.a) + ")"
    elif op == IR_OP_RSQRT:
        rhs = "inverseSqrt(" + _ssa(ins.a) + ")"
    elif op == IR_OP_FMIN:
        rhs = "min(" + _ssa(ins.a) + ", " + _ssa(ins.b) + ")"
    elif op == IR_OP_FMAX:
        rhs = "max(" + _ssa(ins.a) + ", " + _ssa(ins.b) + ")"
    elif op == IR_OP_FCLAMP:
        rhs = "clamp(" + _ssa(ins.a) + ", " + _ssa(ins.b) + ", " + _ssa(ins.c) + ")"
    elif op == IR_OP_IADD:
        rhs = "(" + _ssa(ins.a) + " + " + _ssa(ins.b) + ")"
    elif op == IR_OP_ISUB:
        rhs = "(" + _ssa(ins.a) + " - " + _ssa(ins.b) + ")"
    elif op == IR_OP_IMUL:
        rhs = "(" + _ssa(ins.a) + " * " + _ssa(ins.b) + ")"
    elif op == IR_OP_UDIV:
        rhs = "(" + _ssa(ins.a) + " / max(" + _ssa(ins.b) + ", 1u))"
    elif op == IR_OP_UMOD:
        rhs = "(" + _ssa(ins.a) + " % max(" + _ssa(ins.b) + ", 1u))"
    elif op == IR_OP_BIT_AND:
        rhs = "(" + _ssa(ins.a) + " & " + _ssa(ins.b) + ")"
    elif op == IR_OP_BIT_OR:
        rhs = "(" + _ssa(ins.a) + " | " + _ssa(ins.b) + ")"
    elif op == IR_OP_BIT_XOR:
        rhs = "(" + _ssa(ins.a) + " ^ " + _ssa(ins.b) + ")"
    elif op == IR_OP_SHL:
        rhs = "(" + _ssa(ins.a) + " << (" + _ssa(ins.b) + " & 31u))"
    elif op == IR_OP_SHR:
        rhs = "(" + _ssa(ins.a) + " >> (" + _ssa(ins.b) + " & 31u))"
    elif op == IR_OP_SAR:
        rhs = "bitcast<u32>(bitcast<i32>(" + _ssa(ins.a) + ") >> (" + _ssa(ins.b) + " & 31u))"
    elif op == IR_OP_UMIN:
        rhs = "min(" + _ssa(ins.a) + ", " + _ssa(ins.b) + ")"
    elif op == IR_OP_UMAX:
        rhs = "max(" + _ssa(ins.a) + ", " + _ssa(ins.b) + ")"
    elif op == IR_OP_U_TO_F:
        rhs = "f32(" + _ssa(ins.a) + ")"
    elif op == IR_OP_S_TO_F:
        rhs = "f32(bitcast<i32>(" + _ssa(ins.a) + "))"
    elif op == IR_OP_F_TO_U:
        rhs = "u32(" + _ssa(ins.a) + ")"
    elif op == IR_OP_F_TO_S:
        rhs = "i32(" + _ssa(ins.a) + ")"
    elif op == IR_OP_SADD:
        rhs = "(" + _ssa(ins.a) + " + " + _ssa(ins.b) + ")"
    elif op == IR_OP_SSUB:
        rhs = "(" + _ssa(ins.a) + " - " + _ssa(ins.b) + ")"
    elif op == IR_OP_SMUL:
        rhs = "(" + _ssa(ins.a) + " * " + _ssa(ins.b) + ")"
    elif op == IR_OP_SLT:
        rhs = "(" + _ssa(ins.a) + " < " + _ssa(ins.b) + ")"
    elif op == IR_OP_SGE:
        rhs = "(" + _ssa(ins.a) + " >= " + _ssa(ins.b) + ")"
    elif op == IR_OP_VEC_DOT:
        rhs = "dot(" + _ssa(ins.a) + ", " + _ssa(ins.b) + ")"
    elif op == IR_OP_VEC_CROSS:
        rhs = "cross(" + _ssa(ins.a) + ", " + _ssa(ins.b) + ")"
    elif op == IR_OP_SUBGROUP_ADD_F32 or op == IR_OP_SUBGROUP_ADD_U32:
        rhs = "subgroupAdd(" + _ssa(ins.a) + ")"
    elif op == IR_OP_SUBGROUP_BALLOT:
        rhs = "subgroupBallot(" + _ssa(ins.a) + ").x"
    elif op == IR_OP_SUBGROUP_ELECT:
        rhs = "subgroupElect()"
    elif op == IR_OP_BITCAST_F32:
        rhs = "bitcast<f32>(" + _ssa(ins.a) + ")"
    elif op == IR_OP_BITCAST_U32:
        rhs = "bitcast<u32>(" + _ssa(ins.a) + ")"
    elif op == IR_OP_PACK_F16X2:
        if ins.b != 0:
            rhs = "pack2x16float(vec2<f32>(" + _ssa(ins.a) + ", " + _ssa(ins.b) + "))"
        else:
            rhs = "pack2x16float(" + _ssa(ins.a) + ")"
    elif op == IR_OP_UNPACK_F16X2:
        rhs = "unpack2x16float(" + _ssa(ins.a) + ")"
    elif op == IR_OP_SPEC_CONST_BOOL or op == IR_OP_SPEC_CONST_U32 or op == IR_OP_SPEC_CONST_F32:
        rhs = "flint_spec_" + String(_spec_const_id(ins))
    elif op == IR_OP_IEQ:
        rhs = "(" + _ssa(ins.a) + " == " + _ssa(ins.b) + ")"
    elif op == IR_OP_INE:
        rhs = "(" + _ssa(ins.a) + " != " + _ssa(ins.b) + ")"
    elif op == IR_OP_ULT:
        rhs = "(" + _ssa(ins.a) + " < " + _ssa(ins.b) + ")"
    elif op == IR_OP_UGE:
        rhs = "(" + _ssa(ins.a) + " >= " + _ssa(ins.b) + ")"
    elif op == IR_OP_FLT:
        rhs = "(" + _ssa(ins.a) + " < " + _ssa(ins.b) + ")"
    elif op == IR_OP_FGT:
        rhs = "(" + _ssa(ins.a) + " > " + _ssa(ins.b) + ")"
    elif op == IR_OP_FGE:
        rhs = "(" + _ssa(ins.a) + " >= " + _ssa(ins.b) + ")"
    elif op == IR_OP_FLE:
        rhs = "(" + _ssa(ins.a) + " <= " + _ssa(ins.b) + ")"
    elif op == IR_OP_LOGICAL_AND:
        rhs = "(" + _ssa(ins.a) + " && " + _ssa(ins.b) + ")"
    elif op == IR_OP_LOGICAL_OR:
        rhs = "(" + _ssa(ins.a) + " || " + _ssa(ins.b) + ")"
    elif op == IR_OP_LOGICAL_NOT:
        rhs = "(!" + _ssa(ins.a) + ")"
    elif op == IR_OP_SELECT_F32 or op == IR_OP_SELECT_U32:
        # WGSL select(false_value, true_value, cond) — opposite of SPIR-V OpSelect(cond, true, false).
        rhs = "select(" + _ssa(ins.c) + ", " + _ssa(ins.b) + ", " + _ssa(ins.a) + ")"
    elif op == IR_OP_CONSTRUCT_VEC2:
        rhs = "vec2<f32>(" + _ssa(ins.a) + ", " + _ssa(ins.b) + ")"
    elif op == IR_OP_CONSTRUCT_VEC3:
        rhs = "vec3<f32>(" + _ssa(ins.a) + ", " + _ssa(ins.b) + ", " + _ssa(ins.c) + ")"
    elif op == IR_OP_CONSTRUCT_VEC4:
        rhs = "vec4<f32>(" + _ssa(ins.a) + ", " + _ssa(ins.b) + ", " + _ssa(ins.c) + ", " + _ssa(ins.d) + ")"
    elif op == IR_OP_CONSTRUCT_UVEC2:
        rhs = "vec2<u32>(" + _ssa(ins.a) + ", " + _ssa(ins.b) + ")"
    elif op == IR_OP_EXTRACT:
        rhs = _ssa(ins.a) + "." + _comp_swizzle(ins.const_u32)
    elif op == IR_OP_SAMPLE_LOD:
        if ins.a != 0:
            rhs = (
                "flint_sample_slot_lod("
                + _ssa(ins.a)
                + ", inp.albedo_tex, inp.normal_tex, inp.orm_tex, inp.detail_tex, "
                + _ssa(ins.b)
                + ", "
                + _ssa(ins.c)
                + ")"
            )
        else:
            rhs = "textureSampleLevel(flint_albedo_tex, flint_sampler, " + _ssa(ins.b) + ", " + _ssa(ins.c) + ")"
    elif op == IR_OP_SAMPLE_GRAD:
        if ins.a != 0:
            rhs = (
                "flint_sample_slot_grad("
                + _ssa(ins.a)
                + ", inp.albedo_tex, inp.normal_tex, inp.orm_tex, inp.detail_tex, "
                + _ssa(ins.b)
                + ", "
                + _ssa(ins.c)
                + ", "
                + _ssa(ins.d)
                + ")"
            )
        else:
            rhs = "textureSampleGrad(flint_albedo_tex, flint_sampler, " + _ssa(ins.b) + ", " + _ssa(ins.c) + ", " + _ssa(ins.d) + ")"
    elif op == IR_OP_SAMPLE_2D:
        rhs = "textureSampleLevel(flint_albedo_tex, flint_sampler, " + _ssa(ins.a) + ", 0.0)"
    elif op == IR_OP_MAT4_CONSTRUCT:
        rhs = "mat4x4<f32>(" + _ssa(ins.a) + ", " + _ssa(ins.b) + ", " + _ssa(ins.c) + ", " + _ssa(ins.d) + ")"
    elif op == IR_OP_MAT4_MUL_VEC4:
        rhs = "(" + _ssa(ins.a) + " * " + _ssa(ins.b) + ")"
    elif op == IR_OP_MAT4_MUL_MAT4:
        rhs = "(" + _ssa(ins.a) + " * " + _ssa(ins.b) + ")"
    elif op == IR_OP_IMAGE_LOAD_RGBA:
        rhs = "textureLoad(flint_img_" + String(ins.const_u32) + ", vec2<i32>(" + _ssa(ins.a) + "))"
    elif op == IR_OP_IMAGE_STORE_RGBA:
        return pad + "textureStore(flint_img_" + String(ins.const_u32) + ", vec2<i32>(" + _ssa(ins.a) + "), " + _ssa(ins.b) + ");\n"
    elif op == IR_OP_STAGE_INPUT:
        var field_name = ins.label if ins.label.byte_length() > 0 else ("in_loc_" + String(ins.const_u32))
        rhs = "stage_in." + field_name
    elif op == IR_OP_STAGE_OUTPUT:
        var field_name = ins.label if ins.label.byte_length() > 0 else ("out_loc_" + String(ins.const_u32))
        return pad + "stage_out." + field_name + " = " + _ssa(ins.a) + ";\n"
    else:
        return String("")

    if ins.result_id == 0:
        return String("")
    return pad + "let " + res + ": " + ty + " = " + rhs + ";\n"


def emit_surface_wgsl(ir: ShaderIrGraph) -> String:
    """Emits a complete, deterministic WGSL surface evaluation module from `ShaderIrGraph`."""
    var s = String("// Flint Engine v5 ShaderDsl v2 -> WGSL (shader: ") + ir.name + ")\n"
    for i in range(len(ir.params.specs)):
        ref sp = ir.params.specs[i]
        s += "// param[" + String(sp.slot) + "] " + sp.name + " (" + sp.kind_name() + ")\n"
    s += "// uses_wpo: " + ("true" if ir.uses_wpo else "false") + "\n"

    s += "struct FlintShaderParams {\n"
    s += "    data: array<vec4<f32>, 4>,\n"
    s += "};\n"
    s += "@group(1) @binding(0) var<uniform> flint_params: FlintShaderParams;\n"
    if _ir_uses_audio(ir):
        s += "struct FlintAudioTelemetry {\n"
        s += "    data: array<vec4<f32>, 4>,\n"
        s += "};\n"
        s += "@group(1) @binding(3) var<uniform> flint_audio: FlintAudioTelemetry;\n"
    if ir.uses_texture:
        s += "@group(1) @binding(1) var flint_albedo_tex: texture_2d<f32>;\n"
        s += "@group(1) @binding(2) var flint_sampler: sampler;\n"
        s += "@group(1) @binding(5) var flint_normal_tex: texture_2d<f32>;\n"
        s += "@group(1) @binding(6) var flint_orm_tex: texture_2d<f32>;\n"
        s += "@group(1) @binding(7) var flint_detail_tex: texture_2d<f32>;\n"
    s += _emit_wgsl_spec_consts(ir)

    s += "\nstruct FlintSurfaceIn {\n"
    s += "    world_pos: vec3<f32>,\n"
    s += "    local_pos: vec3<f32>,\n"
    s += "    normal: vec3<f32>,\n"
    s += "    uv: vec2<f32>,\n"
    s += "    ddx_uv: vec2<f32>,\n"
    s += "    ddy_uv: vec2<f32>,\n"
    s += "    view_dir: vec3<f32>,\n"
    s += "    time: f32,\n"
    s += "    color: vec3<f32>,\n"
    s += "    values: vec3<f32>,\n"
    s += "    has_texture: bool,\n"
    s += "    has_normal_tex: bool,\n"
    s += "    has_orm_tex: bool,\n"
    s += "    has_detail_tex: bool,\n"
    s += "    albedo_tex: u32,\n"
    s += "    normal_tex: u32,\n"
    s += "    orm_tex: u32,\n"
    s += "    detail_tex: u32,\n"
    s += "    vertex_ao: f32,\n"
    s += "    instance_param: f32,\n"
    s += "    instance_id: u32,\n"
    s += "    material_id: u32,\n"
    s += "    camera_pos: vec3<f32>,\n"
    s += "};\n\n"

    s += "struct FlintSurfaceOut {\n"
    s += "    base_color: vec3<f32>,\n"
    s += "    normal_ts: vec3<f32>,\n"
    s += "    roughness: f32,\n"
    s += "    metallic: f32,\n"
    s += "    emissive: vec3<f32>,\n"
    s += "    opacity: f32,\n"
    s += "    clearcoat: f32,\n"
    s += "    clearcoat_roughness: f32,\n"
    s += "    world_pos_offset: vec3<f32>,\n"
    s += "};\n\n"

    s += "fn flint_default_surface_out() -> FlintSurfaceOut {\n"
    s += "    var o: FlintSurfaceOut;\n"
    s += "    o.base_color = vec3<f32>(0.8, 0.8, 0.8);\n"
    s += "    o.normal_ts = vec3<f32>(0.0, 0.0, 1.0);\n"
    s += "    o.roughness = 0.5;\n"
    s += "    o.metallic = 0.0;\n"
    s += "    o.emissive = vec3<f32>(0.0, 0.0, 0.0);\n"
    s += "    o.opacity = 1.0;\n"
    s += "    o.clearcoat = 0.0;\n"
    s += "    o.clearcoat_roughness = 0.1;\n"
    s += "    o.world_pos_offset = vec3<f32>(0.0, 0.0, 0.0);\n"
    s += "    return o;\n"
    s += "}\n\n"

    if ir.uses_texture:
        s += "fn flint_sample_slot_lod(\n"
        s += "    slot: u32, albedo_slot: u32, normal_slot: u32, orm_slot: u32, detail_slot: u32, uv: vec2<f32>, lod: f32\n"
        s += ") -> vec4<f32> {\n"
        s += "    if (slot == normal_slot && normal_slot != albedo_slot) {\n"
        s += "        return textureSampleLevel(flint_normal_tex, flint_sampler, uv, lod);\n"
        s += "    }\n"
        s += "    if (slot == orm_slot && orm_slot != albedo_slot) {\n"
        s += "        return textureSampleLevel(flint_orm_tex, flint_sampler, uv, lod);\n"
        s += "    }\n"
        s += "    if (slot == detail_slot && detail_slot != albedo_slot) {\n"
        s += "        return textureSampleLevel(flint_detail_tex, flint_sampler, uv, lod);\n"
        s += "    }\n"
        s += "    return textureSampleLevel(flint_albedo_tex, flint_sampler, uv, lod);\n"
        s += "}\n\n"
        s += "fn flint_sample_slot_grad(\n"
        s += "    slot: u32, albedo_slot: u32, normal_slot: u32, orm_slot: u32, detail_slot: u32, uv: vec2<f32>, ddx: vec2<f32>, ddy: vec2<f32>\n"
        s += ") -> vec4<f32> {\n"
        s += "    if (slot == normal_slot && normal_slot != albedo_slot) {\n"
        s += "        return textureSampleGrad(flint_normal_tex, flint_sampler, uv, ddx, ddy);\n"
        s += "    }\n"
        s += "    if (slot == orm_slot && orm_slot != albedo_slot) {\n"
        s += "        return textureSampleGrad(flint_orm_tex, flint_sampler, uv, ddx, ddy);\n"
        s += "    }\n"
        s += "    if (slot == detail_slot && detail_slot != albedo_slot) {\n"
        s += "        return textureSampleGrad(flint_detail_tex, flint_sampler, uv, ddx, ddy);\n"
        s += "    }\n"
        s += "    return textureSampleGrad(flint_albedo_tex, flint_sampler, uv, ddx, ddy);\n"
        s += "}\n\n"

    s += "fn flint_eval_surface(inp: FlintSurfaceIn) -> FlintSurfaceOut {\n"

    # Pass 1: Hoist inputs, typed params, constants, and function-local vars to function entry scope.
    for i in range(len(ir.insts)):
        ref ins = ir.insts[i]
        if ins.op == IR_OP_INPUT:
            s += "    let " + _ssa(ins.result_id) + ": " + _wgsl_type(ins.result_type) + " = " + _input_expr(ins.label, True) + ";\n"
        elif ins.op == IR_OP_PARAM_F32:
            s += "    let " + _ssa(ins.result_id) + ": f32 = " + _param_access_wgsl(Int(ins.const_u32)) + "; // " + ins.label + "\n"
        elif ins.op == IR_OP_CONST_F32:
            s += "    let " + _ssa(ins.result_id) + ": f32 = " + _fmt_f32_literal(ins.const_f32) + ";\n"
        elif ins.op == IR_OP_CONST_U32:
            s += "    let " + _ssa(ins.result_id) + ": u32 = " + String(ins.const_u32) + "u;\n"
        elif ins.op == IR_OP_CONST_I32:
            s += "    let " + _ssa(ins.result_id) + ": i32 = " + String(bitcast[DType.int32](ins.const_u32)) + "i;\n"
        elif ins.op == IR_OP_CONST_BOOL:
            var b_lit = String("true") if ins.const_u32 != 0 else String("false")
            s += "    let " + _ssa(ins.result_id) + ": bool = " + b_lit + ";\n"
        elif ins.op == IR_OP_VAR_F32:
            s += "    var " + _lvar(ins.result_id) + ": f32 = 0.0;\n"
        elif ins.op == IR_OP_VAR_U32:
            s += "    var " + _lvar(ins.result_id) + ": u32 = 0u;\n"
    s += _emit_wgsl_spec_const_bindings(ir)

    # Pass 2: Emit structured SSA body instructions.
    var indent = 1
    for i in range(len(ir.insts)):
        ref ins = ir.insts[i]
        var op = ins.op
        if _is_hoisted_op(op):
            continue
        if op == IR_OP_ELSE or op == IR_OP_IF_END or op == IR_OP_LOOP_END:
            if indent > 1:
                indent -= 1
        s += _emit_wgsl_inst(ins, indent)
        if op == IR_OP_IF_BEGIN or op == IR_OP_ELSE or op == IR_OP_LOOP_BEGIN:
            indent += 1

    # Pass 3: Pack outputs into FlintSurfaceOut.
    var out_map = Dict[String, UInt32]()
    for i in range(len(ir.outputs)):
        out_map[ir.outputs[i].name] = ir.outputs[i].id

    s += "    var out_surf: FlintSurfaceOut = flint_default_surface_out();\n"
    s += (
        "    out_surf.base_color = clamp(vec3<f32>("
        + _lookup_out(out_map, "base_color.x", "0.8")
        + ", "
        + _lookup_out(out_map, "base_color.y", "0.8")
        + ", "
        + _lookup_out(out_map, "base_color.z", "0.8")
        + "), vec3<f32>(0.0), vec3<f32>(1.0));\n"
    )
    s += (
        "    out_surf.normal_ts = vec3<f32>("
        + _lookup_out(out_map, "normal_ts.x", "0.0")
        + ", "
        + _lookup_out(out_map, "normal_ts.y", "0.0")
        + ", "
        + _lookup_out(out_map, "normal_ts.z", "1.0")
        + ");\n"
    )
    s += "    out_surf.roughness = clamp(" + _lookup_out(out_map, "roughness", "0.5") + ", 0.04, 1.0);\n"
    s += "    out_surf.metallic = clamp(" + _lookup_out(out_map, "metallic", "0.0") + ", 0.0, 1.0);\n"
    s += (
        "    out_surf.emissive = max(vec3<f32>("
        + _lookup_out(out_map, "emissive.x", "0.0")
        + ", "
        + _lookup_out(out_map, "emissive.y", "0.0")
        + ", "
        + _lookup_out(out_map, "emissive.z", "0.0")
        + "), vec3<f32>(0.0));\n"
    )
    s += "    out_surf.opacity = clamp(" + _lookup_out(out_map, "opacity", "1.0") + ", 0.0, 1.0);\n"
    s += "    out_surf.clearcoat = clamp(" + _lookup_out(out_map, "clearcoat", "0.0") + ", 0.0, 1.0);\n"
    s += "    out_surf.clearcoat_roughness = clamp(" + _lookup_out(out_map, "clearcoat_roughness", "0.1") + ", 0.04, 1.0);\n"
    s += (
        "    out_surf.world_pos_offset = clamp(vec3<f32>("
        + _lookup_out(out_map, "world_pos_offset.x", "0.0")
        + ", "
        + _lookup_out(out_map, "world_pos_offset.y", "0.0")
        + ", "
        + _lookup_out(out_map, "world_pos_offset.z", "0.0")
        + "), vec3<f32>(-1000.0), vec3<f32>(1000.0));\n"
    )
    s += "    return out_surf;\n"
    s += "}\n"
    return s^


def emit_wgsl(ir: ShaderIrGraph) -> String:
    """Direct WGSL multi-target entry point dispatched by `ir.stage_meta.stage_kind`."""
    if ir.stage_meta.stage_kind == IR_STAGE_COMPUTE:
        return emit_compute_wgsl(ir)
    if ir.stage_meta.stage_kind == IR_STAGE_VERTEX or ir.stage_meta.stage_kind == IR_STAGE_FRAGMENT:
        if ir.has_op(IR_OP_STAGE_INPUT) or ir.has_op(IR_OP_STAGE_OUTPUT):
            return emit_stage_wgsl(ir)
        if ir.stage_meta.stage_kind == IR_STAGE_VERTEX:
            return emit_surface_wpo_wgsl(ir)
    return emit_surface_wgsl(ir)


# ============================================================================
# 2. Direct GLSL ES 3.00 Emission (`emit_glsl_es300`, `emit_surface_glsl_es300`)
# ============================================================================

def _emit_glsl_inst(
    ins: ShaderIrInst, indent: Int, return_fallback: String = "flint_default_surface_out()"
) -> String:
    var pad = _indent_str(indent)
    var op = ins.op
    var res = _ssa(ins.result_id)
    var ty = _glsl_type(ins.result_type)

    if op == IR_OP_IF_BEGIN:
        return pad + "if (" + _ssa(ins.a) + ") {\n"
    if op == IR_OP_ELSE:
        return pad + "} else {\n"
    if op == IR_OP_IF_END:
        return pad + "}\n"
    if op == IR_OP_LOOP_BEGIN:
        return pad + "while (true) {\n"
    if op == IR_OP_BREAK_IF:
        return pad + "if (" + _ssa(ins.a) + ") { break; }\n"
    if op == IR_OP_CONTINUE_IF:
        return pad + "if (" + _ssa(ins.a) + ") { continue; }\n"
    if op == IR_OP_LOOP_END:
        return pad + "}\n"
    if op == IR_OP_RETURN_IF:
        if return_fallback.byte_length() == 0:
            return pad + "if (" + _ssa(ins.a) + ") { return; }\n"
        return pad + "if (" + _ssa(ins.a) + ") { return " + return_fallback + "; }\n"
    if op == IR_OP_STORE_VAR:
        return pad + _lvar(ins.a) + " = " + _ssa(ins.b) + ";\n"
    if op == IR_OP_STORAGE_STORE_U32:
        return pad + "flint_buf_" + String(ins.const_u32) + ".data[" + _ssa(ins.a) + "] = " + _ssa(ins.b) + ";\n"
    if op == IR_OP_STORAGE_STORE_F32:
        return pad + "flint_buf_" + String(ins.const_u32) + ".data[" + _ssa(ins.a) + "] = floatBitsToUint(" + _ssa(ins.b) + ");\n"
    if op == IR_OP_LDS_STORE_U32 or op == IR_OP_LDS_STORE_F32:
        return pad + "flint_lds_" + String(ins.const_u32) + "[" + _ssa(ins.a) + "] = " + _ssa(ins.b) + ";\n"
    if op == IR_OP_WORKGROUP_BARRIER:
        return pad + "barrier();\n" + pad + "memoryBarrierShared();\n"
    if op == IR_OP_MEMORY_BARRIER:
        var has_wg = (ins.const_u32 & UInt32(0x100)) != 0
        var has_st = (ins.const_u32 & UInt32(0x40)) != 0
        if has_wg and not has_st:
            return pad + "memoryBarrierShared();\n" + pad + "barrier();\n"
        if has_st and not has_wg:
            return pad + "memoryBarrierBuffer();\n" + pad + "memoryBarrier();\n"
        return pad + "memoryBarrier();\n" + pad + "barrier();\n"
    if op == IR_OP_DISCARD_IF:
        if ins.a == 0:
            return pad + "discard;\n"
        return pad + "if (" + _ssa(ins.a) + ") { discard; }\n"

    var rhs: String
    if op == IR_OP_LOAD_VAR:
        rhs = _lvar(ins.a)
    elif op == IR_OP_GLOBAL_ID_X:
        rhs = "gl_GlobalInvocationID.x"
    elif op == IR_OP_GLOBAL_ID_Y:
        rhs = "gl_GlobalInvocationID.y"
    elif op == IR_OP_GLOBAL_ID_Z:
        rhs = "gl_GlobalInvocationID.z"
    elif op == IR_OP_LOCAL_ID_X:
        rhs = "gl_LocalInvocationID.x"
    elif op == IR_OP_LOCAL_ID_Y:
        rhs = "gl_LocalInvocationID.y"
    elif op == IR_OP_WORKGROUP_ID_X:
        rhs = "gl_WorkGroupID.x"
    elif op == IR_OP_PUSH_U32:
        var vi = Int(ins.const_u32) // 4
        var cc = _comp_swizzle(ins.const_u32 % UInt32(4))
        rhs = "u_flint_push[" + String(vi) + "]." + cc
    elif op == IR_OP_PUSH_F32:
        var vi = Int(ins.const_u32) // 4
        var cc = _comp_swizzle(ins.const_u32 % UInt32(4))
        rhs = "uintBitsToFloat(u_flint_push[" + String(vi) + "]." + cc + ")"
    elif op == IR_OP_STORAGE_LOAD_U32:
        rhs = "flint_buf_" + String(ins.const_u32) + ".data[" + _ssa(ins.a) + "]"
    elif op == IR_OP_STORAGE_LOAD_F32:
        rhs = "uintBitsToFloat(flint_buf_" + String(ins.const_u32) + ".data[" + _ssa(ins.a) + "])"
    elif op == IR_OP_LDS_LOAD_U32 or op == IR_OP_LDS_LOAD_F32:
        rhs = "flint_lds_" + String(ins.const_u32) + "[" + _ssa(ins.a) + "]"
    elif op == IR_OP_ATOMIC_ADD_U32:
        rhs = "atomicAdd(flint_buf_" + String(ins.const_u32) + ".data[" + _ssa(ins.a) + "], " + _ssa(ins.b) + ")"
    elif op == IR_OP_FNEG:
        rhs = "(-" + _ssa(ins.a) + ")"
    elif op == IR_OP_FADD:
        rhs = "(" + _ssa(ins.a) + " + " + _ssa(ins.b) + ")"
    elif op == IR_OP_FSUB:
        rhs = "(" + _ssa(ins.a) + " - " + _ssa(ins.b) + ")"
    elif op == IR_OP_FMUL:
        rhs = "(" + _ssa(ins.a) + " * " + _ssa(ins.b) + ")"
    elif op == IR_OP_FDIV:
        rhs = "(" + _ssa(ins.a) + " / " + _ssa(ins.b) + ")"
    elif op == IR_OP_FMA:
        # GLSL ES 3.00 does not have built-in fma(); emit exact multiply-add expression.
        rhs = "((" + _ssa(ins.a) + ") * (" + _ssa(ins.b) + ") + (" + _ssa(ins.c) + "))"
    elif op == IR_OP_FABS:
        rhs = "abs(" + _ssa(ins.a) + ")"
    elif op == IR_OP_FLOOR:
        rhs = "floor(" + _ssa(ins.a) + ")"
    elif op == IR_OP_FRACT:
        rhs = "fract(" + _ssa(ins.a) + ")"
    elif op == IR_OP_SIN:
        rhs = "sin(" + _ssa(ins.a) + ")"
    elif op == IR_OP_COS:
        rhs = "cos(" + _ssa(ins.a) + ")"
    elif op == IR_OP_ATAN2:
        rhs = "atan(" + _ssa(ins.a) + ", " + _ssa(ins.b) + ")"
    elif op == IR_OP_POW:
        rhs = "pow(" + _ssa(ins.a) + ", " + _ssa(ins.b) + ")"
    elif op == IR_OP_EXP2:
        rhs = "exp2(" + _ssa(ins.a) + ")"
    elif op == IR_OP_LOG2:
        rhs = "log2(" + _ssa(ins.a) + ")"
    elif op == IR_OP_SQRT:
        rhs = "sqrt(" + _ssa(ins.a) + ")"
    elif op == IR_OP_RSQRT:
        rhs = "inversesqrt(" + _ssa(ins.a) + ")"
    elif op == IR_OP_FMIN:
        rhs = "min(" + _ssa(ins.a) + ", " + _ssa(ins.b) + ")"
    elif op == IR_OP_FMAX:
        rhs = "max(" + _ssa(ins.a) + ", " + _ssa(ins.b) + ")"
    elif op == IR_OP_FCLAMP:
        rhs = "clamp(" + _ssa(ins.a) + ", " + _ssa(ins.b) + ", " + _ssa(ins.c) + ")"
    elif op == IR_OP_IADD:
        rhs = "(" + _ssa(ins.a) + " + " + _ssa(ins.b) + ")"
    elif op == IR_OP_ISUB:
        rhs = "(" + _ssa(ins.a) + " - " + _ssa(ins.b) + ")"
    elif op == IR_OP_IMUL:
        rhs = "(" + _ssa(ins.a) + " * " + _ssa(ins.b) + ")"
    elif op == IR_OP_UDIV:
        rhs = "(" + _ssa(ins.a) + " / max(" + _ssa(ins.b) + ", 1u))"
    elif op == IR_OP_UMOD:
        rhs = "(" + _ssa(ins.a) + " % max(" + _ssa(ins.b) + ", 1u))"
    elif op == IR_OP_BIT_AND:
        rhs = "(" + _ssa(ins.a) + " & " + _ssa(ins.b) + ")"
    elif op == IR_OP_BIT_OR:
        rhs = "(" + _ssa(ins.a) + " | " + _ssa(ins.b) + ")"
    elif op == IR_OP_BIT_XOR:
        rhs = "(" + _ssa(ins.a) + " ^ " + _ssa(ins.b) + ")"
    elif op == IR_OP_SHL:
        rhs = "(" + _ssa(ins.a) + " << (" + _ssa(ins.b) + " & 31u))"
    elif op == IR_OP_SHR:
        rhs = "(" + _ssa(ins.a) + " >> (" + _ssa(ins.b) + " & 31u))"
    elif op == IR_OP_SAR:
        rhs = "uint(int(" + _ssa(ins.a) + ") >> int(" + _ssa(ins.b) + " & 31u))"
    elif op == IR_OP_UMIN:
        rhs = "min(" + _ssa(ins.a) + ", " + _ssa(ins.b) + ")"
    elif op == IR_OP_UMAX:
        rhs = "max(" + _ssa(ins.a) + ", " + _ssa(ins.b) + ")"
    elif op == IR_OP_U_TO_F:
        rhs = "float(" + _ssa(ins.a) + ")"
    elif op == IR_OP_S_TO_F:
        rhs = "float(int(" + _ssa(ins.a) + "))"
    elif op == IR_OP_F_TO_U:
        rhs = "uint(" + _ssa(ins.a) + ")"
    elif op == IR_OP_BITCAST_F32:
        rhs = "uintBitsToFloat(" + _ssa(ins.a) + ")"
    elif op == IR_OP_F_TO_S:
        rhs = "int(" + _ssa(ins.a) + ")"
    elif op == IR_OP_SADD:
        rhs = "(" + _ssa(ins.a) + " + " + _ssa(ins.b) + ")"
    elif op == IR_OP_SSUB:
        rhs = "(" + _ssa(ins.a) + " - " + _ssa(ins.b) + ")"
    elif op == IR_OP_SMUL:
        rhs = "(" + _ssa(ins.a) + " * " + _ssa(ins.b) + ")"
    elif op == IR_OP_SLT:
        rhs = "(" + _ssa(ins.a) + " < " + _ssa(ins.b) + ")"
    elif op == IR_OP_SGE:
        rhs = "(" + _ssa(ins.a) + " >= " + _ssa(ins.b) + ")"
    elif op == IR_OP_VEC_DOT:
        rhs = "dot(" + _ssa(ins.a) + ", " + _ssa(ins.b) + ")"
    elif op == IR_OP_VEC_CROSS:
        rhs = "cross(" + _ssa(ins.a) + ", " + _ssa(ins.b) + ")"
    elif op == IR_OP_SUBGROUP_ADD_F32 or op == IR_OP_SUBGROUP_ADD_U32:
        rhs = _ssa(ins.a)
    elif op == IR_OP_SUBGROUP_BALLOT:
        rhs = "(" + _ssa(ins.a) + " ? 1u : 0u)"
    elif op == IR_OP_SUBGROUP_ELECT:
        rhs = "true"
    elif op == IR_OP_BITCAST_U32:
        rhs = "floatBitsToUint(" + _ssa(ins.a) + ")"
    elif op == IR_OP_PACK_F16X2:
        if ins.b != 0:
            rhs = "packHalf2x16(vec2(" + _ssa(ins.a) + ", " + _ssa(ins.b) + "))"
        else:
            rhs = "packHalf2x16(" + _ssa(ins.a) + ")"
    elif op == IR_OP_UNPACK_F16X2:
        rhs = "unpackHalf2x16(" + _ssa(ins.a) + ")"
    elif op == IR_OP_SPEC_CONST_BOOL or op == IR_OP_SPEC_CONST_U32 or op == IR_OP_SPEC_CONST_F32:
        rhs = "flint_spec_" + String(_spec_const_id(ins))
    elif op == IR_OP_IEQ:
        rhs = "(" + _ssa(ins.a) + " == " + _ssa(ins.b) + ")"
    elif op == IR_OP_INE:
        rhs = "(" + _ssa(ins.a) + " != " + _ssa(ins.b) + ")"
    elif op == IR_OP_ULT:
        rhs = "(" + _ssa(ins.a) + " < " + _ssa(ins.b) + ")"
    elif op == IR_OP_UGE:
        rhs = "(" + _ssa(ins.a) + " >= " + _ssa(ins.b) + ")"
    elif op == IR_OP_FLT:
        rhs = "(" + _ssa(ins.a) + " < " + _ssa(ins.b) + ")"
    elif op == IR_OP_FGT:
        rhs = "(" + _ssa(ins.a) + " > " + _ssa(ins.b) + ")"
    elif op == IR_OP_FGE:
        rhs = "(" + _ssa(ins.a) + " >= " + _ssa(ins.b) + ")"
    elif op == IR_OP_FLE:
        rhs = "(" + _ssa(ins.a) + " <= " + _ssa(ins.b) + ")"
    elif op == IR_OP_LOGICAL_AND:
        rhs = "(" + _ssa(ins.a) + " && " + _ssa(ins.b) + ")"
    elif op == IR_OP_LOGICAL_OR:
        rhs = "(" + _ssa(ins.a) + " || " + _ssa(ins.b) + ")"
    elif op == IR_OP_LOGICAL_NOT:
        rhs = "(!" + _ssa(ins.a) + ")"
    elif op == IR_OP_SELECT_F32 or op == IR_OP_SELECT_U32:
        rhs = "(" + _ssa(ins.a) + " ? " + _ssa(ins.b) + " : " + _ssa(ins.c) + ")"
    elif op == IR_OP_CONSTRUCT_VEC2:
        rhs = "vec2(" + _ssa(ins.a) + ", " + _ssa(ins.b) + ")"
    elif op == IR_OP_CONSTRUCT_VEC3:
        rhs = "vec3(" + _ssa(ins.a) + ", " + _ssa(ins.b) + ", " + _ssa(ins.c) + ")"
    elif op == IR_OP_CONSTRUCT_VEC4:
        rhs = "vec4(" + _ssa(ins.a) + ", " + _ssa(ins.b) + ", " + _ssa(ins.c) + ", " + _ssa(ins.d) + ")"
    elif op == IR_OP_CONSTRUCT_UVEC2:
        rhs = "uvec2(" + _ssa(ins.a) + ", " + _ssa(ins.b) + ")"
    elif op == IR_OP_EXTRACT:
        rhs = _ssa(ins.a) + "." + _comp_swizzle(ins.const_u32)
    elif op == IR_OP_SAMPLE_LOD:
        if ins.a != 0:
            rhs = (
                "flint_sample_slot_lod("
                + _ssa(ins.a)
                + ", inp.albedo_tex, inp.normal_tex, inp.orm_tex, inp.detail_tex, "
                + _ssa(ins.b)
                + ", "
                + _ssa(ins.c)
                + ")"
            )
        else:
            rhs = "textureLod(u_flint_albedo_tex, " + _ssa(ins.b) + ", " + _ssa(ins.c) + ")"
    elif op == IR_OP_SAMPLE_GRAD:
        if ins.a != 0:
            rhs = (
                "flint_sample_slot_grad("
                + _ssa(ins.a)
                + ", inp.albedo_tex, inp.normal_tex, inp.orm_tex, inp.detail_tex, "
                + _ssa(ins.b)
                + ", "
                + _ssa(ins.c)
                + ", "
                + _ssa(ins.d)
                + ")"
            )
        else:
            rhs = "textureGrad(u_flint_albedo_tex, " + _ssa(ins.b) + ", " + _ssa(ins.c) + ", " + _ssa(ins.d) + ")"
    elif op == IR_OP_SAMPLE_2D:
        rhs = "textureLod(u_flint_albedo_tex, " + _ssa(ins.a) + ", 0.0)"
    elif op == IR_OP_MAT4_CONSTRUCT:
        rhs = "mat4(" + _ssa(ins.a) + ", " + _ssa(ins.b) + ", " + _ssa(ins.c) + ", " + _ssa(ins.d) + ")"
    elif op == IR_OP_MAT4_MUL_VEC4:
        rhs = "(" + _ssa(ins.a) + " * " + _ssa(ins.b) + ")"
    elif op == IR_OP_MAT4_MUL_MAT4:
        rhs = "(" + _ssa(ins.a) + " * " + _ssa(ins.b) + ")"
    elif op == IR_OP_IMAGE_LOAD_RGBA:
        rhs = "imageLoad(flint_img_" + String(ins.const_u32) + ", ivec2(" + _ssa(ins.a) + "))"
    elif op == IR_OP_IMAGE_STORE_RGBA:
        return pad + "imageStore(flint_img_" + String(ins.const_u32) + ", ivec2(" + _ssa(ins.a) + "), " + _ssa(ins.b) + ");\n"
    elif op == IR_OP_STAGE_INPUT:
        var in_name = ins.label if ins.label.byte_length() > 0 else ("in_loc_" + String(ins.const_u32))
        rhs = in_name
    elif op == IR_OP_STAGE_OUTPUT:
        var out_name = ins.label if ins.label.byte_length() > 0 else ("out_loc_" + String(ins.const_u32))
        if out_name == "clip_pos":
            return pad + "gl_Position = " + _ssa(ins.a) + ";\n"
        return pad + out_name + " = " + _ssa(ins.a) + ";\n"
    else:
        return String("")

    if ins.result_id == 0:
        return String("")
    return pad + ty + " " + res + " = " + rhs + ";\n"


def emit_surface_glsl_es300(
    ir: ShaderIrGraph,
    include_version_header: Bool = True,
    emit_struct_defs: Bool = True,
) -> String:
    """Emits a complete, deterministic GLSL ES 3.00 surface evaluation unit from `ShaderIrGraph`,
    strictly matching `tools/sketch_web.html`'s v2 `FlintSurfaceIn`/`FlintSurfaceOut` ABI.
    Pass `emit_struct_defs=False` to omit `struct FlintSurfaceIn`/`FlintSurfaceOut` and
    `flint_default_surface_out()` when splicing into a host that pre-declares them."""
    var s = String("")
    if include_version_header:
        s += "#version 300 es\n"
        s += "precision highp float;\n"
        s += "precision highp int;\n"
    s += "// Flint Engine v5 ShaderDsl v2 -> GLSL ES 3.00 (shader: " + ir.name + ")\n"
    for i in range(len(ir.params.specs)):
        ref sp = ir.params.specs[i]
        s += "// param[" + String(sp.slot) + "] " + sp.name + " (" + sp.kind_name() + ")\n"
    s += "// uses_wpo: " + ("true" if ir.uses_wpo else "false") + "\n"

    s += "uniform vec4 u_flint_params[4];\n"
    if _ir_uses_audio(ir):
        s += "uniform vec4 u_audio[4];\n"
    if ir.uses_texture:
        s += "uniform sampler2D u_flint_albedo_tex;\n"
        s += "uniform sampler2D u_flint_normal_tex;\n"
        s += "uniform sampler2D u_flint_orm_tex;\n"
        s += "uniform sampler2D u_flint_detail_tex;\n"
    s += _emit_glsl_spec_consts(ir)

    var should_emit_structs = emit_struct_defs
    if should_emit_structs:
        s += "\nstruct FlintSurfaceIn {\n"
        s += "    vec3 world_pos;\n"
        s += "    vec3 local_pos;\n"
        s += "    vec3 normal;\n"
        s += "    vec2 uv;\n"
        s += "    vec2 ddx_uv;\n"
        s += "    vec2 ddy_uv;\n"
        s += "    vec3 view_dir;\n"
        s += "    float time;\n"
        s += "    vec3 color;\n"
        s += "    vec3 values;\n"
        s += "    bool has_texture;\n"
        s += "    bool has_normal_tex;\n"
        s += "    bool has_orm_tex;\n"
        s += "    bool has_detail_tex;\n"
        s += "    uint albedo_tex;\n"
        s += "    uint normal_tex;\n"
        s += "    uint orm_tex;\n"
        s += "    uint detail_tex;\n"
        s += "    float vertex_ao;\n"
        s += "    float instance_param;\n"
        s += "    uint instance_id;\n"
        s += "    uint material_id;\n"
        s += "    vec3 camera_pos;\n"
        s += "};\n\n"

        s += "struct FlintSurfaceOut {\n"
        s += "    vec3 base_color;\n"
        s += "    vec3 normal_ts;\n"
        s += "    float roughness;\n"
        s += "    float metallic;\n"
        s += "    vec3 emissive;\n"
        s += "    float opacity;\n"
        s += "    float clearcoat;\n"
        s += "    float clearcoat_roughness;\n"
        s += "    vec3 world_pos_offset;\n"
        s += "};\n\n"

        s += "FlintSurfaceOut flint_default_surface_out() {\n"
        s += "    FlintSurfaceOut o;\n"
        s += "    o.base_color = vec3(0.8, 0.8, 0.8);\n"
        s += "    o.normal_ts = vec3(0.0, 0.0, 1.0);\n"
        s += "    o.roughness = 0.5;\n"
        s += "    o.metallic = 0.0;\n"
        s += "    o.emissive = vec3(0.0, 0.0, 0.0);\n"
        s += "    o.opacity = 1.0;\n"
        s += "    o.clearcoat = 0.0;\n"
        s += "    o.clearcoat_roughness = 0.1;\n"
        s += "    o.world_pos_offset = vec3(0.0, 0.0, 0.0);\n"
        s += "    return o;\n"
        s += "}\n\n"

    if ir.uses_texture:
        s += "vec4 flint_sample_slot_lod(\n"
        s += "    uint slot, uint albedo_slot, uint normal_slot, uint orm_slot, uint detail_slot, vec2 uv, float lod\n"
        s += ") {\n"
        s += "    if (slot == normal_slot && normal_slot != albedo_slot) {\n"
        s += "        return textureLod(u_flint_normal_tex, uv, lod);\n"
        s += "    }\n"
        s += "    if (slot == orm_slot && orm_slot != albedo_slot) {\n"
        s += "        return textureLod(u_flint_orm_tex, uv, lod);\n"
        s += "    }\n"
        s += "    if (slot == detail_slot && detail_slot != albedo_slot) {\n"
        s += "        return textureLod(u_flint_detail_tex, uv, lod);\n"
        s += "    }\n"
        s += "    return textureLod(u_flint_albedo_tex, uv, lod);\n"
        s += "}\n\n"
        s += "vec4 flint_sample_slot_grad(\n"
        s += "    uint slot, uint albedo_slot, uint normal_slot, uint orm_slot, uint detail_slot, vec2 uv, vec2 ddx, vec2 ddy\n"
        s += ") {\n"
        s += "    if (slot == normal_slot && normal_slot != albedo_slot) {\n"
        s += "        return textureGrad(u_flint_normal_tex, uv, ddx, ddy);\n"
        s += "    }\n"
        s += "    if (slot == orm_slot && orm_slot != albedo_slot) {\n"
        s += "        return textureGrad(u_flint_orm_tex, uv, ddx, ddy);\n"
        s += "    }\n"
        s += "    if (slot == detail_slot && detail_slot != albedo_slot) {\n"
        s += "        return textureGrad(u_flint_detail_tex, uv, ddx, ddy);\n"
        s += "    }\n"
        s += "    return textureGrad(u_flint_albedo_tex, uv, ddx, ddy);\n"
        s += "}\n\n"

    s += "FlintSurfaceOut flint_eval_surface(FlintSurfaceIn inp) {\n"

    # Pass 1: Hoist inputs, typed params, constants, and function-local vars.
    for i in range(len(ir.insts)):
        ref ins = ir.insts[i]
        if ins.op == IR_OP_INPUT:
            s += "    " + _glsl_type(ins.result_type) + " " + _ssa(ins.result_id) + " = " + _input_expr(ins.label, False, False) + ";\n"
        elif ins.op == IR_OP_PARAM_F32:
            s += "    float " + _ssa(ins.result_id) + " = " + _param_access_glsl(Int(ins.const_u32)) + "; // " + ins.label + "\n"
        elif ins.op == IR_OP_CONST_F32:
            s += "    float " + _ssa(ins.result_id) + " = " + _fmt_f32_literal(ins.const_f32) + ";\n"
        elif ins.op == IR_OP_CONST_U32:
            s += "    uint " + _ssa(ins.result_id) + " = " + String(ins.const_u32) + "u;\n"
        elif ins.op == IR_OP_CONST_I32:
            s += "    int " + _ssa(ins.result_id) + " = " + String(bitcast[DType.int32](ins.const_u32)) + ";\n"
        elif ins.op == IR_OP_CONST_BOOL:
            var b_lit = String("true") if ins.const_u32 != 0 else String("false")
            s += "    bool " + _ssa(ins.result_id) + " = " + b_lit + ";\n"
        elif ins.op == IR_OP_VAR_F32:
            s += "    float " + _lvar(ins.result_id) + " = 0.0;\n"
        elif ins.op == IR_OP_VAR_U32:
            s += "    uint " + _lvar(ins.result_id) + " = 0u;\n"
    s += _emit_glsl_spec_const_bindings(ir)

    # Pass 2: Emit structured SSA body instructions.
    var indent = 1
    for i in range(len(ir.insts)):
        ref ins = ir.insts[i]
        var op = ins.op
        if _is_hoisted_op(op):
            continue
        if op == IR_OP_ELSE or op == IR_OP_IF_END or op == IR_OP_LOOP_END:
            if indent > 1:
                indent -= 1
        s += _emit_glsl_inst(ins, indent)
        if op == IR_OP_IF_BEGIN or op == IR_OP_ELSE or op == IR_OP_LOOP_BEGIN:
            indent += 1

    # Pass 3: Pack outputs into unified v2 `FlintSurfaceOut` ABI (matching `tools/sketch_web.html`).
    var out_map = Dict[String, UInt32]()
    for i in range(len(ir.outputs)):
        out_map[ir.outputs[i].name] = ir.outputs[i].id

    s += "    FlintSurfaceOut out_surf = flint_default_surface_out();\n"
    s += (
        "    out_surf.base_color = clamp(vec3("
        + _lookup_out(out_map, "base_color.x", "0.8")
        + ", "
        + _lookup_out(out_map, "base_color.y", "0.8")
        + ", "
        + _lookup_out(out_map, "base_color.z", "0.8")
        + "), vec3(0.0), vec3(1.0));\n"
    )
    s += (
        "    out_surf.normal_ts = vec3("
        + _lookup_out(out_map, "normal_ts.x", "0.0")
        + ", "
        + _lookup_out(out_map, "normal_ts.y", "0.0")
        + ", "
        + _lookup_out(out_map, "normal_ts.z", "1.0")
        + ");\n"
    )
    s += "    out_surf.roughness = clamp(" + _lookup_out(out_map, "roughness", "0.5") + ", 0.04, 1.0);\n"
    s += "    out_surf.metallic = clamp(" + _lookup_out(out_map, "metallic", "0.0") + ", 0.0, 1.0);\n"
    s += (
        "    out_surf.emissive = max(vec3("
        + _lookup_out(out_map, "emissive.x", "0.0")
        + ", "
        + _lookup_out(out_map, "emissive.y", "0.0")
        + ", "
        + _lookup_out(out_map, "emissive.z", "0.0")
        + "), vec3(0.0));\n"
    )
    s += "    out_surf.opacity = clamp(" + _lookup_out(out_map, "opacity", "1.0") + ", 0.0, 1.0);\n"
    s += "    out_surf.clearcoat = clamp(" + _lookup_out(out_map, "clearcoat", "0.0") + ", 0.0, 1.0);\n"
    s += "    out_surf.clearcoat_roughness = clamp(" + _lookup_out(out_map, "clearcoat_roughness", "0.1") + ", 0.04, 1.0);\n"
    s += (
        "    out_surf.world_pos_offset = clamp(vec3("
        + _lookup_out(out_map, "world_pos_offset.x", "0.0")
        + ", "
        + _lookup_out(out_map, "world_pos_offset.y", "0.0")
        + ", "
        + _lookup_out(out_map, "world_pos_offset.z", "0.0")
        + "), vec3(-1000.0), vec3(1000.0));\n"
    )
    s += "    return out_surf;\n"
    s += "}\n"
    return s^


def emit_glsl_es300(
    ir: ShaderIrGraph,
    include_version_header: Bool = True,
    emit_struct_defs: Bool = True,
) -> String:
    """Direct GLSL ES 3.00 / 3.10 multi-target entry point dispatched by `ir.stage_meta.stage_kind`."""
    if ir.stage_meta.stage_kind == IR_STAGE_COMPUTE:
        return emit_compute_glsl(ir, include_version_header=include_version_header)
    if ir.stage_meta.stage_kind == IR_STAGE_VERTEX or ir.stage_meta.stage_kind == IR_STAGE_FRAGMENT:
        if ir.has_op(IR_OP_STAGE_INPUT) or ir.has_op(IR_OP_STAGE_OUTPUT):
            return emit_stage_glsl_es300(ir, include_version_header=include_version_header)
        if ir.stage_meta.stage_kind == IR_STAGE_VERTEX:
            return emit_surface_wpo_glsl_es300(
                ir,
                include_version_header=include_version_header,
                emit_struct_defs=emit_struct_defs,
            )
    return emit_surface_glsl_es300(
        ir,
        include_version_header=include_version_header,
        emit_struct_defs=emit_struct_defs,
    )


def emit_image_effect_wgsl(ir: ShaderIrGraph) -> String:
    """Emits a complete, deterministic WGSL fullscreen `ImageEffect` module from `ShaderIrGraph`."""
    var s = String("// Flint Engine v5 ShaderDsl v2 ImageEffect -> WGSL (effect: ") + ir.name + ")\n"
    for i in range(len(ir.params.specs)):
        ref sp = ir.params.specs[i]
        s += "// param[" + String(sp.slot) + "] " + sp.name + " (" + sp.kind_name() + ")\n"

    s += "struct FlintShaderParams {\n"
    s += "    data: array<vec4<f32>, 4>,\n"
    s += "};\n"
    s += "@group(0) @binding(0) var<uniform> flint_params: FlintShaderParams;\n"
    s += "struct FlintImageEffectUniforms {\n"
    s += "    time_dt_res: vec4<f32>,\n"
    s += "};\n"
    s += "@group(0) @binding(1) var<uniform> flint_fx: FlintImageEffectUniforms;\n"
    s += "@group(0) @binding(2) var flint_color_tex: texture_2d<f32>;\n"
    s += "@group(0) @binding(3) var flint_prev_tex: texture_2d<f32>;\n"
    s += "@group(0) @binding(4) var flint_fx_sampler: sampler;\n"
    if _ir_uses_audio(ir):
        s += "struct FlintAudioTelemetry {\n"
        s += "    data: array<vec4<f32>, 4>,\n"
        s += "};\n"
        s += "@group(0) @binding(5) var<uniform> flint_audio: FlintAudioTelemetry;\n"
    s += _emit_wgsl_spec_consts(ir)

    s += "\nstruct FlintImageEffectIn {\n"
    s += "    color: vec3<f32>,\n"
    s += "    previous: vec3<f32>,\n"
    s += "    uv: vec2<f32>,\n"
    s += "    time: f32,\n"
    s += "    dt: f32,\n"
    s += "};\n\n"

    s += "fn flint_eval_image_effect(inp: FlintImageEffectIn) -> vec3<f32> {\n"
    for i in range(len(ir.insts)):
        ref ins = ir.insts[i]
        if ins.op == IR_OP_INPUT:
            s += (
                "    let "
                + _ssa(ins.result_id)
                + ": "
                + _wgsl_type(ins.result_type)
                + " = "
                + _image_effect_input_expr(ins.label, True)
                + ";\n"
            )
        elif ins.op == IR_OP_PARAM_F32:
            s += "    let " + _ssa(ins.result_id) + ": f32 = " + _param_access_wgsl(Int(ins.const_u32)) + "; // " + ins.label + "\n"
        elif ins.op == IR_OP_CONST_F32:
            s += "    let " + _ssa(ins.result_id) + ": f32 = " + _fmt_f32_literal(ins.const_f32) + ";\n"
        elif ins.op == IR_OP_CONST_U32:
            s += "    let " + _ssa(ins.result_id) + ": u32 = " + String(ins.const_u32) + "u;\n"
        elif ins.op == IR_OP_CONST_I32:
            s += "    let " + _ssa(ins.result_id) + ": i32 = " + String(bitcast[DType.int32](ins.const_u32)) + "i;\n"
        elif ins.op == IR_OP_CONST_BOOL:
            var b_lit = String("true") if ins.const_u32 != 0 else String("false")
            s += "    let " + _ssa(ins.result_id) + ": bool = " + b_lit + ";\n"
        elif ins.op == IR_OP_VAR_F32:
            s += "    var " + _lvar(ins.result_id) + ": f32 = 0.0;\n"
        elif ins.op == IR_OP_VAR_U32:
            s += "    var " + _lvar(ins.result_id) + ": u32 = 0u;\n"
    s += _emit_wgsl_spec_const_bindings(ir)

    var indent = 1
    for i in range(len(ir.insts)):
        ref ins = ir.insts[i]
        var op = ins.op
        if _is_hoisted_op(op):
            continue
        if op == IR_OP_ELSE or op == IR_OP_IF_END or op == IR_OP_LOOP_END:
            if indent > 1:
                indent -= 1
        s += _emit_wgsl_inst(ins, indent, "inp.color")
        if op == IR_OP_IF_BEGIN or op == IR_OP_ELSE or op == IR_OP_LOOP_BEGIN:
            indent += 1

    var out_map = Dict[String, UInt32]()
    for i in range(len(ir.outputs)):
        out_map[ir.outputs[i].name] = ir.outputs[i].id

    s += (
        "    return vec3<f32>("
        + _lookup_out(out_map, "out_color.x", "inp.color.x")
        + ", "
        + _lookup_out(out_map, "out_color.y", "inp.color.y")
        + ", "
        + _lookup_out(out_map, "out_color.z", "inp.color.z")
        + ");\n"
    )
    s += "}\n\n"

    s += "struct FlintImageEffectVsOut {\n"
    s += "    @builtin(position) pos: vec4<f32>,\n"
    s += "    @location(0) uv: vec2<f32>,\n"
    s += "};\n\n"
    s += "@vertex\n"
    s += "fn vs_image_effect(@builtin(vertex_index) vid: u32) -> FlintImageEffectVsOut {\n"
    s += "    var p = array<vec2<f32>, 3>(\n"
    s += "        vec2<f32>(-1.0, -1.0),\n"
    s += "        vec2<f32>(3.0, -1.0),\n"
    s += "        vec2<f32>(-1.0, 3.0),\n"
    s += "    );\n"
    s += "    var out: FlintImageEffectVsOut;\n"
    s += "    out.pos = vec4<f32>(p[vid], 0.0, 1.0);\n"
    s += "    out.uv = vec2<f32>(p[vid].x * 0.5 + 0.5, 0.5 - p[vid].y * 0.5);\n"
    s += "    return out;\n"
    s += "}\n\n"
    s += "@fragment\n"
    s += "fn fs_image_effect(v: FlintImageEffectVsOut) -> @location(0) vec4<f32> {\n"
    s += "    var fx_in: FlintImageEffectIn;\n"
    s += "    fx_in.color = textureSampleLevel(flint_color_tex, flint_fx_sampler, v.uv, 0.0).rgb;\n"
    s += "    fx_in.previous = textureSampleLevel(flint_prev_tex, flint_fx_sampler, v.uv, 0.0).rgb;\n"
    s += "    fx_in.uv = v.uv;\n"
    s += "    fx_in.time = flint_fx.time_dt_res.x;\n"
    s += "    fx_in.dt = flint_fx.time_dt_res.y;\n"
    s += "    return vec4<f32>(max(flint_eval_image_effect(fx_in), vec3<f32>(0.0)), 1.0);\n"
    s += "}\n"
    return s^


def emit_image_effect_glsl_es300(
    ir: ShaderIrGraph,
    include_version_header: Bool = True,
) -> String:
    """Emits a complete, deterministic GLSL ES 3.00 fullscreen `ImageEffect` shader from `ShaderIrGraph`."""
    var s = String("")
    if include_version_header:
        s += "#version 300 es\n"
        s += "precision highp float;\n"
        s += "precision highp int;\n"
    s += "// Flint Engine v5 ShaderDsl v2 ImageEffect -> GLSL ES 3.00 (effect: " + ir.name + ")\n"
    for i in range(len(ir.params.specs)):
        ref sp = ir.params.specs[i]
        s += "// param[" + String(sp.slot) + "] " + sp.name + " (" + sp.kind_name() + ")\n"

    s += "uniform vec4 u_flint_params[4];\n"
    if _ir_uses_audio(ir):
        s += "uniform vec4 u_audio[4];\n"
    s += "uniform sampler2D u_flint_color_tex;\n"
    s += "uniform sampler2D u_flint_prev_tex;\n"
    s += "uniform float u_time;\n"
    s += "uniform float u_dt;\n"
    s += _emit_glsl_spec_consts(ir)
    s += "in vec2 v_uv;\n"
    s += "out vec4 fragColor;\n\n"

    s += "struct FlintImageEffectIn {\n"
    s += "    vec3 color;\n"
    s += "    vec3 previous;\n"
    s += "    vec2 uv;\n"
    s += "    float time;\n"
    s += "    float dt;\n"
    s += "};\n\n"

    s += "vec3 flint_eval_image_effect(FlintImageEffectIn inp) {\n"
    for i in range(len(ir.insts)):
        ref ins = ir.insts[i]
        if ins.op == IR_OP_INPUT:
            s += (
                "    "
                + _glsl_type(ins.result_type)
                + " "
                + _ssa(ins.result_id)
                + " = "
                + _image_effect_input_expr(ins.label, False)
                + ";\n"
            )
        elif ins.op == IR_OP_PARAM_F32:
            s += "    float " + _ssa(ins.result_id) + " = " + _param_access_glsl(Int(ins.const_u32)) + "; // " + ins.label + "\n"
        elif ins.op == IR_OP_CONST_F32:
            s += "    float " + _ssa(ins.result_id) + " = " + _fmt_f32_literal(ins.const_f32) + ";\n"
        elif ins.op == IR_OP_CONST_U32:
            s += "    uint " + _ssa(ins.result_id) + " = " + String(ins.const_u32) + "u;\n"
        elif ins.op == IR_OP_CONST_I32:
            s += "    int " + _ssa(ins.result_id) + " = " + String(bitcast[DType.int32](ins.const_u32)) + ";\n"
        elif ins.op == IR_OP_CONST_BOOL:
            var b_lit = String("true") if ins.const_u32 != 0 else String("false")
            s += "    bool " + _ssa(ins.result_id) + " = " + b_lit + ";\n"
        elif ins.op == IR_OP_VAR_F32:
            s += "    float " + _lvar(ins.result_id) + " = 0.0;\n"
        elif ins.op == IR_OP_VAR_U32:
            s += "    uint " + _lvar(ins.result_id) + " = 0u;\n"
    s += _emit_glsl_spec_const_bindings(ir)

    var indent = 1
    for i in range(len(ir.insts)):
        ref ins = ir.insts[i]
        var op = ins.op
        if _is_hoisted_op(op):
            continue
        if op == IR_OP_ELSE or op == IR_OP_IF_END or op == IR_OP_LOOP_END:
            if indent > 1:
                indent -= 1
        s += _emit_glsl_inst(ins, indent, "inp.color")
        if op == IR_OP_IF_BEGIN or op == IR_OP_ELSE or op == IR_OP_LOOP_BEGIN:
            indent += 1

    var out_map = Dict[String, UInt32]()
    for i in range(len(ir.outputs)):
        out_map[ir.outputs[i].name] = ir.outputs[i].id

    s += (
        "    return vec3("
        + _lookup_out(out_map, "out_color.x", "inp.color.x")
        + ", "
        + _lookup_out(out_map, "out_color.y", "inp.color.y")
        + ", "
        + _lookup_out(out_map, "out_color.z", "inp.color.z")
        + ");\n"
    )
    s += "}\n\n"

    s += "void main() {\n"
    s += "    FlintImageEffectIn fx_in;\n"
    s += "    fx_in.color = texture(u_flint_color_tex, v_uv).rgb;\n"
    s += "    fx_in.previous = texture(u_flint_prev_tex, v_uv).rgb;\n"
    s += "    fx_in.uv = v_uv;\n"
    s += "    fx_in.time = u_time;\n"
    s += "    fx_in.dt = u_dt;\n"
    s += "    fragColor = vec4(max(flint_eval_image_effect(fx_in), vec3(0.0)), 1.0);\n"
    s += "}\n"
    return s^


# ============================================================================
# 3. Structural WGSL & GLSL ES 3.00 Source Validators (Pure Mojo)
# ============================================================================

@fieldwise_init
struct ShaderSourceValidation(Copyable, Movable):
    var valid: Bool
    var error: String
    var line_count: Int
    var brace_depth_end: Int


def _check_balanced_delimiters(src: String) -> Tuple[Bool, String, Int, Int]:
    var braces = 0
    var parens = 0
    var brackets = 0
    var lines = 1
    var bytes = src.as_bytes()
    var n = len(bytes)
    var i = 0
    while i < n:
        var c = bytes[i]
        # Skip single-line comments `// ...`
        if c == 47 and i + 1 < n and bytes[i + 1] == 47:
            while i < n and bytes[i] != 10:
                i += 1
            continue
        if c == 10:
            lines += 1
        elif c == 123:  # '{'
            braces += 1
        elif c == 125:  # '}'
            braces -= 1
            if braces < 0:
                return (False, String("unmatched closing brace '}'"), lines, braces)
        elif c == 40:  # '('
            parens += 1
        elif c == 41:  # ')'
            parens -= 1
            if parens < 0:
                return (False, String("unmatched closing paren ')'"), lines, braces)
        elif c == 91:  # '['
            brackets += 1
        elif c == 93:  # ']'
            brackets -= 1
            if brackets < 0:
                return (False, String("unmatched closing bracket ']'"), lines, braces)
        i += 1
    if braces != 0:
        return (False, String("unclosed braces"), lines, braces)
    if parens != 0:
        return (False, String("unclosed parentheses"), lines, braces)
    if brackets != 0:
        return (False, String("unclosed brackets"), lines, braces)
    return (True, String(""), lines, 0)


def emit_compute_wgsl(ir: ShaderIrGraph) -> String:
    """Emits a complete WGSL compute shader with storage buffers, workgroup LDS, and barriers from `ShaderIrGraph` v2."""
    var s = String("// Flint Engine v6 ShaderIrGraph v2 Compute -> WGSL (kernel: ") + ir.name + ")\n"
    if ir.push_word_count > 0:
        var n_v4 = max(1, (ir.push_word_count + 3) // 4)
        s += "struct FlintPushConstants {\n"
        s += "    words: array<vec4<u32>, " + String(n_v4) + ">,\n"
        s += "};\n"
        s += "@group(0) @binding(31) var<uniform> flint_push: FlintPushConstants;\n"
    for i in range(len(ir.buffers)):
        ref b = ir.buffers[i]
        var access = String("read") if b.read_only else String("read_write")
        s += (
            "@group(0) @binding(" + String(b.binding) + ") var<storage, " + access + "> flint_buf_"
            + String(b.binding) + ": array<u32>; // " + b.name + "\n"
        )
    for i in range(len(ir.images)):
        ref im = ir.images[i]
        var im_access = String("read") if im.read_only else String("read_write")
        s += (
            "@group(0) @binding(" + String(im.binding) + ") var flint_img_"
            + String(im.binding) + ": texture_storage_2d<rgba16float, " + im_access + ">; // " + im.name + "\n"
        )
    if ir.uses_texture:
        s += "@group(1) @binding(1) var flint_albedo_tex: texture_2d<f32>;\n"
        s += "@group(1) @binding(2) var flint_sampler: sampler;\n"
    for i in range(len(ir.lds_arrays)):
        ref ld = ir.lds_arrays[i]
        s += (
            "var<workgroup> flint_lds_" + String(ld.id) + ": array<"
            + _wgsl_type(ld.elem_type) + ", " + String(ld.count) + ">; // " + ld.name + "\n"
        )
    s += _emit_wgsl_spec_consts(ir)
    s += (
        "\n@compute @workgroup_size("
        + String(max(1, ir.stage_meta.workgroup_x)) + ", "
        + String(max(1, ir.stage_meta.workgroup_y)) + ", "
        + String(max(1, ir.stage_meta.workgroup_z)) + ")\n"
    )
    s += "fn cs_main(\n"
    s += "    @builtin(global_invocation_id) gid: vec3<u32>,\n"
    s += "    @builtin(local_invocation_id) lid: vec3<u32>,\n"
    s += "    @builtin(workgroup_id) wgid: vec3<u32>,\n"
    s += ") {\n"
    for i in range(len(ir.insts)):
        ref ins = ir.insts[i]
        if ins.op == IR_OP_CONST_F32:
            s += "    let " + _ssa(ins.result_id) + ": f32 = " + _fmt_f32_literal(ins.const_f32) + ";\n"
        elif ins.op == IR_OP_CONST_U32:
            s += "    let " + _ssa(ins.result_id) + ": u32 = " + String(ins.const_u32) + "u;\n"
        elif ins.op == IR_OP_CONST_I32:
            s += "    let " + _ssa(ins.result_id) + ": i32 = " + String(bitcast[DType.int32](ins.const_u32)) + "i;\n"
        elif ins.op == IR_OP_CONST_BOOL:
            var bl = String("true") if ins.const_u32 != 0 else String("false")
            s += "    let " + _ssa(ins.result_id) + ": bool = " + bl + ";\n"
        elif ins.op == IR_OP_VAR_F32:
            s += "    var " + _lvar(ins.result_id) + ": f32 = 0.0;\n"
        elif ins.op == IR_OP_VAR_U32:
            s += "    var " + _lvar(ins.result_id) + ": u32 = 0u;\n"
    s += _emit_wgsl_spec_const_bindings(ir)
    var indent = 1
    for i in range(len(ir.insts)):
        ref ins = ir.insts[i]
        var op = ins.op
        if _is_hoisted_op(op):
            continue
        if op == IR_OP_ELSE or op == IR_OP_IF_END or op == IR_OP_LOOP_END:
            if indent > 1:
                indent -= 1
        s += _emit_wgsl_inst(ins, indent, "")
        if op == IR_OP_IF_BEGIN or op == IR_OP_ELSE or op == IR_OP_LOOP_BEGIN:
            indent += 1
    s += "}\n"
    return s^


def emit_compute_glsl(ir: ShaderIrGraph, include_version_header: Bool = True) -> String:
    """Emits a complete GLSL ES 3.10 compute shader with SSBOs, workgroup shared LDS, and barriers from `ShaderIrGraph` v2."""
    var s = String("")
    if include_version_header:
        s += "#version 310 es\n"
        s += "precision highp float;\n"
        s += "precision highp int;\n"
    s += "// Flint Engine v6 ShaderIrGraph v2 Compute -> GLSL ES 3.10 (kernel: " + ir.name + ")\n"
    s += (
        "layout(local_size_x = " + String(max(1, ir.stage_meta.workgroup_x))
        + ", local_size_y = " + String(max(1, ir.stage_meta.workgroup_y))
        + ", local_size_z = " + String(max(1, ir.stage_meta.workgroup_z)) + ") in;\n"
    )
    if ir.push_word_count > 0:
        var n_v4 = max(1, (ir.push_word_count + 3) // 4)
        s += "uniform uvec4 u_flint_push[" + String(n_v4) + "];\n"
    for i in range(len(ir.buffers)):
        ref b = ir.buffers[i]
        var qual = String("readonly ") if b.read_only else String("")
        s += (
            "layout(std430, binding = " + String(b.binding) + ") " + qual
            + "buffer FlintBuf_" + String(b.binding) + " { uint data[]; } flint_buf_"
            + String(b.binding) + "; // " + b.name + "\n"
        )
    for i in range(len(ir.lds_arrays)):
        ref ld = ir.lds_arrays[i]
        s += (
            "shared " + _glsl_type(ld.elem_type) + " flint_lds_" + String(ld.id)
            + "[" + String(ld.count) + "]; // " + ld.name + "\n"
        )
    for i in range(len(ir.images)):
        ref im = ir.images[i]
        var qual = String("readonly ") if im.read_only else String("")
        s += (
            "layout(rgba16f, binding = " + String(im.binding) + ") " + qual
            + "uniform highp image2D flint_img_" + String(im.binding) + "; // " + im.name + "\n"
        )
    if ir.uses_texture:
        s += "uniform sampler2D u_flint_albedo_tex;\n"
    s += _emit_glsl_spec_consts(ir)
    s += "\nvoid main() {\n"
    for i in range(len(ir.insts)):
        ref ins = ir.insts[i]
        if ins.op == IR_OP_CONST_F32:
            s += "    float " + _ssa(ins.result_id) + " = " + _fmt_f32_literal(ins.const_f32) + ";\n"
        elif ins.op == IR_OP_CONST_U32:
            s += "    uint " + _ssa(ins.result_id) + " = " + String(ins.const_u32) + "u;\n"
        elif ins.op == IR_OP_CONST_I32:
            s += "    int " + _ssa(ins.result_id) + " = " + String(bitcast[DType.int32](ins.const_u32)) + ";\n"
        elif ins.op == IR_OP_CONST_BOOL:
            var bl = String("true") if ins.const_u32 != 0 else String("false")
            s += "    bool " + _ssa(ins.result_id) + " = " + bl + ";\n"
        elif ins.op == IR_OP_VAR_F32:
            s += "    float " + _lvar(ins.result_id) + " = 0.0;\n"
        elif ins.op == IR_OP_VAR_U32:
            s += "    uint " + _lvar(ins.result_id) + " = 0u;\n"
    s += _emit_glsl_spec_const_bindings(ir)
    var indent = 1
    for i in range(len(ir.insts)):
        ref ins = ir.insts[i]
        var op = ins.op
        if _is_hoisted_op(op):
            continue
        if op == IR_OP_ELSE or op == IR_OP_IF_END or op == IR_OP_LOOP_END:
            if indent > 1:
                indent -= 1
        s += _emit_glsl_inst(ins, indent, "")
        if op == IR_OP_IF_BEGIN or op == IR_OP_ELSE or op == IR_OP_LOOP_BEGIN:
            indent += 1
    s += "}\n"
    return s^


def emit_surface_wpo_wgsl(ir: ShaderIrGraph) -> String:
    """Emits a dead-output-sliced WGSL vertex World-Position-Offset (WPO) helper from `ShaderIrGraph` v2."""
    var wpo_ir = ir.slice_wpo()
    var s = String("// Flint Engine v6 ShaderIrGraph v2 Sliced WPO -> WGSL (shader: ") + wpo_ir.name + ")\n"
    s += "struct FlintShaderParams {\n"
    s += "    data: array<vec4<f32>, 4>,\n"
    s += "};\n"
    s += "@group(1) @binding(0) var<uniform> flint_params: FlintShaderParams;\n"
    if _ir_uses_audio(wpo_ir):
        s += "struct FlintAudioTelemetry {\n"
        s += "    data: array<vec4<f32>, 4>,\n"
        s += "};\n"
        s += "@group(1) @binding(3) var<uniform> flint_audio: FlintAudioTelemetry;\n"
    s += _emit_wgsl_spec_consts(wpo_ir)
    s += "\nstruct FlintSurfaceIn {\n"
    s += "    world_pos: vec3<f32>,\n"
    s += "    local_pos: vec3<f32>,\n"
    s += "    normal: vec3<f32>,\n"
    s += "    uv: vec2<f32>,\n"
    s += "    view_dir: vec3<f32>,\n"
    s += "    time: f32,\n"
    s += "    color: vec3<f32>,\n"
    s += "    values: vec3<f32>,\n"
    s += "    has_texture: bool,\n"
    s += "    ddx_uv: vec2<f32>,\n"
    s += "    ddy_uv: vec2<f32>,\n"
    s += "    albedo_tex: u32,\n"
    s += "    normal_tex: u32,\n"
    s += "    orm_tex: u32,\n"
    s += "    detail_tex: u32,\n"
    s += "    has_normal_tex: bool,\n"
    s += "    has_orm_tex: bool,\n"
    s += "    has_detail_tex: bool,\n"
    s += "    vertex_ao: f32,\n"
    s += "    instance_param: f32,\n"
    s += "    instance_id: u32,\n"
    s += "    material_id: u32,\n"
    s += "    camera_pos: vec3<f32>,\n"
    s += "};\n\n"
    s += "fn flint_eval_wpo(inp: FlintSurfaceIn) -> vec3<f32> {\n"
    for i in range(len(wpo_ir.insts)):
        ref ins = wpo_ir.insts[i]
        if ins.op == IR_OP_INPUT:
            s += "    let " + _ssa(ins.result_id) + ": " + _wgsl_type(ins.result_type) + " = " + _input_expr(ins.label, True) + ";\n"
        elif ins.op == IR_OP_PARAM_F32:
            s += "    let " + _ssa(ins.result_id) + ": f32 = " + _param_access_wgsl(Int(ins.const_u32)) + "; // " + ins.label + "\n"
        elif ins.op == IR_OP_CONST_F32:
            s += "    let " + _ssa(ins.result_id) + ": f32 = " + _fmt_f32_literal(ins.const_f32) + ";\n"
        elif ins.op == IR_OP_CONST_U32:
            s += "    let " + _ssa(ins.result_id) + ": u32 = " + String(ins.const_u32) + "u;\n"
        elif ins.op == IR_OP_CONST_I32:
            s += "    let " + _ssa(ins.result_id) + ": i32 = " + String(bitcast[DType.int32](ins.const_u32)) + "i;\n"
        elif ins.op == IR_OP_CONST_BOOL:
            var bl = String("true") if ins.const_u32 != 0 else String("false")
            s += "    let " + _ssa(ins.result_id) + ": bool = " + bl + ";\n"
        elif ins.op == IR_OP_VAR_F32:
            s += "    var " + _lvar(ins.result_id) + ": f32 = 0.0;\n"
        elif ins.op == IR_OP_VAR_U32:
            s += "    var " + _lvar(ins.result_id) + ": u32 = 0u;\n"
    s += _emit_wgsl_spec_const_bindings(wpo_ir)
    var indent = 1
    for i in range(len(wpo_ir.insts)):
        ref ins = wpo_ir.insts[i]
        var op = ins.op
        if _is_hoisted_op(op):
            continue
        if op == IR_OP_ELSE or op == IR_OP_IF_END or op == IR_OP_LOOP_END:
            if indent > 1:
                indent -= 1
        s += _emit_wgsl_inst(ins, indent, "vec3<f32>(0.0)")
        if op == IR_OP_IF_BEGIN or op == IR_OP_ELSE or op == IR_OP_LOOP_BEGIN:
            indent += 1
    var out_map = Dict[String, UInt32]()
    for i in range(len(wpo_ir.outputs)):
        out_map[wpo_ir.outputs[i].name] = wpo_ir.outputs[i].id
    s += (
        "    return clamp(vec3<f32>("
        + _lookup_out(out_map, "world_pos_offset.x", "0.0") + ", "
        + _lookup_out(out_map, "world_pos_offset.y", "0.0") + ", "
        + _lookup_out(out_map, "world_pos_offset.z", "0.0")
        + "), vec3<f32>(-1000.0), vec3<f32>(1000.0));\n"
    )
    s += "}\n"
    return s^


def emit_surface_wpo_glsl_es300(
    ir: ShaderIrGraph,
    include_version_header: Bool = True,
    emit_struct_defs: Bool = True,
) -> String:
    """Emits a dead-output-sliced GLSL ES 3.00 vertex World-Position-Offset (WPO) helper from `ShaderIrGraph` v2."""
    var wpo_ir = ir.slice_wpo()
    var s = String("")
    if include_version_header:
        s += "#version 300 es\n"
        s += "precision highp float;\n"
        s += "precision highp int;\n"
    s += "// Flint Engine v6 ShaderIrGraph v2 Sliced WPO -> GLSL ES 3.00 (shader: " + wpo_ir.name + ")\n"
    s += "uniform vec4 u_flint_params[4];\n"
    if _ir_uses_audio(wpo_ir):
        s += "uniform vec4 u_audio[4];\n"
    s += _emit_glsl_spec_consts(wpo_ir)
    if emit_struct_defs:
        s += "\nstruct FlintSurfaceIn {\n"
        s += "    vec3 world_pos;\n"
        s += "    vec3 local_pos;\n"
        s += "    vec3 normal;\n"
        s += "    vec2 uv;\n"
        s += "    vec3 view_dir;\n"
        s += "    float time;\n"
        s += "    vec3 color;\n"
        s += "    vec3 values;\n"
        s += "    bool has_texture;\n"
        s += "    vec2 ddx_uv;\n"
        s += "    vec2 ddy_uv;\n"
        s += "    uint albedo_tex;\n"
        s += "    uint normal_tex;\n"
        s += "    uint orm_tex;\n"
        s += "    uint detail_tex;\n"
        s += "    bool has_normal_tex;\n"
        s += "    bool has_orm_tex;\n"
        s += "    bool has_detail_tex;\n"
        s += "    float vertex_ao;\n"
        s += "    float instance_param;\n"
        s += "    uint instance_id;\n"
        s += "    uint material_id;\n"
        s += "    vec3 camera_pos;\n"
        s += "};\n\n"
    s += "vec3 flint_eval_wpo(FlintSurfaceIn inp) {\n"
    for i in range(len(wpo_ir.insts)):
        ref ins = wpo_ir.insts[i]
        if ins.op == IR_OP_INPUT:
            s += "    " + _glsl_type(ins.result_type) + " " + _ssa(ins.result_id) + " = " + _input_expr(ins.label, False, False) + ";\n"
        elif ins.op == IR_OP_PARAM_F32:
            s += "    float " + _ssa(ins.result_id) + " = " + _param_access_glsl(Int(ins.const_u32)) + "; // " + ins.label + "\n"
        elif ins.op == IR_OP_CONST_F32:
            s += "    float " + _ssa(ins.result_id) + " = " + _fmt_f32_literal(ins.const_f32) + ";\n"
        elif ins.op == IR_OP_CONST_U32:
            s += "    uint " + _ssa(ins.result_id) + " = " + String(ins.const_u32) + "u;\n"
        elif ins.op == IR_OP_CONST_I32:
            s += "    int " + _ssa(ins.result_id) + " = " + String(bitcast[DType.int32](ins.const_u32)) + ";\n"
        elif ins.op == IR_OP_CONST_BOOL:
            var bl = String("true") if ins.const_u32 != 0 else String("false")
            s += "    bool " + _ssa(ins.result_id) + " = " + bl + ";\n"
        elif ins.op == IR_OP_VAR_F32:
            s += "    float " + _lvar(ins.result_id) + " = 0.0;\n"
        elif ins.op == IR_OP_VAR_U32:
            s += "    uint " + _lvar(ins.result_id) + " = 0u;\n"
    s += _emit_glsl_spec_const_bindings(wpo_ir)
    var indent = 1
    for i in range(len(wpo_ir.insts)):
        ref ins = wpo_ir.insts[i]
        var op = ins.op
        if _is_hoisted_op(op):
            continue
        if op == IR_OP_ELSE or op == IR_OP_IF_END or op == IR_OP_LOOP_END:
            if indent > 1:
                indent -= 1
        s += _emit_glsl_inst(ins, indent, "vec3(0.0)")
        if op == IR_OP_IF_BEGIN or op == IR_OP_ELSE or op == IR_OP_LOOP_BEGIN:
            indent += 1
    var out_map = Dict[String, UInt32]()
    for i in range(len(wpo_ir.outputs)):
        out_map[wpo_ir.outputs[i].name] = wpo_ir.outputs[i].id
    s += (
        "    return clamp(vec3("
        + _lookup_out(out_map, "world_pos_offset.x", "0.0") + ", "
        + _lookup_out(out_map, "world_pos_offset.y", "0.0") + ", "
        + _lookup_out(out_map, "world_pos_offset.z", "0.0")
        + "), vec3(-1000.0), vec3(1000.0));\n"
    )
    s += "}\n"
    return s^


def emit_stage_wgsl(ir: ShaderIrGraph) -> String:
    """Emits a complete WGSL `@vertex` or `@fragment` stage module with explicit `StageIn`/`StageOut` I/O."""
    var is_vert = ir.stage_meta.stage_kind == IR_STAGE_VERTEX
    var stage_tag = String("Vertex") if is_vert else String("Fragment")
    var s = String("// Flint Engine v7 ShaderIrGraph v2 ") + stage_tag + " Stage -> WGSL (shader: " + ir.name + ")\n"
    s += "struct FlintShaderParams {\n"
    s += "    data: array<vec4<f32>, 4>,\n"
    s += "};\n"
    s += "@group(1) @binding(0) var<uniform> flint_params: FlintShaderParams;\n"
    if ir.uses_texture:
        s += "@group(1) @binding(1) var flint_albedo_tex: texture_2d<f32>;\n"
        s += "@group(1) @binding(2) var flint_sampler: sampler;\n"
    for i in range(len(ir.buffers)):
        ref b = ir.buffers[i]
        var access = String("read") if b.read_only else String("read_write")
        s += "@group(0) @binding(" + String(b.binding) + ") var<storage, " + access + "> flint_buf_" + String(b.binding) + ": array<u32>;\n"
    for i in range(len(ir.images)):
        ref im = ir.images[i]
        var im_access = String("read") if im.read_only else String("read_write")
        s += "@group(0) @binding(" + String(im.binding) + ") var flint_img_" + String(im.binding) + ": texture_storage_2d<rgba16float, " + im_access + ">;\n"
    s += _emit_wgsl_spec_consts(ir)

    s += "\nstruct StageIn {\n"
    var has_in = False
    for i in range(len(ir.insts)):
        ref ins = ir.insts[i]
        if ins.op == IR_OP_STAGE_INPUT:
            has_in = True
            var fname = ins.label if ins.label.byte_length() > 0 else ("in_loc_" + String(ins.const_u32))
            s += "    @location(" + String(ins.const_u32) + ") " + fname + ": " + _wgsl_type(ins.result_type) + ",\n"
    if not has_in:
        s += "    @location(0) _unused_in: vec4<f32>,\n"
    s += "};\n"

    s += "struct StageOut {\n"
    var has_out = False
    for i in range(len(ir.insts)):
        ref ins = ir.insts[i]
        if ins.op == IR_OP_STAGE_OUTPUT:
            has_out = True
            var fname = ins.label if ins.label.byte_length() > 0 else ("out_loc_" + String(ins.const_u32))
            if is_vert and (fname == "clip_pos" or fname == "gl_Position"):
                s += "    @builtin(position) " + fname + ": vec4<f32>,\n"
            else:
                s += "    @location(" + String(ins.const_u32) + ") " + fname + ": " + _wgsl_type(ins.result_type) + ",\n"
    if not has_out:
        if is_vert:
            s += "    @builtin(position) clip_pos: vec4<f32>,\n"
        else:
            s += "    @location(0) frag_color: vec4<f32>,\n"
    s += "};\n\n"

    s += ("@vertex\nfn vs_main(" if is_vert else "@fragment\nfn fs_main(") + "stage_in: StageIn) -> StageOut {\n"
    s += "    var stage_out: StageOut;\n"
    for i in range(len(ir.insts)):
        ref ins = ir.insts[i]
        if ins.op == IR_OP_CONST_F32:
            s += "    let " + _ssa(ins.result_id) + ": f32 = " + _fmt_f32_literal(ins.const_f32) + ";\n"
        elif ins.op == IR_OP_CONST_U32:
            s += "    let " + _ssa(ins.result_id) + ": u32 = " + String(ins.const_u32) + "u;\n"
        elif ins.op == IR_OP_CONST_I32:
            s += "    let " + _ssa(ins.result_id) + ": i32 = " + String(bitcast[DType.int32](ins.const_u32)) + "i;\n"
        elif ins.op == IR_OP_CONST_BOOL:
            var bl = String("true") if ins.const_u32 != 0 else String("false")
            s += "    let " + _ssa(ins.result_id) + ": bool = " + bl + ";\n"
        elif ins.op == IR_OP_PARAM_F32:
            s += "    let " + _ssa(ins.result_id) + ": f32 = " + _param_access_wgsl(Int(ins.const_u32)) + ";\n"
        elif ins.op == IR_OP_VAR_F32:
            s += "    var " + _lvar(ins.result_id) + ": f32 = 0.0;\n"
        elif ins.op == IR_OP_VAR_U32:
            s += "    var " + _lvar(ins.result_id) + ": u32 = 0u;\n"
    s += _emit_wgsl_spec_const_bindings(ir)
    var indent = 1
    for i in range(len(ir.insts)):
        ref ins = ir.insts[i]
        var op = ins.op
        if _is_hoisted_op(op):
            continue
        if op == IR_OP_ELSE or op == IR_OP_IF_END or op == IR_OP_LOOP_END:
            if indent > 1:
                indent -= 1
        s += _emit_wgsl_inst(ins, indent, "stage_out")
        if op == IR_OP_IF_BEGIN or op == IR_OP_ELSE or op == IR_OP_LOOP_BEGIN:
            indent += 1
    s += "    return stage_out;\n"
    s += "}\n"
    return s^


def emit_stage_glsl_es300(ir: ShaderIrGraph, include_version_header: Bool = True) -> String:
    """Emits a complete GLSL ES 3.00 vertex or fragment stage shader with `layout(location=...)` I/O."""
    var is_vert = ir.stage_meta.stage_kind == IR_STAGE_VERTEX
    var stage_tag = String("Vertex") if is_vert else String("Fragment")
    var s = String("")
    if include_version_header:
        s += "#version 300 es\n"
        s += "precision highp float;\n"
        s += "precision highp int;\n"
    s += "// Flint Engine v7 ShaderIrGraph v2 " + stage_tag + " Stage -> GLSL ES 3.00 (shader: " + ir.name + ")\n"
    s += "uniform vec4 u_flint_params[4];\n"
    if ir.uses_texture:
        s += "uniform sampler2D u_flint_albedo_tex;\n"
    s += _emit_glsl_spec_consts(ir)
    for i in range(len(ir.insts)):
        ref ins = ir.insts[i]
        if ins.op == IR_OP_STAGE_INPUT:
            var in_name = ins.label if ins.label.byte_length() > 0 else ("in_loc_" + String(ins.const_u32))
            if is_vert:
                s += "layout(location = " + String(ins.const_u32) + ") in " + _glsl_type(ins.result_type) + " " + in_name + ";\n"
            else:
                s += "in " + _glsl_type(ins.result_type) + " " + in_name + ";\n"
        elif ins.op == IR_OP_STAGE_OUTPUT:
            var out_name = ins.label if ins.label.byte_length() > 0 else ("out_loc_" + String(ins.const_u32))
            if is_vert and (out_name == "clip_pos" or out_name == "gl_Position"):
                continue
            if is_vert:
                s += "out " + _glsl_type(ins.result_type) + " " + out_name + ";\n"
            else:
                s += "layout(location = " + String(ins.const_u32) + ") out " + _glsl_type(ins.result_type) + " " + out_name + ";\n"

    s += "\nvoid main() {\n"
    for i in range(len(ir.insts)):
        ref ins = ir.insts[i]
        if ins.op == IR_OP_CONST_F32:
            s += "    float " + _ssa(ins.result_id) + " = " + _fmt_f32_literal(ins.const_f32) + ";\n"
        elif ins.op == IR_OP_CONST_U32:
            s += "    uint " + _ssa(ins.result_id) + " = " + String(ins.const_u32) + "u;\n"
        elif ins.op == IR_OP_CONST_I32:
            s += "    int " + _ssa(ins.result_id) + " = " + String(bitcast[DType.int32](ins.const_u32)) + ";\n"
        elif ins.op == IR_OP_CONST_BOOL:
            var bl = String("true") if ins.const_u32 != 0 else String("false")
            s += "    bool " + _ssa(ins.result_id) + " = " + bl + ";\n"
        elif ins.op == IR_OP_PARAM_F32:
            s += "    float " + _ssa(ins.result_id) + " = " + _param_access_glsl(Int(ins.const_u32)) + ";\n"
        elif ins.op == IR_OP_VAR_F32:
            s += "    float " + _lvar(ins.result_id) + " = 0.0;\n"
        elif ins.op == IR_OP_VAR_U32:
            s += "    uint " + _lvar(ins.result_id) + " = 0u;\n"
    s += _emit_glsl_spec_const_bindings(ir)
    var indent = 1
    for i in range(len(ir.insts)):
        ref ins = ir.insts[i]
        var op = ins.op
        if _is_hoisted_op(op):
            continue
        if op == IR_OP_ELSE or op == IR_OP_IF_END or op == IR_OP_LOOP_END:
            if indent > 1:
                indent -= 1
        s += _emit_glsl_inst(ins, indent, "")
        if op == IR_OP_IF_BEGIN or op == IR_OP_ELSE or op == IR_OP_LOOP_BEGIN:
            indent += 1
    s += "}\n"
    return s^


def validate_wgsl_source(src: String) -> ShaderSourceValidation:
    """Validates emitted WGSL syntax invariants (balanced delimiters, required structs/entry, no GLSL leaks)."""
    var bal = _check_balanced_delimiters(src)
    if not bal[0]:
        return ShaderSourceValidation(False, bal[1], bal[2], bal[3])
    var is_compute = src.find("@compute").or_else(-1) >= 0 and src.find("fn cs_main(").or_else(-1) >= 0
    var is_stage = (src.find("@vertex").or_else(-1) >= 0 and src.find("fn vs_main(").or_else(-1) >= 0) or (src.find("@fragment").or_else(-1) >= 0 and src.find("fn fs_main(").or_else(-1) >= 0)
    if not is_compute and not is_stage:
        if src.find("struct FlintShaderParams").or_else(-1) < 0:
            return ShaderSourceValidation(False, String("missing FlintShaderParams struct"), bal[2], bal[3])
        if src.find("fn flint_eval_surface(").or_else(-1) < 0 and src.find("fn flint_eval_image_effect(").or_else(-1) < 0 and src.find("fn flint_eval_wpo(").or_else(-1) < 0:
            return ShaderSourceValidation(False, String("missing flint_eval_surface, flint_eval_wpo, or flint_eval_image_effect entry"), bal[2], bal[3])
    if src.find("#version").or_else(-1) >= 0:
        return ShaderSourceValidation(False, String("GLSL #version directive leaked into WGSL"), bal[2], bal[3])
    if src.find("inversesqrt(").or_else(-1) >= 0:
        return ShaderSourceValidation(False, String("GLSL inversesqrt() leaked into WGSL (must be inverseSqrt)"), bal[2], bal[3])
    if src.find("textureLod(").or_else(-1) >= 0 or src.find("textureGrad(").or_else(-1) >= 0:
        return ShaderSourceValidation(False, String("GLSL texture call leaked into WGSL"), bal[2], bal[3])
    return ShaderSourceValidation(True, String(""), bal[2], bal[3])


def validate_glsl_es300_source(src: String, require_version_header: Bool = True) -> ShaderSourceValidation:
    """Validates emitted GLSL ES 3.00 / 3.10 invariants (balanced delimiters, ES header, no WGSL leaks)."""
    var bal = _check_balanced_delimiters(src)
    if not bal[0]:
        return ShaderSourceValidation(False, bal[1], bal[2], bal[3])
    var is_compute = src.find("layout(local_size_x =").or_else(-1) >= 0 and src.find("void main()").or_else(-1) >= 0
    var is_stage = (not is_compute) and src.find("void main()").or_else(-1) >= 0 and (src.find("layout(location =").or_else(-1) >= 0 or src.find("gl_Position").or_else(-1) >= 0)
    if is_compute:
        if require_version_header and not src.startswith("#version 310 es\n"):
            return ShaderSourceValidation(False, String("missing #version 310 es header"), bal[2], bal[3])
    elif is_stage:
        if require_version_header and not src.startswith("#version 300 es\n"):
            return ShaderSourceValidation(False, String("missing #version 300 es header"), bal[2], bal[3])
    else:
        if require_version_header and not src.startswith("#version 300 es\n"):
            return ShaderSourceValidation(False, String("missing #version 300 es header"), bal[2], bal[3])
        if src.find("uniform vec4 u_flint_params[4];").or_else(-1) < 0:
            return ShaderSourceValidation(False, String("missing u_flint_params[4] uniform"), bal[2], bal[3])
        if src.find("FlintSurfaceOut flint_eval_surface(").or_else(-1) < 0 and src.find("vec3 flint_eval_image_effect(").or_else(-1) < 0 and src.find("vec3 flint_eval_wpo(").or_else(-1) < 0:
            return ShaderSourceValidation(False, String("missing flint_eval_surface, flint_eval_wpo, or flint_eval_image_effect entry"), bal[2], bal[3])
    if src.find("fma(").or_else(-1) >= 0:
        return ShaderSourceValidation(False, String("fma() is invalid in GLSL ES 3.00"), bal[2], bal[3])
    if src.find("inverseSqrt(").or_else(-1) >= 0:
        return ShaderSourceValidation(False, String("WGSL inverseSqrt() leaked into GLSL ES 3.00"), bal[2], bal[3])
    if src.find("vec3<f32>").or_else(-1) >= 0 or src.find("var<uniform>").or_else(-1) >= 0 or src.find("var<storage").or_else(-1) >= 0:
        return ShaderSourceValidation(False, String("WGSL syntax leaked into GLSL ES 3.00"), bal[2], bal[3])
    return ShaderSourceValidation(True, String(""), bal[2], bal[3])
